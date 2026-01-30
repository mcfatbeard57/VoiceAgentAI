"""
ASR Agent - Speech to text transcription using local Whisper.

Responsibilities:
- Accumulate audio frames into chunks
- Use local Whisper model for transcription
- Emit partial transcripts during speech
- Emit final transcript with confidence score
"""

import asyncio
import io
import time
import tempfile
import os
from typing import AsyncIterator, Optional

from voice_agent.agents.base import BaseAgent
from voice_agent.config import ASRConfig
from voice_agent.events import (
    Event, EventType,
    AudioNormalizedEvent, SilenceDetectedEvent,
    TranscriptPartialEvent, TranscriptFinalEvent
)
from voice_agent.logging_utils import log_with_data
import logging

# Local Whisper import
try:
    import whisper
    import numpy as np
    HAS_WHISPER = True
except ImportError:
    HAS_WHISPER = False


class ASRAgent(BaseAgent):
    """
    Automatic Speech Recognition agent.
    
    Converts speech audio to text using local Whisper model.
    Accumulates audio during speech and transcribes when silence is detected.
    """
    
    def __init__(
        self,
        config: Optional[ASRConfig] = None,
        session_id: Optional[str] = None
    ):
        """
        Initialize ASRAgent.
        
        Args:
            config: ASR configuration
            session_id: Session ID for logging
        """
        super().__init__(session_id)
        self.config = config or ASRConfig()
        
        # Whisper model (loaded lazily)
        self._model = None
        self._model_loaded = False
        
        # Audio accumulator
        self._audio_buffer: list[bytes] = []
        self._speech_start_time: Optional[float] = None
        self._is_accumulating = False
        self._accumulated_duration_ms = 0.0
    
    def _load_model(self):
        """Load Whisper model lazily."""
        if self._model_loaded:
            return
        
        if not HAS_WHISPER:
            self.logger.warning("Whisper not installed. Install with: pip install openai-whisper")
            return
        
        self.logger.info(f"Loading Whisper model: {self.config.model}")
        try:
            self._model = whisper.load_model(
                self.config.model,
                device=self.config.device
            )
            self._model_loaded = True
            self.logger.info(f"Whisper model loaded on {self.config.device}")
        except Exception as e:
            self.logger.error(f"Failed to load Whisper model: {e}")
    
    @property
    def name(self) -> str:
        return "ASRAgent"
    
    def reset(self) -> None:
        """Reset state for new turn."""
        self._audio_buffer.clear()
        self._speech_start_time = None
        self._is_accumulating = False
        self._accumulated_duration_ms = 0.0
    
    async def process(self, event: Event) -> AsyncIterator[Event]:
        """
        Process audio events and produce transcripts.
        
        Accumulates audio during speech, transcribes on silence.
        
        Args:
            event: AudioNormalizedEvent or SilenceDetectedEvent
            
        Yields:
            TranscriptPartialEvent during speech
            TranscriptFinalEvent when speech ends
        """
        with self.log_context():
            if event.event_type == EventType.AUDIO_NORMALIZED:
                assert isinstance(event, AudioNormalizedEvent)
                async for output_event in self._handle_audio(event):
                    yield output_event
            
            elif event.event_type == EventType.SILENCE_DETECTED:
                assert isinstance(event, SilenceDetectedEvent)
                async for output_event in self._handle_silence(event):
                    yield output_event
    
    async def _handle_audio(
        self, event: AudioNormalizedEvent
    ) -> AsyncIterator[Event]:
        """Handle audio frame during speech."""
        if event.is_speech:
            # Start accumulating if not already
            if not self._is_accumulating:
                self._is_accumulating = True
                self._speech_start_time = time.time()
                self.logger.debug("Started accumulating audio")
            
            # Add to buffer
            self._audio_buffer.append(event.audio_data)
            
            # Calculate duration (assuming 20ms frames)
            self._accumulated_duration_ms += 20.0
            
            # Emit partial transcript periodically (every ~1 second)
            if len(self._audio_buffer) % 50 == 0 and len(self._audio_buffer) > 0:
                # For streaming partial, we could transcribe incrementally
                # For simplicity, we just emit a placeholder
                yield TranscriptPartialEvent(
                    session_id=self.session_id,
                    text="[listening...]"
                )
        
        # No output for non-speech frames during accumulation
    
    async def _handle_silence(
        self, event: SilenceDetectedEvent
    ) -> AsyncIterator[Event]:
        """Handle silence detection - trigger transcription."""
        if not self._is_accumulating or not self._audio_buffer:
            return
        
        self.logger.debug(
            f"Speech ended, transcribing {len(self._audio_buffer)} frames"
        )
        
        # Concatenate all audio
        audio_data = b"".join(self._audio_buffer)
        speech_duration = time.time() - (self._speech_start_time or time.time())
        
        # Reset accumulator
        self._audio_buffer.clear()
        self._is_accumulating = False
        self._speech_start_time = None
        
        # Transcribe
        try:
            text, confidence = await self._transcribe(audio_data)
            
            if text.strip():
                log_with_data(
                    self.logger, logging.INFO,
                    f"Transcribed: {text}",
                    confidence=confidence,
                    duration_seconds=speech_duration
                )
                
                yield TranscriptFinalEvent(
                    session_id=self.session_id,
                    text=text,
                    confidence=confidence,
                    duration_seconds=speech_duration
                )
            else:
                self.logger.debug("Empty transcription result")
                
        except Exception as e:
            self.logger.error(f"Transcription error: {e}")
            # Emit empty transcript on error
            yield TranscriptFinalEvent(
                session_id=self.session_id,
                text="",
                confidence=0.0,
                duration_seconds=speech_duration
            )
    
    async def _transcribe(self, audio_data: bytes) -> tuple[str, float]:
        """
        Transcribe audio using local Whisper model.
        
        Args:
            audio_data: 16-bit PCM audio at 16kHz
            
        Returns:
            Tuple of (transcript text, confidence score)
        """
        # Ensure model is loaded
        self._load_model()
        
        if self._model is None:
            self.logger.warning("Whisper model not available, using mock transcription")
            return self._mock_transcribe(audio_data)
        
        # Convert PCM bytes to numpy float array
        audio_array = self._pcm_to_float(audio_data)
        
        # Run transcription in executor to not block
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            lambda: self._model.transcribe(
                audio_array,
                language=self.config.language,
                fp16=False  # Use fp32 for CPU compatibility
            )
        )
        
        text = result.get("text", "").strip()
        
        # Calculate confidence from segment probabilities if available
        segments = result.get("segments", [])
        if segments:
            avg_prob = sum(s.get("no_speech_prob", 0) for s in segments) / len(segments)
            confidence = 1.0 - avg_prob  # Higher prob of speech = higher confidence
        else:
            confidence = 0.9 if text else 0.0
        
        return text, confidence
    
    def _pcm_to_float(self, pcm_data: bytes) -> "np.ndarray":
        """
        Convert 16-bit PCM to float32 numpy array for Whisper.
        
        Args:
            pcm_data: 16-bit mono PCM at 16kHz
            
        Returns:
            Float32 numpy array normalized to [-1, 1]
        """
        import numpy as np
        
        # Convert bytes to int16
        audio_int16 = np.frombuffer(pcm_data, dtype=np.int16)
        
        # Convert to float32 and normalize
        audio_float = audio_int16.astype(np.float32) / 32768.0
        
        return audio_float
    
    def _mock_transcribe(self, audio_data: bytes) -> tuple[str, float]:
        """
        Mock transcription for testing without model.
        
        Returns a placeholder based on audio length.
        """
        duration_seconds = len(audio_data) / (16000 * 2)  # 16kHz, 16-bit
        
        if duration_seconds < 0.5:
            return "", 0.0
        elif duration_seconds < 2:
            return "[short audio detected]", 0.5
        else:
            return "[audio detected - install whisper with: pip install openai-whisper]", 0.5
    
    async def transcribe_audio(self, audio_data: bytes) -> TranscriptFinalEvent:
        """
        Transcribe audio directly (for replay mode).
        
        Args:
            audio_data: Complete audio to transcribe
            
        Returns:
            TranscriptFinalEvent with result
        """
        text, confidence = await self._transcribe(audio_data)
        return TranscriptFinalEvent(
            session_id=self.session_id,
            text=text,
            confidence=confidence
        )
