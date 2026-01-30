"""
Audio Agent - handles audio I/O, buffering, and interruptions.

Responsibilities:
- Buffer incoming PCM audio frames
- Normalize audio levels (RMS-based)
- Detect voice activity (VAD) for barge-in interrupts
- Output normalized frames and interrupt events
"""

from collections import deque
from typing import AsyncIterator, Optional
import struct
import math

from voice_agent.agents.base import BaseAgent
from voice_agent.config import AudioConfig
from voice_agent.events import (
    Event, EventType,
    AudioFrameEvent, AudioNormalizedEvent,
    InterruptEvent, SilenceDetectedEvent
)

# Optional VAD import - graceful fallback if not available
try:
    import webrtcvad
    HAS_WEBRTCVAD = True
except ImportError:
    HAS_WEBRTCVAD = False


class AudioAgent(BaseAgent):
    """
    Audio processing agent.
    
    Handles raw audio input, normalizes levels, detects voice activity,
    and generates interrupt events for barge-in scenarios.
    """
    
    def __init__(
        self,
        config: Optional[AudioConfig] = None,
        session_id: Optional[str] = None
    ):
        """
        Initialize AudioAgent.
        
        Args:
            config: Audio configuration
            session_id: Session ID for logging
        """
        super().__init__(session_id)
        self.config = config or AudioConfig()
        
        # VAD setup
        self._vad = None
        if HAS_WEBRTCVAD:
            self._vad = webrtcvad.Vad(self.config.vad_aggressiveness)
        else:
            self.logger.warning("webrtcvad not available, using simple energy-based VAD")
        
        # State
        self._audio_buffer: deque[bytes] = deque(maxlen=100)
        self._is_speaking = False
        self._silence_frames = 0
        self._speech_frames = 0
        self._current_rms = 0.0
        
        # For interrupt detection during TTS playback
        self._is_playing_tts = False
        
        # Frame size for 20ms at 16kHz (webrtcvad requirement)
        self._frame_size = int(self.config.sample_rate * 0.02) * 2  # 2 bytes per sample
    
    @property
    def name(self) -> str:
        return "AudioAgent"
    
    def reset(self) -> None:
        """Reset state for new turn."""
        self._audio_buffer.clear()
        self._is_speaking = False
        self._silence_frames = 0
        self._speech_frames = 0
        self._current_rms = 0.0
    
    def set_tts_playing(self, is_playing: bool) -> None:
        """
        Set TTS playback state for interrupt detection.
        
        Args:
            is_playing: True if TTS is currently playing
        """
        self._is_playing_tts = is_playing
        if not is_playing:
            # Reset speech detection when TTS stops
            self._speech_frames = 0
    
    async def process(self, event: Event) -> AsyncIterator[Event]:
        """
        Process audio frame events.
        
        Args:
            event: AudioFrameEvent with raw PCM audio
            
        Yields:
            AudioNormalizedEvent with processed audio
            InterruptEvent if barge-in detected
            SilenceDetectedEvent if extended silence
        """
        if event.event_type != EventType.AUDIO_FRAME:
            return
        
        assert isinstance(event, AudioFrameEvent)
        
        with self.log_context():
            audio_data = event.audio_data
            
            # Store in buffer
            self._audio_buffer.append(audio_data)
            
            # Calculate RMS level
            rms = self._calculate_rms(audio_data)
            self._current_rms = rms
            
            # Detect speech using VAD
            is_speech = self._detect_speech(audio_data)
            
            # Emit normalized audio
            yield AudioNormalizedEvent(
                session_id=self.session_id,
                audio_data=audio_data,
                rms_level=rms,
                is_speech=is_speech
            )
            
            # Handle speech/silence state transitions
            if is_speech:
                self._speech_frames += 1
                self._silence_frames = 0
                
                if not self._is_speaking:
                    self._is_speaking = True
                    self.logger.debug("Speech started")
                
                # Check for interrupt during TTS playback
                if self._is_playing_tts:
                    interrupt_frames = int(
                        self.config.interrupt_threshold_ms / 20  # 20ms per frame
                    )
                    if self._speech_frames >= interrupt_frames:
                        self.logger.info("Interrupt detected (barge-in)")
                        yield InterruptEvent(
                            session_id=self.session_id,
                            reason="speech_detected_during_tts"
                        )
            else:
                self._silence_frames += 1
                
                if self._is_speaking:
                    silence_threshold_frames = int(
                        self.config.silence_threshold_ms / 20
                    )
                    
                    if self._silence_frames >= silence_threshold_frames:
                        self._is_speaking = False
                        silence_ms = self._silence_frames * 20
                        self.logger.debug(f"Silence detected after {silence_ms}ms")
                        
                        yield SilenceDetectedEvent(
                            session_id=self.session_id,
                            silence_duration_ms=silence_ms
                        )
    
    def _calculate_rms(self, audio_data: bytes) -> float:
        """
        Calculate RMS level of audio data.
        
        Args:
            audio_data: 16-bit PCM audio bytes
            
        Returns:
            RMS level (0.0 to 1.0 normalized)
        """
        if len(audio_data) < 2:
            return 0.0
        
        # Unpack 16-bit samples
        num_samples = len(audio_data) // 2
        samples = struct.unpack(f"<{num_samples}h", audio_data)
        
        if not samples:
            return 0.0
        
        # Calculate RMS
        sum_squares = sum(s * s for s in samples)
        rms = math.sqrt(sum_squares / num_samples)
        
        # Normalize to 0-1 range (16-bit max is 32767)
        return rms / 32767.0
    
    def _detect_speech(self, audio_data: bytes) -> bool:
        """
        Detect if audio contains speech.
        
        Uses webrtcvad if available, otherwise falls back to
        simple energy-based detection.
        
        Args:
            audio_data: 16-bit PCM audio bytes
            
        Returns:
            True if speech detected
        """
        if self._vad is not None:
            # webrtcvad requires specific frame sizes (10, 20, or 30ms)
            # Process in 20ms chunks
            try:
                # Ensure we have the right frame size
                if len(audio_data) >= self._frame_size:
                    frame = audio_data[:self._frame_size]
                    return self._vad.is_speech(frame, self.config.sample_rate)
            except Exception as e:
                self.logger.warning(f"VAD error: {e}, falling back to energy detection")
        
        # Fallback: simple energy threshold
        rms = self._calculate_rms(audio_data)
        return rms > 0.02  # ~-34 dB threshold
    
    def get_buffered_audio(self) -> bytes:
        """
        Get all buffered audio data.
        
        Returns:
            Concatenated audio from buffer
        """
        return b"".join(self._audio_buffer)
    
    @property
    def is_speaking(self) -> bool:
        """Check if user is currently speaking."""
        return self._is_speaking
    
    @property
    def current_rms(self) -> float:
        """Get current RMS level."""
        return self._current_rms
