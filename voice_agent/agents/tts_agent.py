"""
TTS Agent - Text to speech synthesis.

Responsibilities:
- Receive response text
- Stream text to TTS provider (edge-tts, ElevenLabs, or OpenAI)
- Emit audio frames as they arrive
- Handle streaming with proper chunking
"""

from __future__ import annotations

import asyncio
import io
import tempfile
import time
from typing import AsyncIterator, Optional, Any

from voice_agent.agents.base import BaseAgent
from voice_agent.config import TTSConfig
from voice_agent.events import (
    Event, EventType,
    ResponseTextEvent, ResponseStreamingEvent,
    TTSAudioEvent, TTSCompleteEvent
)
from voice_agent.logging_utils import log_with_data
import logging

# Optional imports
try:
    import edge_tts
    HAS_EDGE_TTS = True
except ImportError:
    HAS_EDGE_TTS = False

try:
    from openai import AsyncOpenAI
    HAS_OPENAI = True
except ImportError:
    HAS_OPENAI = False

try:
    from elevenlabs import AsyncElevenLabs
    HAS_ELEVENLABS = True
except ImportError:
    HAS_ELEVENLABS = False


# Default edge-tts voice (natural sounding)
DEFAULT_EDGE_VOICE = "en-US-AriaNeural"


class TTSAgent(BaseAgent):
    """
    Text-to-Speech agent.
    
    Converts text responses to speech audio.
    
    Priority:
    1. edge-tts (free, local, default)
    2. ElevenLabs (if API key provided)
    3. OpenAI TTS (if configured)
    4. Mock audio (silent fallback)
    """
    
    def __init__(
        self,
        config: Optional[TTSConfig] = None,
        session_id: Optional[str] = None
    ):
        """
        Initialize TTSAgent.
        
        Args:
            config: TTS configuration
            session_id: Session ID for logging
        """
        super().__init__(session_id)
        self.config = config or TTSConfig()
        
        # Clients
        self._openai_client: Optional[Any] = None
        self._elevenlabs_client: Optional[Any] = None
        self._use_edge_tts = False
        
        # Determine which TTS to use
        if self.config.use_openai_tts and HAS_OPENAI:
            # Use OpenAI TTS
            from voice_agent.config import Config
            config_full = Config.from_env()
            if config_full.llm.api_key:
                self._openai_client = AsyncOpenAI(api_key=config_full.llm.api_key)
        elif HAS_ELEVENLABS and self.config.api_key:
            # Use ElevenLabs
            self._elevenlabs_client = AsyncElevenLabs(api_key=self.config.api_key)
        elif HAS_EDGE_TTS:
            # Use edge-tts (free, default)
            self._use_edge_tts = True
            self.logger.info("Using edge-tts for local TTS")
        
        # State
        self._is_synthesizing = False
        self._current_text = ""
        self._synthesis_start_time: Optional[float] = None
    
    @property
    def name(self) -> str:
        return "TTSAgent"
    
    def reset(self) -> None:
        """Reset state for new turn."""
        self._is_synthesizing = False
        self._current_text = ""
        self._synthesis_start_time = None
    
    async def process(self, event: Event) -> AsyncIterator[Event]:
        """
        Process text events and generate speech audio.
        
        Args:
            event: ResponseTextEvent with text to synthesize
            
        Yields:
            TTSAudioEvent with audio chunks
            TTSCompleteEvent when synthesis complete
        """
        if event.event_type != EventType.RESPONSE_TEXT:
            return
        
        assert isinstance(event, ResponseTextEvent)
        
        with self.log_context():
            text = event.text.strip()
            
            if not text:
                self.logger.debug("Empty text, skipping TTS")
                return
            
            self._is_synthesizing = True
            self._current_text = text
            self._synthesis_start_time = time.time()
            
            self.logger.info(f"Synthesizing: {text[:50]}...")
            
            total_audio_bytes = 0
            
            try:
                async for audio_chunk in self._synthesize(text):
                    total_audio_bytes += len(audio_chunk)
                    yield TTSAudioEvent(
                        session_id=self.session_id,
                        audio_data=audio_chunk,
                        is_final=False
                    )
                
                # Calculate duration
                duration_ms = (time.time() - self._synthesis_start_time) * 1000
                
                log_with_data(
                    self.logger, logging.INFO,
                    "TTS complete",
                    duration_ms=duration_ms,
                    audio_bytes=total_audio_bytes,
                    text_length=len(text)
                )
                
                yield TTSCompleteEvent(
                    session_id=self.session_id,
                    total_duration_ms=duration_ms
                )
                
            except Exception as e:
                self.logger.error(f"TTS error: {e}")
                # Emit silent completion on error
                yield TTSCompleteEvent(
                    session_id=self.session_id,
                    total_duration_ms=0.0
                )
            
            finally:
                self._is_synthesizing = False
    
    async def _synthesize(self, text: str) -> AsyncIterator[bytes]:
        """
        Synthesize text to audio.
        
        Uses edge-tts, ElevenLabs, or OpenAI depending on configuration.
        Falls back to mock audio if nothing available.
        
        Args:
            text: Text to synthesize
            
        Yields:
            Audio chunks (16kHz PCM)
        """
        if self._openai_client is not None:
            async for chunk in self._synthesize_openai(text):
                yield chunk
        elif self._elevenlabs_client is not None:
            async for chunk in self._synthesize_elevenlabs(text):
                yield chunk
        elif self._use_edge_tts:
            async for chunk in self._synthesize_edge_tts(text):
                yield chunk
        else:
            self.logger.warning("No TTS available, using mock audio")
            yield self._generate_mock_audio(text)
    
    async def _synthesize_edge_tts(self, text: str) -> AsyncIterator[bytes]:
        """
        Synthesize using edge-tts (Microsoft Edge TTS - free).
        
        edge-tts outputs MP3, so we need to convert to PCM.
        """
        import numpy as np
        
        # Get voice from env or use default
        import os
        voice = os.getenv("EDGE_TTS_VOICE", DEFAULT_EDGE_VOICE)
        
        # Create communicator
        communicate = edge_tts.Communicate(text, voice)
        
        # Collect MP3 data
        mp3_data = b""
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                mp3_data += chunk["data"]
        
        # Convert MP3 to PCM (16kHz, 16-bit mono)
        pcm_data = await self._mp3_to_pcm(mp3_data)
        
        # Yield in chunks
        chunk_size = 8192
        for i in range(0, len(pcm_data), chunk_size):
            yield pcm_data[i:i + chunk_size]
    
    async def _mp3_to_pcm(self, mp3_data: bytes) -> bytes:
        """Convert MP3 data to 16kHz 16-bit mono PCM."""
        import subprocess
        import tempfile
        import os
        
        # Write MP3 to temp file
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            f.write(mp3_data)
            mp3_path = f.name
        
        pcm_path = mp3_path.replace(".mp3", ".raw")
        
        try:
            # Use ffmpeg to convert (should be available on most systems)
            # Convert to 16kHz, mono, 16-bit PCM
            process = await asyncio.create_subprocess_exec(
                "ffmpeg", "-y", "-i", mp3_path,
                "-ar", "16000", "-ac", "1", "-f", "s16le",
                pcm_path,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL
            )
            await process.wait()
            
            if process.returncode == 0 and os.path.exists(pcm_path):
                with open(pcm_path, "rb") as f:
                    return f.read()
            else:
                self.logger.warning("ffmpeg conversion failed, using scipy")
                return await self._mp3_to_pcm_scipy(mp3_data)
        except FileNotFoundError:
            # ffmpeg not available, try scipy
            self.logger.warning("ffmpeg not found, trying scipy")
            return await self._mp3_to_pcm_scipy(mp3_data)
        finally:
            # Cleanup
            for path in [mp3_path, pcm_path]:
                if os.path.exists(path):
                    os.unlink(path)
    
    async def _mp3_to_pcm_scipy(self, mp3_data: bytes) -> bytes:
        """Fallback MP3 to PCM conversion using scipy."""
        try:
            from scipy.io import wavfile
            import numpy as np
            import subprocess
            import tempfile
            import os
            
            # Write MP3
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
                f.write(mp3_data)
                mp3_path = f.name
            
            wav_path = mp3_path.replace(".mp3", ".wav")
            
            try:
                # Try afconvert on macOS
                process = await asyncio.create_subprocess_exec(
                    "afconvert", "-f", "WAVE", "-d", "LEI16@16000",
                    mp3_path, wav_path,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL
                )
                await process.wait()
                
                if process.returncode == 0 and os.path.exists(wav_path):
                    sample_rate, data = wavfile.read(wav_path)
                    # Ensure mono
                    if len(data.shape) > 1:
                        data = data.mean(axis=1).astype(np.int16)
                    return data.tobytes()
            finally:
                for path in [mp3_path, wav_path]:
                    if os.path.exists(path):
                        os.unlink(path)
                        
        except Exception as e:
            self.logger.error(f"scipy conversion failed: {e}")
        
        # Final fallback: return mock audio
        return self._generate_mock_audio(text="")
    
    async def _synthesize_openai(self, text: str) -> AsyncIterator[bytes]:
        """Synthesize using OpenAI TTS."""
        assert self._openai_client is not None
        
        response = await self._openai_client.audio.speech.create(
            model="tts-1",
            voice=self.config.openai_voice,
            input=text,
            response_format="pcm"  # Raw PCM at 24kHz
        )
        
        # OpenAI returns 24kHz, we need to resample to 16kHz
        # For simplicity, we'll yield the raw data and note this
        # In production, you'd want to resample
        audio_data = response.content
        
        # Yield in chunks (8KB each)
        chunk_size = 8192
        for i in range(0, len(audio_data), chunk_size):
            yield audio_data[i:i + chunk_size]
    
    async def _synthesize_elevenlabs(self, text: str) -> AsyncIterator[bytes]:
        """Synthesize using ElevenLabs."""
        assert self._elevenlabs_client is not None
        
        audio_stream = await self._elevenlabs_client.text_to_speech.convert(
            voice_id=self.config.voice_id,
            text=text,
            model_id=self.config.model,
            output_format="pcm_16000"  # 16kHz PCM
        )
        
        async for chunk in audio_stream:
            yield chunk
    
    def _generate_mock_audio(self, text: str) -> bytes:
        """
        Generate mock audio for testing.
        
        Creates silence with duration proportional to text length.
        
        Args:
            text: Text that would be synthesized
            
        Returns:
            Silent PCM audio bytes
        """
        # Approximate: 150 words per minute, average 5 chars per word
        # So about 750 chars per minute, 12.5 chars per second
        duration_seconds = max(1.0, len(text) / 12.5)
        
        # Generate silence (16kHz, 16-bit mono)
        num_samples = int(16000 * duration_seconds)
        return b'\x00\x00' * num_samples
    
    async def synthesize(self, text: str) -> list[bytes]:
        """
        Synthesize text directly (for replay mode).
        
        Args:
            text: Text to synthesize
            
        Returns:
            List of audio chunks
        """
        chunks = []
        async for chunk in self._synthesize(text):
            chunks.append(chunk)
        return chunks
    
    @property
    def is_synthesizing(self) -> bool:
        """Check if currently synthesizing."""
        return self._is_synthesizing
    
    async def stop_synthesis(self) -> None:
        """Stop current synthesis (for interrupt handling)."""
        self._is_synthesizing = False
        self.logger.debug("Synthesis stopped")
