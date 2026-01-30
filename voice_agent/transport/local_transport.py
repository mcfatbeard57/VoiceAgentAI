"""
Local transport - for development and testing.

Supports:
- WAV file input/output
- Microphone input (via PyAudio)
- Speaker output (via PyAudio)
"""

import asyncio
import io
import struct
import wave
from pathlib import Path
from typing import AsyncIterator, Optional, Union

from voice_agent.transport.base import BaseTransport
from voice_agent.logging_utils import get_logger

# Optional PyAudio import
try:
    import pyaudio
    HAS_PYAUDIO = True
except ImportError:
    HAS_PYAUDIO = False


class LocalTransport(BaseTransport):
    """
    Local transport for development.
    
    Modes:
    - File mode: Read from WAV, write to WAV
    - Live mode: Use microphone and speakers
    """
    
    def __init__(
        self,
        input_file: Optional[Union[str, Path]] = None,
        output_file: Optional[Union[str, Path]] = None,
        use_microphone: bool = False,
        sample_rate: int = 16000,
        chunk_duration_ms: int = 20,
    ):
        """
        Initialize LocalTransport.
        
        Args:
            input_file: WAV file to read audio from
            output_file: WAV file to write audio to
            use_microphone: Use microphone for input (requires PyAudio)
            sample_rate: Audio sample rate
            chunk_duration_ms: Duration of each audio chunk
        """
        super().__init__()
        self.logger = get_logger("transport.local")
        
        self.input_file = Path(input_file) if input_file else None
        self.output_file = Path(output_file) if output_file else None
        self.use_microphone = use_microphone
        self.sample_rate = sample_rate
        self.chunk_duration_ms = chunk_duration_ms
        
        # Chunk size in bytes (16-bit mono)
        self.chunk_size = int(sample_rate * chunk_duration_ms / 1000) * 2
        
        # PyAudio instances
        self._pyaudio: Optional["pyaudio.PyAudio"] = None
        self._input_stream = None
        self._output_stream = None
        
        # File handles
        self._input_wav: Optional[wave.Wave_read] = None
        self._output_wav: Optional[wave.Wave_write] = None
        self._output_buffer: list[bytes] = []
        
        # Control
        self._should_stop = False
    
    async def start(self) -> None:
        """Start the transport."""
        self.logger.info("Starting local transport")
        self._should_stop = False
        
        # Open input file if specified
        if self.input_file and self.input_file.exists():
            self._input_wav = wave.open(str(self.input_file), 'rb')
            self.logger.info(f"Opened input file: {self.input_file}")
        
        # Initialize PyAudio if needed
        if self.use_microphone or (not self.output_file):
            if not HAS_PYAUDIO:
                self.logger.warning("PyAudio not available, audio playback disabled")
            else:
                self._pyaudio = pyaudio.PyAudio()
                
                if self.use_microphone:
                    self._input_stream = self._pyaudio.open(
                        format=pyaudio.paInt16,
                        channels=1,
                        rate=self.sample_rate,
                        input=True,
                        frames_per_buffer=self.chunk_size // 2
                    )
                    self.logger.info("Microphone input enabled")
                
                # Output stream for speakers
                self._output_stream = self._pyaudio.open(
                    format=pyaudio.paInt16,
                    channels=1,
                    rate=self.sample_rate,
                    output=True,
                    frames_per_buffer=self.chunk_size // 2
                )
        
        self._is_connected = True
    
    async def stop(self) -> None:
        """Stop the transport."""
        self.logger.info("Stopping local transport")
        self._should_stop = True
        self._is_connected = False
        
        # Close input file
        if self._input_wav:
            self._input_wav.close()
            self._input_wav = None
        
        # Write output file
        if self.output_file and self._output_buffer:
            self._write_output_file()
        
        # Close PyAudio streams
        if self._input_stream:
            self._input_stream.stop_stream()
            self._input_stream.close()
            self._input_stream = None
        
        if self._output_stream:
            self._output_stream.stop_stream()
            self._output_stream.close()
            self._output_stream = None
        
        if self._pyaudio:
            self._pyaudio.terminate()
            self._pyaudio = None
    
    async def send_audio(self, audio_data: bytes) -> None:
        """
        Send audio to output.
        
        Either plays through speakers or buffers for file output.
        """
        if not audio_data:
            return
        
        # Buffer for file output
        if self.output_file:
            self._output_buffer.append(audio_data)
        
        # Play through speakers
        if self._output_stream and not self.output_file:
            try:
                self._output_stream.write(audio_data)
            except Exception as e:
                self.logger.warning(f"Audio playback error: {e}")
    
    async def receive_audio(self) -> AsyncIterator[bytes]:
        """
        Receive audio from input source.
        
        Yields audio chunks from file or microphone.
        """
        if self._input_wav:
            # Read from file
            async for chunk in self._read_from_file():
                yield chunk
        
        elif self._input_stream:
            # Read from microphone
            async for chunk in self._read_from_microphone():
                yield chunk
        
        else:
            # No input source
            self.logger.warning("No input source configured")
    
    async def _read_from_file(self) -> AsyncIterator[bytes]:
        """Read audio chunks from WAV file."""
        if not self._input_wav:
            return
        
        # Check format
        channels = self._input_wav.getnchannels()
        sample_width = self._input_wav.getsampwidth()
        framerate = self._input_wav.getframerate()
        
        self.logger.info(
            f"Input file: {channels}ch, {sample_width*8}bit, {framerate}Hz"
        )
        
        # Calculate chunk size in frames
        chunk_frames = int(framerate * self.chunk_duration_ms / 1000)
        
        while not self._should_stop:
            data = self._input_wav.readframes(chunk_frames)
            
            if not data:
                break
            
            # Convert to mono 16kHz if needed
            processed = self._process_audio(
                data, channels, sample_width, framerate
            )
            
            if processed:
                yield processed
            
            # Simulate real-time playback
            await asyncio.sleep(self.chunk_duration_ms / 1000)
    
    async def _read_from_microphone(self) -> AsyncIterator[bytes]:
        """Read audio chunks from microphone."""
        if not self._input_stream:
            return
        
        self.logger.info("Listening on microphone... (Ctrl+C to stop)")
        
        while not self._should_stop:
            try:
                data = self._input_stream.read(
                    self.chunk_size // 2,
                    exception_on_overflow=False
                )
                yield data
            except Exception as e:
                self.logger.warning(f"Microphone read error: {e}")
                await asyncio.sleep(0.01)
    
    def _process_audio(
        self,
        data: bytes,
        channels: int,
        sample_width: int,
        framerate: int
    ) -> bytes:
        """
        Convert audio to standard format (16kHz mono 16-bit).
        
        Very simplified - production would use proper resampling.
        """
        # Handle stereo -> mono
        if channels == 2 and sample_width == 2:
            samples = struct.unpack(f"<{len(data)//2}h", data)
            mono = []
            for i in range(0, len(samples), 2):
                if i + 1 < len(samples):
                    mono.append((samples[i] + samples[i+1]) // 2)
            data = struct.pack(f"<{len(mono)}h", *mono)
        
        # Handle sample rate conversion (very naive)
        if framerate != self.sample_rate:
            # This is a very rough approximation
            # Production code should use scipy.signal.resample
            ratio = self.sample_rate / framerate
            samples = struct.unpack(f"<{len(data)//2}h", data)
            
            if ratio < 1:
                # Downsample - skip samples
                step = int(1 / ratio)
                resampled = samples[::step]
            else:
                # Upsample - duplicate samples (very rough)
                resampled = []
                for s in samples:
                    resampled.extend([s] * int(ratio))
            
            data = struct.pack(f"<{len(resampled)}h", *resampled)
        
        return data
    
    def _write_output_file(self) -> None:
        """Write buffered audio to output WAV file."""
        if not self.output_file or not self._output_buffer:
            return
        
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with wave.open(str(self.output_file), 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(b''.join(self._output_buffer))
        
        self.logger.info(f"Wrote output file: {self.output_file}")
        self._output_buffer.clear()


class FileTransport(LocalTransport):
    """Convenience class for file-only transport."""
    
    def __init__(
        self,
        input_file: Union[str, Path],
        output_file: Optional[Union[str, Path]] = None,
    ):
        """
        Initialize file transport.
        
        Args:
            input_file: WAV file to read
            output_file: WAV file to write (optional)
        """
        super().__init__(
            input_file=input_file,
            output_file=output_file,
            use_microphone=False
        )


class MicrophoneTransport(LocalTransport):
    """Convenience class for microphone input."""
    
    def __init__(
        self,
        output_file: Optional[Union[str, Path]] = None,
    ):
        """
        Initialize microphone transport.
        
        Args:
            output_file: Optional WAV file to save output
        """
        super().__init__(
            input_file=None,
            output_file=output_file,
            use_microphone=True
        )
