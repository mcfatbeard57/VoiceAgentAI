#!/usr/bin/env python3
"""
Local Demo - run the voice agent locally with full voice support.

This demo supports:
- Voice input via microphone (PyAudio)
- Voice output via speakers (PyAudio)
- Local TTS via edge-tts (free, no API key needed)
- Local ASR via Whisper
- Local LLM via Ollama

Usage:
    # Interactive voice mode (mic + speaker)
    python local_demo.py --voice
    
    # Text-only mode (keyboard input)
    python local_demo.py --text
    
    # Process a WAV file
    python local_demo.py --input recording.wav
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import wave
from pathlib import Path
from typing import Optional

# Add parent to path for local development
sys.path.insert(0, str(Path(__file__).parent.parent))

from voice_agent import Config, VoiceSession
from voice_agent.logging_utils import setup_logging

# Optional PyAudio import
try:
    import pyaudio
    HAS_PYAUDIO = True
except ImportError:
    HAS_PYAUDIO = False


class AudioPlayer:
    """Simple audio player using PyAudio."""
    
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
        self._pyaudio = pyaudio.PyAudio()
        self._stream = None
    
    def start(self):
        """Start audio output stream."""
        self._stream = self._pyaudio.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.sample_rate,
            output=True,
            frames_per_buffer=1024
        )
    
    def play(self, audio_data: bytes):
        """Play audio data through speakers."""
        if self._stream and audio_data:
            self._stream.write(audio_data)
    
    def stop(self):
        """Stop audio output."""
        if self._stream:
            self._stream.stop_stream()
            self._stream.close()
        self._pyaudio.terminate()


class AudioRecorder:
    """Simple audio recorder using PyAudio."""
    
    def __init__(self, sample_rate: int = 16000, chunk_size: int = 1024):
        self.sample_rate = sample_rate
        self.chunk_size = chunk_size
        self._pyaudio = pyaudio.PyAudio()
        self._stream = None
        self._recording = False
    
    def start(self):
        """Start audio input stream."""
        self._stream = self._pyaudio.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self.sample_rate,
            input=True,
            frames_per_buffer=self.chunk_size
        )
        self._recording = True
    
    def read(self) -> bytes:
        """Read audio chunk from microphone."""
        if self._stream and self._recording:
            return self._stream.read(self.chunk_size, exception_on_overflow=False)
        return b""
    
    def stop(self):
        """Stop audio input."""
        self._recording = False
        if self._stream:
            self._stream.stop_stream()
            self._stream.close()
        self._pyaudio.terminate()


async def run_voice_demo():
    """Run interactive voice demo with mic + speakers."""
    if not HAS_PYAUDIO:
        print("❌ PyAudio not installed. Install with: pip install pyaudio")
        print("   You may also need: brew install portaudio")
        return
    
    print("\n🎤 Voice Demo - Speak naturally!")
    print("   Press Ctrl+C to stop\n")
    
    config = Config.from_env()
    
    # Audio I/O
    player = AudioPlayer(sample_rate=16000)
    recorder = AudioRecorder(sample_rate=16000)
    
    # Collected audio for TTS output
    tts_audio_buffer: list[bytes] = []
    
    def on_audio_output(audio_data: bytes):
        """Callback for TTS audio output."""
        tts_audio_buffer.append(audio_data)
    
    def on_transcript(text: str):
        """Callback for transcription."""
        print(f"\n📝 You: {text}")
    
    def on_response(text: str):
        """Callback for LLM response."""
        print(f"\n🤖 Assistant: {text}")
    
    # Create session
    session = VoiceSession(
        config=config,
        on_transcript=on_transcript,
        on_response=on_response,
        on_audio_output=on_audio_output,
    )
    
    try:
        # Start audio
        player.start()
        recorder.start()
        
        await session.start()
        print("🎙️  Listening... (speak into your microphone)")
        
        while True:
            # Read audio from mic
            audio_chunk = recorder.read()
            
            if audio_chunk:
                # Push to session
                await session.push_audio(audio_chunk)
            
            # Play any TTS audio
            while tts_audio_buffer:
                audio = tts_audio_buffer.pop(0)
                player.play(audio)
            
            # Small delay to prevent busy loop
            await asyncio.sleep(0.01)
            
    except KeyboardInterrupt:
        print("\n\n⏹️  Stopped by user")
    finally:
        await session.stop()
        recorder.stop()
        player.stop()
    
    print(f"\n📊 Session stats:")
    print(f"   Turns: {session.turn_number}")


async def run_text_demo():
    """Run text-only demo with voice output."""
    print("\n💬 Text Demo (with voice output)")
    print("   Type your messages. Enter 'quit' to exit.\n")
    
    config = Config.from_env()
    
    # Setup audio player for TTS output
    player = None
    if HAS_PYAUDIO:
        player = AudioPlayer(sample_rate=16000)
        player.start()
        print("🔊 Voice output enabled\n")
    else:
        print("ℹ️  Voice output disabled (PyAudio not installed)\n")
    
    session = VoiceSession(config=config)
    
    try:
        while True:
            user_input = input("You: ").strip()
            
            if user_input.lower() in ('quit', 'exit', 'q'):
                break
            
            if not user_input:
                continue
            
            # Get response and audio
            response, audio_chunks = await session.text_to_response(user_input)
            print(f"Assistant: {response}\n")
            
            # Play audio if available
            if player and audio_chunks:
                for chunk in audio_chunks:
                    player.play(chunk)
                    
    except KeyboardInterrupt:
        pass
    except EOFError:
        pass
    finally:
        if player:
            player.stop()
    
    print("\n👋 Goodbye!")


async def run_file_demo(input_file: Path, output_file: Optional[Path] = None):
    """Run demo with a WAV file input."""
    print(f"\n🎙️  Processing audio file: {input_file}")
    
    # Read audio file
    with wave.open(str(input_file), 'rb') as wf:
        audio_data = wf.readframes(wf.getnframes())
        sample_rate = wf.getframerate()
        print(f"   Format: {wf.getnchannels()}ch, {wf.getsampwidth()*8}bit, {sample_rate}Hz")
        print(f"   Duration: {len(audio_data) / (sample_rate * wf.getsampwidth()):.2f}s")
    
    # Create session
    config = Config.from_env()
    session = VoiceSession(
        config=config,
        on_transcript=lambda t: print(f"\n📝 You said: {t}"),
        on_response=lambda r: print(f"\n🤖 Assistant: {r}"),
    )
    
    # Process
    print("\n⏳ Processing...")
    response = await session.process_audio_file(audio_data)
    
    print("\n✅ Done!")
    print(f"\n📊 Session stats:")
    print(f"   Turns: {session.turn_number}")
    print(f"   Events: {len(session.events)}")
    
    return response


def main():
    parser = argparse.ArgumentParser(
        description="Run the voice agent locally with full voice support",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python local_demo.py --voice      # Interactive voice mode
    python local_demo.py --text       # Text input with voice output
    python local_demo.py --input recording.wav
        """
    )
    
    parser.add_argument(
        "--voice", "-v",
        action="store_true",
        help="Interactive voice mode (mic + speakers)"
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        help="Input WAV file to process"
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        help="Output WAV file for responses"
    )
    parser.add_argument(
        "--text", "-t",
        action="store_true",
        help="Text input mode (with voice output)"
    )
    parser.add_argument(
        "--debug", "-d",
        action="store_true",
        help="Enable debug logging"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    log_level = "DEBUG" if args.debug else "INFO"
    setup_logging(level=log_level)
    
    print("=" * 50)
    print("🎙️  Voice Agent - Local Demo")
    print("=" * 50)
    
    # Check dependencies
    print("\n📦 Checking dependencies...")
    
    try:
        import ollama
        print("   ✅ Ollama (LLM)")
    except ImportError:
        print("   ❌ Ollama - pip install ollama")
    
    try:
        import whisper
        print("   ✅ Whisper (ASR)")
    except ImportError:
        print("   ⚠️  Whisper - pip install openai-whisper")
    
    try:
        import edge_tts
        print("   ✅ edge-tts (TTS)")
    except ImportError:
        print("   ⚠️  edge-tts - pip install edge-tts")
    
    if HAS_PYAUDIO:
        print("   ✅ PyAudio (audio I/O)")
    else:
        print("   ⚠️  PyAudio - pip install pyaudio")
    
    # Run appropriate demo
    if args.voice:
        asyncio.run(run_voice_demo())
    elif args.input:
        if not args.input.exists():
            print(f"\n❌ Input file not found: {args.input}")
            sys.exit(1)
        asyncio.run(run_file_demo(args.input, args.output))
    else:
        # Default to text mode with voice output
        asyncio.run(run_text_demo())


if __name__ == "__main__":
    main()
