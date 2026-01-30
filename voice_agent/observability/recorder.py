"""
Session Recorder - records all session artifacts.

Produces:
session_id/
├── audio_in.wav
├── audio_out.wav
├── transcript.json
├── llm_requests.json
├── llm_responses.json
├── qc_events.json
└── metrics.json
"""

import json
import struct
import wave
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from voice_agent.events import (
    Event, EventType,
    AudioFrameEvent, TTSAudioEvent,
    TranscriptFinalEvent,
    ResponseTextEvent, QCMetricEvent
)
from voice_agent.logging_utils import get_logger


class SessionRecorder:
    """
    Records session artifacts for debugging and replay.
    
    All artifacts are written to disk in structured format.
    """
    
    def __init__(
        self,
        session_id: str,
        storage_path: Path,
        sample_rate: int = 16000
    ):
        """
        Initialize session recorder.
        
        Args:
            session_id: Session identifier
            storage_path: Base path for session storage
            sample_rate: Audio sample rate
        """
        self.session_id = session_id
        self.storage_path = storage_path
        self.sample_rate = sample_rate
        self.logger = get_logger("recorder")
        
        # Create session directory
        self.session_dir = storage_path / session_id
        self.session_dir.mkdir(parents=True, exist_ok=True)
        
        # Audio buffers
        self._audio_in: list[bytes] = []
        self._audio_out: list[bytes] = []
        
        # Event collections
        self._transcripts: list[dict[str, Any]] = []
        self._llm_requests: list[dict[str, Any]] = []
        self._llm_responses: list[dict[str, Any]] = []
        self._qc_events: list[dict[str, Any]] = []
        self._all_events: list[dict[str, Any]] = []
        
        # Metrics
        self._metrics = {
            "session_id": session_id,
            "started_at": datetime.utcnow().isoformat() + "Z",
            "ended_at": None,
            "total_turns": 0,
            "total_audio_in_seconds": 0.0,
            "total_audio_out_seconds": 0.0,
        }
    
    def record_event(self, event: Event) -> None:
        """
        Record an event.
        
        Routes event to appropriate collection based on type.
        
        Args:
            event: Event to record
        """
        event_dict = event.to_dict()
        self._all_events.append(event_dict)
        
        if isinstance(event, AudioFrameEvent):
            self._audio_in.append(event.audio_data)
        
        elif isinstance(event, TTSAudioEvent):
            self._audio_out.append(event.audio_data)
        
        elif isinstance(event, TranscriptFinalEvent):
            self._transcripts.append({
                "timestamp": event.timestamp.isoformat() + "Z",
                "text": event.text,
                "confidence": event.confidence,
                "duration_seconds": event.duration_seconds
            })
            self._metrics["total_turns"] += 1
        
        elif isinstance(event, ResponseTextEvent):
            self._llm_responses.append({
                "timestamp": event.timestamp.isoformat() + "Z",
                "text": event.text,
                "tokens_used": event.tokens_used,
                "latency_ms": event.latency_ms
            })
        
        elif isinstance(event, QCMetricEvent):
            self._qc_events.append(event_dict)
    
    def record_llm_request(
        self,
        messages: list[dict[str, str]],
        model: str,
        timestamp: Optional[datetime] = None
    ) -> None:
        """
        Record an LLM request.
        
        Args:
            messages: Messages sent to LLM
            model: Model name
            timestamp: Request timestamp
        """
        self._llm_requests.append({
            "timestamp": (timestamp or datetime.utcnow()).isoformat() + "Z",
            "model": model,
            "messages": messages
        })
    
    def finalize(self) -> Path:
        """
        Finalize recording and write all artifacts.
        
        Returns:
            Path to session directory
        """
        self.logger.info(f"Finalizing session recording: {self.session_id}")
        
        # Update metrics
        self._metrics["ended_at"] = datetime.utcnow().isoformat() + "Z"
        
        # Calculate audio durations
        audio_in_bytes = sum(len(a) for a in self._audio_in)
        audio_out_bytes = sum(len(a) for a in self._audio_out)
        self._metrics["total_audio_in_seconds"] = audio_in_bytes / (self.sample_rate * 2)
        self._metrics["total_audio_out_seconds"] = audio_out_bytes / (self.sample_rate * 2)
        
        # Write audio files
        if self._audio_in:
            self._write_wav("audio_in.wav", self._audio_in)
        
        if self._audio_out:
            self._write_wav("audio_out.wav", self._audio_out)
        
        # Write JSON files
        self._write_json("transcript.json", self._transcripts)
        self._write_json("llm_requests.json", self._llm_requests)
        self._write_json("llm_responses.json", self._llm_responses)
        self._write_json("qc_events.json", self._qc_events)
        self._write_json("events.json", self._all_events)
        self._write_json("metrics.json", self._metrics)
        
        self.logger.info(f"Session recorded to: {self.session_dir}")
        return self.session_dir
    
    def _write_wav(self, filename: str, audio_chunks: list[bytes]) -> None:
        """Write audio chunks to WAV file."""
        filepath = self.session_dir / filename
        
        with wave.open(str(filepath), 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(self.sample_rate)
            wf.writeframes(b''.join(audio_chunks))
    
    def _write_json(self, filename: str, data: Any) -> None:
        """Write data to JSON file."""
        filepath = self.session_dir / filename
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2, default=str)


class StreamingRecorder:
    """
    Streaming recorder that writes incrementally.
    
    Useful for long sessions where you don't want to
    buffer everything in memory.
    """
    
    def __init__(
        self,
        session_id: str,
        storage_path: Path,
        sample_rate: int = 16000
    ):
        """
        Initialize streaming recorder.
        
        Args:
            session_id: Session identifier
            storage_path: Base path for session storage
            sample_rate: Audio sample rate
        """
        self.session_id = session_id
        self.storage_path = storage_path
        self.sample_rate = sample_rate
        self.logger = get_logger("recorder.streaming")
        
        # Create session directory
        self.session_dir = storage_path / session_id
        self.session_dir.mkdir(parents=True, exist_ok=True)
        
        # Open files for streaming write
        self._events_file = open(self.session_dir / "events.jsonl", 'a')
        
        # Audio files (opened lazily)
        self._audio_in_file: Optional[wave.Wave_write] = None
        self._audio_out_file: Optional[wave.Wave_write] = None
    
    def record_event(self, event: Event) -> None:
        """Record event to streaming file."""
        # Write event as JSON line
        self._events_file.write(json.dumps(event.to_dict(), default=str) + "\n")
        self._events_file.flush()
        
        # Handle audio
        if isinstance(event, AudioFrameEvent):
            self._write_audio_in(event.audio_data)
        elif isinstance(event, TTSAudioEvent):
            self._write_audio_out(event.audio_data)
    
    def _write_audio_in(self, audio_data: bytes) -> None:
        """Write to input audio file."""
        if self._audio_in_file is None:
            self._audio_in_file = wave.open(
                str(self.session_dir / "audio_in.wav"), 'wb'
            )
            self._audio_in_file.setnchannels(1)
            self._audio_in_file.setsampwidth(2)
            self._audio_in_file.setframerate(self.sample_rate)
        
        self._audio_in_file.writeframes(audio_data)
    
    def _write_audio_out(self, audio_data: bytes) -> None:
        """Write to output audio file."""
        if self._audio_out_file is None:
            self._audio_out_file = wave.open(
                str(self.session_dir / "audio_out.wav"), 'wb'
            )
            self._audio_out_file.setnchannels(1)
            self._audio_out_file.setsampwidth(2)
            self._audio_out_file.setframerate(self.sample_rate)
        
        self._audio_out_file.writeframes(audio_data)
    
    def close(self) -> None:
        """Close all open files."""
        self._events_file.close()
        
        if self._audio_in_file:
            self._audio_in_file.close()
        if self._audio_out_file:
            self._audio_out_file.close()
        
        self.logger.info(f"Streaming recording closed: {self.session_dir}")
