"""
Event definitions for inter-agent communication.

All agents communicate via strongly-typed events.
No direct agent-to-agent calls - only VoiceSession orchestrates.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional
import uuid


class EventType(str, Enum):
    """Types of events in the voice pipeline."""
    # Audio events
    AUDIO_FRAME = "audio_frame"
    AUDIO_NORMALIZED = "audio_normalized"
    
    # ASR events
    TRANSCRIPT_PARTIAL = "transcript_partial"
    TRANSCRIPT_FINAL = "transcript_final"
    
    # Reasoning events
    RESPONSE_TEXT = "response_text"
    RESPONSE_STREAMING = "response_streaming"
    
    # TTS events
    TTS_AUDIO = "tts_audio"
    TTS_COMPLETE = "tts_complete"
    
    # Control events
    INTERRUPT = "interrupt"
    SILENCE_DETECTED = "silence_detected"
    SESSION_START = "session_start"
    SESSION_END = "session_end"
    TURN_START = "turn_start"
    TURN_END = "turn_end"
    
    # QC events
    QC_METRIC = "qc_metric"


@dataclass
class Event:
    """Base event class."""
    event_type: EventType
    timestamp: datetime = field(default_factory=datetime.utcnow)
    event_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    session_id: Optional[str] = None
    
    def to_dict(self) -> dict[str, Any]:
        """Convert event to dictionary for serialization."""
        return {
            "event_type": self.event_type.value,
            "timestamp": self.timestamp.isoformat() + "Z",
            "event_id": self.event_id,
            "session_id": self.session_id,
        }


@dataclass
class AudioFrameEvent(Event):
    """
    Raw audio frame from input.
    
    Audio is 16kHz, 16-bit mono PCM.
    """
    event_type: EventType = field(default=EventType.AUDIO_FRAME)
    audio_data: bytes = field(default=b"")
    sample_rate: int = 16000
    duration_ms: float = 0.0
    
    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data.update({
            "audio_bytes": len(self.audio_data),
            "sample_rate": self.sample_rate,
            "duration_ms": self.duration_ms,
        })
        return data


@dataclass
class AudioNormalizedEvent(Event):
    """Normalized audio frame with metadata."""
    event_type: EventType = field(default=EventType.AUDIO_NORMALIZED)
    audio_data: bytes = field(default=b"")
    rms_level: float = 0.0
    is_speech: bool = False
    
    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data.update({
            "audio_bytes": len(self.audio_data),
            "rms_level": self.rms_level,
            "is_speech": self.is_speech,
        })
        return data


@dataclass
class TranscriptPartialEvent(Event):
    """Partial transcript during speech."""
    event_type: EventType = field(default=EventType.TRANSCRIPT_PARTIAL)
    text: str = ""
    
    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["text"] = self.text
        return data


@dataclass
class TranscriptFinalEvent(Event):
    """Final transcript after speech ends."""
    event_type: EventType = field(default=EventType.TRANSCRIPT_FINAL)
    text: str = ""
    confidence: float = 1.0
    language: str = "en"
    duration_seconds: float = 0.0
    
    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data.update({
            "text": self.text,
            "confidence": self.confidence,
            "language": self.language,
            "duration_seconds": self.duration_seconds,
        })
        return data


@dataclass
class ResponseTextEvent(Event):
    """Complete response text from LLM."""
    event_type: EventType = field(default=EventType.RESPONSE_TEXT)
    text: str = ""
    needs_clarification: bool = False
    tokens_used: int = 0
    latency_ms: float = 0.0
    
    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data.update({
            "text": self.text,
            "needs_clarification": self.needs_clarification,
            "tokens_used": self.tokens_used,
            "latency_ms": self.latency_ms,
        })
        return data


@dataclass
class ResponseStreamingEvent(Event):
    """Streaming chunk from LLM response."""
    event_type: EventType = field(default=EventType.RESPONSE_STREAMING)
    text_chunk: str = ""
    is_final: bool = False
    
    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data.update({
            "text_chunk": self.text_chunk,
            "is_final": self.is_final,
        })
        return data


@dataclass
class TTSAudioEvent(Event):
    """Audio chunk from TTS synthesis."""
    event_type: EventType = field(default=EventType.TTS_AUDIO)
    audio_data: bytes = field(default=b"")
    is_final: bool = False
    
    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data.update({
            "audio_bytes": len(self.audio_data),
            "is_final": self.is_final,
        })
        return data


@dataclass
class TTSCompleteEvent(Event):
    """TTS synthesis completed."""
    event_type: EventType = field(default=EventType.TTS_COMPLETE)
    total_duration_ms: float = 0.0
    
    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["total_duration_ms"] = self.total_duration_ms
        return data


@dataclass
class InterruptEvent(Event):
    """Barge-in interrupt detected."""
    event_type: EventType = field(default=EventType.INTERRUPT)
    reason: str = "speech_detected"
    
    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["reason"] = self.reason
        return data


@dataclass
class SilenceDetectedEvent(Event):
    """Extended silence detected (end of speech)."""
    event_type: EventType = field(default=EventType.SILENCE_DETECTED)
    silence_duration_ms: float = 0.0
    
    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["silence_duration_ms"] = self.silence_duration_ms
        return data


@dataclass
class SessionEvent(Event):
    """Session lifecycle events."""
    event_type: EventType = field(default=EventType.SESSION_START)
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["metadata"] = self.metadata
        return data


@dataclass
class TurnEvent(Event):
    """Turn lifecycle events."""
    event_type: EventType = field(default=EventType.TURN_START)
    turn_number: int = 0
    
    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["turn_number"] = self.turn_number
        return data


@dataclass
class QCMetricEvent(Event):
    """Quality control metric."""
    event_type: EventType = field(default=EventType.QC_METRIC)
    module: str = ""  # audio, asr, llm, tts
    metrics: dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data.update({
            "module": self.module,
            "metrics": self.metrics,
        })
        return data
