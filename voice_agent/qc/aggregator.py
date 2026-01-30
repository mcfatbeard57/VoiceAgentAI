"""
QC Aggregator - aggregates all QC metrics for a session.

Produces structured JSON output for debugging and analysis.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Any
import json

from voice_agent.qc.audio_qc import AudioQC
from voice_agent.qc.asr_qc import ASRQC
from voice_agent.qc.llm_qc import LLMQC
from voice_agent.qc.tts_qc import TTSQC
from voice_agent.events import (
    Event, EventType,
    AudioFrameEvent, TranscriptFinalEvent,
    ResponseTextEvent, TTSCompleteEvent,
    QCMetricEvent
)


@dataclass
class SessionQCReport:
    """Complete QC report for a session."""
    session_id: str
    started_at: datetime
    ended_at: Optional[datetime] = None
    
    audio_metrics: dict = field(default_factory=dict)
    asr_metrics: dict = field(default_factory=dict)
    llm_metrics: dict = field(default_factory=dict)
    tts_metrics: dict = field(default_factory=dict)
    
    events: list[dict] = field(default_factory=list)
    
    def to_dict(self) -> dict[str, Any]:
        """Convert to dictionary."""
        return {
            "session_id": self.session_id,
            "started_at": self.started_at.isoformat() + "Z",
            "ended_at": self.ended_at.isoformat() + "Z" if self.ended_at else None,
            "metrics": {
                "audio": self.audio_metrics,
                "asr": self.asr_metrics,
                "llm": self.llm_metrics,
                "tts": self.tts_metrics,
            },
            "event_count": len(self.events),
        }
    
    def to_json(self, indent: int = 2) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=indent)


class QCAggregator:
    """
    Aggregates QC metrics from all modules.
    
    Provides a unified interface for quality control across
    the entire voice pipeline.
    """
    
    def __init__(
        self,
        session_id: str,
        llm_model: str = "gpt-4o-mini"
    ):
        """
        Initialize QC Aggregator.
        
        Args:
            session_id: Session ID
            llm_model: LLM model for cost estimation
        """
        self.session_id = session_id
        
        # Initialize QC modules
        self.audio_qc = AudioQC(session_id=session_id)
        self.asr_qc = ASRQC(session_id=session_id)
        self.llm_qc = LLMQC(model=llm_model, session_id=session_id)
        self.tts_qc = TTSQC(session_id=session_id)
        
        # Report
        self._report = SessionQCReport(
            session_id=session_id,
            started_at=datetime.utcnow()
        )
    
    def process_event(self, event: Event) -> Optional[QCMetricEvent]:
        """
        Process an event through the appropriate QC module.
        
        Args:
            event: Pipeline event
            
        Returns:
            QC metric event if applicable
        """
        qc_event = None
        
        if isinstance(event, AudioFrameEvent):
            qc_event = self.audio_qc.analyze(event)
        
        elif isinstance(event, TranscriptFinalEvent):
            qc_event = self.asr_qc.analyze(event)
        
        elif isinstance(event, ResponseTextEvent):
            qc_event = self.llm_qc.analyze(event)
            # Also set TTS input for duration comparison
            self.tts_qc.set_input_text(event.text)
        
        elif isinstance(event, TTSCompleteEvent):
            qc_event = self.tts_qc.analyze(event)
        
        if qc_event:
            self._report.events.append(qc_event.to_dict())
        
        return qc_event
    
    def finalize(self) -> SessionQCReport:
        """
        Finalize and return the session QC report.
        
        Returns:
            Complete QC report
        """
        self._report.ended_at = datetime.utcnow()
        
        # Get summaries from each module
        self._report.audio_metrics = self.audio_qc.get_summary().metrics
        self._report.asr_metrics = self.asr_qc.get_summary().metrics
        self._report.llm_metrics = self.llm_qc.get_summary().metrics
        self._report.tts_metrics = self.tts_qc.get_summary().metrics
        
        return self._report
    
    def reset(self) -> None:
        """Reset all QC modules for a new session."""
        self.audio_qc.reset()
        self.asr_qc.reset()
        self.llm_qc.reset()
        self.tts_qc.reset()
        
        self._report = SessionQCReport(
            session_id=self.session_id,
            started_at=datetime.utcnow()
        )
