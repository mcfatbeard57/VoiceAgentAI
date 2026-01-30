"""
ASR Quality Control - observational transcription metrics.

Monitors:
- Confidence scores
- Repetition detection
- Word rate analysis
"""

from dataclasses import dataclass, field
from typing import Optional
import re

from voice_agent.events import TranscriptFinalEvent, QCMetricEvent


@dataclass
class ASRMetrics:
    """Accumulated ASR metrics."""
    total_transcripts: int = 0
    total_words: int = 0
    total_duration_seconds: float = 0.0
    
    # Confidence
    min_confidence: float = 1.0
    max_confidence: float = 0.0
    avg_confidence: float = 0.0
    confidence_sum: float = 0.0
    low_confidence_count: int = 0  # Below 0.7
    
    # Repetition
    repetitions_detected: int = 0
    last_transcript: str = ""
    
    # Word rate
    words_per_minute: float = 0.0


class ASRQC:
    """
    ASR quality control module.
    
    Observational only - never blocks execution.
    Analyzes transcripts and produces metrics.
    """
    
    def __init__(
        self,
        low_confidence_threshold: float = 0.7,
        repetition_threshold: float = 0.8,
        session_id: Optional[str] = None
    ):
        """
        Initialize ASRQC.
        
        Args:
            low_confidence_threshold: Confidence below which is "low"
            repetition_threshold: Similarity above which is repetition
            session_id: Session ID for events
        """
        self.low_confidence_threshold = low_confidence_threshold
        self.repetition_threshold = repetition_threshold
        self.session_id = session_id
        
        self._metrics = ASRMetrics()
    
    def analyze(self, event: TranscriptFinalEvent) -> QCMetricEvent:
        """
        Analyze a transcript.
        
        Args:
            event: Final transcript event
            
        Returns:
            QC metric event with analysis
        """
        text = event.text.strip()
        confidence = event.confidence
        duration = event.duration_seconds
        
        # Count words
        words = len(text.split()) if text else 0
        
        # Check for repetition
        is_repetition = self._check_repetition(text)
        
        # Update metrics
        self._metrics.total_transcripts += 1
        self._metrics.total_words += words
        self._metrics.total_duration_seconds += duration
        
        self._metrics.confidence_sum += confidence
        self._metrics.avg_confidence = (
            self._metrics.confidence_sum / self._metrics.total_transcripts
        )
        self._metrics.min_confidence = min(self._metrics.min_confidence, confidence)
        self._metrics.max_confidence = max(self._metrics.max_confidence, confidence)
        
        if confidence < self.low_confidence_threshold:
            self._metrics.low_confidence_count += 1
        
        if is_repetition:
            self._metrics.repetitions_detected += 1
        
        # Calculate words per minute
        if self._metrics.total_duration_seconds > 0:
            self._metrics.words_per_minute = (
                self._metrics.total_words / self._metrics.total_duration_seconds * 60
            )
        
        self._metrics.last_transcript = text
        
        return self._create_event({
            "confidence": round(confidence, 3),
            "word_count": words,
            "is_repetition": is_repetition,
            "duration_seconds": round(duration, 2),
        })
    
    def _check_repetition(self, text: str) -> bool:
        """
        Check if transcript is a repetition of the last one.
        
        Uses simple word overlap for detection.
        """
        if not text or not self._metrics.last_transcript:
            return False
        
        # Normalize texts
        current_words = set(text.lower().split())
        last_words = set(self._metrics.last_transcript.lower().split())
        
        if not current_words or not last_words:
            return False
        
        # Calculate Jaccard similarity
        intersection = len(current_words & last_words)
        union = len(current_words | last_words)
        similarity = intersection / union if union > 0 else 0
        
        return similarity >= self.repetition_threshold
    
    def get_summary(self) -> QCMetricEvent:
        """Get session summary metrics."""
        return self._create_event({
            "total_transcripts": self._metrics.total_transcripts,
            "total_words": self._metrics.total_words,
            "min_confidence": round(self._metrics.min_confidence, 3),
            "max_confidence": round(self._metrics.max_confidence, 3),
            "avg_confidence": round(self._metrics.avg_confidence, 3),
            "low_confidence_count": self._metrics.low_confidence_count,
            "repetitions_detected": self._metrics.repetitions_detected,
            "words_per_minute": round(self._metrics.words_per_minute, 1),
        })
    
    def reset(self) -> None:
        """Reset metrics for new session."""
        self._metrics = ASRMetrics()
    
    def _create_event(self, metrics: dict) -> QCMetricEvent:
        """Create QC metric event."""
        return QCMetricEvent(
            session_id=self.session_id,
            module="asr",
            metrics=metrics
        )
