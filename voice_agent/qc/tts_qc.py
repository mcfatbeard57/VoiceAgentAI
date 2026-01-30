"""
TTS Quality Control - observational TTS metrics.

Monitors:
- Duration mismatch
- Audio underruns
- Synthesis latency
"""

from dataclasses import dataclass, field
from typing import Optional

from voice_agent.events import TTSCompleteEvent, ResponseTextEvent, QCMetricEvent


@dataclass
class TTSMetrics:
    """Accumulated TTS metrics."""
    total_syntheses: int = 0
    total_duration_ms: float = 0.0
    total_text_length: int = 0
    
    # Latency
    min_latency_ms: float = float('inf')
    max_latency_ms: float = 0.0
    avg_latency_ms: float = 0.0
    latency_sum: float = 0.0
    
    # Duration
    expected_duration_ms: float = 0.0
    duration_mismatch_count: int = 0
    
    # Underruns
    underrun_count: int = 0


class TTSQC:
    """
    TTS quality control module.
    
    Observational only - never blocks execution.
    Tracks TTS performance and quality.
    """
    
    def __init__(
        self,
        chars_per_second: float = 12.5,  # ~150 wpm
        mismatch_threshold: float = 0.3,  # 30% deviation
        session_id: Optional[str] = None
    ):
        """
        Initialize TTSQC.
        
        Args:
            chars_per_second: Expected speech rate
            mismatch_threshold: Allowed deviation from expected duration
            session_id: Session ID for events
        """
        self.chars_per_second = chars_per_second
        self.mismatch_threshold = mismatch_threshold
        self.session_id = session_id
        
        self._metrics = TTSMetrics()
        self._current_text_length = 0
    
    def set_input_text(self, text: str) -> None:
        """Set the input text for duration comparison."""
        self._current_text_length = len(text)
    
    def analyze(self, event: TTSCompleteEvent) -> QCMetricEvent:
        """
        Analyze TTS completion.
        
        Args:
            event: TTS complete event
            
        Returns:
            QC metric event with analysis
        """
        duration_ms = event.total_duration_ms
        text_length = self._current_text_length
        
        # Calculate expected duration
        expected_ms = (text_length / self.chars_per_second) * 1000
        
        # Check for duration mismatch
        is_mismatch = False
        mismatch_ratio = 0.0
        if expected_ms > 0:
            mismatch_ratio = abs(duration_ms - expected_ms) / expected_ms
            is_mismatch = mismatch_ratio > self.mismatch_threshold
        
        # Update metrics
        self._metrics.total_syntheses += 1
        self._metrics.total_duration_ms += duration_ms
        self._metrics.total_text_length += text_length
        
        self._metrics.latency_sum += duration_ms
        self._metrics.avg_latency_ms = (
            self._metrics.latency_sum / self._metrics.total_syntheses
        )
        
        if duration_ms > 0:
            self._metrics.min_latency_ms = min(self._metrics.min_latency_ms, duration_ms)
        self._metrics.max_latency_ms = max(self._metrics.max_latency_ms, duration_ms)
        
        if is_mismatch:
            self._metrics.duration_mismatch_count += 1
        
        self._metrics.expected_duration_ms += expected_ms
        
        # Reset for next synthesis
        self._current_text_length = 0
        
        return self._create_event({
            "duration_ms": round(duration_ms, 2),
            "expected_duration_ms": round(expected_ms, 2),
            "mismatch_ratio": round(mismatch_ratio, 3),
            "is_mismatch": is_mismatch,
            "text_length": text_length,
        })
    
    def record_underrun(self) -> None:
        """Record an audio underrun event."""
        self._metrics.underrun_count += 1
    
    def get_summary(self) -> QCMetricEvent:
        """Get session summary metrics."""
        return self._create_event({
            "total_syntheses": self._metrics.total_syntheses,
            "total_duration_ms": round(self._metrics.total_duration_ms, 2),
            "total_text_length": self._metrics.total_text_length,
            "min_latency_ms": round(self._metrics.min_latency_ms, 2) if self._metrics.min_latency_ms != float('inf') else 0,
            "max_latency_ms": round(self._metrics.max_latency_ms, 2),
            "avg_latency_ms": round(self._metrics.avg_latency_ms, 2),
            "duration_mismatch_count": self._metrics.duration_mismatch_count,
            "underrun_count": self._metrics.underrun_count,
        })
    
    def reset(self) -> None:
        """Reset metrics for new session."""
        self._metrics = TTSMetrics()
        self._current_text_length = 0
    
    def _create_event(self, metrics: dict) -> QCMetricEvent:
        """Create QC metric event."""
        return QCMetricEvent(
            session_id=self.session_id,
            module="tts",
            metrics=metrics
        )
