"""
Audio Quality Control - observational audio metrics.

Monitors:
- RMS volume levels
- Silence percentage
- Clipping detection
"""

from dataclasses import dataclass, field
from typing import Optional
import struct
import math

from voice_agent.events import AudioFrameEvent, QCMetricEvent


@dataclass
class AudioMetrics:
    """Accumulated audio metrics."""
    total_frames: int = 0
    total_duration_ms: float = 0.0
    
    # Volume
    min_rms: float = 1.0
    max_rms: float = 0.0
    avg_rms: float = 0.0
    rms_sum: float = 0.0
    
    # Silence
    silence_frames: int = 0
    silence_percentage: float = 0.0
    
    # Clipping
    clipped_samples: int = 0
    clipping_percentage: float = 0.0
    total_samples: int = 0


class AudioQC:
    """
    Audio quality control module.
    
    Observational only - never blocks execution.
    Analyzes audio frames and produces metrics.
    """
    
    def __init__(
        self,
        silence_threshold: float = 0.01,
        clipping_threshold: float = 0.95,
        session_id: Optional[str] = None
    ):
        """
        Initialize AudioQC.
        
        Args:
            silence_threshold: RMS level below which audio is silence
            clipping_threshold: Normalized level above which is clipping
            session_id: Session ID for events
        """
        self.silence_threshold = silence_threshold
        self.clipping_threshold = clipping_threshold
        self.session_id = session_id
        
        self._metrics = AudioMetrics()
    
    def analyze(self, event: AudioFrameEvent) -> QCMetricEvent:
        """
        Analyze an audio frame.
        
        Args:
            event: Audio frame event
            
        Returns:
            QC metric event with frame analysis
        """
        audio_data = event.audio_data
        
        if len(audio_data) < 2:
            return self._create_event({})
        
        # Unpack samples
        num_samples = len(audio_data) // 2
        samples = struct.unpack(f"<{num_samples}h", audio_data)
        
        # Calculate RMS
        sum_squares = sum(s * s for s in samples)
        rms = math.sqrt(sum_squares / num_samples) / 32767.0
        
        # Check for clipping
        clipped = sum(1 for s in samples if abs(s) > 32000)
        
        # Check for silence
        is_silence = rms < self.silence_threshold
        
        # Update accumulated metrics
        self._metrics.total_frames += 1
        self._metrics.total_duration_ms += event.duration_ms
        self._metrics.rms_sum += rms
        self._metrics.avg_rms = self._metrics.rms_sum / self._metrics.total_frames
        self._metrics.min_rms = min(self._metrics.min_rms, rms)
        self._metrics.max_rms = max(self._metrics.max_rms, rms)
        
        if is_silence:
            self._metrics.silence_frames += 1
        
        self._metrics.silence_percentage = (
            self._metrics.silence_frames / self._metrics.total_frames * 100
        )
        
        self._metrics.total_samples += num_samples
        self._metrics.clipped_samples += clipped
        self._metrics.clipping_percentage = (
            self._metrics.clipped_samples / max(1, self._metrics.total_samples) * 100
        )
        
        return self._create_event({
            "rms": round(rms, 4),
            "is_silence": is_silence,
            "clipped_samples": clipped,
        })
    
    def get_summary(self) -> QCMetricEvent:
        """
        Get session summary metrics.
        
        Returns:
            QC metric event with summary
        """
        return self._create_event({
            "total_frames": self._metrics.total_frames,
            "total_duration_ms": round(self._metrics.total_duration_ms, 2),
            "min_rms": round(self._metrics.min_rms, 4),
            "max_rms": round(self._metrics.max_rms, 4),
            "avg_rms": round(self._metrics.avg_rms, 4),
            "silence_percentage": round(self._metrics.silence_percentage, 2),
            "clipping_percentage": round(self._metrics.clipping_percentage, 4),
        })
    
    def reset(self) -> None:
        """Reset metrics for new session."""
        self._metrics = AudioMetrics()
    
    def _create_event(self, metrics: dict) -> QCMetricEvent:
        """Create QC metric event."""
        return QCMetricEvent(
            session_id=self.session_id,
            module="audio",
            metrics=metrics
        )
