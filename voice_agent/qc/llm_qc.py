"""
LLM Quality Control - observational LLM metrics.

Monitors:
- Response latency
- Token counts
- Cost estimation
"""

from dataclasses import dataclass, field
from typing import Optional

from voice_agent.events import ResponseTextEvent, QCMetricEvent


# Approximate costs per 1K tokens (as of 2024)
MODEL_COSTS = {
    "gpt-4o": {"input": 0.005, "output": 0.015},
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    "gpt-4-turbo": {"input": 0.01, "output": 0.03},
    "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
}


@dataclass
class LLMMetrics:
    """Accumulated LLM metrics."""
    total_requests: int = 0
    total_tokens: int = 0
    total_latency_ms: float = 0.0
    
    # Latency
    min_latency_ms: float = float('inf')
    max_latency_ms: float = 0.0
    avg_latency_ms: float = 0.0
    
    # Tokens
    min_tokens: int = 0
    max_tokens: int = 0
    avg_tokens: float = 0.0
    
    # Cost
    estimated_cost_usd: float = 0.0


class LLMQC:
    """
    LLM quality control module.
    
    Observational only - never blocks execution.
    Tracks LLM performance and cost.
    """
    
    def __init__(
        self,
        model: str = "gpt-4o-mini",
        session_id: Optional[str] = None
    ):
        """
        Initialize LLMQC.
        
        Args:
            model: LLM model name for cost estimation
            session_id: Session ID for events
        """
        self.model = model
        self.session_id = session_id
        
        self._metrics = LLMMetrics()
    
    def analyze(self, event: ResponseTextEvent) -> QCMetricEvent:
        """
        Analyze an LLM response.
        
        Args:
            event: Response text event
            
        Returns:
            QC metric event with analysis
        """
        tokens = event.tokens_used
        latency_ms = event.latency_ms
        
        # Update metrics
        self._metrics.total_requests += 1
        self._metrics.total_tokens += tokens
        self._metrics.total_latency_ms += latency_ms
        
        # Latency stats
        self._metrics.min_latency_ms = min(self._metrics.min_latency_ms, latency_ms)
        self._metrics.max_latency_ms = max(self._metrics.max_latency_ms, latency_ms)
        self._metrics.avg_latency_ms = (
            self._metrics.total_latency_ms / self._metrics.total_requests
        )
        
        # Token stats
        if self._metrics.min_tokens == 0:
            self._metrics.min_tokens = tokens
        self._metrics.min_tokens = min(self._metrics.min_tokens, tokens) if tokens > 0 else self._metrics.min_tokens
        self._metrics.max_tokens = max(self._metrics.max_tokens, tokens)
        self._metrics.avg_tokens = (
            self._metrics.total_tokens / self._metrics.total_requests
        )
        
        # Estimate cost
        request_cost = self._estimate_cost(tokens)
        self._metrics.estimated_cost_usd += request_cost
        
        return self._create_event({
            "tokens": tokens,
            "latency_ms": round(latency_ms, 2),
            "estimated_cost_usd": round(request_cost, 6),
            "response_length": len(event.text),
        })
    
    def _estimate_cost(self, tokens: int) -> float:
        """
        Estimate cost for tokens.
        
        Simplified - assumes all tokens are output tokens.
        """
        model_key = self.model
        
        # Try to match model
        costs = MODEL_COSTS.get(model_key)
        if not costs:
            # Try partial match
            for key in MODEL_COSTS:
                if key in model_key or model_key in key:
                    costs = MODEL_COSTS[key]
                    break
        
        if not costs:
            costs = MODEL_COSTS["gpt-4o-mini"]  # Default
        
        # Assume 80% output, 20% input (approximation)
        return tokens * costs["output"] / 1000
    
    def get_summary(self) -> QCMetricEvent:
        """Get session summary metrics."""
        return self._create_event({
            "total_requests": self._metrics.total_requests,
            "total_tokens": self._metrics.total_tokens,
            "min_latency_ms": round(self._metrics.min_latency_ms, 2) if self._metrics.min_latency_ms != float('inf') else 0,
            "max_latency_ms": round(self._metrics.max_latency_ms, 2),
            "avg_latency_ms": round(self._metrics.avg_latency_ms, 2),
            "avg_tokens": round(self._metrics.avg_tokens, 1),
            "estimated_cost_usd": round(self._metrics.estimated_cost_usd, 4),
        })
    
    def reset(self) -> None:
        """Reset metrics for new session."""
        self._metrics = LLMMetrics()
    
    def _create_event(self, metrics: dict) -> QCMetricEvent:
        """Create QC metric event."""
        return QCMetricEvent(
            session_id=self.session_id,
            module="llm",
            metrics=metrics
        )
