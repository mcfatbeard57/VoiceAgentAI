"""
Open-Source Deterministic Voice Agent

A minimal, deterministic voice agent in Python supporting real-time phone calls,
low-latency audio routing, and strong observability.
"""

__version__ = "0.1.0"
__author__ = "Voice AI Agent Contributors"

from voice_agent.config import Config
from voice_agent.orchestrator.voice_session import VoiceSession

__all__ = ["Config", "VoiceSession", "__version__"]
