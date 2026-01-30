"""
Configuration module for Voice Agent.

All configuration is driven by environment variables.
No secrets in code - open-source friendly defaults.
"""

import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Optional


class TransportMode(str, Enum):
    """Available transport modes."""
    LOCAL = "local"
    TWILIO = "twilio"
    LIVEKIT = "livekit"


class LogLevel(str, Enum):
    """Logging levels."""
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


@dataclass
class LLMConfig:
    """LLM (Language Model) configuration - using Ollama."""
    # Ollama settings
    ollama_host: str = field(default_factory=lambda: os.getenv("OLLAMA_HOST", "http://localhost:11434"))
    model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "llama3.1:8b"))
    max_tokens: int = field(default_factory=lambda: int(os.getenv("LLM_MAX_TOKENS", "256")))
    temperature: float = field(default_factory=lambda: float(os.getenv("LLM_TEMPERATURE", "0.7")))
    system_prompt: str = field(default_factory=lambda: os.getenv(
        "LLM_SYSTEM_PROMPT",
        "You are a helpful voice assistant. Keep responses concise and conversational."
    ))
    # Legacy OpenAI key (for TTS/other services if needed)
    api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))


@dataclass
class ASRConfig:
    """ASR (Automatic Speech Recognition) configuration - using local Whisper."""
    # Local Whisper model (tiny, base, small, medium, large)
    model: str = field(default_factory=lambda: os.getenv("ASR_MODEL", "base"))
    language: str = field(default_factory=lambda: os.getenv("ASR_LANGUAGE", "en"))
    chunk_duration_ms: int = field(default_factory=lambda: int(os.getenv("ASR_CHUNK_DURATION_MS", "250")))
    # Device for Whisper (cpu, cuda, mps)
    device: str = field(default_factory=lambda: os.getenv("ASR_DEVICE", "cpu"))


@dataclass
class TTSConfig:
    """TTS (Text-to-Speech) configuration."""
    api_key: str = field(default_factory=lambda: os.getenv("ELEVENLABS_API_KEY", ""))
    voice_id: str = field(default_factory=lambda: os.getenv("TTS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM"))
    model: str = field(default_factory=lambda: os.getenv("TTS_MODEL", "eleven_monolingual_v1"))
    # Fallback to OpenAI TTS if ElevenLabs not configured
    use_openai_tts: bool = field(default_factory=lambda: os.getenv("USE_OPENAI_TTS", "false").lower() == "true")
    openai_voice: str = field(default_factory=lambda: os.getenv("OPENAI_TTS_VOICE", "alloy"))


@dataclass
class AudioConfig:
    """Audio processing configuration."""
    sample_rate: int = field(default_factory=lambda: int(os.getenv("AUDIO_SAMPLE_RATE", "16000")))
    channels: int = 1  # Mono only
    sample_width: int = 2  # 16-bit
    vad_aggressiveness: int = field(default_factory=lambda: int(os.getenv("VAD_AGGRESSIVENESS", "2")))
    silence_threshold_ms: int = field(default_factory=lambda: int(os.getenv("SILENCE_THRESHOLD_MS", "700")))
    interrupt_threshold_ms: int = field(default_factory=lambda: int(os.getenv("INTERRUPT_THRESHOLD_MS", "200")))


@dataclass
class TwilioConfig:
    """Twilio configuration."""
    account_sid: str = field(default_factory=lambda: os.getenv("TWILIO_ACCOUNT_SID", ""))
    auth_token: str = field(default_factory=lambda: os.getenv("TWILIO_AUTH_TOKEN", ""))
    phone_number: str = field(default_factory=lambda: os.getenv("TWILIO_PHONE_NUMBER", ""))
    websocket_port: int = field(default_factory=lambda: int(os.getenv("TWILIO_WEBSOCKET_PORT", "8765")))


@dataclass
class LiveKitConfig:
    """LiveKit configuration."""
    url: str = field(default_factory=lambda: os.getenv("LIVEKIT_URL", ""))
    api_key: str = field(default_factory=lambda: os.getenv("LIVEKIT_API_KEY", ""))
    api_secret: str = field(default_factory=lambda: os.getenv("LIVEKIT_API_SECRET", ""))


@dataclass
class ObservabilityConfig:
    """Observability and debugging configuration."""
    session_storage_path: Path = field(default_factory=lambda: Path(
        os.getenv("SESSION_STORAGE_PATH", "./sessions")
    ))
    enable_recording: bool = field(default_factory=lambda: os.getenv("ENABLE_RECORDING", "true").lower() == "true")
    enable_qc: bool = field(default_factory=lambda: os.getenv("ENABLE_QC", "true").lower() == "true")


@dataclass
class Config:
    """
    Main configuration container.
    
    All configuration is loaded from environment variables.
    Use .env files for local development.
    
    Example:
        config = Config()
        print(config.transport_mode)
    """
    # General
    transport_mode: TransportMode = field(default_factory=lambda: TransportMode(
        os.getenv("TRANSPORT_MODE", "local")
    ))
    log_level: LogLevel = field(default_factory=lambda: LogLevel(
        os.getenv("LOG_LEVEL", "INFO")
    ))
    
    # Timeouts
    asr_timeout_seconds: float = field(default_factory=lambda: float(os.getenv("ASR_TIMEOUT_SECONDS", "10.0")))
    llm_timeout_seconds: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT_SECONDS", "30.0")))
    tts_timeout_seconds: float = field(default_factory=lambda: float(os.getenv("TTS_TIMEOUT_SECONDS", "30.0")))
    
    # Sub-configs
    llm: LLMConfig = field(default_factory=LLMConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    twilio: TwilioConfig = field(default_factory=TwilioConfig)
    livekit: LiveKitConfig = field(default_factory=LiveKitConfig)
    observability: ObservabilityConfig = field(default_factory=ObservabilityConfig)
    
    def validate(self) -> list[str]:
        """
        Validate configuration and return list of warnings/errors.
        
        Returns:
            List of validation messages (empty if all valid)
        """
        issues = []
        
        if self.transport_mode == TransportMode.TWILIO:
            if not self.twilio.account_sid:
                issues.append("TWILIO_ACCOUNT_SID is required for Twilio transport")
            if not self.twilio.auth_token:
                issues.append("TWILIO_AUTH_TOKEN is required for Twilio transport")
        
        if self.transport_mode == TransportMode.LIVEKIT:
            if not self.livekit.url:
                issues.append("LIVEKIT_URL is required for LiveKit transport")
            if not self.livekit.api_key:
                issues.append("LIVEKIT_API_KEY is required for LiveKit transport")
        
        # Note: Ollama runs locally, no API key needed for LLM
        # TTS is optional - will use mock if not configured
        if not self.tts.use_openai_tts and not self.tts.api_key:
            # This is just a warning, not an error
            pass  # TTS will fall back to mock
        
        return issues
    
    @classmethod
    def from_env(cls) -> "Config":
        """Create configuration from environment variables."""
        return cls()
