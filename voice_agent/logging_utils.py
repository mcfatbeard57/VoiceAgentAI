"""
Structured logging utilities for Voice Agent.

Provides consistent, JSON-formatted logging with session context.
"""

import logging
import json
import sys
from datetime import datetime
from typing import Any, Optional
from contextvars import ContextVar

# Context variables for session tracking
current_session_id: ContextVar[Optional[str]] = ContextVar("session_id", default=None)
current_agent_name: ContextVar[Optional[str]] = ContextVar("agent_name", default=None)


class StructuredFormatter(logging.Formatter):
    """JSON formatter for structured logging."""
    
    def format(self, record: logging.LogRecord) -> str:
        log_data = {
            "timestamp": datetime.utcnow().isoformat() + "Z",
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        
        # Add session context if available
        session_id = current_session_id.get()
        if session_id:
            log_data["session_id"] = session_id
        
        agent_name = current_agent_name.get()
        if agent_name:
            log_data["agent"] = agent_name
        
        # Add extra fields
        if hasattr(record, "extra_data"):
            log_data["data"] = record.extra_data
        
        # Add exception info if present
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        
        return json.dumps(log_data)


class PrettyFormatter(logging.Formatter):
    """Human-readable formatter for development."""
    
    COLORS = {
        "DEBUG": "\033[36m",    # Cyan
        "INFO": "\033[32m",     # Green
        "WARNING": "\033[33m",  # Yellow
        "ERROR": "\033[31m",    # Red
        "CRITICAL": "\033[35m", # Magenta
    }
    RESET = "\033[0m"
    
    def format(self, record: logging.LogRecord) -> str:
        color = self.COLORS.get(record.levelname, self.RESET)
        
        # Build prefix with context
        prefix_parts = [
            datetime.utcnow().strftime("%H:%M:%S.%f")[:-3],
            f"{color}{record.levelname:8}{self.RESET}",
        ]
        
        session_id = current_session_id.get()
        if session_id:
            prefix_parts.append(f"[{session_id[:8]}]")
        
        agent_name = current_agent_name.get()
        if agent_name:
            prefix_parts.append(f"<{agent_name}>")
        
        prefix = " ".join(prefix_parts)
        message = record.getMessage()
        
        # Add extra data if present
        if hasattr(record, "extra_data") and record.extra_data:
            extra_str = " | " + " ".join(f"{k}={v}" for k, v in record.extra_data.items())
            message += extra_str
        
        return f"{prefix} {message}"


def setup_logging(
    level: str = "INFO",
    json_format: bool = False,
    log_file: Optional[str] = None
) -> None:
    """
    Configure logging for the application.
    
    Args:
        level: Log level (DEBUG, INFO, WARNING, ERROR)
        json_format: Use JSON format (for production) vs pretty format (for dev)
        log_file: Optional file path to write logs
    """
    root_logger = logging.getLogger("voice_agent")
    root_logger.setLevel(getattr(logging, level.upper()))
    
    # Remove existing handlers
    root_logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    if json_format:
        console_handler.setFormatter(StructuredFormatter())
    else:
        console_handler.setFormatter(PrettyFormatter())
    root_logger.addHandler(console_handler)
    
    # File handler (always JSON)
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(StructuredFormatter())
        root_logger.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger with the voice_agent namespace.
    
    Args:
        name: Logger name (will be prefixed with 'voice_agent.')
        
    Returns:
        Configured logger instance
    """
    return logging.getLogger(f"voice_agent.{name}")


class LogContext:
    """Context manager for setting session/agent context in logs."""
    
    def __init__(
        self,
        session_id: Optional[str] = None,
        agent_name: Optional[str] = None
    ):
        self.session_id = session_id
        self.agent_name = agent_name
        self._session_token = None
        self._agent_token = None
    
    def __enter__(self):
        if self.session_id:
            self._session_token = current_session_id.set(self.session_id)
        if self.agent_name:
            self._agent_token = current_agent_name.set(self.agent_name)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._session_token:
            current_session_id.reset(self._session_token)
        if self._agent_token:
            current_agent_name.reset(self._agent_token)


def log_with_data(
    logger: logging.Logger,
    level: int,
    message: str,
    **data: Any
) -> None:
    """
    Log a message with additional structured data.
    
    Args:
        logger: Logger instance
        level: Log level (e.g., logging.INFO)
        message: Log message
        **data: Additional key-value pairs to include
    """
    record = logger.makeRecord(
        logger.name,
        level,
        "(unknown)",
        0,
        message,
        (),
        None
    )
    record.extra_data = data
    logger.handle(record)
