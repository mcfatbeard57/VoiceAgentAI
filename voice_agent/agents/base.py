"""
Base agent interface.

All agents inherit from this base class and implement
the pure, role-scoped processing pattern.
"""

from abc import ABC, abstractmethod
from typing import AsyncIterator, Optional

from voice_agent.events import Event
from voice_agent.logging_utils import get_logger, LogContext


class BaseAgent(ABC):
    """
    Abstract base class for all agents.
    
    Agents are deterministic, role-scoped processors.
    They do not plan, choose tools, or loop autonomously.
    
    Design principles:
    - Agents never call each other directly
    - Only VoiceSession orchestrates execution
    - No global mutable state
    - All transitions are explicit
    """
    
    def __init__(self, session_id: Optional[str] = None):
        """
        Initialize the agent.
        
        Args:
            session_id: Optional session ID for logging context
        """
        self.session_id = session_id
        self.logger = get_logger(self.name)
        self._is_active = False
    
    @property
    @abstractmethod
    def name(self) -> str:
        """
        Agent name for logging and identification.
        
        Returns:
            Agent name string (e.g., 'AudioAgent', 'ASRAgent')
        """
        pass
    
    @abstractmethod
    async def process(self, event: Event) -> AsyncIterator[Event]:
        """
        Process an input event and yield output events.
        
        This is the core processing method. Each agent accepts
        specific event types and produces specific output events.
        
        Args:
            event: Input event to process
            
        Yields:
            Output events produced by processing
        """
        pass
    
    @abstractmethod
    def reset(self) -> None:
        """
        Reset agent state for a new turn or session.
        
        Called by VoiceSession when starting a new conversation turn
        or when needing to clear agent state (e.g., after interrupt).
        """
        pass
    
    async def start(self) -> None:
        """
        Start the agent.
        
        Called when the agent should begin accepting events.
        Override for custom initialization logic.
        """
        self._is_active = True
        self.logger.info(f"{self.name} started")
    
    async def stop(self) -> None:
        """
        Stop the agent.
        
        Called when the agent should stop processing.
        Override for cleanup logic.
        """
        self._is_active = False
        self.logger.info(f"{self.name} stopped")
    
    @property
    def is_active(self) -> bool:
        """Check if agent is currently active."""
        return self._is_active
    
    def log_context(self) -> LogContext:
        """Get logging context for this agent."""
        return LogContext(
            session_id=self.session_id,
            agent_name=self.name
        )
