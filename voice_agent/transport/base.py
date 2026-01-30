"""
Base transport interface.

Transports handle audio I/O between the voice session
and the outside world (phone, browser, local audio).
"""

from abc import ABC, abstractmethod
from typing import AsyncIterator, Optional, Callable, Any


class BaseTransport(ABC):
    """
    Abstract base class for audio transport.
    
    Transports are pluggable components that handle:
    - Receiving audio from caller/user
    - Sending audio to caller/user
    - Connection lifecycle management
    
    Design principle: Transport implementations live
    outside core logic - they are pure I/O adapters.
    """
    
    def __init__(self):
        """Initialize transport."""
        self._is_connected = False
        self._on_audio_received: Optional[Callable[[bytes], Any]] = None
    
    @property
    def is_connected(self) -> bool:
        """Check if transport is connected."""
        return self._is_connected
    
    def set_audio_callback(self, callback: Callable[[bytes], Any]) -> None:
        """
        Set callback for received audio.
        
        Args:
            callback: Function to call with audio bytes
        """
        self._on_audio_received = callback
    
    @abstractmethod
    async def start(self) -> None:
        """
        Start the transport connection.
        
        Should establish connection and begin receiving audio.
        """
        pass
    
    @abstractmethod
    async def stop(self) -> None:
        """
        Stop the transport connection.
        
        Should cleanly close connection and release resources.
        """
        pass
    
    @abstractmethod
    async def send_audio(self, audio_data: bytes) -> None:
        """
        Send audio data to the caller/user.
        
        Args:
            audio_data: PCM audio bytes to send
        """
        pass
    
    @abstractmethod
    async def receive_audio(self) -> AsyncIterator[bytes]:
        """
        Receive audio data from caller/user.
        
        Yields:
            Audio chunks as they arrive
        """
        pass
    
    async def __aenter__(self):
        """Async context manager entry."""
        await self.start()
        return self
    
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        """Async context manager exit."""
        await self.stop()
