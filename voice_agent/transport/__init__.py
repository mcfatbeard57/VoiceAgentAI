"""Transport layer - pluggable audio I/O."""

from voice_agent.transport.base import BaseTransport
from voice_agent.transport.local_transport import LocalTransport

__all__ = ["BaseTransport", "LocalTransport"]

# Conditional imports for optional transports
# Only import if the underlying SDK is available

try:
    import websockets  # noqa: F401
    from voice_agent.transport.twilio_transport import TwilioTransport
    __all__.append("TwilioTransport")
except ImportError:
    TwilioTransport = None  # type: ignore

try:
    from livekit import rtc  # noqa: F401
    from voice_agent.transport.livekit_transport import LiveKitTransport
    __all__.append("LiveKitTransport")
except ImportError:
    LiveKitTransport = None  # type: ignore
