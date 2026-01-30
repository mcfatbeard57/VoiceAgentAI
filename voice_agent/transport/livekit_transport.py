"""
LiveKit transport - for WebRTC audio via LiveKit.

Handles:
- Room connection and management
- Audio track publishing/subscribing
- Low-latency audio routing
"""

from __future__ import annotations

import asyncio
from typing import AsyncIterator, Optional, Any, TYPE_CHECKING

from voice_agent.transport.base import BaseTransport
from voice_agent.logging_utils import get_logger

# Optional import
try:
    from livekit import rtc
    HAS_LIVEKIT = True
except ImportError:
    HAS_LIVEKIT = False
    rtc = None  # type: ignore


class LiveKitTransport(BaseTransport):
    """
    LiveKit WebRTC transport.
    
    Connects to a LiveKit room for low-latency
    bidirectional audio streaming.
    """
    
    def __init__(
        self,
        url: str,
        token: str,
        room_name: Optional[str] = None,
        sample_rate: int = 16000,
    ):
        """
        Initialize LiveKit transport.
        
        Args:
            url: LiveKit server URL
            token: Access token for room
            room_name: Optional room name (for logging)
            sample_rate: Audio sample rate
        """
        super().__init__()
        self.logger = get_logger("transport.livekit")
        
        if not HAS_LIVEKIT:
            raise ImportError("livekit package required for LiveKit transport")
        
        self.url = url
        self.token = token
        self.room_name = room_name
        self.sample_rate = sample_rate
        
        # LiveKit objects (typed as Any to avoid import issues)
        self._room: Any = None
        self._audio_source: Any = None
        self._local_track: Any = None
        
        # Audio queue for received audio
        self._audio_queue: asyncio.Queue[bytes] = asyncio.Queue()
        
        # Control
        self._should_stop = False
    
    async def start(self) -> None:
        """Connect to LiveKit room."""
        self.logger.info(f"Connecting to LiveKit: {self.url}")
        self._should_stop = False
        
        # Create room
        self._room = rtc.Room()
        
        # Set up event handlers
        self._room.on("track_subscribed", self._on_track_subscribed)
        self._room.on("disconnected", self._on_disconnected)
        
        # Connect
        await self._room.connect(self.url, self.token)
        self.logger.info(f"Connected to room: {self._room.name}")
        
        # Create audio source for publishing
        self._audio_source = rtc.AudioSource(
            self.sample_rate,
            1  # Mono
        )
        
        # Create and publish local audio track
        self._local_track = rtc.LocalAudioTrack.create_audio_track(
            "voice-agent-audio",
            self._audio_source
        )
        
        await self._room.local_participant.publish_track(self._local_track)
        self.logger.info("Published audio track")
        
        self._is_connected = True
    
    async def stop(self) -> None:
        """Disconnect from LiveKit room."""
        self.logger.info("Disconnecting from LiveKit")
        self._should_stop = True
        
        if self._room:
            await self._room.disconnect()
            self._room = None
        
        self._audio_source = None
        self._local_track = None
        self._is_connected = False
    
    async def send_audio(self, audio_data: bytes) -> None:
        """
        Send audio to LiveKit room.
        
        Publishes audio frame to the local audio track.
        """
        if not self._audio_source:
            return
        
        # Create audio frame
        # audio_data is 16-bit PCM, need to convert to float32
        import struct
        import numpy as np
        
        samples = struct.unpack(f"<{len(audio_data)//2}h", audio_data)
        float_samples = np.array(samples, dtype=np.float32) / 32768.0
        
        # Create frame
        frame = rtc.AudioFrame(
            data=float_samples.tobytes(),
            sample_rate=self.sample_rate,
            num_channels=1,
            samples_per_channel=len(samples)
        )
        
        # Capture to source
        await self._audio_source.capture_frame(frame)
    
    async def receive_audio(self) -> AsyncIterator[bytes]:
        """Receive audio from LiveKit room."""
        while not self._should_stop:
            try:
                audio = await asyncio.wait_for(
                    self._audio_queue.get(),
                    timeout=0.1
                )
                yield audio
            except asyncio.TimeoutError:
                continue
    
    def _on_track_subscribed(
        self,
        track: Any,
        publication: Any,
        participant: Any
    ) -> None:
        """Handle subscribed audio track."""
        if track.kind != rtc.TrackKind.KIND_AUDIO:
            return
        
        self.logger.info(f"Subscribed to audio from {participant.identity}")
        
        # Set up audio stream
        audio_stream = rtc.AudioStream(track)
        
        async def process_audio():
            async for frame in audio_stream:
                if self._should_stop:
                    break
                
                # Convert float32 to 16-bit PCM
                import numpy as np
                import struct
                
                float_data = np.frombuffer(frame.data, dtype=np.float32)
                int_data = (float_data * 32768).astype(np.int16)
                pcm_data = struct.pack(f"<{len(int_data)}h", *int_data)
                
                await self._audio_queue.put(pcm_data)
                
                if self._on_audio_received:
                    self._on_audio_received(pcm_data)
        
        asyncio.create_task(process_audio())
    
    def _on_disconnected(self, reason: str) -> None:
        """Handle room disconnection."""
        self.logger.info(f"Disconnected: {reason}")
        self._is_connected = False


async def create_livekit_token(
    api_key: str,
    api_secret: str,
    room_name: str,
    participant_name: str = "voice-agent",
) -> str:
    """
    Create a LiveKit access token.
    
    Args:
        api_key: LiveKit API key
        api_secret: LiveKit API secret
        room_name: Name of the room to join
        participant_name: Name for the participant
        
    Returns:
        JWT access token
    """
    from livekit import api
    
    token = api.AccessToken(api_key, api_secret)
    token.with_identity(participant_name)
    token.with_name(participant_name)
    token.with_grants(api.VideoGrants(
        room_join=True,
        room=room_name,
    ))
    
    return token.to_jwt()
