"""
Twilio transport - for PSTN phone calls via Twilio Media Streams.

Handles:
- WebSocket connection for media streams
- µ-law to PCM conversion
- Bidirectional audio streaming
"""

import asyncio
import base64
import json
import struct
from typing import AsyncIterator, Optional

from voice_agent.transport.base import BaseTransport
from voice_agent.logging_utils import get_logger

# Optional imports
try:
    import websockets
    from websockets.server import serve
    HAS_WEBSOCKETS = True
except ImportError:
    HAS_WEBSOCKETS = False


# µ-law to linear PCM conversion table
ULAW_TO_PCM = [
    -32124, -31100, -30076, -29052, -28028, -27004, -25980, -24956,
    -23932, -22908, -21884, -20860, -19836, -18812, -17788, -16764,
    -15996, -15484, -14972, -14460, -13948, -13436, -12924, -12412,
    -11900, -11388, -10876, -10364, -9852, -9340, -8828, -8316,
    -7932, -7676, -7420, -7164, -6908, -6652, -6396, -6140,
    -5884, -5628, -5372, -5116, -4860, -4604, -4348, -4092,
    -3900, -3772, -3644, -3516, -3388, -3260, -3132, -3004,
    -2876, -2748, -2620, -2492, -2364, -2236, -2108, -1980,
    -1884, -1820, -1756, -1692, -1628, -1564, -1500, -1436,
    -1372, -1308, -1244, -1180, -1116, -1052, -988, -924,
    -876, -844, -812, -780, -748, -716, -684, -652,
    -620, -588, -556, -524, -492, -460, -428, -396,
    -372, -356, -340, -324, -308, -292, -276, -260,
    -244, -228, -212, -196, -180, -164, -148, -132,
    -120, -112, -104, -96, -88, -80, -72, -64,
    -56, -48, -40, -32, -24, -16, -8, 0,
    32124, 31100, 30076, 29052, 28028, 27004, 25980, 24956,
    23932, 22908, 21884, 20860, 19836, 18812, 17788, 16764,
    15996, 15484, 14972, 14460, 13948, 13436, 12924, 12412,
    11900, 11388, 10876, 10364, 9852, 9340, 8828, 8316,
    7932, 7676, 7420, 7164, 6908, 6652, 6396, 6140,
    5884, 5628, 5372, 5116, 4860, 4604, 4348, 4092,
    3900, 3772, 3644, 3516, 3388, 3260, 3132, 3004,
    2876, 2748, 2620, 2492, 2364, 2236, 2108, 1980,
    1884, 1820, 1756, 1692, 1628, 1564, 1500, 1436,
    1372, 1308, 1244, 1180, 1116, 1052, 988, 924,
    876, 844, 812, 780, 748, 716, 684, 652,
    620, 588, 556, 524, 492, 460, 428, 396,
    372, 356, 340, 324, 308, 292, 276, 260,
    244, 228, 212, 196, 180, 164, 148, 132,
    120, 112, 104, 96, 88, 80, 72, 64,
    56, 48, 40, 32, 24, 16, 8, 0,
]


def pcm_to_ulaw(sample: int) -> int:
    """Convert 16-bit PCM sample to µ-law."""
    BIAS = 0x84
    CLIP = 32635
    
    sign = (sample >> 8) & 0x80
    if sign:
        sample = -sample
    if sample > CLIP:
        sample = CLIP
    
    sample += BIAS
    
    if sample >= 0x4000:
        exp = 7
    elif sample >= 0x2000:
        exp = 6
    elif sample >= 0x1000:
        exp = 5
    elif sample >= 0x800:
        exp = 4
    elif sample >= 0x400:
        exp = 3
    elif sample >= 0x200:
        exp = 2
    elif sample >= 0x100:
        exp = 1
    else:
        exp = 0
    
    mantissa = (sample >> (exp + 3)) & 0x0F
    return ~(sign | (exp << 4) | mantissa) & 0xFF


class TwilioTransport(BaseTransport):
    """
    Twilio Media Streams transport.
    
    Runs a WebSocket server that Twilio connects to for
    bidirectional audio streaming.
    """
    
    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 8765,
        sample_rate_in: int = 8000,   # Twilio sends 8kHz
        sample_rate_out: int = 16000,  # Our internal rate
    ):
        """
        Initialize Twilio transport.
        
        Args:
            host: WebSocket server host
            port: WebSocket server port
            sample_rate_in: Twilio audio sample rate
            sample_rate_out: Target sample rate for processing
        """
        super().__init__()
        self.logger = get_logger("transport.twilio")
        
        if not HAS_WEBSOCKETS:
            raise ImportError("websockets package required for Twilio transport")
        
        self.host = host
        self.port = port
        self.sample_rate_in = sample_rate_in
        self.sample_rate_out = sample_rate_out
        
        # WebSocket state
        self._server = None
        self._websocket = None
        self._stream_sid: Optional[str] = None
        
        # Audio queue
        self._audio_queue: asyncio.Queue[bytes] = asyncio.Queue()
        
        # Control
        self._should_stop = False
    
    async def start(self) -> None:
        """Start the WebSocket server."""
        self.logger.info(f"Starting Twilio transport on {self.host}:{self.port}")
        self._should_stop = False
        
        self._server = await serve(
            self._handle_connection,
            self.host,
            self.port
        )
        
        self.logger.info("Waiting for Twilio connection...")
    
    async def stop(self) -> None:
        """Stop the WebSocket server."""
        self.logger.info("Stopping Twilio transport")
        self._should_stop = True
        
        if self._websocket:
            await self._websocket.close()
        
        if self._server:
            self._server.close()
            await self._server.wait_closed()
        
        self._is_connected = False
    
    async def send_audio(self, audio_data: bytes) -> None:
        """
        Send audio to Twilio.
        
        Converts PCM to µ-law and sends as media message.
        """
        if not self._websocket or not self._stream_sid:
            return
        
        # Resample from 16kHz to 8kHz (simple decimation)
        samples = struct.unpack(f"<{len(audio_data)//2}h", audio_data)
        downsampled = samples[::2]  # Take every other sample
        
        # Convert to µ-law
        ulaw_data = bytes(pcm_to_ulaw(s) for s in downsampled)
        
        # Encode as base64
        payload = base64.b64encode(ulaw_data).decode()
        
        # Send media message
        message = {
            "event": "media",
            "streamSid": self._stream_sid,
            "media": {
                "payload": payload
            }
        }
        
        try:
            await self._websocket.send(json.dumps(message))
        except Exception as e:
            self.logger.warning(f"Error sending audio: {e}")
    
    async def receive_audio(self) -> AsyncIterator[bytes]:
        """Receive audio from Twilio."""
        while not self._should_stop:
            try:
                audio = await asyncio.wait_for(
                    self._audio_queue.get(),
                    timeout=0.1
                )
                yield audio
            except asyncio.TimeoutError:
                continue
    
    async def _handle_connection(self, websocket, path):
        """Handle incoming WebSocket connection from Twilio."""
        self.logger.info(f"Twilio connected from {websocket.remote_address}")
        self._websocket = websocket
        self._is_connected = True
        
        try:
            async for message in websocket:
                if self._should_stop:
                    break
                
                await self._handle_message(message)
                
        except Exception as e:
            self.logger.error(f"Connection error: {e}")
        finally:
            self._is_connected = False
            self._websocket = None
            self.logger.info("Twilio disconnected")
    
    async def _handle_message(self, message: str) -> None:
        """Handle a message from Twilio."""
        try:
            data = json.loads(message)
            event = data.get("event")
            
            if event == "connected":
                self.logger.info("Stream connected")
            
            elif event == "start":
                self._stream_sid = data.get("streamSid")
                self.logger.info(f"Stream started: {self._stream_sid}")
            
            elif event == "media":
                await self._handle_media(data.get("media", {}))
            
            elif event == "stop":
                self.logger.info("Stream stopped")
                self._stream_sid = None
            
        except json.JSONDecodeError:
            self.logger.warning("Invalid JSON message")
    
    async def _handle_media(self, media: dict) -> None:
        """Handle incoming media from Twilio."""
        payload = media.get("payload", "")
        if not payload:
            return
        
        # Decode base64 µ-law audio
        ulaw_data = base64.b64decode(payload)
        
        # Convert µ-law to PCM
        pcm_samples = [ULAW_TO_PCM[b] for b in ulaw_data]
        
        # Upsample from 8kHz to 16kHz (simple interpolation)
        upsampled = []
        for i, s in enumerate(pcm_samples):
            upsampled.append(s)
            if i < len(pcm_samples) - 1:
                # Linear interpolation
                upsampled.append((s + pcm_samples[i + 1]) // 2)
        
        # Pack as 16-bit PCM
        pcm_data = struct.pack(f"<{len(upsampled)}h", *upsampled)
        
        # Queue for processing
        await self._audio_queue.put(pcm_data)
        
        # Callback if set
        if self._on_audio_received:
            self._on_audio_received(pcm_data)
