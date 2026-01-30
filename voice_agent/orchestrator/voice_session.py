"""
VoiceSession - The core orchestrator.

Manages the deterministic voice pipeline:
Audio → ASR → Reasoning → TTS → Audio

All intelligence is explicit. No hidden control flow.
"""

import asyncio
import uuid
from datetime import datetime
from enum import Enum
from typing import AsyncIterator, Optional, Callable, Any

from voice_agent.agents import (
    AudioAgent, ASRAgent, ReasoningAgent, TTSAgent
)
from voice_agent.config import Config
from voice_agent.events import (
    Event, EventType,
    AudioFrameEvent, AudioNormalizedEvent,
    TranscriptFinalEvent,
    ResponseTextEvent, ResponseStreamingEvent,
    TTSAudioEvent, TTSCompleteEvent,
    InterruptEvent, SilenceDetectedEvent,
    SessionEvent, TurnEvent, QCMetricEvent
)
from voice_agent.logging_utils import get_logger, LogContext


class SessionState(str, Enum):
    """Session state machine states."""
    IDLE = "idle"
    LISTENING = "listening"       # Receiving user audio
    PROCESSING = "processing"     # LLM generating response
    SPEAKING = "speaking"         # TTS playing response
    INTERRUPTED = "interrupted"   # Barge-in detected
    ENDED = "ended"


class VoiceSession:
    """
    Core orchestrator for voice conversations.
    
    Manages the deterministic pipeline:
    1. LISTENING: AudioAgent → ASRAgent
    2. PROCESSING: ReasoningAgent
    3. SPEAKING: TTSAgent → AudioAgent
    
    Design principles:
    - Agents never call each other directly
    - Only VoiceSession orchestrates execution
    - No global mutable state
    - All transitions are explicit
    """
    
    def __init__(
        self,
        config: Optional[Config] = None,
        session_id: Optional[str] = None,
        on_audio_output: Optional[Callable[[bytes], Any]] = None,
        on_transcript: Optional[Callable[[str], Any]] = None,
        on_response: Optional[Callable[[str], Any]] = None,
    ):
        """
        Initialize VoiceSession.
        
        Args:
            config: Configuration instance
            session_id: Optional session ID (generated if not provided)
            on_audio_output: Callback for outgoing audio
            on_transcript: Callback for user transcripts
            on_response: Callback for assistant responses
        """
        self.config = config or Config.from_env()
        self.session_id = session_id or str(uuid.uuid4())
        self.logger = get_logger("session")
        
        # Callbacks
        self._on_audio_output = on_audio_output
        self._on_transcript = on_transcript
        self._on_response = on_response
        
        # State
        self._state = SessionState.IDLE
        self._turn_number = 0
        self._start_time: Optional[datetime] = None
        self._events: list[Event] = []
        
        # Agents
        self._audio_agent = AudioAgent(
            config=self.config.audio,
            session_id=self.session_id
        )
        self._asr_agent = ASRAgent(
            config=self.config.asr,
            session_id=self.session_id
        )
        self._reasoning_agent = ReasoningAgent(
            config=self.config.llm,
            session_id=self.session_id
        )
        self._tts_agent = TTSAgent(
            config=self.config.tts,
            session_id=self.session_id
        )
        
        # Processing queues
        self._audio_queue: asyncio.Queue[AudioFrameEvent] = asyncio.Queue()
        self._should_stop = False
        
        # Tasks
        self._processing_task: Optional[asyncio.Task] = None
    
    @property
    def state(self) -> SessionState:
        """Get current session state."""
        return self._state
    
    @property
    def turn_number(self) -> int:
        """Get current turn number."""
        return self._turn_number
    
    @property
    def events(self) -> list[Event]:
        """Get recorded events for the session."""
        return self._events.copy()
    
    def _log_context(self) -> LogContext:
        """Get logging context for session."""
        return LogContext(session_id=self.session_id)
    
    def _transition_to(self, new_state: SessionState) -> None:
        """
        Transition to a new state.
        
        Args:
            new_state: New session state
        """
        old_state = self._state
        self._state = new_state
        with self._log_context():
            self.logger.info(f"State: {old_state.value} → {new_state.value}")
    
    def _record_event(self, event: Event) -> None:
        """Record event for observability."""
        event.session_id = self.session_id
        self._events.append(event)
    
    async def start(self) -> None:
        """
        Start the voice session.
        
        Initializes all agents and begins the processing loop.
        """
        with self._log_context():
            self.logger.info("Session starting")
            
            self._start_time = datetime.utcnow()
            self._should_stop = False
            
            # Start all agents
            await self._audio_agent.start()
            await self._asr_agent.start()
            await self._reasoning_agent.start()
            await self._tts_agent.start()
            
            # Record session start
            self._record_event(SessionEvent(
                event_type=EventType.SESSION_START,
                session_id=self.session_id,
                metadata={
                    "transport_mode": self.config.transport_mode.value,
                    "started_at": self._start_time.isoformat()
                }
            ))
            
            # Transition to listening
            self._transition_to(SessionState.LISTENING)
            
            # Start processing loop
            self._processing_task = asyncio.create_task(
                self._processing_loop()
            )
    
    async def stop(self) -> None:
        """Stop the voice session."""
        with self._log_context():
            self.logger.info("Session stopping")
            
            self._should_stop = True
            
            # Cancel processing task
            if self._processing_task:
                self._processing_task.cancel()
                try:
                    await self._processing_task
                except asyncio.CancelledError:
                    pass
            
            # Stop all agents
            await self._audio_agent.stop()
            await self._asr_agent.stop()
            await self._reasoning_agent.stop()
            await self._tts_agent.stop()
            
            # Record session end
            self._record_event(SessionEvent(
                event_type=EventType.SESSION_END,
                session_id=self.session_id,
                metadata={
                    "ended_at": datetime.utcnow().isoformat(),
                    "total_turns": self._turn_number
                }
            ))
            
            self._transition_to(SessionState.ENDED)
    
    async def push_audio(self, audio_data: bytes) -> None:
        """
        Push audio data into the session.
        
        Called by transport layer when audio is received.
        
        Args:
            audio_data: Raw PCM audio bytes (16kHz, 16-bit mono)
        """
        if self._should_stop:
            return
        
        event = AudioFrameEvent(
            session_id=self.session_id,
            audio_data=audio_data,
            duration_ms=len(audio_data) / (16000 * 2) * 1000
        )
        
        await self._audio_queue.put(event)
    
    async def _processing_loop(self) -> None:
        """
        Main processing loop.
        
        Continuously processes audio from the queue through
        the deterministic pipeline.
        """
        with self._log_context():
            while not self._should_stop:
                try:
                    # Wait for audio with timeout
                    try:
                        event = await asyncio.wait_for(
                            self._audio_queue.get(),
                            timeout=0.1
                        )
                    except asyncio.TimeoutError:
                        continue
                    
                    # Process through pipeline based on state
                    await self._process_audio_event(event)
                    
                except asyncio.CancelledError:
                    break
                except Exception as e:
                    self.logger.error(f"Processing error: {e}")
    
    async def _process_audio_event(self, event: AudioFrameEvent) -> None:
        """
        Process an audio event through the pipeline.
        
        Args:
            event: Audio frame event to process
        """
        # Step 1: Audio Agent - normalize and detect VAD
        async for audio_event in self._audio_agent.process(event):
            self._record_event(audio_event)
            
            if isinstance(audio_event, InterruptEvent):
                await self._handle_interrupt(audio_event)
            
            elif isinstance(audio_event, AudioNormalizedEvent):
                # Step 2: ASR Agent - transcribe
                async for asr_event in self._asr_agent.process(audio_event):
                    self._record_event(asr_event)
                    
                    if isinstance(asr_event, TranscriptFinalEvent):
                        if asr_event.text.strip():
                            await self._handle_transcript(asr_event)
            
            elif isinstance(audio_event, SilenceDetectedEvent):
                # Pass silence to ASR for transcript finalization
                async for asr_event in self._asr_agent.process(audio_event):
                    self._record_event(asr_event)
                    
                    if isinstance(asr_event, TranscriptFinalEvent):
                        if asr_event.text.strip():
                            await self._handle_transcript(asr_event)
    
    async def _handle_transcript(self, event: TranscriptFinalEvent) -> None:
        """
        Handle completed transcript - process through reasoning and TTS.
        
        Args:
            event: Transcript event with user speech text
        """
        with self._log_context():
            self._turn_number += 1
            
            # Record turn start
            self._record_event(TurnEvent(
                event_type=EventType.TURN_START,
                session_id=self.session_id,
                turn_number=self._turn_number
            ))
            
            # Callback for transcript
            if self._on_transcript:
                self._on_transcript(event.text)
            
            self.logger.info(f"Turn {self._turn_number}: {event.text[:50]}...")
            
            # Transition to processing
            self._transition_to(SessionState.PROCESSING)
            
            # Step 3: Reasoning Agent - generate response
            response_text = ""
            async for reasoning_event in self._reasoning_agent.process(event):
                self._record_event(reasoning_event)
                
                if isinstance(reasoning_event, ResponseTextEvent):
                    response_text = reasoning_event.text
                    
                    # Callback for response
                    if self._on_response:
                        self._on_response(response_text)
            
            if not response_text:
                self._transition_to(SessionState.LISTENING)
                return
            
            # Transition to speaking
            self._transition_to(SessionState.SPEAKING)
            self._audio_agent.set_tts_playing(True)
            
            # Step 4: TTS Agent - synthesize speech
            response_event = ResponseTextEvent(
                session_id=self.session_id,
                text=response_text
            )
            
            async for tts_event in self._tts_agent.process(response_event):
                self._record_event(tts_event)
                
                # Check for interrupt during TTS
                if self._state == SessionState.INTERRUPTED:
                    await self._tts_agent.stop_synthesis()
                    break
                
                if isinstance(tts_event, TTSAudioEvent):
                    # Send audio to output
                    if self._on_audio_output:
                        self._on_audio_output(tts_event.audio_data)
                
                elif isinstance(tts_event, TTSCompleteEvent):
                    pass  # TTS finished
            
            # Done speaking
            self._audio_agent.set_tts_playing(False)
            
            # Record turn end
            self._record_event(TurnEvent(
                event_type=EventType.TURN_END,
                session_id=self.session_id,
                turn_number=self._turn_number
            ))
            
            # Return to listening (if not interrupted)
            if self._state == SessionState.SPEAKING:
                self._transition_to(SessionState.LISTENING)
    
    async def _handle_interrupt(self, event: InterruptEvent) -> None:
        """
        Handle barge-in interrupt.
        
        Stops TTS and returns to listening state.
        
        Args:
            event: Interrupt event
        """
        with self._log_context():
            if self._state == SessionState.SPEAKING:
                self.logger.info("Interrupt: stopping TTS")
                self._transition_to(SessionState.INTERRUPTED)
                
                # Stop TTS
                await self._tts_agent.stop_synthesis()
                self._audio_agent.set_tts_playing(False)
                
                # Reset ASR for new input
                self._asr_agent.reset()
                
                # Return to listening
                self._transition_to(SessionState.LISTENING)
    
    # ==================== Direct API for local mode ====================
    
    async def process_audio_file(self, audio_data: bytes) -> str:
        """
        Process complete audio file (local mode).
        
        Runs the full pipeline synchronously on recorded audio.
        
        Args:
            audio_data: Complete audio file (PCM 16kHz)
            
        Returns:
            Assistant response text
        """
        with self._log_context():
            await self.start()
            
            # Feed audio in chunks (20ms = 640 bytes at 16kHz, 16-bit)
            chunk_size = 640
            for i in range(0, len(audio_data), chunk_size):
                chunk = audio_data[i:i + chunk_size]
                if len(chunk) == chunk_size:  # Only full frames
                    await self.push_audio(chunk)
            
            # Add silence to trigger end of speech
            silence = b'\x00\x00' * chunk_size
            for _ in range(50):  # 1 second of silence
                await self.push_audio(silence)
            
            # Wait for processing
            await asyncio.sleep(0.5)
            
            await self.stop()
            
            # Find the response in events
            for event in reversed(self._events):
                if isinstance(event, ResponseTextEvent):
                    return event.text
            
            return ""
    
    async def text_to_response(self, user_text: str) -> tuple[str, list[bytes]]:
        """
        Process text input directly (skip ASR).
        
        Useful for testing or text-based fallback.
        
        Args:
            user_text: User input text
            
        Returns:
            Tuple of (response text, audio chunks)
        """
        with self._log_context():
            self._turn_number += 1
            
            # Create transcript event
            transcript_event = TranscriptFinalEvent(
                session_id=self.session_id,
                text=user_text,
                confidence=1.0
            )
            self._record_event(transcript_event)
            
            # Process through reasoning
            response_text = ""
            async for event in self._reasoning_agent.process(transcript_event):
                self._record_event(event)
                if isinstance(event, ResponseTextEvent):
                    response_text = event.text
            
            if not response_text:
                return "", []
            
            # Synthesize audio
            audio_chunks = []
            response_event = ResponseTextEvent(
                session_id=self.session_id,
                text=response_text
            )
            
            async for event in self._tts_agent.process(response_event):
                self._record_event(event)
                if isinstance(event, TTSAudioEvent):
                    audio_chunks.append(event.audio_data)
            
            return response_text, audio_chunks
