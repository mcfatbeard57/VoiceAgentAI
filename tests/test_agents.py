"""
Tests for the voice agent agents.
"""

import pytest
import asyncio
from unittest.mock import AsyncMock, MagicMock

from voice_agent.agents import AudioAgent, ASRAgent, ReasoningAgent, TTSAgent
from voice_agent.events import (
    AudioFrameEvent, AudioNormalizedEvent,
    TranscriptFinalEvent, ResponseTextEvent,
    SilenceDetectedEvent, InterruptEvent
)
from voice_agent.config import AudioConfig, ASRConfig, LLMConfig, TTSConfig


class TestAudioAgent:
    """Tests for AudioAgent."""
    
    @pytest.fixture
    def agent(self):
        config = AudioConfig()
        return AudioAgent(config=config, session_id="test-session")
    
    @pytest.mark.asyncio
    async def test_process_audio_frame(self, agent):
        """Test processing an audio frame."""
        # Create a simple audio frame (silence)
        audio_data = b'\x00\x00' * 320  # 20ms at 16kHz
        event = AudioFrameEvent(audio_data=audio_data)
        
        events = []
        async for output in agent.process(event):
            events.append(output)
        
        assert len(events) >= 1
        assert isinstance(events[0], AudioNormalizedEvent)
    
    @pytest.mark.asyncio
    async def test_speech_detection(self, agent):
        """Test that speech triggers normalized event with is_speech=True."""
        # Create loud audio (will be detected as speech)
        import struct
        samples = [10000] * 320  # Loud samples
        audio_data = struct.pack(f"<{len(samples)}h", *samples)
        event = AudioFrameEvent(audio_data=audio_data)
        
        events = []
        async for output in agent.process(event):
            events.append(output)
        
        assert len(events) >= 1
        normalized = events[0]
        assert isinstance(normalized, AudioNormalizedEvent)
        assert normalized.rms_level > 0.1
    
    def test_reset(self, agent):
        """Test agent reset."""
        agent._is_speaking = True
        agent._silence_frames = 100
        
        agent.reset()
        
        assert not agent._is_speaking
        assert agent._silence_frames == 0


class TestASRAgent:
    """Tests for ASRAgent."""
    
    @pytest.fixture
    def agent(self):
        config = ASRConfig()
        return ASRAgent(config=config, session_id="test-session")
    
    @pytest.mark.asyncio
    async def test_accumulate_audio(self, agent):
        """Test audio accumulation during speech."""
        # Send audio with speech
        audio_event = AudioNormalizedEvent(
            audio_data=b'\x00\x00' * 320,
            is_speech=True,
            rms_level=0.5
        )
        
        events = []
        async for output in agent.process(audio_event):
            events.append(output)
        
        # Should accumulate without immediate output
        assert len(agent._audio_buffer) > 0
    
    @pytest.mark.asyncio
    async def test_transcribe_on_silence(self, agent):
        """Test transcription triggered on silence."""
        # First, accumulate some audio
        for _ in range(10):
            audio_event = AudioNormalizedEvent(
                audio_data=b'\x00\x00' * 320,
                is_speech=True,
                rms_level=0.5
            )
            async for _ in agent.process(audio_event):
                pass
        
        # Now send silence
        silence_event = SilenceDetectedEvent(silence_duration_ms=700)
        
        events = []
        async for output in agent.process(silence_event):
            events.append(output)
        
        # Should produce transcript (mock)
        assert len(events) >= 1
        assert isinstance(events[0], TranscriptFinalEvent)
    
    def test_reset(self, agent):
        """Test agent reset."""
        agent._audio_buffer = [b'data']
        agent._is_accumulating = True
        
        agent.reset()
        
        assert len(agent._audio_buffer) == 0
        assert not agent._is_accumulating


class TestReasoningAgent:
    """Tests for ReasoningAgent."""
    
    @pytest.fixture
    def agent(self):
        config = LLMConfig()
        return ReasoningAgent(config=config, session_id="test-session")
    
    @pytest.mark.asyncio
    async def test_process_transcript(self, agent):
        """Test processing a transcript."""
        transcript = TranscriptFinalEvent(
            text="Hello, how are you?",
            confidence=0.95
        )
        
        events = []
        async for output in agent.process(transcript):
            events.append(output)
        
        # Should produce response (mock)
        assert len(events) >= 1
        # Last event should be ResponseTextEvent
        assert any(isinstance(e, ResponseTextEvent) for e in events)
    
    @pytest.mark.asyncio
    async def test_empty_transcript_ignored(self, agent):
        """Test that empty transcripts are ignored."""
        transcript = TranscriptFinalEvent(text="", confidence=0.0)
        
        events = []
        async for output in agent.process(transcript):
            events.append(output)
        
        assert len(events) == 0
    
    def test_conversation_history(self, agent):
        """Test conversation history management."""
        agent._state.add_user_message("Hello")
        agent._state.add_assistant_message("Hi there!")
        
        messages = agent._state.get_messages_for_api()
        
        assert len(messages) == 3  # system + user + assistant
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"
        assert messages[2]["role"] == "assistant"
    
    def test_reset(self, agent):
        """Test agent reset."""
        agent._state.add_user_message("Hello")
        
        agent.reset()
        
        assert len(agent._state.messages) == 0


class TestTTSAgent:
    """Tests for TTSAgent."""
    
    @pytest.fixture
    def agent(self):
        config = TTSConfig()
        return TTSAgent(config=config, session_id="test-session")
    
    @pytest.mark.asyncio
    async def test_process_response(self, agent):
        """Test processing a response for TTS."""
        response = ResponseTextEvent(
            text="Hello, how can I help you today?",
            tokens_used=10,
            latency_ms=100
        )
        
        events = []
        async for output in agent.process(response):
            events.append(output)
        
        # Should produce TTS audio (mock)
        assert len(events) >= 1
    
    @pytest.mark.asyncio
    async def test_empty_text_ignored(self, agent):
        """Test that empty text is ignored."""
        response = ResponseTextEvent(text="", tokens_used=0, latency_ms=0)
        
        events = []
        async for output in agent.process(response):
            events.append(output)
        
        assert len(events) == 0
    
    def test_reset(self, agent):
        """Test agent reset."""
        agent._is_synthesizing = True
        agent._current_text = "test"
        
        agent.reset()
        
        assert not agent._is_synthesizing
        assert agent._current_text == ""
