"""
Tests for VoiceSession orchestrator.
"""

import pytest
import asyncio

from voice_agent.orchestrator import VoiceSession, SessionState
from voice_agent.config import Config


class TestVoiceSession:
    """Tests for VoiceSession."""
    
    @pytest.fixture
    def session(self):
        config = Config.from_env()
        return VoiceSession(config=config, session_id="test-session")
    
    def test_initial_state(self, session):
        """Test initial session state."""
        assert session.state == SessionState.IDLE
        assert session.turn_number == 0
        assert session.session_id == "test-session"
    
    @pytest.mark.asyncio
    async def test_start_stop(self, session):
        """Test session start and stop."""
        await session.start()
        
        assert session.state == SessionState.LISTENING
        
        await session.stop()
        
        assert session.state == SessionState.ENDED
    
    @pytest.mark.asyncio
    async def test_text_to_response(self, session):
        """Test text-only mode (skip ASR)."""
        response, audio = await session.text_to_response("Hello!")
        
        assert isinstance(response, str)
        assert len(response) > 0
        assert session.turn_number == 1
    
    @pytest.mark.asyncio
    async def test_multiple_turns(self, session):
        """Test multiple conversation turns."""
        await session.text_to_response("Hello")
        await session.text_to_response("How are you?")
        await session.text_to_response("Goodbye")
        
        assert session.turn_number == 3
    
    def test_events_recorded(self, session):
        """Test that events are recorded."""
        assert len(session.events) == 0
        
        asyncio.run(session.text_to_response("Test"))
        
        assert len(session.events) > 0


class TestSessionState:
    """Tests for SessionState enum."""
    
    def test_state_values(self):
        """Test state enum values."""
        assert SessionState.IDLE.value == "idle"
        assert SessionState.LISTENING.value == "listening"
        assert SessionState.PROCESSING.value == "processing"
        assert SessionState.SPEAKING.value == "speaking"
        assert SessionState.INTERRUPTED.value == "interrupted"
        assert SessionState.ENDED.value == "ended"
