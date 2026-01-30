"""
Reasoning Agent - Turn logic and LLM call using Ollama.

Responsibilities:
- Receive final transcript
- Maintain conversation history
- Call Ollama LLM with system prompt + history
- Return response text
"""

import asyncio
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Optional

from voice_agent.agents.base import BaseAgent
from voice_agent.config import LLMConfig
from voice_agent.events import (
    Event, EventType,
    TranscriptFinalEvent,
    ResponseTextEvent, ResponseStreamingEvent
)
from voice_agent.logging_utils import log_with_data
import logging

# Ollama import
try:
    import ollama
    HAS_OLLAMA = True
except ImportError:
    HAS_OLLAMA = False


@dataclass
class Message:
    """Conversation message."""
    role: str  # 'system', 'user', 'assistant'
    content: str
    
    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


@dataclass
class ConversationState:
    """Maintains conversation history."""
    system_prompt: str
    messages: list[Message] = field(default_factory=list)
    max_messages: int = 20  # Keep last N messages to manage context
    
    def add_user_message(self, content: str) -> None:
        """Add user message to history."""
        self.messages.append(Message(role="user", content=content))
        self._trim_history()
    
    def add_assistant_message(self, content: str) -> None:
        """Add assistant message to history."""
        self.messages.append(Message(role="assistant", content=content))
        self._trim_history()
    
    def _trim_history(self) -> None:
        """Keep only the most recent messages."""
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]
    
    def get_messages_for_api(self) -> list[dict[str, str]]:
        """Get messages formatted for API call."""
        result = [{"role": "system", "content": self.system_prompt}]
        result.extend(m.to_dict() for m in self.messages)
        return result
    
    def clear(self) -> None:
        """Clear conversation history."""
        self.messages.clear()


class ReasoningAgent(BaseAgent):
    """
    Reasoning agent for turn logic and LLM interaction.
    
    Maintains conversation state and generates responses
    using Ollama (local LLM).
    
    This agent is deterministic - it does not:
    - Choose tools autonomously
    - Plan or loop
    - Make decisions about conversation flow
    """
    
    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        session_id: Optional[str] = None
    ):
        """
        Initialize ReasoningAgent.
        
        Args:
            config: LLM configuration
            session_id: Session ID for logging
        """
        super().__init__(session_id)
        self.config = config or LLMConfig()
        
        # Ollama client
        self._client = None
        if HAS_OLLAMA:
            self._client = ollama.AsyncClient(host=self.config.ollama_host)
        
        # Conversation state
        self._state = ConversationState(system_prompt=self.config.system_prompt)
        
        # Metrics
        self._last_latency_ms = 0.0
        self._last_tokens_used = 0
    
    @property
    def name(self) -> str:
        return "ReasoningAgent"
    
    def reset(self) -> None:
        """Reset for new conversation (clears history)."""
        self._state.clear()
        self._last_latency_ms = 0.0
        self._last_tokens_used = 0
    
    def reset_turn(self) -> None:
        """Reset for new turn (keeps history)."""
        # Nothing to reset per-turn, history is maintained
        pass
    
    @property
    def conversation_state(self) -> ConversationState:
        """Access conversation state."""
        return self._state
    
    async def process(self, event: Event) -> AsyncIterator[Event]:
        """
        Process transcript and generate response.
        
        Args:
            event: TranscriptFinalEvent with user input
            
        Yields:
            ResponseStreamingEvent chunks during generation
            ResponseTextEvent with complete response
        """
        if event.event_type != EventType.TRANSCRIPT_FINAL:
            return
        
        assert isinstance(event, TranscriptFinalEvent)
        
        with self.log_context():
            user_text = event.text.strip()
            
            if not user_text:
                self.logger.debug("Empty transcript, skipping LLM call")
                return
            
            # Add user message to history
            self._state.add_user_message(user_text)
            
            self.logger.info(f"Processing: {user_text[:50]}...")
            
            # Generate response
            start_time = time.time()
            
            full_response = ""
            async for chunk in self._generate_response():
                full_response += chunk
                yield ResponseStreamingEvent(
                    session_id=self.session_id,
                    text_chunk=chunk,
                    is_final=False
                )
            
            # Calculate metrics
            latency_ms = (time.time() - start_time) * 1000
            self._last_latency_ms = latency_ms
            
            # Add assistant response to history
            self._state.add_assistant_message(full_response)
            
            log_with_data(
                self.logger, logging.INFO,
                f"Response: {full_response[:50]}...",
                latency_ms=latency_ms,
                tokens=self._last_tokens_used,
                response_length=len(full_response)
            )
            
            # Emit final response
            yield ResponseTextEvent(
                session_id=self.session_id,
                text=full_response,
                tokens_used=self._last_tokens_used,
                latency_ms=latency_ms
            )
    
    async def _generate_response(self) -> AsyncIterator[str]:
        """
        Generate LLM response with streaming using Ollama.
        
        Yields:
            Text chunks as they're generated
        """
        if self._client is None:
            self.logger.warning("Ollama client not configured, using mock response")
            yield self._mock_response()
            return
        
        messages = self._state.get_messages_for_api()
        
        try:
            # Stream response from Ollama
            stream = await self._client.chat(
                model=self.config.model,
                messages=messages,
                stream=True,
                options={
                    "num_predict": self.config.max_tokens,
                    "temperature": self.config.temperature,
                }
            )
            
            token_count = 0
            async for chunk in stream:
                if chunk.get("message", {}).get("content"):
                    content = chunk["message"]["content"]
                    token_count += 1  # Approximate
                    yield content
            
            self._last_tokens_used = token_count
            
        except Exception as e:
            self.logger.error(f"Ollama error: {e}")
            yield f"I'm sorry, I encountered an error: {str(e)}"
    
    def _mock_response(self) -> str:
        """Generate mock response for testing without Ollama."""
        last_message = self._state.messages[-1].content if self._state.messages else ""
        
        if "hello" in last_message.lower():
            return "Hello! How can I help you today?"
        elif "bye" in last_message.lower():
            return "Goodbye! Have a great day!"
        elif "?" in last_message:
            return "That's a great question. Let me think about that... I would need more context to give you a complete answer."
        else:
            return "I understand. Is there anything specific you'd like me to help you with?"
    
    async def generate_response(self, user_text: str) -> ResponseTextEvent:
        """
        Generate response directly (for replay mode).
        
        Args:
            user_text: User input text
            
        Returns:
            ResponseTextEvent with generated response
        """
        self._state.add_user_message(user_text)
        
        start_time = time.time()
        full_response = ""
        
        async for chunk in self._generate_response():
            full_response += chunk
        
        latency_ms = (time.time() - start_time) * 1000
        self._state.add_assistant_message(full_response)
        
        return ResponseTextEvent(
            session_id=self.session_id,
            text=full_response,
            tokens_used=self._last_tokens_used,
            latency_ms=latency_ms
        )
