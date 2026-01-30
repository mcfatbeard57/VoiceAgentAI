"""
Session Replayer - replay recorded sessions for debugging.

Supports:
- Re-running pipeline from recorded audio
- Swapping ASR/LLM/TTS implementations
- Comparing outputs across runs
"""

import asyncio
import json
import wave
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from voice_agent.config import Config
from voice_agent.orchestrator.voice_session import VoiceSession
from voice_agent.logging_utils import get_logger


class SessionReplayer:
    """
    Replays recorded sessions for debugging and testing.
    
    Can re-run the pipeline with different configurations
    to compare results.
    """
    
    def __init__(
        self,
        session_dir: Path,
        config: Optional[Config] = None
    ):
        """
        Initialize session replayer.
        
        Args:
            session_dir: Path to recorded session directory
            config: Optional config override (for testing different settings)
        """
        self.session_dir = Path(session_dir)
        self.config = config or Config.from_env()
        self.logger = get_logger("replayer")
        
        # Loaded data
        self._audio_in: Optional[bytes] = None
        self._original_transcripts: list[dict] = []
        self._original_responses: list[dict] = []
        self._original_metrics: dict[str, Any] = {}
        
        # Replay results
        self._replay_transcripts: list[str] = []
        self._replay_responses: list[str] = []
    
    def load(self) -> None:
        """Load session data from disk."""
        self.logger.info(f"Loading session from: {self.session_dir}")
        
        # Load audio
        audio_path = self.session_dir / "audio_in.wav"
        if audio_path.exists():
            with wave.open(str(audio_path), 'rb') as wf:
                self._audio_in = wf.readframes(wf.getnframes())
            self.logger.info(f"Loaded {len(self._audio_in)} bytes of audio")
        
        # Load transcripts
        transcript_path = self.session_dir / "transcript.json"
        if transcript_path.exists():
            with open(transcript_path) as f:
                self._original_transcripts = json.load(f)
        
        # Load responses
        responses_path = self.session_dir / "llm_responses.json"
        if responses_path.exists():
            with open(responses_path) as f:
                self._original_responses = json.load(f)
        
        # Load metrics
        metrics_path = self.session_dir / "metrics.json"
        if metrics_path.exists():
            with open(metrics_path) as f:
                self._original_metrics = json.load(f)
    
    async def replay(self) -> dict[str, Any]:
        """
        Replay the session through the pipeline.
        
        Returns:
            Comparison results between original and replay
        """
        if self._audio_in is None:
            self.load()
        
        if self._audio_in is None:
            raise ValueError("No audio data to replay")
        
        self.logger.info("Starting replay...")
        
        # Create fresh session
        session = VoiceSession(
            config=self.config,
            session_id=f"replay-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}",
            on_transcript=lambda t: self._replay_transcripts.append(t),
            on_response=lambda r: self._replay_responses.append(r),
        )
        
        # Process audio through session
        response = await session.process_audio_file(self._audio_in)
        
        # Compare results
        return self._compare_results()
    
    async def replay_text_only(self) -> dict[str, Any]:
        """
        Replay using original transcripts (skip ASR).
        
        Useful for testing LLM/TTS changes without ASR variation.
        
        Returns:
            Comparison results
        """
        if not self._original_transcripts:
            self.load()
        
        self.logger.info("Starting text-only replay...")
        
        # Create session
        session = VoiceSession(
            config=self.config,
            session_id=f"replay-text-{datetime.utcnow().strftime('%Y%m%d-%H%M%S')}",
        )
        
        # Process each transcript
        for transcript in self._original_transcripts:
            text = transcript.get("text", "")
            if text:
                response, audio = await session.text_to_response(text)
                self._replay_responses.append(response)
        
        return self._compare_results()
    
    def _compare_results(self) -> dict[str, Any]:
        """Compare original and replay results."""
        comparison = {
            "session_id": self._original_metrics.get("session_id"),
            "replayed_at": datetime.utcnow().isoformat() + "Z",
            "original_turns": len(self._original_transcripts),
            "replay_turns": len(self._replay_transcripts) or len(self._replay_responses),
            "transcript_comparison": [],
            "response_comparison": [],
        }
        
        # Compare transcripts
        for i, orig in enumerate(self._original_transcripts):
            replay_text = self._replay_transcripts[i] if i < len(self._replay_transcripts) else None
            comparison["transcript_comparison"].append({
                "turn": i + 1,
                "original": orig.get("text"),
                "replay": replay_text,
                "match": orig.get("text") == replay_text if replay_text else None
            })
        
        # Compare responses
        for i, orig in enumerate(self._original_responses):
            replay_text = self._replay_responses[i] if i < len(self._replay_responses) else None
            comparison["response_comparison"].append({
                "turn": i + 1,
                "original": orig.get("text"),
                "replay": replay_text,
                "match": orig.get("text") == replay_text if replay_text else None
            })
        
        return comparison
    
    def get_original_transcripts(self) -> list[str]:
        """Get list of original transcript texts."""
        return [t.get("text", "") for t in self._original_transcripts]
    
    def get_original_responses(self) -> list[str]:
        """Get list of original response texts."""
        return [r.get("text", "") for r in self._original_responses]


async def replay_session(session_path: str) -> dict[str, Any]:
    """
    Convenience function to replay a session.
    
    Args:
        session_path: Path to session directory
        
    Returns:
        Comparison results
    """
    replayer = SessionReplayer(Path(session_path))
    return await replayer.replay()


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python -m voice_agent.observability.replayer <session_path>")
        sys.exit(1)
    
    session_path = sys.argv[1]
    results = asyncio.run(replay_session(session_path))
    print(json.dumps(results, indent=2))
