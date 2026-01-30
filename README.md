# 🎙️ Voice Agent

**Open-source, deterministic voice agent for real-time phone calls.**

A minimal Python framework for building voice AI applications with:
- 📞 Real-time phone calls via Twilio
- 🔊 Low-latency audio routing via LiveKit
- 🔍 Strong observability and debugging
- 🎯 Deterministic, role-based agents
- 💻 Local-first development and replay

---

## ✨ Features

- **Deterministic Agents** - Pure, role-scoped processors that don't autonomously plan or loop
- **Full Pipeline** - Audio → ASR → Reasoning → TTS → Audio
- **Pluggable Transports** - Local files, Twilio, LiveKit
- **Complete Observability** - Session recording, replay, QC metrics
- **Local Development** - Run and test without external services

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/voice-agent.git
cd voice-agent

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -e .

# For local audio (microphone/speakers)
pip install -e ".[local]"

# For all features
pip install -e ".[all]"
```

### Prerequisites

**1. Install Ollama (for LLM):**
```bash
# macOS
brew install ollama

# Or download from https://ollama.ai

# Start Ollama and pull a model
ollama serve  # In a separate terminal
ollama pull llama3.2
```

**2. Create `.env` file:**
```bash
cp .env.example .env
# Edit .env with your settings
```

**Default configuration uses:**
- **LLM:** Ollama with llama3.2 (local)
- **ASR:** OpenAI Whisper (local)
- **TTS:** Mock (or configure ElevenLabs/OpenAI)

### Run the Demo

```bash
# Text mode (no audio required)
python examples/local_demo.py --text

# With a WAV file
python examples/local_demo.py --input your_recording.wav

# With microphone (requires PyAudio)
python examples/local_demo.py --microphone
```

---

## 📐 Architecture

### High-Level Flow

```
Caller (PSTN)
→ Twilio Media Stream
→ LiveKit Room
→ Python Voice Session
→ Deterministic Agents
→ LiveKit Audio Track
→ Twilio → Caller
```

### Core Design Principle

> **All intelligence is explicit. No hidden control flow.**

### Deterministic Agent Model

Agents are **not autonomous**. They don't plan, choose tools, or loop.
They are **pure, role-scoped processors**.

| Agent | Responsibility |
|-------|----------------|
| `AudioAgent` | Audio I/O, buffering, barge-in detection |
| `ASRAgent` | Speech → text (streaming) |
| `ReasoningAgent` | Turn logic + LLM call |
| `TTSAgent` | Text → speech (streaming) |

### Orchestration Rules

- Agents never call each other directly
- Only `VoiceSession` orchestrates execution
- No global mutable state
- All transitions are explicit

---

## 📁 Project Structure

```
voice_agent/
├── voice_agent/
│   ├── __init__.py
│   ├── config.py           # Environment-based configuration
│   ├── events.py           # Event definitions
│   ├── logging_utils.py    # Structured logging
│   ├── agents/
│   │   ├── base.py         # Agent interface
│   │   ├── audio_agent.py  # Audio processing & VAD
│   │   ├── asr_agent.py    # Speech recognition
│   │   ├── reasoning_agent.py  # LLM interaction
│   │   └── tts_agent.py    # Speech synthesis
│   ├── orchestrator/
│   │   └── voice_session.py  # Main orchestrator
│   ├── qc/
│   │   ├── audio_qc.py     # Audio quality metrics
│   │   ├── asr_qc.py       # ASR quality metrics
│   │   ├── llm_qc.py       # LLM quality metrics
│   │   ├── tts_qc.py       # TTS quality metrics
│   │   └── aggregator.py   # Combined QC
│   ├── transport/
│   │   ├── base.py         # Transport interface
│   │   ├── local_transport.py   # File/microphone
│   │   ├── twilio_transport.py  # Twilio streams
│   │   └── livekit_transport.py # LiveKit WebRTC
│   └── observability/
│       ├── recorder.py     # Session recording
│       └── replayer.py     # Session replay
├── examples/
│   └── local_demo.py       # Demo script
└── tests/
```

---

## 🔧 Configuration Reference

### LLM (Ollama)
| Variable | Description | Default |
|----------|-------------|---------|
| `OLLAMA_HOST` | Ollama server URL | `http://localhost:11434` |
| `LLM_MODEL` | Ollama model name | `llama3.2` |
| `LLM_MAX_TOKENS` | Max response tokens | `256` |
| `LLM_TEMPERATURE` | Response creativity | `0.7` |

### ASR (Local Whisper)
| Variable | Description | Default |
|----------|-------------|---------|
| `ASR_MODEL` | Whisper model size | `base` |
| `ASR_LANGUAGE` | Language code | `en` |
| `ASR_DEVICE` | Compute device | `cpu` |

### Other
| Variable | Description | Default |
|----------|-------------|---------|
| `TRANSPORT_MODE` | `local`, `twilio`, or `livekit` | `local` |
| `SESSION_STORAGE_PATH` | Path for session recordings | `./sessions` |
| `LOG_LEVEL` | Logging verbosity | `INFO` |

---

## 🔍 Observability

### Per-Session Artifacts

Each session produces:

```
sessions/<session_id>/
├── audio_in.wav          # Input audio
├── audio_out.wav         # Output audio
├── transcript.json       # Transcripts
├── llm_requests.json     # LLM requests
├── llm_responses.json    # LLM responses
├── qc_events.json        # Quality control events
└── metrics.json          # Session metrics
```

### Replay Mode

Re-run sessions for debugging:

```python
from voice_agent.observability import SessionReplayer

replayer = SessionReplayer("sessions/abc123")
results = await replayer.replay()
print(results)  # Compare original vs replay
```

---

## 🔌 Transport Modes

### Local (Development)

```python
from voice_agent.transport import LocalTransport

transport = LocalTransport(
    input_file="input.wav",
    output_file="output.wav"
)
```

### Twilio (Phone Calls)

```python
from voice_agent.transport import TwilioTransport

transport = TwilioTransport(
    host="0.0.0.0",
    port=8765
)
```

### LiveKit (WebRTC)

```python
from voice_agent.transport import LiveKitTransport

transport = LiveKitTransport(
    url="wss://your-livekit-server",
    token="your-access-token"
)
```

---

## 📊 Quality Control

QC modules are **observational only** - they never block execution.

| Module | Metrics |
|--------|---------|
| Audio QC | RMS volume, silence %, clipping |
| ASR QC | Confidence, repetition detection |
| LLM QC | Latency, token count, cost estimate |
| TTS QC | Duration mismatch, underruns |

---

## 🧪 Testing

```bash
# Run tests
pytest tests/ -v

# With coverage
pytest tests/ --cov=voice_agent

# Type checking
mypy voice_agent/

# Linting
ruff check voice_agent/
```

---

## 🗺️ Roadmap

### v1.0 (Current)
- ✅ Inbound phone calls end-to-end
- ✅ Deterministic agent flow
- ✅ Session replay
- ✅ QC metrics
- ✅ Local mode

### v1.1 (Planned)
- 📦 Docker support
- 🔄 GitHub Actions CI
- 📚 More examples & plugins

### Future
- 🔧 Tool calling (explicit, not autonomous)
- 🌍 Multi-language support
- 📊 Dashboard for monitoring

---

## 📜 License

MIT License - see [LICENSE](LICENSE) for details.

---

## 🤝 Contributing

Contributions welcome! Please read our contribution guidelines first.

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run tests and linting
5. Submit a pull request

---

## 💡 Philosophy

> "All intelligence is explicit. No hidden control flow."

This project prioritizes:
- **Observability** over abstraction
- **Determinism** over autonomy
- **Simplicity** over features
- **Local-first** development

Built for developers who need to debug, understand, and control their voice AI systems.
