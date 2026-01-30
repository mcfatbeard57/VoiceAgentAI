# 📄 PRD — Open-Source Deterministic Voice Agent (Python)

## 1. Overview

### Problem
Real-time voice agents are difficult to debug, fragile in production, and often tightly coupled to proprietary frameworks. Many existing solutions sacrifice **observability and determinism** in favor of abstraction-heavy “agent magic”.

### Goal
Build a **minimal, open-source, deterministic voice agent** in Python that supports:
- Real-time phone calls via Twilio
- Low-latency audio routing via LiveKit
- Strong observability and debugging
- Deterministic, role-based agents
- Local-first development and replay

This system is intended as a **foundational voice infrastructure**, not a chatbot demo.

---

## 2. Non-Goals (Explicit)

To keep scope tight, **v1 will NOT include**:
- Autonomous or planning agents
- RAG or vector databases
- Tool selection by the LLM
- Emotion detection or sentiment analysis
- Voice cloning
- Multi-language support
- UI or dashboards

These features may be layered later.

---

## 3. Architecture Summary

### High-Level Flow

Caller (PSTN)
→ Twilio Media Stream
→ LiveKit Room
→ Python Voice Session
→ Deterministic Agents
→ LiveKit Audio Track
→ Twilio → Caller


### Core Design Principle
> All intelligence is explicit. No hidden control flow.

---

## 4. Deterministic Agent Model

Agents are **not autonomous**.  
They do not plan, choose tools, or loop.

They are **pure, role-scoped processors**.

### Agent Set (v1)

| Agent | Responsibility |
|-----|----------------|
| AudioAgent | Audio I/O, buffering, interruptions |
| ASRAgent | Speech → text (streaming) |
| ReasoningAgent | Turn logic + LLM call |
| TTSAgent | Text → speech (streaming) |

### Orchestration Rules
- Agents never call each other directly
- Only `VoiceSession` orchestrates execution
- No global mutable state
- All transitions are explicit

---

## 5. Agent Interfaces (Conceptual)

### AudioAgent
**Inputs**
- Audio frames (PCM)

**Outputs**
- Normalized audio frames
- Interrupt (barge-in) events

---

### ASRAgent
**Inputs**
- Audio frames

**Outputs**
- Partial transcripts
- Final transcript with confidence score

---

### ReasoningAgent
**Inputs**
- Transcript
- Conversation state

**Outputs**
- Response text
- Optional clarification flag

---

### TTSAgent
**Inputs**
- Text

**Outputs**
- Streaming audio frames

---

## 6. VoiceSession (Orchestrator)

### Responsibilities
- Session lifecycle management
- Agent coordination
- Interrupt handling
- Timeout enforcement
- Quality control hooks
- Logging and tracing

### Deterministic Turn Logic (v1)

Audio → ASR → Reasoning → TTS → Audio


No branching unless explicitly coded.

---

## 7. Quality Control (QC)

Quality Control is **observational only** — it never blocks execution.

### QC Modules

| Module | Metrics |
|------|---------|
| Audio QC | RMS volume, silence %, clipping |
| ASR QC | Confidence, repetition detection |
| LLM QC | Latency, token count |
| TTS QC | Duration mismatch, underruns |

### Output
- Structured JSON events
- Session-level aggregation

---

## 8. Debugging & Observability

### Per-Session Artifacts

session_id/
├── audio_in.wav
├── audio_out.wav
├── transcript.json
├── llm_requests.json
├── llm_responses.json
├── qc_events.json
└── metrics.json


### Replay Mode (Required)
- Re-run pipeline from recorded audio
- Disable Twilio and LiveKit
- Swap ASR / LLM / TTS implementations during replay

---

## 9. Transport Layer (Pluggable)

### Supported in v1
- Twilio Media Streams
- LiveKit WebRTC
- Local WAV / microphone (development mode)

### Design Rule
Transport implementations live **outside core logic**.

---

## 10. Configuration

- Single `config.py`
- Environment-variable driven
- No secrets in code
- Open-source–friendly defaults

---

## 11. Open-Source Requirements

### Must Have
- MIT or Apache 2.0 license
- Local demo without Twilio
- Clear README
- Minimal dependencies
- Type hints
- Structured logging

### Nice to Have (v1.1)
- Dockerfile
- GitHub Actions CI
- Example plugins

---

## 12. Success Criteria (v1)

The system is considered **v1-complete** if:

- ✅ Inbound phone calls work end-to-end
- ✅ Deterministic agent flow is enforced
- ✅ Sessions are fully replayable
- ✅ QC metrics are captured
- ✅ Local mode runs without Twilio or LiveKit
- ✅ The system is easy to understand and extend

---