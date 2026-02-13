# Claude Code Instructions

Read `agents.md` in this directory for full instructions on developing Reachy Mini applications.

---

## Reachy Mini AI Assistant ("Клавдия") — Architecture & Pipeline

The AI assistant lives in `src/reachy_mini_ai/`. It extends the base `ReachyMiniApp` and runs as a state machine on the robot.

### State Machine

```
IDLE ──(wake word)──> LISTENING ──(silence)──> PROCESSING ──> IDLE
                         ^                         │
                         └────(user interrupts)────┘
```

Five states: `IDLE`, `LISTENING`, `PROCESSING`, `SPEAKING` (embedded in PROCESSING), `GREETING_NEW_PERSON`.

### Audio Pipeline (end-to-end)

1. **IDLE** — microphone audio is fed to Vosk wake word detector (`wake_word.py`). Detects "клавдия", "робот", "ричи". Idle head movements run every 6s.
2. **LISTENING** — raw audio chunks collected. Silence detection via RMS energy (`vad_energy_threshold`). Transitions to PROCESSING after 1.5s silence or 30s max.
3. **PROCESSING** — the main pipeline:
   - Voice recognition (Resemblyzer) identifies speaker from audio
   - Face recognition (face_recognition lib) identifies visible face from camera
   - `PersonManager` combines face + voice → person identity + loaded facts
   - Context built: person info, facts, interrupted transcript (if any), background research results
   - Audio sent to **GPT-4o-audio-preview** via OpenRouter (`audio_chat.py`) — streaming
   - Audio chunks (PCM16 24kHz) arrive via queue, resampled to 16kHz, played immediately
   - After stream: transcript sent to **background brain** (GPT-4o-mini) for autonomous tool calling
   - **Emotion engine** (GPT-4o-mini) picks robot expressions based on conversation
4. **SPEAKING** (inside PROCESSING) — streaming playback with interruption detection. After 1s of playback, microphone is checked for user speech. If interrupted:
   - Playback stops immediately, output buffer cleared
   - Interrupted transcript saved as context for next turn
   - State goes directly to LISTENING (no wake word needed)
   - Emotion engine tracks interruption frequency (annoyed → angry → furious)

### Parallel Processing

Three things run in parallel, never blocking the audio dialogue:

| Thread | What it does |
|--------|-------------|
| **Main loop** | State machine, audio I/O, face recognition |
| **Brain executor** (ThreadPoolExecutor, 2 workers) | GPT-4o-mini autonomous tool calling (memory writes, deep research) |
| **Emotion engine** (ThreadPoolExecutor, 1 worker) | GPT-4o-mini picks robot emotions/gestures |

### Key Modules

| Module | Purpose |
|--------|---------|
| `app.py` | Main orchestrator, state machine, streaming playback |
| `config.py` | Dataclass config from env vars (API keys, thresholds, prompts) |
| `audio_chat.py` | GPT-4o-audio-preview streaming (audio in → audio+text out) |
| `llm_brain.py` | GPT-4o-mini with tool/function calling via OpenRouter |
| `wake_word.py` | Vosk Russian wake word detection |
| `interruption.py` | RMS energy VAD during playback |
| `emotion_engine.py` | Background emotion picker + interruption anger escalation |
| `memory.py` | SQLite fact store (remember/recall facts) |
| `person_manager.py` | Unified person ID (face + voice → name + facts) |
| `face_recognition_mod.py` | face_recognition lib, 128-dim encodings, HOG |
| `voice_recognition_mod.py` | Resemblyzer 256-dim speaker embeddings |
| `expressions.py` | RecordedMoves wrapper (emotions, nod, shake, wiggle, idle) |
| `tools/deep_research.py` | Tavily search (sync + background) |
| `tools/robot_control.py` | Queue-based robot actions |
| `tools/memory_tools.py` | LLM ↔ MemoryStore bridge |
| `skills/` | MCP-like plugin system (Notion, web browse) |
| `background_jobs.py` | ThreadPoolExecutor job manager |

### Environment Variables

| Variable | Required | Description |
|----------|----------|-------------|
| `OPENROUTER_API_KEY` | **yes** | OpenRouter API key (routes to GPT-4o, GPT-4o-mini) |
| `TAVILY_API_KEY` | no | Tavily for deep research |
| `NOTION_API_KEY` | no | Notion skill |
| `VOSK_MODEL_PATH` | no | Path to Vosk Russian model (default: `~/.cache/vosk/vosk-model-small-ru-0.22`) |
| `AI_ASSISTANT_DB` | no | SQLite DB path (default: `~/.reachy_mini_ai/brain.db`) |

### Models Used (via OpenRouter)

- **Audio**: `openai/gpt-audio-mini` — voice in/out, main conversation
- **Brain**: `openai/gpt-4o-mini` — autonomous tool calling (memory, research)
- **Emotion**: `openai/gpt-4o-mini` — picks robot expressions from conversation

### Interruption Context

When the user interrupts, the transcript of what the robot was saying is saved and passed as context to the next GPT call:
> "Тебя только что перебили. Ты говорила: '...' Не продолжай старую речь. Начни заново."

This ensures the robot acknowledges the interruption without repeating itself.
