# Reachy Mini 🤖

[![Ask on HuggingChat](https://img.shields.io/badge/Read_the-Documentation-yellow?logo=huggingface&logoColor=yellow)](https://huggingface.co/docs/reachy_mini/)
[![Discord](https://img.shields.io/badge/Discord-Join_the_Community-7289DA?logo=discord&logoColor=white)](https://discord.gg/Y7FgMqHsub)

**Reachy Mini is an open-source, expressive robot made for hackers and AI builders.**

🛒 [**Buy Reachy Mini**](https://www.hf.co/reachy-mini/)

[![Reachy Mini Hello](/docs/assets/reachy_mini_hello.gif)](https://www.pollen-robotics.com/reachy-mini/)

## ⚡️ Build and start your own robot

**Choose your platform to access the specific guide:**

| **🤖 Reachy Mini (Wireless)** | **🔌 Reachy Mini Lite** | **💻 Simulation** |
| :---: | :---: | :---: |
| The full autonomous experience.<br>Raspberry Pi 4 + Battery + WiFi. | The developer version.<br>USB connection to your computer. | No hardware required.<br>Prototype in MuJoCo. |
| 👉 [**Go to Wireless Guide**](https://huggingface.co/docs/reachy_mini/platforms/reachy_mini/get_started) | 👉 [**Go to Lite Guide**](https://huggingface.co/docs/reachy_mini/platforms/reachy_mini_lite/get_started) | 👉 [**Go to Simulation**](https://huggingface.co/docs/reachy_mini/platforms/simulation/get_started) |



> ⚡ **Pro tip:** Install [uv](https://docs.astral.sh/uv/getting-started/installation/) for 10-100x faster app installations (auto-detected, falls back to `pip`).

<br>

## 📱 Apps & Ecosystem

Reachy Mini comes with an app store powered by Hugging Face Spaces. You can install these apps directly from your robot's dashboard with one click!

* **🗣️ [Conversation App](https://huggingface.co/spaces/pollen-robotics/reachy_mini_conversation_app):** Talk naturally with Reachy Mini (powered by LLMs).
* **📻 [Radio](https://huggingface.co/spaces/pollen-robotics/reachy_mini_radio):** Listen to the radio with Reachy Mini!
* **👋 [Hand Tracker](https://huggingface.co/spaces/pollen-robotics/hand_tracker_v2):** The robot follows your hand movements in real-time.

👉 [**Browse all apps on Hugging Face**](https://hf.co/reachy-mini/#/apps)

<br>

## 🚀 Getting Started with Reachy Mini SDK

### User guides
* **[Installation](https://huggingface.co/docs/reachy_mini/SDK/installation)**: 5 minutes to set up your computer
* **[Quickstart Guide](https://huggingface.co/docs/reachy_mini/SDK/quickstart)**: Run your first behavior on Reachy Mini
* **[Python SDK](https://huggingface.co/docs/reachy_mini/SDK/python-sdk)**: Learn to move, see, speak, and hear.
* **[AI Integrations](https://huggingface.co/docs/reachy_mini/SDK/integration)**: Connect LLMs, build Apps, and publish to Hugging Face.
* **[Core Concepts](https://huggingface.co/docs/reachy_mini/SDK/core-concept)**: Architecture, coordinate systems, and safety limits.
* 🤗[**Share your app with the community**](https://huggingface.co/blog/pollen-robotics/make-and-publish-your-reachy-mini-apps)
* 📂 [**Browse the Examples Folder**](examples)

### 🤖 AI-Assisted Development

Using an AI coding agent (Claude Code, Codex, Copilot, etc.)? You can start building apps right away. Paste this prompt to your agent:

> *I'd like to create a Reachy Mini app. Start by reading https://github.com/pollen-robotics/reachy_mini/blob/develop/agents.md*

This [**agents.md**](agents.md) guide gives AI agents everything they need: SDK patterns, best practices, example apps, and step-by-step skills.

### Quick Look
After [installing the SDK](https://huggingface.co/docs/reachy_mini/SDK/installation), once your robot is awake, you can control it in just **a few lines of code**:

```python
from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose

with ReachyMini() as mini:
    # Look up and tilt head
    mini.goto_target(
        head=create_head_pose(z=10, roll=15, degrees=True, mm=True),
        duration=1.0
    )
```

<br>

## 🛠 Hardware Overview

Reachy Mini robots are sold as kits and generally take **2 to 3 hours** to assemble. Detailed step-by-step guides are available in the platform-specific folders linked above.

* **Reachy Mini (Wireless):** Runs onboard (RPi 4), autonomous, includes IMU. [See specs](https://huggingface.co/docs/reachy_mini/platforms/reachy_mini/hardware).
* **Reachy Mini Lite:** Runs on your PC, powered via wall outlet. [See specs](https://huggingface.co/docs/reachy_mini/platforms/reachy_mini_lite/hardware).

<br>

## ❓ Troubleshooting

Encountering an issue? 👉 **[Check the Troubleshooting & FAQ Guide](https://huggingface.co/docs/reachy_mini/troubleshooting)**

<br>

## 🧠 AI Assistant — "Клавдия"

A full-featured voice AI assistant that lives inside Reachy Mini. Speaks Russian, recognizes faces and voices, remembers facts, researches the web, and expresses emotions through robot movements.

**Source:** [`src/reachy_mini_ai/`](src/reachy_mini_ai/)

### How It Works

```
  Microphone                                            Speaker
     │                                                     ▲
     ▼                                                     │
┌─────────┐   wake word    ┌───────────┐  silence   ┌─────────────┐
│  Vosk   │ ─────────────> │ Recording │ ────────>  │ Processing  │
│ (idle)  │  "клавдия"     │ (chunks)  │  1.5s      │             │
└─────────┘                └───────────┘            │  ┌────────┐ │
     ▲                          ▲                   │  │Voice ID│ │
     │                          │                   │  │Face ID │ │
     │        interrupted       │                   │  │Context │ │
     │        (no wake word     │                   │  └───┬────┘ │
     │         needed)          │                   │      ▼      │
     │                          │                   │  GPT-4o     │
     │                     ┌────┴────┐              │  audio      │
     │                     │ User    │              │  streaming  │──> chunks ──> resample ──> play
     │                     │ speaks  │              │             │       ▲
     │                     │ over    │              └─────────────┘       │
     │                     │ robot   │◄──── interruption detected ───────┘
     │                     └────┬────┘
     │                          │
     └──────────────────────────┘
                                         ┌─────────────────────────┐
     In parallel (non-blocking):         │ Background Brain        │
                                         │ (GPT-4o-mini)           │
     transcript from conversation ──────>│  - remember_fact()      │
                                         │  - deep_research()      │
                                         │  - recall_person()      │
                                         └─────────────────────────┘
                                         ┌─────────────────────────┐
     transcript from conversation ──────>│ Emotion Engine          │
                                         │ (GPT-4o-mini)           │
                                         │  - play emotions        │
                                         │  - nod / shake / wiggle │
                                         └─────────────────────────┘
```

### Pipeline Step-by-Step

1. **Wake word** — Vosk (Russian) listens for "клавдия" / "робот" / "ричи"
2. **Recording** — audio chunks collected until 1.5s silence or 30s max
3. **Person ID** — face (dlib 128-dim) + voice (Resemblyzer 256-dim) identify the speaker, load known facts from SQLite
4. **GPT-4o audio streaming** — audio sent to GPT-4o-audio-preview via OpenRouter. Response streams back as PCM16 chunks (24kHz), resampled to 16kHz and played immediately (~1s to first audio)
5. **Interruption** — during playback, mic is monitored via RMS energy VAD. If user speaks over the robot: playback stops, transcript of interrupted speech saved, state goes to LISTENING (no wake word needed)
6. **Background brain** — transcript sent to GPT-4o-mini which autonomously decides: save a fact? research something? recall a person? Runs in a separate thread pool, never blocks the conversation
7. **Emotion engine** — another GPT-4o-mini call picks 1-2 robot actions (emotions, nod, shake, wiggle) based on the conversation. Tracks interruption frequency: 2x = annoyed, 3x = angry, 4x = furious

### Quick Start

```bash
export OPENROUTER_API_KEY="sk-or-..."
export TAVILY_API_KEY="tvly-..."  # optional, for web research

# Download Vosk Russian model
mkdir -p ~/.cache/vosk && cd ~/.cache/vosk
wget https://alphacephei.com/vosk/models/vosk-model-small-ru-0.22.zip
unzip vosk-model-small-ru-0.22.zip

# Run with simulator
reachy-mini-daemon --sim &
python -m reachy_mini_ai.app
```

### Key Dependencies

| Package | Purpose |
|---------|---------|
| `openai` | GPT-4o audio + GPT-4o-mini brain (via OpenRouter) |
| `vosk` | Russian wake word detection |
| `face_recognition` | Face identification (dlib) |
| `resemblyzer` | Speaker voice embeddings |
| `tavily-python` | Web research |
| `scipy` | Audio resampling (24kHz → 16kHz) |

<br>

## 🤝 Community & Contributing

* **Join the Community:** Join [Discord](https://discord.gg/2bAhWfXme9) to share your moments with Reachy, build apps together, and get help.
* **Found a bug?** Open an issue on this repository.


## License

This project is licensed under the Apache 2.0 License. See the [LICENSE](LICENSE) file for details.
Hardware design files are licensed under Creative Commons BY-SA-NC.
