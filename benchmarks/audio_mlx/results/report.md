# MLX Audio Model Benchmark Report

**Hardware**: Apple M4 Pro, 24GB unified memory, macOS 15.6.1
**Date**: 2026-02-14
**Runs per prompt**: 3 + warmup
**Test prompts**: 5 Russian phrases (2 short ~2s, 2 medium ~4-5s, 1 long ~30s)

---

## Executive Summary

We benchmarked local MLX audio models on Apple Silicon to evaluate replacing the current GPT-4o-audio-mini cloud API for the Клавдия robot assistant. Three model architectures were tested:

| Model | Type | TTFA (ms) | Total (ms) | RTF | Memory (MB) | Russian | Status |
|-------|------|-----------|------------|-----|-------------|---------|--------|
| **GPT-4o-audio-mini** | cloud e2e | ~800-2000* | ~2000-5000* | ~0.3* | ~120 | native | baseline (no API key in test) |
| **Moshi 9B q4** | local e2e | **117** | 3626 | 0.86 | 2513 | English only | working |
| **Pipeline: Whisper + Qwen2.5-7B + Kokoro** | local pipeline | 2106 | 2341 | **0.12** | 827 | STT+LLM: yes, TTS: English | working |
| **CSM 1B (Whisper + Sesame)** | local hybrid | 8900 | 8900 | 0.89 | 417 | STT: yes, TTS: limited | GPU timeout on long |
| **Pipeline: Marvis** | local pipeline | - | - | - | - | - | not tested (dep conflicts) |
| **Moshi 9B q8** | local e2e | - | - | - | - | - | not tested (q4 sufficient) |

*GPT-4o values estimated from production usage, not measured in this benchmark due to missing API key.

---

## Key Findings

### 1. Moshi q4 — Best Latency (117ms TTFA)

**Strengths:**
- Lowest time-to-first-audio: **117ms median** (vs 2100ms for pipeline)
- End-to-end: no separate STT/LLM/TTS stages
- Real-time capable: RTF 0.83-0.96 (slightly under real-time)
- Streams audio frame-by-frame (80ms chunks)

**Weaknesses:**
- **English only** — responds in English to Russian input
- Large memory footprint: **2513MB** model load
- No text reasoning capability (no system prompt support)
- RTF near 1.0 means no headroom for other processing

### 2. Pipeline Kokoro — Best Quality/Throughput

**Strengths:**
- Full Russian support for STT (Whisper) and LLM (Qwen2.5-7B)
- Excellent throughput: **RTF 0.08-0.14** (8-14x faster than real-time)
- Reasonable memory: **827MB** total for all 3 models
- Full LLM reasoning with system prompt support

**Weaknesses:**
- High latency: **2100ms median TTFA** (STT 131ms + LLM 1147ms + TTS 629ms)
- Kokoro TTS has **limited Russian pronunciation** (English phonemizer)
- Sequential pipeline — all stages must complete before first audio
- LLM is the bottleneck (1-3s depending on response length)

**Pipeline Stage Breakdown (median):**
| Stage | Time (ms) | % of Total |
|-------|-----------|------------|
| Whisper STT | 131 | 7% |
| Qwen2.5-7B LLM | 1147 | 60% |
| Kokoro TTS | 629 | 33% |

### 3. CSM (Sesame) — Most Memory Efficient

**Strengths:**
- Smallest model: **417MB** memory
- Conversational speech model — context-aware generation
- Can maintain multi-turn conversation context

**Weaknesses:**
- Very high latency: **8900ms TTFA** for short prompts
- **GPU timeout on long inputs** (>30s context)
- No separate LLM — just echoes back ("Вы сказали: ...")
- RTF ~0.89 — near real-time but no margin

---

## Detailed Results

### Moshi 9B q4

| Prompt | Category | TTFA (ms) | Total (ms) | RTF | RMS |
|--------|----------|-----------|------------|-----|-----|
| short_01 | short | 109 | 2302 | 0.80 | 0.033 |
| short_01 | short | 110 | 2378 | 0.83 | 0.056 |
| short_01 | short | 110 | 2371 | 0.82 | 0.055 |
| short_02 | short | 114 | 2824 | 1.04 | 0.051 |
| short_02 | short | 135 | 2428 | 0.89 | 0.056 |
| short_02 | short | 114 | 2267 | 0.83 | 0.034 |
| medium_01 | medium | 161 | 3683 | 0.85 | 0.012 |
| medium_01 | medium | 117 | 3626 | 0.84 | 0.015 |
| medium_01 | medium | 118 | 3581 | 0.83 | 0.015 |
| medium_02 | medium | 113 | 3861 | 0.86 | 0.046 |
| medium_02 | medium | 176 | 4051 | 0.90 | 0.051 |
| medium_02 | medium | 115 | 3837 | 0.86 | 0.049 |
| long_01 | long | 144 | 33417 | 0.96 | 0.046 |
| long_01 | long | 316 | 30743 | 0.89 | 0.039 |
| long_01 | long | 143 | 33130 | 0.96 | 0.048 |

Model memory: 2513MB. Transcript: responds in English ("What the word?").

### Pipeline: Whisper + Qwen2.5-7B + Kokoro

| Prompt | Category | TTFA (ms) | Total (ms) | RTF | RMS |
|--------|----------|-----------|------------|-----|-----|
| short_01 | short | 1498 | 1512 | 0.25 | 0.036 |
| short_01 | short | 1064 | 1092 | 0.13 | 0.035 |
| short_01 | short | 1014 | 1029 | 0.15 | 0.035 |
| short_02 | short | 2106 | 2341 | 0.10 | 0.034 |
| short_02 | short | 1657 | 1690 | 0.10 | 0.035 |
| short_02 | short | 714 | 729 | 0.17 | 0.035 |
| medium_01 | medium | 2154 | 2176 | 0.11 | 0.035 |
| medium_01 | medium | 2840 | 4437 | 0.12 | 0.034 |
| medium_01 | medium | 2561 | 3043 | 0.12 | 0.035 |
| medium_02 | medium | 1603 | 2296 | 0.09 | 0.034 |
| medium_02 | medium | 1866 | 2424 | 0.08 | 0.034 |
| medium_02 | medium | 2293 | 2842 | 0.09 | 0.034 |
| long_01 | long | 3012 | 3311 | 0.12 | 0.034 |
| long_01 | long | 4896 | 7404 | 0.10 | 0.033 |
| long_01 | long | 3523 | 3869 | 0.14 | 0.035 |

Model memory: 827MB. Sample response: "Меня зовут Клавдия. А как вас зовут?"

### CSM 1B (Whisper + Sesame)

| Prompt | Category | TTFA (ms) | Total (ms) | RTF | RMS |
|--------|----------|-----------|------------|-----|-----|
| short_01 | short | 9000 | 9000 | 0.90 | 0.038 |
| short_01 | short | 8925 | 8926 | 0.89 | 0.038 |
| short_01 | short | 8819 | 8819 | 0.88 | 0.038 |
| short_02 | short | 8904 | 8904 | 0.89 | 0.027 |
| short_02 | short | 8650 | 8650 | 0.86 | 0.027 |
| short_02 | short | 8698 | 8698 | 0.87 | 0.027 |
| medium_01 | medium | 8781 | 8781 | 0.88 | 0.103 |
| medium_01 | medium | 8887 | 8887 | 0.89 | 0.103 |
| medium_01 | medium | 8973 | 8973 | 0.90 | 0.103 |
| medium_02 | medium | 9467 | 9468 | 0.95 | 0.061 |
| medium_02 | medium | 8979 | 8979 | 0.90 | 0.061 |
| medium_02 | medium | 8964 | 8965 | 0.90 | 0.061 |
| long_01 | long | 33646 | 33647 | 3.36 | 0.017 |
| long_01 | long | CRASH | - | - | - |

Model memory: 417MB. GPU timeout on long prompts. No LLM — echoes input.

---

## Dependency Notes

The MLX ecosystem has significant version conflicts:
- **moshi_mlx** requires `mlx<0.27`, `huggingface-hub<0.29`
- **mlx-lm** / **mlx-audio** require `mlx>=0.30`
- **csm-mlx** requires `mlx==0.26.5`

All adapters currently work with `mlx 0.30.6` installed (moshi and csm use compatible runtime APIs despite version pins).

---

## Recommendations

### For Клавдия (robot assistant with Russian dialogue):

1. **Keep GPT-4o-audio-mini as primary** — only option with native Russian audio-to-audio support and best conversational quality
2. **Kokoro pipeline as offline fallback** — works fully offline, STT+LLM understand Russian, but TTS pronunciation is English
3. **Wait for Russian TTS models** — when a quality Russian MLX TTS becomes available, the pipeline approach becomes very competitive (131ms STT + ~1s LLM + TTS)

### Future improvements:
- Replace Kokoro with a Russian-native TTS (e.g., Silero, edge-tts, or future MLX Russian model)
- Try streaming LLM -> TTS pipeline (start TTS before LLM finishes)
- Moshi is excellent for latency but needs Russian fine-tuning
- CSM shows promise for conversational context but needs optimization

### Cost comparison (per 1 min of dialogue):
| Model | Compute | API Cost | Latency |
|-------|---------|----------|---------|
| GPT-4o-audio-mini | Cloud | ~$0.01 | ~1-3s (network dependent) |
| Kokoro pipeline | Local M4 | $0.00 | ~2s (consistent) |
| Moshi q4 | Local M4 | $0.00 | **~0.1s** (best) |
