# MLX Audio Model Benchmark Report

**Hardware**: Apple M4 Pro, 24GB, macOS 15.6.1
**Date**: 2026-02-14 01:10
**Total runs**: 15

---

## Summary

| Model | Type | TTFA (ms) | Total (ms) | RTF | Peak RAM (MB) | Success |
|-------|------|-----------|------------|-----|---------------|---------|
| Pipeline: Whisper + Qwen2.5-7B + Kokoro | pipeline | 2106 | 2341 | 0.12 | 372 | 15/15 |

---

## Detailed Results

### Pipeline: Whisper + Qwen2.5-7B + Kokoro

| Prompt | Category | TTFA (ms) | Total (ms) | RTF | Output (s) | RMS |
|--------|----------|-----------|------------|-----|------------|-----|
| short_01 | short | 1498 | 1512 | 0.25 | 6.1 | 0.0356 |
| short_01 | short | 1064 | 1092 | 0.13 | 8.6 | 0.0352 |
| short_01 | short | 1014 | 1029 | 0.15 | 6.8 | 0.0354 |
| short_02 | short | 2106 | 2341 | 0.10 | 24.6 | 0.0342 |
| short_02 | short | 1657 | 1690 | 0.10 | 17.3 | 0.0351 |
| short_02 | short | 714 | 729 | 0.17 | 4.3 | 0.0349 |
| medium_01 | medium | 2154 | 2176 | 0.11 | 19.6 | 0.0347 |
| medium_01 | medium | 2840 | 4437 | 0.12 | 37.4 | 0.0335 |
| medium_01 | medium | 2561 | 3043 | 0.12 | 24.7 | 0.0345 |
| medium_02 | medium | 1603 | 2296 | 0.09 | 26.9 | 0.0338 |
| medium_02 | medium | 1866 | 2424 | 0.08 | 31.3 | 0.0339 |
| medium_02 | medium | 2293 | 2842 | 0.09 | 33.3 | 0.0339 |
| long_01 | long | 3012 | 3311 | 0.12 | 26.8 | 0.0340 |
| long_01 | long | 4896 | 7404 | 0.10 | 72.9 | 0.0330 |
| long_01 | long | 3523 | 3869 | 0.14 | 28.4 | 0.0348 |

**Pipeline Stage Breakdown** (median):
- STT: 131ms
- LLM: 1147ms
- TTS: 629ms

**Memory**: Model load: 827MB, Peak: 372MB

**Sample response**: "Меня зовут Клавдия. А как вас зовут?..."

---

## Recommendations

- **Lowest latency (TTFA)**: Pipeline: Whisper + Qwen2.5-7B + Kokoro (2106ms)
- **Lowest memory**: Pipeline: Whisper + Qwen2.5-7B + Kokoro (372MB)
- **Best real-time factor**: Pipeline: Whisper + Qwen2.5-7B + Kokoro (0.12x)