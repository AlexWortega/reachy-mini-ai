# MLX Audio Model Benchmark Report

**Hardware**: Apple M4 Pro, 24GB, macOS 15.6.1
**Date**: 2026-02-14 01:22
**Total runs**: 15

---

## Summary

| Model | Type | TTFA (ms) | Total (ms) | RTF | Peak RAM (MB) | Success |
|-------|------|-----------|------------|-----|---------------|---------|
| Moshi 9B q4 | end-to-end | 117 | 3626 | 0.86 | 2154 | 15/15 |

---

## Detailed Results

### Moshi 9B q4

| Prompt | Category | TTFA (ms) | Total (ms) | RTF | Output (s) | RMS |
|--------|----------|-----------|------------|-----|------------|-----|
| short_01 | short | 109 | 2302 | 0.80 | 2.9 | 0.0331 |
| short_01 | short | 110 | 2378 | 0.83 | 2.9 | 0.0559 |
| short_01 | short | 110 | 2371 | 0.82 | 2.9 | 0.0545 |
| short_02 | short | 114 | 2824 | 1.04 | 2.7 | 0.0514 |
| short_02 | short | 135 | 2428 | 0.89 | 2.7 | 0.0563 |
| short_02 | short | 114 | 2267 | 0.83 | 2.7 | 0.0336 |
| medium_01 | medium | 161 | 3683 | 0.85 | 4.3 | 0.0123 |
| medium_01 | medium | 117 | 3626 | 0.84 | 4.3 | 0.0154 |
| medium_01 | medium | 118 | 3581 | 0.83 | 4.3 | 0.0150 |
| medium_02 | medium | 113 | 3861 | 0.86 | 4.5 | 0.0463 |
| medium_02 | medium | 176 | 4051 | 0.90 | 4.5 | 0.0509 |
| medium_02 | medium | 115 | 3837 | 0.86 | 4.5 | 0.0489 |
| long_01 | long | 144 | 33417 | 0.96 | 34.6 | 0.0460 |
| long_01 | long | 316 | 30743 | 0.89 | 34.6 | 0.0391 |
| long_01 | long | 143 | 33130 | 0.96 | 34.6 | 0.0475 |

**Memory**: Model load: 2513MB, Peak: 2154MB

**Sample response**: "What the word?..."

---

## Recommendations

- **Lowest latency (TTFA)**: Moshi 9B q4 (117ms)
- **Lowest memory**: Moshi 9B q4 (2154MB)
- **Best real-time factor**: Moshi 9B q4 (0.86x)