"""Markdown report generator for benchmark results."""

import statistics
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from .metrics import BenchmarkMetrics


def generate_report(
    all_metrics: list[BenchmarkMetrics],
    output_path: str,
    hardware_info: str = "",
) -> str:
    """Generate a markdown report from benchmark results."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    # Group by model
    by_model: dict[str, list[BenchmarkMetrics]] = defaultdict(list)
    for m in all_metrics:
        by_model[m.model_name].append(m)

    lines = [
        "# MLX Audio Model Benchmark Report\n",
        f"**Hardware**: {hardware_info or 'Apple Silicon'}",
        f"**Date**: {now}",
        f"**Total runs**: {len(all_metrics)}\n",
        "---\n",
        "## Summary\n",
    ]

    # Summary table
    lines.append("| Model | Type | TTFA (ms) | Total (ms) | RTF | Peak RAM (MB) | Success |")
    lines.append("|-------|------|-----------|------------|-----|---------------|---------|")

    model_summaries = {}
    for model_name, metrics in by_model.items():
        successful = [m for m in metrics if m.success]
        if not successful:
            lines.append(f"| {model_name} | - | FAILED | - | - | - | 0/{len(metrics)} |")
            continue

        ttfa = statistics.median([m.time_to_first_chunk_ms for m in successful])
        total = statistics.median([m.total_generation_time_ms for m in successful])
        rtf = statistics.median([m.real_time_factor for m in successful if m.real_time_factor > 0])
        peak_rss = max(m.peak_rss_mb for m in successful)
        model_type = "pipeline" if successful[0].stt_time_ms > 0 else "end-to-end"

        lines.append(
            f"| {model_name} | {model_type} | {ttfa:.0f} | {total:.0f} | "
            f"{rtf:.2f} | {peak_rss:.0f} | {len(successful)}/{len(metrics)} |"
        )
        model_summaries[model_name] = {
            "ttfa": ttfa, "total": total, "rtf": rtf,
            "peak_rss": peak_rss, "successful": successful,
        }

    # Detailed per-model tables
    lines.append("\n---\n")
    lines.append("## Detailed Results\n")

    for model_name, metrics in by_model.items():
        lines.append(f"### {model_name}\n")

        successful = [m for m in metrics if m.success]
        failed = [m for m in metrics if not m.success]

        if failed:
            lines.append(f"**Failures**: {len(failed)}")
            for f in failed[:3]:
                lines.append(f"- {f.prompt_id}: {f.error[:100]}")
            lines.append("")

        if not successful:
            lines.append("*No successful runs.*\n")
            continue

        lines.append("| Prompt | Category | TTFA (ms) | Total (ms) | RTF | Output (s) | RMS |")
        lines.append("|--------|----------|-----------|------------|-----|------------|-----|")

        for m in successful:
            lines.append(
                f"| {m.prompt_id} | {m.prompt_category} | "
                f"{m.time_to_first_chunk_ms:.0f} | {m.total_generation_time_ms:.0f} | "
                f"{m.real_time_factor:.2f} | {m.output_duration_ms / 1000:.1f} | "
                f"{m.output_rms:.4f} |"
            )

        # Pipeline stage breakdown if applicable
        pipeline_runs = [m for m in successful if m.stt_time_ms > 0]
        if pipeline_runs:
            lines.append(f"\n**Pipeline Stage Breakdown** (median):")
            stt = statistics.median([m.stt_time_ms for m in pipeline_runs])
            llm = statistics.median([m.llm_time_ms for m in pipeline_runs])
            tts = statistics.median([m.tts_time_ms for m in pipeline_runs])
            lines.append(f"- STT: {stt:.0f}ms")
            lines.append(f"- LLM: {llm:.0f}ms")
            lines.append(f"- TTS: {tts:.0f}ms")

        # Memory
        if any(m.model_load_rss_mb > 0 for m in successful):
            lines.append(f"\n**Memory**: Model load: {successful[0].model_load_rss_mb:.0f}MB, Peak: {max(m.peak_rss_mb for m in successful):.0f}MB")

        # Sample transcript
        with_transcript = [m for m in successful if m.transcript_output]
        if with_transcript:
            lines.append(f"\n**Sample response**: \"{with_transcript[0].transcript_output[:150]}...\"")

        lines.append("")

    # Recommendations
    lines.append("---\n")
    lines.append("## Recommendations\n")

    if model_summaries:
        fastest = min(model_summaries.items(), key=lambda x: x[1]["ttfa"])
        lightest = min(model_summaries.items(), key=lambda x: x[1]["peak_rss"])
        best_rtf = min(model_summaries.items(), key=lambda x: x[1]["rtf"])

        lines.append(f"- **Lowest latency (TTFA)**: {fastest[0]} ({fastest[1]['ttfa']:.0f}ms)")
        lines.append(f"- **Lowest memory**: {lightest[0]} ({lightest[1]['peak_rss']:.0f}MB)")
        lines.append(f"- **Best real-time factor**: {best_rtf[0]} ({best_rtf[1]['rtf']:.2f}x)")

    report = "\n".join(lines)

    # Write to file
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(report)

    return report
