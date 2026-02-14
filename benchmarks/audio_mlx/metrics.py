"""Benchmark metrics collection."""

from dataclasses import dataclass, field


@dataclass
class BenchmarkMetrics:
    """Metrics for a single benchmark run."""

    model_name: str = ""
    prompt_id: str = ""
    prompt_category: str = ""  # "short" | "medium" | "long"

    # Timing (ms)
    time_to_first_chunk_ms: float = 0.0
    total_generation_time_ms: float = 0.0
    input_duration_ms: float = 0.0
    output_duration_ms: float = 0.0
    real_time_factor: float = 0.0  # gen_time / output_duration

    # Pipeline breakdown (ms)
    stt_time_ms: float = 0.0
    llm_time_ms: float = 0.0
    tts_time_ms: float = 0.0

    # Memory
    peak_rss_mb: float = 0.0
    model_load_rss_mb: float = 0.0

    # Quality
    transcript_output: str = ""
    output_rms: float = 0.0
    output_silence_ratio: float = 0.0

    # Status
    success: bool = True
    error: str = ""
