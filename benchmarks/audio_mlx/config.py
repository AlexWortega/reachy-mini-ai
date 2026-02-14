"""Benchmark configuration."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class BenchmarkConfig:
    runs_per_prompt: int = 3
    warmup_runs: int = 1
    timeout_seconds: float = 120.0
    output_dir: str = str(Path(__file__).parent / "results")
    prompts_dir: str = str(Path(__file__).parent / "test_prompts")
    system_prompt: str = (
        "Ты — Клавдия, дружелюбный робот-ассистент. "
        "Отвечай кратко и естественно по-русски."
    )
    target_sample_rate: int = 16000  # Input sample rate
    adapters: list[str] = field(default_factory=lambda: [
        "baseline",
        "moshi_q4",
        "moshi_q8",
        "pipeline_kokoro",
        "pipeline_marvis",
        "csm",
    ])
