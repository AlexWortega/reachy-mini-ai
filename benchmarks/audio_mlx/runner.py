"""Benchmark runner — orchestrates model comparison."""

import argparse
import gc
import logging
import platform
import subprocess
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

try:
    import psutil
except ImportError:
    psutil = None

from .adapters.base import AudioModelAdapter
from .config import BenchmarkConfig
from .metrics import BenchmarkMetrics
from .prompts import generate_prompts, load_prompts
from .report import generate_report

logger = logging.getLogger(__name__)


def _get_adapter(name: str) -> Optional[AudioModelAdapter]:
    """Factory: create adapter by name."""
    if name == "baseline":
        from .adapters.openrouter_baseline import OpenRouterBaseline
        return OpenRouterBaseline()
    elif name == "moshi_q4":
        from .adapters.moshi_adapter import MoshiAdapter
        return MoshiAdapter(quantization=4)
    elif name == "moshi_q8":
        from .adapters.moshi_adapter import MoshiAdapter
        return MoshiAdapter(quantization=8)
    elif name == "pipeline_kokoro":
        from .adapters.pipeline_kokoro import PipelineKokoro
        return PipelineKokoro()
    elif name == "pipeline_marvis":
        from .adapters.pipeline_marvis import PipelineMarvis
        return PipelineMarvis()
    elif name == "csm":
        from .adapters.csm_adapter import CSMAdapter
        return CSMAdapter()
    else:
        logger.warning(f"Unknown adapter: {name}")
        return None


def _get_rss_mb() -> float:
    """Get current process RSS in MB."""
    if psutil is None:
        return 0.0
    return psutil.Process().memory_info().rss / 1024 / 1024


def _monitor_peak_rss(stop_event: threading.Event) -> list[float]:
    """Background thread: sample RSS every 100ms, return samples."""
    samples = []
    while not stop_event.is_set():
        samples.append(_get_rss_mb())
        time.sleep(0.1)
    return samples


def _compute_audio_quality(audio: Optional[np.ndarray]) -> tuple[float, float]:
    """Compute RMS and silence ratio for output audio."""
    if audio is None or len(audio) == 0:
        return 0.0, 1.0
    rms = float(np.sqrt(np.mean(audio ** 2)))
    silence_threshold = 0.005
    silence_frames = np.sum(np.abs(audio) < silence_threshold)
    silence_ratio = float(silence_frames) / len(audio)
    return rms, silence_ratio


def _get_hardware_info() -> str:
    """Get hardware description string."""
    try:
        chip = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            text=True,
        ).strip()
        mem_bytes = int(subprocess.check_output(
            ["sysctl", "-n", "hw.memsize"],
            text=True,
        ).strip())
        mem_gb = mem_bytes / (1024 ** 3)
        return f"{chip}, {mem_gb:.0f}GB, macOS {platform.mac_ver()[0]}"
    except Exception:
        return f"{platform.processor()}, {platform.platform()}"


def run_benchmark(config: BenchmarkConfig) -> list[BenchmarkMetrics]:
    """Run the full benchmark suite."""
    all_metrics: list[BenchmarkMetrics] = []

    # Generate prompts if needed
    logger.info("Checking test prompts...")
    generate_prompts(config.prompts_dir, config.target_sample_rate)

    # Load prompts
    prompts = load_prompts(config.prompts_dir)
    if not prompts:
        logger.error("No test prompts found!")
        return []

    logger.info(f"Loaded {len(prompts)} test prompts")

    for adapter_name in config.adapters:
        logger.info(f"\n{'='*60}")
        logger.info(f"Adapter: {adapter_name}")
        logger.info(f"{'='*60}")

        adapter = _get_adapter(adapter_name)
        if adapter is None:
            continue

        # Record baseline memory
        baseline_rss = _get_rss_mb()

        # Load model
        try:
            logger.info(f"Loading {adapter.name}...")
            load_start = time.perf_counter()
            adapter.load()
            load_time = (time.perf_counter() - load_start) * 1000
            model_rss = _get_rss_mb() - baseline_rss
            logger.info(f"Loaded in {load_time:.0f}ms, model memory: {model_rss:.0f}MB")
        except Exception as e:
            logger.error(f"Failed to load {adapter_name}: {e}")
            all_metrics.append(BenchmarkMetrics(
                model_name=adapter.name if hasattr(adapter, 'name') else adapter_name,
                success=False,
                error=f"Load failed: {e}",
            ))
            continue

        # Warmup
        if config.warmup_runs > 0 and prompts:
            logger.info(f"Warmup ({config.warmup_runs} run)...")
            try:
                warmup_prompt = prompts[0]
                result = adapter.generate(
                    warmup_prompt.audio,
                    warmup_prompt.sample_rate,
                    config.system_prompt,
                )
                if result.error:
                    logger.warning(f"Warmup error: {result.error}")
            except Exception as e:
                logger.warning(f"Warmup failed: {e}")

        # Benchmark runs
        for prompt in prompts:
            for run_idx in range(config.runs_per_prompt):
                logger.info(
                    f"  [{adapter.name}] {prompt.id} run {run_idx + 1}/{config.runs_per_prompt}"
                )

                metrics = BenchmarkMetrics(
                    model_name=adapter.name,
                    prompt_id=prompt.id,
                    prompt_category=prompt.category,
                    input_duration_ms=len(prompt.audio) / prompt.sample_rate * 1000,
                    model_load_rss_mb=model_rss,
                )

                # Start memory monitoring
                stop_monitor = threading.Event()
                rss_samples: list[float] = []
                monitor_thread = threading.Thread(
                    target=lambda: rss_samples.extend(_monitor_peak_rss(stop_monitor)),
                    daemon=True,
                )
                monitor_thread.start()

                try:
                    start = time.perf_counter()
                    first_chunk_time = None
                    chunks = []

                    for chunk in adapter.generate_streaming(
                        prompt.audio, prompt.sample_rate, config.system_prompt,
                    ):
                        if first_chunk_time is None:
                            first_chunk_time = time.perf_counter()
                        chunks.append(chunk)

                    end = time.perf_counter()

                    # Timing
                    if first_chunk_time is not None:
                        metrics.time_to_first_chunk_ms = (first_chunk_time - start) * 1000
                    metrics.total_generation_time_ms = (end - start) * 1000

                    # Output audio
                    if chunks:
                        full_audio = np.concatenate([c.audio for c in chunks])
                        output_sr = chunks[0].sample_rate
                        metrics.output_duration_ms = len(full_audio) / output_sr * 1000
                        if metrics.output_duration_ms > 0:
                            metrics.real_time_factor = (
                                metrics.total_generation_time_ms / metrics.output_duration_ms
                            )
                        rms, silence = _compute_audio_quality(full_audio)
                        metrics.output_rms = rms
                        metrics.output_silence_ratio = silence

                    # Transcript
                    metrics.transcript_output = adapter.get_last_transcript()

                    # Pipeline timings
                    st = adapter.stage_timings
                    metrics.stt_time_ms = st.get("stt", 0.0)
                    metrics.llm_time_ms = st.get("llm", 0.0)
                    metrics.tts_time_ms = st.get("tts", 0.0)

                except Exception as e:
                    metrics.success = False
                    metrics.error = str(e)
                    logger.error(f"    Error: {e}")
                finally:
                    stop_monitor.set()
                    monitor_thread.join(timeout=1)
                    if rss_samples:
                        metrics.peak_rss_mb = max(rss_samples)

                all_metrics.append(metrics)

                if metrics.success:
                    logger.info(
                        f"    TTFA={metrics.time_to_first_chunk_ms:.0f}ms "
                        f"Total={metrics.total_generation_time_ms:.0f}ms "
                        f"RTF={metrics.real_time_factor:.2f} "
                        f"RMS={metrics.output_rms:.4f}"
                    )

        # Unload
        try:
            adapter.unload()
        except Exception as e:
            logger.warning(f"Unload error: {e}")

        # Clear memory
        gc.collect()
        try:
            import mlx.core
            mlx.core.clear_cache()
        except Exception:
            pass

    return all_metrics


def main():
    parser = argparse.ArgumentParser(description="MLX Audio Model Benchmark")
    parser.add_argument("--adapter", type=str, help="Run specific adapter only")
    parser.add_argument("--category", type=str, help="Prompt category filter (short/medium/long)")
    parser.add_argument("--runs", type=int, default=3, help="Runs per prompt")
    parser.add_argument("--output", type=str, help="Report output path")
    parser.add_argument("--list-adapters", action="store_true", help="List available adapters")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(name)-30s] %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    config = BenchmarkConfig(runs_per_prompt=args.runs)

    if args.list_adapters:
        print("Available adapters:")
        for a in config.adapters:
            print(f"  - {a}")
        return

    if args.adapter:
        config.adapters = [args.adapter]

    if args.output:
        config.output_dir = str(Path(args.output).parent)

    # Run benchmark
    metrics = run_benchmark(config)

    if not metrics:
        logger.error("No results!")
        return

    # Generate report
    hw_info = _get_hardware_info()
    report_path = args.output or str(Path(config.output_dir) / "report.md")
    report = generate_report(metrics, report_path, hw_info)

    logger.info(f"\nReport written to: {report_path}")
    print(f"\n{'='*60}")
    print(report)


if __name__ == "__main__":
    main()
