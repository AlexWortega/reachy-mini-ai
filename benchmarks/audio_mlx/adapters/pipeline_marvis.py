"""Pipeline adapter: Whisper STT + Qwen LLM + Marvis TTS."""

import logging
import time
from typing import Iterator

import numpy as np
import numpy.typing as npt

from .base import AudioChunk, AudioModelAdapter

logger = logging.getLogger(__name__)

WHISPER_MODEL = "mlx-community/whisper-small-mlx"
LLM_MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"
MARVIS_MODEL = "Marvis-AI/marvis-tts-250m-v0.1-MLX-8bit"
MARVIS_SR = 24000


class PipelineMarvis(AudioModelAdapter):
    """Whisper (STT) → Qwen 2.5 7B (LLM) → Marvis 250M (TTS)."""

    def __init__(self) -> None:
        self._llm_model = None
        self._llm_tokenizer = None
        self._tts_model = None
        self._last_transcript = ""
        self._timings: dict[str, float] = {}

    @property
    def name(self) -> str:
        return "Pipeline: Whisper + Qwen2.5-7B + Marvis"

    @property
    def model_type(self) -> str:
        return "pipeline"

    @property
    def stage_timings(self) -> dict[str, float]:
        return self._timings.copy()

    def load(self) -> None:
        # Pre-load Whisper
        try:
            import mlx_whisper
            logger.info(f"Whisper: {WHISPER_MODEL}")
        except ImportError:
            raise RuntimeError("mlx-whisper not installed. Run: pip install mlx-whisper")

        # Load LLM
        try:
            from mlx_lm import load
            logger.info(f"Loading LLM: {LLM_MODEL}")
            self._llm_model, self._llm_tokenizer = load(LLM_MODEL)
        except ImportError:
            raise RuntimeError("mlx-lm not installed. Run: pip install mlx-lm")

        # Load TTS (Marvis via mlx-audio)
        try:
            from mlx_audio.tts.utils import load_model
        except ImportError:
            raise RuntimeError("mlx-audio not installed. Run: pip install mlx-audio")
        try:
            logger.info(f"Loading TTS: {MARVIS_MODEL}")
            self._tts_model = load_model(MARVIS_MODEL)
        except Exception as e:
            # Marvis might need direct loading
            logger.warning(f"mlx-audio load failed for Marvis, trying direct: {e}")
            self._load_marvis_direct()

    def _load_marvis_direct(self) -> None:
        """Try loading Marvis via its own package or HuggingFace."""
        try:
            from huggingface_hub import snapshot_download
            import importlib

            model_path = snapshot_download(MARVIS_MODEL)
            # Try to find and import the model's inference code
            import sys
            sys.path.insert(0, model_path)
            try:
                marvis = importlib.import_module("inference")
                self._tts_model = marvis
            except ImportError:
                raise RuntimeError(
                    f"Cannot load Marvis TTS from {MARVIS_MODEL}. "
                    "Ensure the model repo contains inference code or install marvis-tts."
                )
        except Exception as e:
            raise RuntimeError(f"Failed to load Marvis TTS: {e}")

    def unload(self) -> None:
        self._llm_model = None
        self._llm_tokenizer = None
        self._tts_model = None

    def generate_streaming(
        self,
        audio_input: npt.NDArray[np.float32],
        sample_rate: int,
        system_prompt: str = "",
    ) -> Iterator[AudioChunk]:
        self._last_transcript = ""
        self._timings = {}

        # --- Stage 1: STT (Whisper) ---
        t0 = time.perf_counter()
        import mlx_whisper

        result = mlx_whisper.transcribe(
            audio_input,
            path_or_hf_repo=WHISPER_MODEL,
            language="ru",
        )
        user_text = result.get("text", "").strip()
        self._timings["stt"] = (time.perf_counter() - t0) * 1000

        if not user_text:
            logger.warning("Whisper returned empty transcript")
            return

        logger.info(f"  STT ({self._timings['stt']:.0f}ms): {user_text[:80]}")

        # --- Stage 2: LLM (Qwen) ---
        t1 = time.perf_counter()
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_text})

        prompt = self._llm_tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        response_text = generate(
            self._llm_model,
            self._llm_tokenizer,
            prompt=prompt,
            max_tokens=512,
            sampler=make_sampler(temp=0.7),
        )
        self._timings["llm"] = (time.perf_counter() - t1) * 1000
        self._last_transcript = response_text.strip()

        if not self._last_transcript:
            logger.warning("LLM returned empty response")
            return

        logger.info(f"  LLM ({self._timings['llm']:.0f}ms): {self._last_transcript[:80]}")

        # --- Stage 3: TTS (Marvis) ---
        t2 = time.perf_counter()
        first_chunk = True

        try:
            # Try mlx-audio interface (same as Kokoro)
            for result in self._tts_model.generate(
                text=self._last_transcript,
                voice="af_heart",
                speed=1.0,
            ):
                audio_chunk = np.array(result.audio).flatten().astype(np.float32)
                if len(audio_chunk) > 0:
                    if first_chunk:
                        self._timings["tts"] = (time.perf_counter() - t2) * 1000
                        first_chunk = False
                    yield AudioChunk(audio=audio_chunk, sample_rate=MARVIS_SR)
        except (AttributeError, TypeError):
            # Marvis might have a different API
            try:
                audio_out = self._tts_model.synthesize(self._last_transcript)
                audio_np = np.array(audio_out).flatten().astype(np.float32)
                self._timings["tts"] = (time.perf_counter() - t2) * 1000
                if len(audio_np) > 0:
                    yield AudioChunk(audio=audio_np, sample_rate=MARVIS_SR)
            except Exception as e:
                self._timings["tts"] = (time.perf_counter() - t2) * 1000
                raise RuntimeError(f"Marvis TTS generation failed: {e}")

        if first_chunk:
            self._timings["tts"] = (time.perf_counter() - t2) * 1000
            logger.warning("Marvis TTS produced no audio")

    def get_last_transcript(self) -> str:
        return self._last_transcript
