"""CSM adapter: Whisper STT + Sesame CSM 1B TTS."""

import logging
import time
from typing import Iterator

import numpy as np
import numpy.typing as npt

from .base import AudioChunk, AudioModelAdapter

logger = logging.getLogger(__name__)

WHISPER_MODEL = "mlx-community/whisper-small-mlx"
CSM_REPO = "senstella/csm-1b-mlx"
CSM_SR = 24000


class CSMAdapter(AudioModelAdapter):
    """Whisper (STT) → Sesame CSM 1B (conversational TTS)."""

    def __init__(self) -> None:
        self._csm = None
        self._last_transcript = ""
        self._timings: dict[str, float] = {}
        self._conversation_context: list = []

    @property
    def name(self) -> str:
        return "CSM 1B (Whisper + Sesame)"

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

        # Load CSM
        try:
            from csm_mlx import CSM, csm_1b
            from huggingface_hub import hf_hub_download

            logger.info(f"Loading CSM: {CSM_REPO}")
            self._csm = CSM(csm_1b())
            weight = hf_hub_download(repo_id=CSM_REPO, filename="ckpt.safetensors")
            self._csm.load_weights(weight)
            logger.info("CSM loaded")
        except ImportError:
            raise RuntimeError("csm-mlx not installed. Run: pip install csm-mlx")
        except Exception as e:
            raise RuntimeError(f"Failed to load CSM: {e}")

    def unload(self) -> None:
        self._csm = None
        self._conversation_context = []

    def generate_streaming(
        self,
        audio_input: npt.NDArray[np.float32],
        sample_rate: int,
        system_prompt: str = "",
    ) -> Iterator[AudioChunk]:
        if self._csm is None:
            raise RuntimeError("Model not loaded")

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

        # --- Stage 2: TTS via CSM (text → speech directly, no separate LLM) ---
        t1 = time.perf_counter()

        try:
            from csm_mlx import generate, Segment
            import mlx.core as mx

            # Build context: include user audio as context turn
            # Resample to 24kHz if needed
            if sample_rate != CSM_SR:
                ratio = CSM_SR / sample_rate
                n_out = int(len(audio_input) * ratio)
                indices = np.linspace(0, len(audio_input) - 1, n_out)
                user_audio = np.interp(
                    indices, np.arange(len(audio_input)), audio_input
                ).astype(np.float32)
            else:
                user_audio = audio_input

            context = [
                Segment(
                    speaker=0,
                    text=user_text,
                    audio=mx.array(user_audio),
                ),
            ]

            # Generate response
            response_text = f"Вы сказали: {user_text}"
            self._last_transcript = response_text

            audio = generate(
                self._csm,
                text=response_text,
                speaker=1,
                context=context,
                max_audio_length_ms=10_000,
            )

            self._timings["tts"] = (time.perf_counter() - t1) * 1000

            audio_np = np.asarray(audio).flatten().astype(np.float32)

            if len(audio_np) > 0:
                # Yield in chunks for streaming simulation
                chunk_size = CSM_SR  # 1 second chunks
                for i in range(0, len(audio_np), chunk_size):
                    chunk = audio_np[i : i + chunk_size]
                    yield AudioChunk(audio=chunk, sample_rate=CSM_SR)
            else:
                logger.warning("CSM produced no audio")

        except Exception as e:
            self._timings["tts"] = (time.perf_counter() - t1) * 1000
            raise RuntimeError(f"CSM generation failed: {e}")

    def get_last_transcript(self) -> str:
        return self._last_transcript
