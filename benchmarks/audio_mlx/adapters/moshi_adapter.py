"""Moshi 9B MLX adapter — end-to-end speech-to-speech."""

import logging
from typing import Iterator

import numpy as np
import numpy.typing as npt

from .base import AudioChunk, AudioModelAdapter

logger = logging.getLogger(__name__)

MOSHI_SR = 24000  # Mimi codec native sample rate
FRAME_SIZE = 1920  # 80ms at 24kHz


def _resample(audio: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    """Resample via linear interpolation."""
    if src_sr == dst_sr:
        return audio
    ratio = dst_sr / src_sr
    n_out = int(len(audio) * ratio)
    indices = np.linspace(0, len(audio) - 1, n_out)
    return np.interp(indices, np.arange(len(audio)), audio).astype(np.float32)


class MoshiAdapter(AudioModelAdapter):
    """Moshi 9B via moshi_mlx — full-duplex speech model."""

    def __init__(self, quantization: int = 4) -> None:
        self._q = quantization
        self._model = None
        self._audio_tokenizer = None
        self._text_tokenizer = None
        self._lm_config = None
        self._last_transcript = ""

        if quantization == 4:
            self._hf_repo = "kyutai/moshika-mlx-q4"
        elif quantization == 8:
            self._hf_repo = "kyutai/moshika-mlx-q8"
        else:
            self._hf_repo = "kyutai/moshika-mlx-bf16"

    @property
    def name(self) -> str:
        return f"Moshi 9B q{self._q}"

    @property
    def model_type(self) -> str:
        return "end_to_end"

    def load(self) -> None:
        try:
            import mlx.core as mx
            import mlx.nn as nn
            import rustymimi
            import sentencepiece
            from huggingface_hub import hf_hub_download

            from moshi_mlx import models, utils
        except ImportError as e:
            raise RuntimeError(
                f"Missing dependency for Moshi. Run: pip install moshi_mlx\n{e}"
            )

        # Use hardcoded config (same as local.py)
        self._lm_config = models.config_v0_1()

        # Download model weights
        if self._q == 4:
            model_file = hf_hub_download(self._hf_repo, "model.q4.safetensors")
        elif self._q == 8:
            model_file = hf_hub_download(self._hf_repo, "model.q8.safetensors")
        else:
            model_file = hf_hub_download(self._hf_repo, "model.safetensors")

        tokenizer_file = hf_hub_download(
            self._hf_repo, "tokenizer_spm_32k_3.model"
        )
        mimi_file = hf_hub_download(
            self._hf_repo, "tokenizer-e351c8d8-checkpoint125.safetensors"
        )

        # Build model
        mx.random.seed(299792458)
        self._model = models.Lm(self._lm_config)
        self._model.set_dtype(mx.bfloat16)

        if self._q in (4, 8):
            group_size = 32 if self._q == 4 else 64
            nn.quantize(self._model, bits=self._q, group_size=group_size)

        logger.info(f"Loading Moshi weights from {model_file}")
        self._model.load_weights(model_file, strict=True)

        # Load text tokenizer
        self._text_tokenizer = sentencepiece.SentencePieceProcessor(tokenizer_file)

        # Load audio tokenizer (Mimi via Rust) — non-streaming version
        num_codebooks = max(
            self._lm_config.generated_codebooks,
            self._lm_config.other_codebooks,
        )
        self._audio_tokenizer = rustymimi.Tokenizer(
            mimi_file, num_codebooks=num_codebooks
        )

        # Warmup
        logger.info("Warming up Moshi model...")
        self._model.warmup()
        logger.info("Moshi warmup done")

    def unload(self) -> None:
        self._model = None
        self._audio_tokenizer = None
        self._text_tokenizer = None

    def generate_streaming(
        self,
        audio_input: npt.NDArray[np.float32],
        sample_rate: int,
        system_prompt: str = "",
    ) -> Iterator[AudioChunk]:
        if self._model is None or self._audio_tokenizer is None:
            raise RuntimeError("Model not loaded")

        import mlx.core as mx
        from moshi_mlx import models, utils

        self._last_transcript = ""

        # Resample to 24kHz
        audio = _resample(audio_input, sample_rate, MOSHI_SR)

        # Pad with 1s of silence after prompt for processing
        pad_right = int(1.0 * MOSHI_SR)
        audio = np.pad(audio, (0, pad_right), mode="constant")

        # Reshape to (1, N) for mimi
        in_pcms = audio.reshape(1, -1)

        steps = in_pcms.shape[-1] // FRAME_SIZE
        if steps == 0:
            logger.warning("Input audio too short for Moshi")
            return

        generated_codebooks = self._lm_config.generated_codebooks
        other_codebooks = self._lm_config.other_codebooks

        gen = models.LmGen(
            model=self._model,
            max_steps=steps,
            text_sampler=utils.Sampler(top_k=25, temp=0.8),
            audio_sampler=utils.Sampler(top_k=250, temp=0.8),
            check=False,
        )

        transcript_parts = []

        for idx in range(steps):
            pcm_data = in_pcms[:, idx * FRAME_SIZE : (idx + 1) * FRAME_SIZE]

            # Encode input audio frame
            other_audio_tokens = self._audio_tokenizer.encode_step(
                pcm_data[None, 0:1]
            )
            other_audio_tokens = mx.array(other_audio_tokens).transpose(0, 2, 1)[
                :, :, :other_codebooks
            ]

            # Run LM step
            text_token = gen.step(other_audio_tokens[0])
            text_token = text_token[0].item()

            # Decode text token
            if text_token not in (0, 3):
                piece = self._text_tokenizer.id_to_piece(text_token)
                piece = piece.replace("\u2581", " ")
                transcript_parts.append(piece)

            # Decode audio tokens
            audio_tokens = gen.last_audio_tokens()
            if audio_tokens is not None and generated_codebooks > 0:
                audio_tokens_np = np.array(audio_tokens[:, :, None]).astype(np.uint32)
                out_pcm = self._audio_tokenizer.decode_step(audio_tokens_np)
                out_audio = np.array(out_pcm).flatten().astype(np.float32)
                if len(out_audio) > 0:
                    yield AudioChunk(audio=out_audio, sample_rate=MOSHI_SR)

        self._last_transcript = "".join(transcript_parts).strip()

    def get_last_transcript(self) -> str:
        return self._last_transcript
