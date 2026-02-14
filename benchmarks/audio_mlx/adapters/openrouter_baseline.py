"""OpenRouter GPT-4o-audio-mini baseline adapter."""

import logging
import os
import queue
from typing import Iterator, Optional

import numpy as np
import numpy.typing as npt

from .base import AudioChunk, AudioModelAdapter

logger = logging.getLogger(__name__)


class OpenRouterBaseline(AudioModelAdapter):
    """Wraps the existing AudioChat to benchmark the cloud baseline."""

    def __init__(self) -> None:
        self._chat = None
        self._last_transcript = ""

    @property
    def name(self) -> str:
        return "GPT-4o-audio-mini (OpenRouter)"

    @property
    def model_type(self) -> str:
        return "end_to_end"

    def load(self) -> None:
        from reachy_mini_ai.config import Config

        config = Config(
            openrouter_api_key=os.environ.get("OPENROUTER_API_KEY", ""),
            openai_api_key=os.environ.get("OPENAI_API_KEY", ""),
        )
        if not config.effective_api_key:
            raise RuntimeError("OPENROUTER_API_KEY or OPENAI_API_KEY required for baseline")

        from reachy_mini_ai.audio_chat import AudioChat

        self._chat = AudioChat(config)

    def unload(self) -> None:
        self._chat = None

    def generate_streaming(
        self,
        audio_input: npt.NDArray[np.float32],
        sample_rate: int,
        system_prompt: str = "",
    ) -> Iterator[AudioChunk]:
        if self._chat is None:
            raise RuntimeError("Model not loaded")

        self._last_transcript = ""
        streaming = self._chat.send_audio_streaming(
            audio_data=audio_input,
            sample_rate=sample_rate,
            system_message=system_prompt,
        )

        while True:
            try:
                chunk = streaming.audio_queue.get(timeout=60.0)
            except queue.Empty:
                break
            if chunk is None:
                break
            yield AudioChunk(audio=chunk, sample_rate=streaming.sample_rate)

        streaming.wait_done(timeout=5.0)
        self._last_transcript = streaming.transcript
        if streaming.error:
            raise RuntimeError(streaming.error)

    def get_last_transcript(self) -> str:
        return self._last_transcript
