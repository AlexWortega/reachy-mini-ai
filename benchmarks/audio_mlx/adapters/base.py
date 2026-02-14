"""Abstract base class for audio model adapters."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Iterator, Optional

import numpy as np
import numpy.typing as npt


@dataclass
class AudioChunk:
    """A single chunk of generated audio."""

    audio: npt.NDArray[np.float32]  # mono float32
    sample_rate: int


@dataclass
class GenerationResult:
    """Complete result from a model generation."""

    chunks: list[AudioChunk] = field(default_factory=list)
    transcript: str = ""
    error: Optional[str] = None

    @property
    def full_audio(self) -> Optional[npt.NDArray[np.float32]]:
        if not self.chunks:
            return None
        return np.concatenate([c.audio for c in self.chunks])

    @property
    def sample_rate(self) -> int:
        return self.chunks[0].sample_rate if self.chunks else 24000

    @property
    def duration_seconds(self) -> float:
        audio = self.full_audio
        if audio is None:
            return 0.0
        return len(audio) / self.sample_rate


class AudioModelAdapter(ABC):
    """Unified interface for all audio model backends."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable model name."""

    @property
    @abstractmethod
    def model_type(self) -> str:
        """'end_to_end' or 'pipeline'."""

    @abstractmethod
    def load(self) -> None:
        """Load model weights into memory."""

    @abstractmethod
    def unload(self) -> None:
        """Release model weights."""

    @abstractmethod
    def generate_streaming(
        self,
        audio_input: npt.NDArray[np.float32],
        sample_rate: int,
        system_prompt: str = "",
    ) -> Iterator[AudioChunk]:
        """Generate audio response, yielding chunks as available."""

    @abstractmethod
    def get_last_transcript(self) -> str:
        """Return transcript from the most recent generate call."""

    def generate(
        self,
        audio_input: npt.NDArray[np.float32],
        sample_rate: int,
        system_prompt: str = "",
    ) -> GenerationResult:
        """Non-streaming convenience wrapper."""
        result = GenerationResult()
        try:
            for chunk in self.generate_streaming(audio_input, sample_rate, system_prompt):
                result.chunks.append(chunk)
            result.transcript = self.get_last_transcript()
        except Exception as e:
            result.error = str(e)
        return result

    @property
    def stage_timings(self) -> dict[str, float]:
        """Pipeline stage breakdown. Empty for end-to-end models."""
        return {}
