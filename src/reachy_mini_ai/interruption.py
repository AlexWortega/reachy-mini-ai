"""Speech interruption detection during TTS playback."""

import logging
import threading

import numpy as np
import numpy.typing as npt

from .config import Config

logger = logging.getLogger(__name__)


class InterruptionDetector:
    """Monitors microphone input during playback to detect user interruptions.

    Uses simple energy-based VAD: if mic RMS exceeds threshold for
    consecutive frames, signals an interruption.
    """

    def __init__(self, config: Config) -> None:
        self._threshold = config.vad_energy_threshold * 1.5  # slightly higher for playback
        self._is_playing = False
        self._interrupted = threading.Event()
        self._consecutive_voice_frames = 0
        self._min_voice_frames = 4  # 4 consecutive frames above threshold

    @property
    def is_interrupted(self) -> bool:
        return self._interrupted.is_set()

    def start_monitoring(self) -> None:
        self._is_playing = True
        self._interrupted.clear()
        self._consecutive_voice_frames = 0

    def stop_monitoring(self) -> None:
        self._is_playing = False
        self._consecutive_voice_frames = 0

    def feed_audio(self, audio_chunk: npt.NDArray[np.float32]) -> bool:
        """Process a mic audio chunk during playback. Returns True if interruption detected."""
        if not self._is_playing or self._interrupted.is_set():
            return False

        if audio_chunk.ndim == 2:
            mono = audio_chunk[:, 0]
        else:
            mono = audio_chunk

        rms = float(np.sqrt(np.mean(mono**2)))

        if rms > self._threshold:
            self._consecutive_voice_frames += 1
            if self._consecutive_voice_frames >= self._min_voice_frames:
                logger.info(f"Interruption detected (RMS={rms:.4f})")
                self._interrupted.set()
                return True
        else:
            self._consecutive_voice_frames = 0

        return False

    def reset(self) -> None:
        self._interrupted.clear()
        self._consecutive_voice_frames = 0
