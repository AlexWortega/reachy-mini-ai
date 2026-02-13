"""Wake word detection using Vosk for Russian speech recognition."""

import json
import logging
import threading
from typing import Callable, Optional

import numpy as np
import numpy.typing as npt
import scipy.signal

from .config import Config

logger = logging.getLogger(__name__)


class WakeWordDetector:
    """Continuously processes audio chunks and fires a callback on wake word detection."""

    def __init__(self, config: Config, on_wake: Callable[[str], None]) -> None:
        self._config = config
        self._on_wake = on_wake
        self._model = None
        self._recognizer = None
        self._active = False
        self._lock = threading.Lock()
        self._feed_count = 0
        self._device_sample_rate: int = config.sample_rate  # will be set by app
        self._last_partial = ""

    @property
    def device_sample_rate(self) -> int:
        return self._device_sample_rate

    @device_sample_rate.setter
    def device_sample_rate(self, rate: int) -> None:
        self._device_sample_rate = rate
        logger.info(f"Wake word detector: device sample rate set to {rate} Hz")

    def start(self) -> None:
        try:
            from vosk import KaldiRecognizer, Model, SetLogLevel

            SetLogLevel(-1)
            self._model = Model(self._config.vosk_model_path)
            self._recognizer = KaldiRecognizer(self._model, self._config.sample_rate)
            self._recognizer.SetWords(True)
            self._active = True
            logger.info(
                f"Wake word detector started. Keywords: {self._config.wake_word_keywords}"
            )
        except ImportError:
            logger.warning("Vosk not installed. Wake word detection disabled.")
            self._active = False
        except Exception as e:
            logger.warning(f"Wake word detector failed to start: {e}")
            self._active = False

    def stop(self) -> None:
        self._active = False
        self._recognizer = None
        self._model = None
        logger.info("Wake word detector stopped.")

    def feed_audio(self, audio_chunk: npt.NDArray[np.float32]) -> bool:
        """Process an audio chunk. Returns True if wake word detected."""
        if not self._active or self._recognizer is None:
            return False

        # Convert to mono
        if audio_chunk.ndim == 2:
            mono = audio_chunk[:, 0]
        else:
            mono = audio_chunk

        # Resample if device rate differs from Vosk's expected rate
        target_rate = self._config.sample_rate
        if self._device_sample_rate != target_rate and len(mono) > 0:
            num_samples = int(len(mono) * target_rate / self._device_sample_rate)
            if num_samples > 0:
                mono = scipy.signal.resample(mono, num_samples).astype(np.float32)

        # Log audio stats periodically
        self._feed_count += 1
        if self._feed_count % 100 == 0:
            rms = float(np.sqrt(np.mean(mono**2)))
            max_val = float(np.max(np.abs(mono)))
            logger.info(
                f"🔊 Wake word audio (resampled to {target_rate}Hz): samples={len(mono)}, "
                f"rms={rms:.6f}, max={max_val:.6f}, feed_count={self._feed_count}"
            )

        int16_data = (mono * 32767).astype(np.int16).tobytes()

        with self._lock:
            if self._recognizer.AcceptWaveform(int16_data):
                result = json.loads(self._recognizer.Result())
                text = result.get("text", "").lower()
                if text:
                    logger.info(f"🗣️ Vosk FINAL: '{text}'")
                if self._check_keywords(text):
                    return True
            else:
                partial = json.loads(self._recognizer.PartialResult())
                partial_text = partial.get("partial", "").lower()
                if partial_text and partial_text != self._last_partial:
                    self._last_partial = partial_text
                    logger.info(f"🗣️ Vosk partial: '{partial_text}'")
                if self._check_keywords(partial_text):
                    return True
        return False

    def _check_keywords(self, text: str) -> bool:
        if not text:
            return False
        for keyword in self._config.wake_word_keywords:
            if keyword in text:
                logger.info(f"✅ Wake word detected: '{keyword}' in '{text}'")
                if self._recognizer is not None:
                    self._recognizer.Reset()
                self._on_wake(keyword)
                return True
        return False
