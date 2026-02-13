"""Tests for wake_word module."""

import json
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from reachy_mini_ai.wake_word import WakeWordDetector


@pytest.fixture
def detected_keywords():
    return []


@pytest.fixture
def detector(config, detected_keywords):
    def on_wake(keyword):
        detected_keywords.append(keyword)

    return WakeWordDetector(config, on_wake)


def test_feed_audio_when_inactive(detector):
    audio = np.zeros(1600, dtype=np.float32)
    assert detector.feed_audio(audio) is False


def test_keyword_detection_in_text(detector, detected_keywords):
    """Test _check_keywords directly."""
    detector._active = True
    # Mock recognizer to avoid needing Vosk model
    detector._recognizer = MagicMock()

    assert detector._check_keywords("привет робот как дела") is True
    assert len(detected_keywords) == 1
    assert detected_keywords[0] == "робот"


def test_keyword_клавдия(detector, detected_keywords):
    detector._active = True
    detector._recognizer = MagicMock()

    assert detector._check_keywords("клавдия расскажи") is True
    assert detected_keywords[0] == "клавдия"


def test_keyword_ричи(detector, detected_keywords):
    detector._active = True
    detector._recognizer = MagicMock()

    assert detector._check_keywords("эй ричи") is True
    assert detected_keywords[0] == "ричи"


def test_no_keyword(detector, detected_keywords):
    detector._active = True
    detector._recognizer = MagicMock()

    assert detector._check_keywords("просто разговор") is False
    assert len(detected_keywords) == 0


def test_empty_text(detector, detected_keywords):
    detector._active = True
    detector._recognizer = MagicMock()

    assert detector._check_keywords("") is False
    assert len(detected_keywords) == 0


def test_feed_audio_with_mock_vosk(detector, detected_keywords):
    """Test feed_audio with a mocked Vosk recognizer."""
    detector._active = True
    mock_recognizer = MagicMock()
    # Simulate Vosk returning a result with wake word
    mock_recognizer.AcceptWaveform.return_value = True
    mock_recognizer.Result.return_value = json.dumps({"text": "привет ричи"})
    detector._recognizer = mock_recognizer

    audio = np.zeros(1600, dtype=np.float32)
    assert detector.feed_audio(audio) is True
    assert len(detected_keywords) == 1


def test_feed_audio_partial_result(detector, detected_keywords):
    """Test detection from partial results."""
    detector._active = True
    mock_recognizer = MagicMock()
    mock_recognizer.AcceptWaveform.return_value = False
    mock_recognizer.PartialResult.return_value = json.dumps({"partial": "робот"})
    detector._recognizer = mock_recognizer

    audio = np.zeros(1600, dtype=np.float32)
    assert detector.feed_audio(audio) is True
    assert detected_keywords[0] == "робот"
