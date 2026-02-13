"""Tests for interruption module."""

import numpy as np
import pytest

from reachy_mini_ai.interruption import InterruptionDetector


@pytest.fixture
def detector(config):
    return InterruptionDetector(config)


def test_not_interrupted_when_not_monitoring(detector):
    loud = np.ones(1600, dtype=np.float32) * 0.5
    assert detector.feed_audio(loud) is False


def test_no_interruption_on_silence(detector):
    detector.start_monitoring()
    silence = np.zeros(1600, dtype=np.float32)
    assert detector.feed_audio(silence) is False
    assert not detector.is_interrupted


def test_interruption_after_consecutive_frames(detector):
    detector.start_monitoring()
    loud = np.ones(1600, dtype=np.float32) * 0.1  # Above default 0.015 threshold
    # Need 3 consecutive frames
    assert detector.feed_audio(loud) is False
    assert detector.feed_audio(loud) is False
    assert detector.feed_audio(loud) is True
    assert detector.is_interrupted


def test_reset_clears_state(detector):
    detector.start_monitoring()
    loud = np.ones(1600, dtype=np.float32) * 0.1
    for _ in range(3):
        detector.feed_audio(loud)
    assert detector.is_interrupted
    detector.reset()
    assert not detector.is_interrupted


def test_non_consecutive_frames_dont_trigger(detector):
    detector.start_monitoring()
    loud = np.ones(1600, dtype=np.float32) * 0.1
    silence = np.zeros(1600, dtype=np.float32)
    # Alternate loud/silence — should NOT trigger
    detector.feed_audio(loud)
    detector.feed_audio(loud)
    detector.feed_audio(silence)  # Resets counter
    detector.feed_audio(loud)
    assert not detector.is_interrupted


def test_stereo_audio(detector):
    detector.start_monitoring()
    stereo = np.ones((1600, 2), dtype=np.float32) * 0.1
    for _ in range(3):
        detector.feed_audio(stereo)
    assert detector.is_interrupted


def test_stop_monitoring_prevents_detection(detector):
    detector.start_monitoring()
    detector.stop_monitoring()
    loud = np.ones(1600, dtype=np.float32) * 0.5
    for _ in range(5):
        detector.feed_audio(loud)
    assert not detector.is_interrupted
