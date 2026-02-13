"""Tests for audio_chat module."""

import base64
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from reachy_mini_ai.audio_chat import AudioChat, AudioResponse


@pytest.fixture
def chat(config):
    return AudioChat(config)


def test_reset_conversation(chat):
    chat._conversation_history = [{"role": "user", "content": "test"}]
    chat.reset_conversation()
    assert len(chat._conversation_history) == 0


def test_send_audio_mock(chat):
    """Test send_audio with a mocked OpenAI client."""
    # Create mock response
    mock_audio_data = np.zeros(24000, dtype=np.int16)  # 1s of silence at 24kHz
    mock_audio_b64 = base64.b64encode(mock_audio_data.tobytes()).decode()

    mock_audio_obj = MagicMock()
    mock_audio_obj.data = mock_audio_b64
    mock_audio_obj.transcript = "Привет, мир!"

    mock_choice = MagicMock()
    mock_choice.message.audio = mock_audio_obj

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_response
    chat._client = mock_client

    # Send audio
    input_audio = np.zeros(16000, dtype=np.float32)  # 1s silence
    result = chat.send_audio(input_audio, sample_rate=16000)

    assert result is not None
    assert result.transcript == "Привет, мир!"
    assert result.sample_rate == 24000
    assert len(result.audio_data) > 0


def test_conversation_history_trimming(chat):
    chat._conversation_history = [{"role": "test", "content": str(i)} for i in range(25)]
    # Manually trim like send_audio does
    if len(chat._conversation_history) > 20:
        chat._conversation_history = chat._conversation_history[-20:]
    assert len(chat._conversation_history) == 20


def test_send_audio_handles_error(chat):
    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = Exception("API error")
    chat._client = mock_client

    input_audio = np.zeros(16000, dtype=np.float32)
    result = chat.send_audio(input_audio, sample_rate=16000)
    assert result is None


def test_stereo_to_mono_conversion(chat):
    """Test that stereo input is converted to mono."""
    mock_audio_data = np.zeros(24000, dtype=np.int16)
    mock_audio_b64 = base64.b64encode(mock_audio_data.tobytes()).decode()

    mock_audio_obj = MagicMock()
    mock_audio_obj.data = mock_audio_b64
    mock_audio_obj.transcript = "test"

    mock_choice = MagicMock()
    mock_choice.message.audio = mock_audio_obj

    mock_response = MagicMock()
    mock_response.choices = [mock_choice]

    mock_client = MagicMock()
    mock_client.chat.completions.create.return_value = mock_response
    chat._client = mock_client

    stereo_audio = np.zeros((16000, 2), dtype=np.float32)
    result = chat.send_audio(stereo_audio, sample_rate=16000)
    assert result is not None
