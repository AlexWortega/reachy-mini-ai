"""Tests for config module."""

import os

from reachy_mini_ai.config import Config


def test_config_defaults():
    config = Config()
    assert config.sample_rate == 16000
    assert "клавдия" in config.wake_word_keywords
    assert "робот" in config.wake_word_keywords
    assert "ричи" in config.wake_word_keywords
    assert config.face_recognition_tolerance == 0.6
    assert config.voice_recognition_threshold == 0.75


def test_config_from_env(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-123")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-456")
    config = Config()
    assert config.openrouter_api_key == "or-test-123"
    assert config.openai_api_key == "sk-test-456"


def test_config_validate_missing():
    config = Config(openrouter_api_key="", openai_api_key="")
    missing = config.validate()
    assert len(missing) == 1
    assert "OPENROUTER_API_KEY" in missing[0]


def test_config_validate_ok():
    config = Config(openrouter_api_key="key1")
    missing = config.validate()
    assert len(missing) == 0


def test_effective_api_key_prefers_openrouter():
    config = Config(openrouter_api_key="or-key", openai_api_key="oai-key")
    assert config.effective_api_key == "or-key"


def test_effective_api_key_fallback():
    config = Config(openrouter_api_key="", openai_api_key="oai-key")
    assert config.effective_api_key == "oai-key"


def test_effective_base_url():
    config = Config(openrouter_api_key="or-key")
    assert config.effective_base_url == "https://openrouter.ai/api/v1"

    config2 = Config(openrouter_api_key="", openai_api_key="oai-key")
    assert config2.effective_base_url is None
