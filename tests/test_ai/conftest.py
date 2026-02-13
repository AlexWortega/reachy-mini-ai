"""Shared test fixtures for reachy_mini_ai tests."""

import os
import sqlite3
import tempfile

import pytest

from reachy_mini_ai.config import Config


@pytest.fixture
def config(tmp_path):
    """Config with a temporary database path."""
    db_path = str(tmp_path / "test_brain.db")
    return Config(
        openrouter_api_key="test-key",
        tavily_api_key="test-key",
        db_path=db_path,
        vosk_model_path="/tmp/fake_vosk_model",
        skills_config_path=str(tmp_path / "skills.yaml"),
    )


@pytest.fixture
def db_connection(config):
    """Shared SQLite connection for tests that need a database."""
    from pathlib import Path

    Path(config.db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(config.db_path, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")
    yield conn
    conn.close()
