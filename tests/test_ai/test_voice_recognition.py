"""Tests for voice_recognition_mod module."""

import sqlite3

import numpy as np
import pytest

from reachy_mini_ai.voice_recognition_mod import VoiceRecognitionSystem


@pytest.fixture
def voice_system(config, db_connection):
    # Create persons table
    db_connection.execute(
        """CREATE TABLE IF NOT EXISTS persons (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            first_seen REAL NOT NULL,
            last_seen REAL NOT NULL,
            is_confirmed INTEGER NOT NULL DEFAULT 1
        )"""
    )
    db_connection.commit()

    # Mock the VoiceEncoder to avoid downloading the model
    system = VoiceRecognitionSystem(config)
    system._db = db_connection
    system._db.execute(
        """CREATE TABLE IF NOT EXISTS voice_prints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            person_id INTEGER NOT NULL,
            embedding BLOB NOT NULL,
            created_at REAL NOT NULL,
            FOREIGN KEY(person_id) REFERENCES persons(id)
        )"""
    )
    system._db.commit()
    # Don't call start() to avoid loading Resemblyzer model
    yield system


def test_register_voice(voice_system, db_connection):
    db_connection.execute(
        "INSERT INTO persons (name, first_seen, last_seen, is_confirmed) VALUES (?, 0, 0, 1)",
        ("Alice",),
    )
    db_connection.commit()

    embedding = np.random.randn(256).astype(np.float32)
    result = voice_system.register_voice(1, embedding)
    assert result is True
    assert len(voice_system._known_embeddings) == 1


def test_register_multiple_voices(voice_system, db_connection):
    for i in range(3):
        db_connection.execute(
            "INSERT INTO persons (name, first_seen, last_seen, is_confirmed) VALUES (?, 0, 0, 1)",
            (f"Person{i}",),
        )
    db_connection.commit()

    for i in range(3):
        embedding = np.random.randn(256).astype(np.float32)
        voice_system.register_voice(i + 1, embedding)

    assert len(voice_system._known_embeddings) == 3


def test_cosine_similarity_logic():
    """Test that cosine similarity works as expected for identification."""
    # Same vector should have similarity ~1.0
    a = np.random.randn(256).astype(np.float32)
    a_norm = a / (np.linalg.norm(a) + 1e-10)
    similarity = float(np.dot(a_norm, a_norm))
    assert similarity > 0.99

    # Orthogonal vectors should have similarity ~0.0
    b = np.zeros(256, dtype=np.float32)
    b[0] = 1.0
    c = np.zeros(256, dtype=np.float32)
    c[1] = 1.0
    similarity = float(np.dot(b, c))
    assert abs(similarity) < 0.01
