"""Tests for face_recognition_mod module."""

import sqlite3

import numpy as np
import pytest

from reachy_mini_ai.face_recognition_mod import FaceRecognitionSystem


@pytest.fixture
def face_system(config, db_connection):
    system = FaceRecognitionSystem(config)
    # Create persons table first (normally done by person_manager)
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
    system.start(db_connection)
    yield system
    system.stop()


def test_register_and_load(face_system, db_connection):
    # Create a person
    db_connection.execute(
        "INSERT INTO persons (name, first_seen, last_seen, is_confirmed) VALUES (?, 0, 0, 1)",
        ("Alice",),
    )
    db_connection.commit()

    # Register a fake encoding
    encoding = np.random.randn(128).astype(np.float64)
    result = face_system.register_face(1, encoding)
    assert result is True
    assert len(face_system._known_encodings) == 1
    assert face_system._known_person_ids[0] == 1


def test_register_multiple_faces(face_system, db_connection):
    for i in range(3):
        db_connection.execute(
            "INSERT INTO persons (name, first_seen, last_seen, is_confirmed) VALUES (?, 0, 0, 1)",
            (f"Person{i}",),
        )
    db_connection.commit()

    for i in range(3):
        encoding = np.random.randn(128).astype(np.float64)
        face_system.register_face(i + 1, encoding)

    assert len(face_system._known_encodings) == 3


def test_empty_system(face_system):
    assert len(face_system._known_encodings) == 0
    assert len(face_system._known_person_ids) == 0


def test_tolerance_setting(config):
    assert config.face_recognition_tolerance == 0.6
