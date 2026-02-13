"""Tests for person_manager module."""

import numpy as np
import pytest

from reachy_mini_ai.face_recognition_mod import DetectedFace
from reachy_mini_ai.memory import MemoryStore
from reachy_mini_ai.person_manager import PersonManager
from reachy_mini_ai.voice_recognition_mod import SpeakerMatch


@pytest.fixture
def memory(config):
    store = MemoryStore(config)
    store.start()
    yield store
    store.stop()


@pytest.fixture
def person_mgr(config):
    mgr = PersonManager(config)
    mgr.start()
    yield mgr
    mgr.stop()


def test_register_new_person(person_mgr, memory):
    # Simulate pending face encoding
    person_mgr._pending_face_encoding = np.random.randn(128).astype(np.float64)
    person_mgr._pending_voice_embedding = np.random.randn(256).astype(np.float32)
    person_mgr._pending_new_person = True

    person = person_mgr.register_new_person("Алиса", memory)
    assert person.name == "Алиса"
    assert person.id > 0
    assert person.is_confirmed is True
    assert not person_mgr.is_pending_new_person


def test_identify_known_face(person_mgr, memory):
    # Register a person first
    encoding = np.random.randn(128).astype(np.float64)
    person_mgr._pending_face_encoding = encoding
    person_mgr._pending_new_person = True
    person = person_mgr.register_new_person("Боб", memory)

    # Now identify with similar face
    detected_face = DetectedFace(
        person_id=person.id,
        confidence=0.85,
        bbox=(10, 100, 100, 10),
        encoding=encoding,
    )
    result = person_mgr.identify([detected_face], None, memory)
    assert result is not None
    assert result.name == "Боб"
    assert result.source == "face"


def test_identify_unknown_person(person_mgr, memory):
    detected_face = DetectedFace(
        person_id=None,
        confidence=0.0,
        bbox=(10, 100, 100, 10),
        encoding=np.random.randn(128).astype(np.float64),
    )
    result = person_mgr.identify([detected_face], None, memory)
    assert result is None
    assert person_mgr.is_pending_new_person


def test_identify_by_voice(person_mgr, memory):
    embedding = np.random.randn(256).astype(np.float32)
    person_mgr._pending_voice_embedding = embedding
    person_mgr._pending_new_person = True
    person = person_mgr.register_new_person("Катя", memory)

    speaker = SpeakerMatch(
        person_id=person.id,
        confidence=0.9,
        embedding=embedding,
    )
    result = person_mgr.identify([], speaker, memory)
    assert result is not None
    assert result.name == "Катя"
    assert result.source == "voice"


def test_identify_both_agree(person_mgr, memory):
    face_enc = np.random.randn(128).astype(np.float64)
    voice_emb = np.random.randn(256).astype(np.float32)
    person_mgr._pending_face_encoding = face_enc
    person_mgr._pending_voice_embedding = voice_emb
    person_mgr._pending_new_person = True
    person = person_mgr.register_new_person("Дима", memory)

    detected_face = DetectedFace(
        person_id=person.id, confidence=0.8,
        bbox=(0, 0, 0, 0), encoding=face_enc,
    )
    speaker = SpeakerMatch(
        person_id=person.id, confidence=0.85,
        embedding=voice_emb,
    )
    result = person_mgr.identify([detected_face], speaker, memory)
    assert result is not None
    assert result.name == "Дима"
    assert result.source == "both"


def test_list_persons(person_mgr, memory):
    person_mgr._pending_new_person = True
    person_mgr.register_new_person("A", memory)
    person_mgr._pending_new_person = True
    person_mgr.register_new_person("B", memory)

    persons = person_mgr.list_persons()
    assert len(persons) == 2
    names = {p["name"] for p in persons}
    assert names == {"A", "B"}


def test_facts_loaded_for_known_person(person_mgr, memory):
    person_mgr._pending_new_person = True
    person = person_mgr.register_new_person("Лена", memory)

    memory.store_fact("лена", "Любит музыку")
    memory.store_fact("лена", "Работает учителем")

    # Re-identify
    detected_face = DetectedFace(
        person_id=person.id, confidence=0.9,
        bbox=(0, 0, 0, 0),
        encoding=np.random.randn(128).astype(np.float64),
    )
    result = person_mgr.identify([detected_face], None, memory)
    assert result is not None
    assert len(result.facts) >= 2
    assert any("музыку" in f for f in result.facts)
