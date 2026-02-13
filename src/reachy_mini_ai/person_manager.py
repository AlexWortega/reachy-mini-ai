"""Unified person identification combining face and voice recognition."""

import logging
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import numpy.typing as npt

from .config import Config
from .face_recognition_mod import DetectedFace, FaceRecognitionSystem
from .memory import MemoryStore
from .voice_recognition_mod import SpeakerMatch, VoiceRecognitionSystem

logger = logging.getLogger(__name__)


@dataclass
class PersonInfo:
    """Information about a recognized person."""

    id: int
    name: str
    confidence: float
    source: str  # "face", "voice", "both"
    is_confirmed: bool
    facts: list[str] = field(default_factory=list)


class PersonManager:
    """Manages person identification, registration, and the new-person flow.

    Combines face + voice recognition into a unified person identity system.
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        self._db: Optional[sqlite3.Connection] = None
        self.face_system = FaceRecognitionSystem(config)
        self.voice_system = VoiceRecognitionSystem(config)
        self._current_person: Optional[PersonInfo] = None
        self._pending_face_encoding: Optional[npt.NDArray[np.float64]] = None
        self._pending_voice_embedding: Optional[npt.NDArray[np.float32]] = None
        self._pending_new_person = False

    def start(self) -> None:
        Path(self._config.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self._config.db_path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS persons (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                first_seen REAL NOT NULL,
                last_seen REAL NOT NULL,
                is_confirmed INTEGER NOT NULL DEFAULT 1
            )"""
        )
        self._db.commit()
        self.face_system.start(self._db)
        self.voice_system.start(self._db)
        logger.info("Person manager started.")

    def stop(self) -> None:
        self.face_system.stop()
        self.voice_system.stop()
        if self._db:
            self._db.close()
            self._db = None

    @property
    def current_person(self) -> Optional[PersonInfo]:
        return self._current_person

    @property
    def is_pending_new_person(self) -> bool:
        return self._pending_new_person

    @is_pending_new_person.setter
    def is_pending_new_person(self, value: bool) -> None:
        self._pending_new_person = value

    def identify(
        self,
        detected_faces: list[DetectedFace],
        speaker_match: Optional[SpeakerMatch],
        memory: MemoryStore,
    ) -> Optional[PersonInfo]:
        """Identify the current person from face and/or voice data.

        Returns PersonInfo if identified, None if unknown (triggers new person flow).
        """
        face_person_id: Optional[int] = None
        face_confidence = 0.0
        best_face: Optional[DetectedFace] = None

        # Get best face match
        for face in detected_faces:
            if face.person_id is not None and face.confidence > face_confidence:
                face_person_id = face.person_id
                face_confidence = face.confidence
                best_face = face

        # Store face encoding for potential registration
        if detected_faces and not detected_faces[0].person_id:
            self._pending_face_encoding = detected_faces[0].encoding

        voice_person_id: Optional[int] = None
        voice_confidence = 0.0
        if speaker_match and speaker_match.person_id is not None:
            voice_person_id = speaker_match.person_id
            voice_confidence = speaker_match.confidence

        # Store voice embedding for potential registration
        if speaker_match and speaker_match.person_id is None:
            self._pending_voice_embedding = speaker_match.embedding

        # Determine identity
        person_id: Optional[int] = None
        source = ""
        confidence = 0.0

        if face_person_id and voice_person_id:
            if face_person_id == voice_person_id:
                # Both agree — high confidence
                person_id = face_person_id
                source = "both"
                confidence = max(face_confidence, voice_confidence)
            else:
                # Conflict — trust higher confidence
                if face_confidence >= voice_confidence:
                    person_id = face_person_id
                    source = "face"
                    confidence = face_confidence
                else:
                    person_id = voice_person_id
                    source = "voice"
                    confidence = voice_confidence
        elif face_person_id:
            person_id = face_person_id
            source = "face"
            confidence = face_confidence
            # If we have a new voice embedding, register it for this known face person
            if speaker_match and speaker_match.person_id is None and speaker_match.embedding is not None:
                self.voice_system.register_voice(person_id, speaker_match.embedding)
                self._pending_voice_embedding = None
        elif voice_person_id:
            person_id = voice_person_id
            source = "voice"
            confidence = voice_confidence
            # If we have a new face encoding, register it for this known voice person
            if best_face is None and detected_faces:
                self.face_system.register_face(person_id, detected_faces[0].encoding)
                self._pending_face_encoding = None

        if person_id is not None:
            # Known person — update last_seen and load info
            self._pending_new_person = False
            person_info = self._load_person_info(person_id, source, confidence, memory)
            self._current_person = person_info
            self._update_last_seen(person_id)
            return person_info

        # Unknown person — check if we have any biometric data
        if detected_faces or (speaker_match and speaker_match.embedding is not None):
            self._pending_new_person = True
            self._current_person = None
            return None

        return self._current_person  # No new data, keep previous

    def register_new_person(self, name: str, memory: MemoryStore) -> PersonInfo:
        """Register a new person with pending face/voice data."""
        if not self._db:
            raise RuntimeError("Person manager not started.")

        now = time.time()
        cursor = self._db.execute(
            "INSERT INTO persons (name, first_seen, last_seen, is_confirmed) VALUES (?, ?, ?, 1)",
            (name, now, now),
        )
        self._db.commit()
        person_id = cursor.lastrowid or 0

        # Register pending biometrics
        if self._pending_face_encoding is not None:
            self.face_system.register_face(person_id, self._pending_face_encoding)
            self._pending_face_encoding = None

        if self._pending_voice_embedding is not None:
            self.voice_system.register_voice(person_id, self._pending_voice_embedding)
            self._pending_voice_embedding = None

        self._pending_new_person = False

        # Store initial fact
        memory.store_fact(name.lower(), f"Впервые встречен(а) {time.strftime('%Y-%m-%d %H:%M')}")

        person_info = PersonInfo(
            id=person_id,
            name=name,
            confidence=1.0,
            source="registered",
            is_confirmed=True,
            facts=[],
        )
        self._current_person = person_info
        logger.info(f"Registered new person: {name} (id={person_id})")
        return person_info

    def retry_recognition_relaxed(
        self,
        detected_faces: list[DetectedFace],
        speaker_match: Optional[SpeakerMatch],
        memory: MemoryStore,
    ) -> Optional[PersonInfo]:
        """Retry recognition with relaxed thresholds (for 'I'm not new' case)."""
        relaxed_face_tolerance = self._config.face_recognition_tolerance * 1.3
        relaxed_voice_threshold = self._config.voice_recognition_threshold * 0.85

        for face in detected_faces:
            if not self.face_system._known_encodings:
                continue
            import face_recognition as fr

            distances = fr.face_distance(self.face_system._known_encodings, face.encoding)
            best_idx = int(np.argmin(distances))
            if float(distances[best_idx]) < relaxed_face_tolerance:
                person_id = self.face_system._known_person_ids[best_idx]
                info = self._load_person_info(person_id, "face", 1.0 - float(distances[best_idx]), memory)
                self._current_person = info
                self._pending_new_person = False
                return info

        if speaker_match and self.voice_system._known_embeddings:
            for i, known_emb in enumerate(self.voice_system._known_embeddings):
                similarity = float(
                    np.dot(speaker_match.embedding, known_emb)
                    / (np.linalg.norm(speaker_match.embedding) * np.linalg.norm(known_emb) + 1e-10)
                )
                if similarity >= relaxed_voice_threshold:
                    person_id = self.voice_system._known_person_ids[i]
                    info = self._load_person_info(person_id, "voice", similarity, memory)
                    self._current_person = info
                    self._pending_new_person = False
                    return info

        return None

    def _load_person_info(
        self, person_id: int, source: str, confidence: float, memory: MemoryStore
    ) -> PersonInfo:
        if not self._db:
            return PersonInfo(
                id=person_id, name="?", confidence=confidence,
                source=source, is_confirmed=False,
            )
        cursor = self._db.execute(
            "SELECT name, is_confirmed FROM persons WHERE id = ?", (person_id,)
        )
        row = cursor.fetchone()
        if not row:
            return PersonInfo(
                id=person_id, name="?", confidence=confidence,
                source=source, is_confirmed=False,
            )
        name, is_confirmed = row
        facts_list = memory.get_facts_about(name.lower(), limit=10)
        return PersonInfo(
            id=person_id,
            name=name,
            confidence=confidence,
            source=source,
            is_confirmed=bool(is_confirmed),
            facts=[f.fact for f in facts_list],
        )

    def _update_last_seen(self, person_id: int) -> None:
        if self._db:
            self._db.execute(
                "UPDATE persons SET last_seen = ? WHERE id = ?",
                (time.time(), person_id),
            )
            self._db.commit()

    def list_persons(self) -> list[dict]:
        """List all known persons."""
        if not self._db:
            return []
        cursor = self._db.execute(
            "SELECT id, name, first_seen, last_seen, is_confirmed FROM persons"
        )
        return [
            {
                "id": r[0], "name": r[1], "first_seen": r[2],
                "last_seen": r[3], "is_confirmed": bool(r[4]),
            }
            for r in cursor
        ]
