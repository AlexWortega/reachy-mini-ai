"""Face detection and recognition using the face_recognition library."""

import logging
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import numpy.typing as npt

from .config import Config

logger = logging.getLogger(__name__)


@dataclass
class DetectedFace:
    """A detected face with optional identity."""

    person_id: Optional[int]
    confidence: float  # 1.0 - distance (higher = better match)
    bbox: tuple[int, int, int, int]  # (top, right, bottom, left) in pixels
    encoding: npt.NDArray[np.float64]  # 128-dim face encoding


class FaceRecognitionSystem:
    """Detect and recognize faces, store encodings in SQLite."""

    ENCODING_DIM = 128

    def __init__(self, config: Config) -> None:
        self._config = config
        self._tolerance = config.face_recognition_tolerance
        self._interval = config.face_recognition_interval
        self._last_recognition_time = 0.0
        self._known_encodings: list[npt.NDArray[np.float64]] = []
        self._known_person_ids: list[int] = []
        self._db: Optional[sqlite3.Connection] = None

    def start(self, db: sqlite3.Connection) -> None:
        """Initialize with a shared database connection."""
        self._db = db
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS face_encodings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id INTEGER NOT NULL,
                encoding BLOB NOT NULL,
                created_at REAL NOT NULL,
                FOREIGN KEY(person_id) REFERENCES persons(id)
            )"""
        )
        self._db.commit()
        self._load_known_faces()
        logger.info(f"Face recognition started. {len(self._known_person_ids)} known faces.")

    def stop(self) -> None:
        self._db = None
        self._known_encodings.clear()
        self._known_person_ids.clear()

    def _load_known_faces(self) -> None:
        if not self._db:
            return
        cursor = self._db.execute("SELECT person_id, encoding FROM face_encodings")
        self._known_encodings.clear()
        self._known_person_ids.clear()
        for person_id, encoding_blob in cursor:
            encoding = np.frombuffer(encoding_blob, dtype=np.float64)
            if len(encoding) == self.ENCODING_DIM:
                self._known_encodings.append(encoding)
                self._known_person_ids.append(person_id)

    def process_frame(
        self, frame: npt.NDArray[np.uint8], force: bool = False
    ) -> list[DetectedFace]:
        """Detect and recognize faces in a BGR frame."""
        try:
            import face_recognition
        except ImportError:
            return []

        now = time.time()
        if not force and (now - self._last_recognition_time) < self._interval:
            return []
        self._last_recognition_time = now

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        small_frame = cv2.resize(rgb_frame, (0, 0), fx=0.5, fy=0.5)
        face_locations = face_recognition.face_locations(small_frame, model="hog")
        face_encodings = face_recognition.face_encodings(small_frame, face_locations)

        results: list[DetectedFace] = []
        for encoding, (top, right, bottom, left) in zip(face_encodings, face_locations):
            top *= 2
            right *= 2
            bottom *= 2
            left *= 2

            person_id = None
            confidence = 0.0

            if self._known_encodings:
                distances = face_recognition.face_distance(self._known_encodings, encoding)
                best_idx = int(np.argmin(distances))
                best_distance = float(distances[best_idx])
                if best_distance < self._tolerance:
                    person_id = self._known_person_ids[best_idx]
                    confidence = 1.0 - best_distance

            results.append(
                DetectedFace(
                    person_id=person_id,
                    confidence=confidence,
                    bbox=(top, right, bottom, left),
                    encoding=encoding,
                )
            )
        return results

    def register_face(self, person_id: int, encoding: npt.NDArray[np.float64]) -> bool:
        """Store a face encoding for a person."""
        if not self._db:
            return False
        self._db.execute(
            "INSERT INTO face_encodings (person_id, encoding, created_at) VALUES (?, ?, ?)",
            (person_id, encoding.tobytes(), time.time()),
        )
        self._db.commit()
        self._known_encodings.append(encoding)
        self._known_person_ids.append(person_id)
        logger.info(f"Registered face for person_id={person_id}")
        return True

    def register_face_from_frame(
        self, person_id: int, frame: npt.NDArray[np.uint8]
    ) -> bool:
        """Detect the largest face in a frame and register it."""
        try:
            import face_recognition
        except ImportError:
            logger.warning("face_recognition not installed.")
            return False

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        face_locations = face_recognition.face_locations(rgb_frame, model="hog")
        face_encodings = face_recognition.face_encodings(rgb_frame, face_locations)
        if not face_encodings:
            logger.warning("No face detected in frame for registration.")
            return False
        return self.register_face(person_id, face_encodings[0])
