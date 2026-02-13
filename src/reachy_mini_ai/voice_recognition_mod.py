"""Voice/speaker recognition using Resemblyzer."""

import logging
import sqlite3
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import numpy.typing as npt

from .config import Config

logger = logging.getLogger(__name__)


@dataclass
class SpeakerMatch:
    """Result of speaker identification."""

    person_id: Optional[int]
    confidence: float  # cosine similarity (0-1, higher = better)
    embedding: npt.NDArray[np.float32]  # 256-dim speaker embedding


class VoiceRecognitionSystem:
    """Identify speakers by their voice using Resemblyzer embeddings."""

    EMBEDDING_DIM = 256

    def __init__(self, config: Config) -> None:
        self._config = config
        self._threshold = config.voice_recognition_threshold
        self._min_duration = config.voice_recognition_min_duration
        self._encoder = None
        self._known_embeddings: list[npt.NDArray[np.float32]] = []
        self._known_person_ids: list[int] = []
        self._db: Optional[sqlite3.Connection] = None

    def start(self, db: sqlite3.Connection) -> None:
        """Initialize with a shared database connection."""
        self._db = db
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS voice_prints (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                person_id INTEGER NOT NULL,
                embedding BLOB NOT NULL,
                created_at REAL NOT NULL,
                FOREIGN KEY(person_id) REFERENCES persons(id)
            )"""
        )
        self._db.commit()
        try:
            from resemblyzer import VoiceEncoder

            self._encoder = VoiceEncoder()
        except ImportError:
            logger.warning("Resemblyzer not installed. Voice recognition disabled.")
            self._encoder = None
        self._load_known_voices()
        logger.info(
            f"Voice recognition started. {len(self._known_person_ids)} known voices."
        )

    def stop(self) -> None:
        self._db = None
        self._encoder = None
        self._known_embeddings.clear()
        self._known_person_ids.clear()

    def _load_known_voices(self) -> None:
        if not self._db:
            return
        cursor = self._db.execute("SELECT person_id, embedding FROM voice_prints")
        self._known_embeddings.clear()
        self._known_person_ids.clear()
        for person_id, embedding_blob in cursor:
            embedding = np.frombuffer(embedding_blob, dtype=np.float32)
            if len(embedding) == self.EMBEDDING_DIM:
                self._known_embeddings.append(embedding)
                self._known_person_ids.append(person_id)

    def process_audio(
        self,
        audio: npt.NDArray[np.float32],
        sample_rate: int,
    ) -> Optional[SpeakerMatch]:
        """Compute speaker embedding and identify the speaker.

        Args:
            audio: Float32 audio, mono or stereo.
            sample_rate: Sample rate of the audio.

        Returns:
            SpeakerMatch or None if audio too short.
        """
        if self._encoder is None:
            return None

        # Convert to mono
        if audio.ndim == 2:
            mono = audio[:, 0]
        else:
            mono = audio

        # Check minimum duration
        duration = len(mono) / sample_rate
        if duration < self._min_duration:
            return None

        # Resample to 16kHz if needed (Resemblyzer expects 16kHz)
        if sample_rate != 16000:
            from scipy.signal import resample

            new_length = int(len(mono) * 16000 / sample_rate)
            mono = resample(mono, new_length).astype(np.float32)

        # Compute embedding
        from resemblyzer import preprocess_wav

        processed = preprocess_wav(mono)
        if len(processed) < 1600:  # Too short after preprocessing
            return None
        embedding = self._encoder.embed_utterance(processed)

        # Identify speaker
        person_id = None
        best_confidence = 0.0

        if self._known_embeddings:
            for i, known_emb in enumerate(self._known_embeddings):
                similarity = float(
                    np.dot(embedding, known_emb)
                    / (np.linalg.norm(embedding) * np.linalg.norm(known_emb) + 1e-10)
                )
                if similarity > best_confidence:
                    best_confidence = similarity
                    if similarity >= self._threshold:
                        person_id = self._known_person_ids[i]

        return SpeakerMatch(
            person_id=person_id,
            confidence=best_confidence,
            embedding=embedding,
        )

    def register_voice(
        self, person_id: int, embedding: npt.NDArray[np.float32]
    ) -> bool:
        """Store a voice print for a person."""
        if not self._db:
            return False
        self._db.execute(
            "INSERT INTO voice_prints (person_id, embedding, created_at) VALUES (?, ?, ?)",
            (person_id, embedding.tobytes(), time.time()),
        )
        self._db.commit()
        self._known_embeddings.append(embedding)
        self._known_person_ids.append(person_id)
        logger.info(f"Registered voice print for person_id={person_id}")
        return True
