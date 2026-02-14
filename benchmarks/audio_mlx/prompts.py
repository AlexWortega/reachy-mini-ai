"""Test prompt generation and loading."""

import asyncio
import io
import logging
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

PROMPTS = [
    {
        "id": "short_01",
        "category": "short",
        "text": "Как тебя зовут?",
    },
    {
        "id": "short_02",
        "category": "short",
        "text": "Который час?",
    },
    {
        "id": "medium_01",
        "category": "medium",
        "text": "Расскажи мне о погоде в Москве сегодня.",
    },
    {
        "id": "medium_02",
        "category": "medium",
        "text": "Что ты думаешь об искусственном интеллекте?",
    },
    {
        "id": "long_01",
        "category": "long",
        "text": (
            "Привет! Хочу рассказать тебе о своём дне. Сегодня я встал рано утром, "
            "выпил кофе и пошёл на работу. По дороге я встретил старого друга, "
            "мы поговорили о том, как давно не виделись. На работе был сложный проект, "
            "но мне удалось всё закончить до обеда. После обеда я пошёл в спортзал, "
            "потренировался час и вернулся домой. Вечером я готовил ужин и читал книгу. "
            "А ты как провёл день? Что нового произошло?"
        ),
    },
]


@dataclass
class TestPrompt:
    id: str
    category: str
    text: str
    audio: np.ndarray  # float32 mono
    sample_rate: int


def generate_prompts(output_dir: str, sample_rate: int = 16000) -> None:
    """Generate test prompt WAV files using edge-tts."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    try:
        import edge_tts
    except ImportError:
        logger.warning("edge-tts not installed. Generating sine wave placeholders.")
        _generate_sine_placeholders(out, sample_rate)
        return

    async def _gen():
        for p in PROMPTS:
            wav_path = out / f"{p['id']}.wav"
            if wav_path.exists():
                logger.info(f"Prompt {p['id']} already exists, skipping")
                continue
            logger.info(f"Generating prompt: {p['id']} — {p['text'][:40]}...")
            mp3_path = out / f"{p['id']}.mp3"
            comm = edge_tts.Communicate(p["text"], "ru-RU-DmitryNeural")
            await comm.save(str(mp3_path))
            # Convert mp3 to wav at target sample rate
            _mp3_to_wav(str(mp3_path), str(wav_path), sample_rate)
            mp3_path.unlink(missing_ok=True)
            logger.info(f"Generated: {wav_path}")

    asyncio.run(_gen())


def _mp3_to_wav(mp3_path: str, wav_path: str, sample_rate: int) -> None:
    """Convert MP3 to WAV using ffmpeg."""
    import subprocess

    subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-i", mp3_path,
            "-ar", str(sample_rate),
            "-ac", "1",
            "-f", "wav",
            wav_path,
        ],
        check=True,
    )


def _generate_sine_placeholders(output_dir: Path, sample_rate: int) -> None:
    """Generate simple sine wave placeholders when edge-tts is unavailable."""
    for p in PROMPTS:
        wav_path = output_dir / f"{p['id']}.wav"
        if wav_path.exists():
            continue
        duration = {"short": 2.0, "medium": 5.0, "long": 15.0}[p["category"]]
        t = np.linspace(0, duration, int(sample_rate * duration), dtype=np.float32)
        audio = (np.sin(2 * np.pi * 440 * t) * 0.3).astype(np.float32)
        _write_wav(str(wav_path), audio, sample_rate)
        logger.info(f"Generated sine placeholder: {wav_path}")


def _write_wav(path: str, audio: np.ndarray, sample_rate: int) -> None:
    """Write float32 mono audio to WAV file."""
    int16 = (audio * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16.tobytes())


def load_prompts(prompts_dir: str, category: str = "") -> list[TestPrompt]:
    """Load test prompts from WAV files."""
    result = []
    for p in PROMPTS:
        if category and p["category"] != category:
            continue
        wav_path = Path(prompts_dir) / f"{p['id']}.wav"
        if not wav_path.exists():
            logger.warning(f"Prompt file not found: {wav_path}")
            continue
        audio, sr = _read_wav(str(wav_path))
        result.append(TestPrompt(
            id=p["id"],
            category=p["category"],
            text=p["text"],
            audio=audio,
            sample_rate=sr,
        ))
    return result


def _read_wav(path: str) -> tuple[np.ndarray, int]:
    """Read WAV file → (float32 mono, sample_rate)."""
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    return audio, sr
