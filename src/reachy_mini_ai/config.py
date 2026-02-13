"""Configuration for the Reachy Mini AI assistant."""

import os
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    """Central configuration loaded from environment variables."""

    # OpenRouter API (единый ключ для всех моделей)
    openrouter_api_key: str = field(
        default_factory=lambda: os.environ.get("OPENROUTER_API_KEY", "")
    )
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # Fallback: прямые ключи (если не через OpenRouter)
    openai_api_key: str = field(default_factory=lambda: os.environ.get("OPENAI_API_KEY", ""))
    gemini_api_key: str = field(default_factory=lambda: os.environ.get("GEMINI_API_KEY", ""))
    tavily_api_key: str = field(default_factory=lambda: os.environ.get("TAVILY_API_KEY", ""))
    notion_api_key: str = field(default_factory=lambda: os.environ.get("NOTION_API_KEY", ""))

    # Model names (OpenRouter format: provider/model)
    audio_model: str = "openai/gpt-audio-mini"
    llm_model: str = "openai/gpt-4o-mini"

    # Audio settings
    sample_rate: int = 16000
    vad_energy_threshold: float = 0.015
    silence_timeout: float = 1.5
    max_recording_duration: float = 30.0

    # Wake words (Russian)
    wake_word_keywords: list[str] = field(
        default_factory=lambda: ["клавдия", "робот", "ричи"]
    )

    # Vosk model
    vosk_model_path: str = field(
        default_factory=lambda: os.environ.get(
            "VOSK_MODEL_PATH",
            str(Path.home() / ".cache" / "vosk" / "vosk-model-small-ru-0.22"),
        )
    )

    # Database
    db_path: str = field(
        default_factory=lambda: os.environ.get(
            "AI_ASSISTANT_DB",
            str(Path.home() / ".reachy_mini_ai" / "brain.db"),
        )
    )

    # Face recognition
    face_recognition_tolerance: float = 0.6
    face_recognition_interval: float = 2.0

    # Voice recognition (Resemblyzer)
    voice_recognition_threshold: float = 0.75
    voice_recognition_min_duration: float = 1.0

    # Background jobs
    max_concurrent_jobs: int = 3
    job_timeout: float = 120.0

    # Skills
    skills_config_path: str = field(
        default_factory=lambda: os.environ.get(
            "SKILLS_CONFIG_PATH",
            str(Path.home() / ".reachy_mini_ai" / "skills.yaml"),
        )
    )

    # System prompt for audio model (GPT-4o voice)
    system_prompt: str = (
        "Ты — Клавдия, ИИ-ассистент, живущий внутри робота Reachy Mini. "
        "Ты дружелюбная, любопытная и выразительная. "
        "Говоришь по-русски, но можешь переключаться на другие языки. "
        "Отвечай кратко и естественно."
    )

    # System prompt for background brain (tool-calling LLM)
    brain_system_prompt: str = (
        "Ты — фоновый мозг робота Клавдия. Ты анализируешь диалог и СРАЗУ решаешь что делать. "
        "Действуй автономно и быстро. Не генерируй текст для пользователя — только вызывай инструменты.\n\n"
        "ПРАВИЛА:\n"
        "1. Если пользователь сообщает факт о себе (имя, возраст, работа, хобби, предпочтения) — СРАЗУ вызови remember_fact.\n"
        "2. Если вопрос требует свежих данных (новости, погода, цены) — вызови deep_research.\n"
        "3. Если вопрос о знакомом человеке — вызови recall_person.\n"
        "4. Если вопрос общий — ничего не делай, верни пустой ответ.\n\n"
        "Не отвечай текстом. Только вызывай инструменты или молчи."
    )

    @property
    def effective_api_key(self) -> str:
        """API key to use (OpenRouter preferred, fallback to direct OpenAI)."""
        return self.openrouter_api_key or self.openai_api_key

    @property
    def effective_base_url(self) -> str | None:
        """Base URL (OpenRouter URL if using OpenRouter, None for direct)."""
        if self.openrouter_api_key:
            return self.openrouter_base_url
        return None

    def validate(self) -> list[str]:
        """Return list of missing required config items."""
        missing = []
        if not self.effective_api_key:
            missing.append("OPENROUTER_API_KEY (or OPENAI_API_KEY)")
        return missing
