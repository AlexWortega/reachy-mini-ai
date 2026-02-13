"""Background emotion engine — small LLM picks robot expressions autonomously."""

import json
import logging
import random
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from .config import Config
from .expressions import ExpressionManager
from .tools.robot_control import RobotControlTool

logger = logging.getLogger(__name__)

# Compact list of emotion categories for the small model
EMOTION_MAP = {
    "happy": ["cheerful1", "enthusiastic1", "success1"],
    "excited": ["enthusiastic2", "electric1", "amazed1"],
    "curious": ["curious1", "inquiring1", "thoughtful1"],
    "sad": ["sad1", "downcast1", "lonely1"],
    "confused": ["confused1", "uncertain1", "incomprehensible2"],
    "grateful": ["grateful1", "loving1", "understanding1"],
    "shy": ["shy1", "uncomfortable1"],
    "proud": ["proud1", "proud2", "success2"],
    "angry": ["irritated1", "frustrated1", "displeased1"],
    "furious": ["furious1", "rage1", "irritated2"],
    "scared": ["scared1", "anxiety1", "fear1"],
    "bored": ["boredom1", "indifferent1", "tired1"],
    "welcoming": ["welcoming1", "welcoming2", "helpful1"],
    "laughing": ["laughing1", "laughing2"],
    "surprised": ["surprised1", "surprised2", "amazed1"],
    "calm": ["serenity1", "calming1", "relief1"],
    "annoyed": ["irritated1", "displeased1", "impatient1"],
}

SYSTEM_PROMPT = """Ты — эмоциональный движок робота Клавдия. На основе реплики пользователя и ответа ассистента, выбери 1-2 действия робота.

Доступные действия:
- emotion:<категория> — выразить эмоцию (happy, excited, curious, sad, confused, grateful, shy, proud, angry, furious, scared, bored, welcoming, laughing, surprised, calm, annoyed)
- nod — кивнуть (согласие, подтверждение)
- shake — покачать головой (несогласие, отрицание)
- wiggle — покачать антеннами (радость, внимание, приветствие)

Дополнительный контекст (если есть): {context}

Ответь JSON массивом действий. Примеры:
["emotion:happy", "wiggle"]
["nod", "emotion:curious"]
["emotion:welcoming", "wiggle"]
["emotion:annoyed", "shake"]

Выбирай уместные эмоции. Не переигрывай — 1-2 действия максимум. Если разговор нейтральный — ["nod"]."""


class EmotionEngine:
    """Runs a small LLM in background to pick robot emotions after each turn."""

    def __init__(
        self,
        config: Config,
        robot_tool: RobotControlTool,
        expression_mgr: ExpressionManager,
    ) -> None:
        self._config = config
        self._robot_tool = robot_tool
        self._expression_mgr = expression_mgr
        self._client = None
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="emotion")
        self._model = "openai/gpt-4o-mini"

        # Interruption tracking
        self._interruption_times: list[float] = []
        self._interruption_window = 60.0  # track interruptions within last 60s

    def _ensure_client(self):
        if self._client is None:
            from openai import OpenAI

            kwargs = {"api_key": self._config.effective_api_key}
            if self._config.effective_base_url:
                kwargs["base_url"] = self._config.effective_base_url
            self._client = OpenAI(**kwargs)

    def record_interruption(self) -> None:
        """Record that the user interrupted the robot."""
        now = time.time()
        self._interruption_times.append(now)
        # Clean old entries
        cutoff = now - self._interruption_window
        self._interruption_times = [t for t in self._interruption_times if t > cutoff]

        count = len(self._interruption_times)
        logger.info(f"🎭 Interruption recorded ({count} in last {self._interruption_window:.0f}s)")

        # React immediately based on interruption frequency
        if count >= 4:
            # Very frequent — furious
            self._queue_emotion("furious", self._expression_mgr.list_emotions())
            logger.info("🎭 Too many interruptions! Playing furious emotion.")
        elif count >= 3:
            # Frequent — angry
            self._queue_emotion("angry", self._expression_mgr.list_emotions())
            logger.info("🎭 Frequent interruptions! Playing angry emotion.")
        elif count >= 2:
            # Some — annoyed
            self._queue_emotion("annoyed", self._expression_mgr.list_emotions())
            logger.info("🎭 Repeated interruption, playing annoyed emotion.")

    def _get_interruption_context(self) -> str:
        """Build context string about interruption state."""
        now = time.time()
        cutoff = now - self._interruption_window
        recent = [t for t in self._interruption_times if t > cutoff]
        count = len(recent)
        if count >= 3:
            return f"Пользователь перебивает робота уже {count} раз за последнюю минуту. Робот раздражён!"
        elif count >= 2:
            return f"Пользователь перебил робота {count} раза. Робот немного раздражён."
        elif count == 1:
            return "Пользователь только что перебил робота."
        return ""

    def process_turn(self, user_text: str, assistant_text: str) -> None:
        """Analyze a conversation turn and queue robot actions in background."""
        self._executor.submit(self._analyze_and_act, user_text, assistant_text)

    def _analyze_and_act(self, user_text: str, assistant_text: str) -> None:
        try:
            self._ensure_client()

            context = self._get_interruption_context()
            prompt = SYSTEM_PROMPT.format(context=context if context else "нет")

            response = self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": prompt},
                    {
                        "role": "user",
                        "content": f"Пользователь: {user_text}\nАссистент: {assistant_text}",
                    },
                ],
                temperature=0.7,
                max_tokens=100,
            )

            text = response.choices[0].message.content.strip()
            logger.info(f"🎭 Emotion engine: {text}")

            # Parse JSON array of actions
            actions = json.loads(text)
            if not isinstance(actions, list):
                actions = [actions]

            available_emotions = self._expression_mgr.list_emotions()

            for action in actions:
                action = str(action).strip().lower()
                if action.startswith("emotion:"):
                    category = action.split(":", 1)[1].strip()
                    self._queue_emotion(category, available_emotions)
                elif action == "nod":
                    self._robot_tool.nod()
                elif action == "shake":
                    self._robot_tool.shake_head()
                elif action == "wiggle":
                    self._robot_tool.wiggle_antennas()

        except json.JSONDecodeError:
            logger.debug(f"Emotion engine: couldn't parse response as JSON")
            self._robot_tool.nod()
        except Exception as e:
            logger.warning(f"Emotion engine error: {e}")

    def _queue_emotion(self, category: str, available: list[str]) -> None:
        """Pick a specific emotion from category and queue it."""
        candidates = EMOTION_MAP.get(category, [])
        # Filter to actually available emotions
        valid = [e for e in candidates if e in available]
        if valid:
            chosen = random.choice(valid)
            self._robot_tool.play_emotion(chosen)
            logger.info(f"🎭 Queued emotion: {chosen} (category: {category})")
        else:
            logger.debug(f"No valid emotions for category '{category}'")

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False)
