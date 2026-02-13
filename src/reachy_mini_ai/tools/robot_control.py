"""Robot control tools for LLM-driven motion and expressions."""

import logging
from queue import Queue
from typing import Any

from ..expressions import ExpressionManager

logger = logging.getLogger(__name__)


class RobotControlTool:
    """LLM-callable tools for robot motion and expressions.

    Uses a queue: LLM decides action -> tool enqueues -> main loop executes.
    """

    def __init__(self, expression_manager: ExpressionManager) -> None:
        self._expression_manager = expression_manager
        self.action_queue: Queue[dict[str, Any]] = Queue()

    def move_head(
        self,
        yaw: float = 0,
        pitch: float = 0,
        roll: float = 0,
        duration: float = 1.0,
    ) -> str:
        self.action_queue.put(
            {
                "type": "goto",
                "yaw": yaw,
                "pitch": pitch,
                "roll": roll,
                "duration": max(0.5, duration),
            }
        )
        return f"Движение головы поставлено в очередь (yaw={yaw}, pitch={pitch}, roll={roll})."

    def play_emotion(self, emotion: str) -> str:
        available = self._expression_manager.list_emotions()
        if emotion not in available:
            return f"Неизвестная эмоция '{emotion}'. Доступные: {', '.join(available)}"
        self.action_queue.put({"type": "emotion", "emotion": emotion})
        return f"Эмоция '{emotion}' поставлена в очередь."

    def nod(self) -> str:
        self.action_queue.put({"type": "nod"})
        return "Кивок поставлен в очередь."

    def shake_head(self) -> str:
        self.action_queue.put({"type": "shake"})
        return "Покачивание головой поставлено в очередь."

    def wiggle_antennas(self) -> str:
        self.action_queue.put({"type": "antenna_wiggle"})
        return "Покачивание антенн поставлено в очередь."

    def get_tool_declarations(self) -> list[dict]:
        return [
            {
                "name": "move_head",
                "description": "Повернуть голову робота. Углы в градусах.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "yaw": {"type": "number", "description": "Поворот влево-вправо (-30..30)."},
                        "pitch": {"type": "number", "description": "Наклон вверх-вниз (-20..20)."},
                        "roll": {"type": "number", "description": "Наклон вбок (-20..20)."},
                        "duration": {"type": "number", "description": "Длительность в секундах."},
                    },
                    "required": [],
                },
                "handler": self.move_head,
            },
            {
                "name": "play_emotion",
                "description": "Выразить эмоцию через движения робота.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "emotion": {"type": "string", "description": "Название эмоции."},
                    },
                    "required": ["emotion"],
                },
                "handler": self.play_emotion,
            },
            {
                "name": "nod",
                "description": "Кивнуть головой (согласие/да).",
                "parameters": {"type": "object", "properties": {}},
                "handler": self.nod,
            },
            {
                "name": "shake_head",
                "description": "Покачать головой (несогласие/нет).",
                "parameters": {"type": "object", "properties": {}},
                "handler": self.shake_head,
            },
            {
                "name": "wiggle_antennas",
                "description": "Покачать антеннами (внимание/радость).",
                "parameters": {"type": "object", "properties": {}},
                "handler": self.wiggle_antennas,
            },
        ]
