"""Memory tools for LLM to read/write persistent facts."""

import logging

from ..memory import MemoryStore

logger = logging.getLogger(__name__)


class MemoryTools:
    """LLM-callable tools for reading and writing memory."""

    def __init__(self, memory: MemoryStore) -> None:
        self._memory = memory

    def remember_fact(self, subject: str, fact: str) -> str:
        self._memory.store_fact(subject=subject, fact=fact)
        return f"Запомнено: [{subject}] {fact}"

    def recall_facts(self, query: str, limit: int = 5) -> str:
        facts = self._memory.search_facts(query=query, limit=limit)
        if not facts:
            return "Ничего не найдено в памяти."
        lines = [f"- [{f.subject}] {f.fact}" for f in facts]
        return "Воспоминания:\n" + "\n".join(lines)

    def recall_person(self, name: str) -> str:
        facts = self._memory.get_facts_about(subject=name)
        if not facts:
            return f"Я ничего не помню о {name}."
        lines = [f"- {f.fact}" for f in facts]
        return f"Что я знаю о {name}:\n" + "\n".join(lines)

    def get_tool_declarations(self) -> list[dict]:
        return [
            {
                "name": "remember_fact",
                "description": "Запомнить факт о человеке или теме для будущего использования.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "subject": {"type": "string", "description": "О ком или о чём факт."},
                        "fact": {"type": "string", "description": "Факт для запоминания."},
                    },
                    "required": ["subject", "fact"],
                },
                "handler": self.remember_fact,
            },
            {
                "name": "recall_facts",
                "description": "Найти факты в памяти по теме или вопросу.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Что искать в памяти."},
                    },
                    "required": ["query"],
                },
                "handler": self.recall_facts,
            },
            {
                "name": "recall_person",
                "description": "Вспомнить всё, что известно о конкретном человеке.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Имя человека."},
                    },
                    "required": ["name"],
                },
                "handler": self.recall_person,
            },
        ]
