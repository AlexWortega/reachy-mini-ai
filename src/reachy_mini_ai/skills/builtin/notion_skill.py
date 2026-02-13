"""Notion API skill — read/write Notion pages and databases."""

import logging
from typing import Any

from ..base import BaseSkill

logger = logging.getLogger(__name__)


class NotionSkill(BaseSkill):
    """Skill for interacting with Notion via API."""

    def __init__(self) -> None:
        self._client = None
        self._api_key = ""

    @property
    def name(self) -> str:
        return "notion"

    @property
    def description(self) -> str:
        return "Чтение и запись в Notion (страницы, базы данных, поиск)"

    @property
    def is_available(self) -> bool:
        try:
            import notion_client  # noqa: F401
            return bool(self._api_key)
        except ImportError:
            return False

    def setup(self, config: dict[str, Any]) -> None:
        self._api_key = config.get("api_key", "")
        if self._api_key:
            from notion_client import Client

            self._client = Client(auth=self._api_key)
            logger.info("Notion skill initialized.")

    def teardown(self) -> None:
        self._client = None

    def search(self, query: str) -> str:
        """Search Notion for pages and databases."""
        if not self._client:
            return "Notion не настроен. Установи NOTION_API_KEY."
        try:
            results = self._client.search(query=query, page_size=5)
            items = results.get("results", [])
            if not items:
                return "Ничего не найдено в Notion."
            lines = []
            for item in items:
                obj_type = item.get("object", "unknown")
                title = self._extract_title(item)
                page_id = item.get("id", "")
                lines.append(f"- [{obj_type}] {title} (id: {page_id})")
            return "Результаты поиска в Notion:\n" + "\n".join(lines)
        except Exception as e:
            return f"Ошибка поиска в Notion: {e}"

    def read_page(self, page_id: str) -> str:
        """Read content of a Notion page."""
        if not self._client:
            return "Notion не настроен."
        try:
            blocks = self._client.blocks.children.list(block_id=page_id)
            content_parts = []
            for block in blocks.get("results", []):
                text = self._extract_block_text(block)
                if text:
                    content_parts.append(text)
            return "\n".join(content_parts) if content_parts else "Пустая страница."
        except Exception as e:
            return f"Ошибка чтения страницы: {e}"

    def create_page(self, parent_id: str, title: str, content: str = "") -> str:
        """Create a new Notion page."""
        if not self._client:
            return "Notion не настроен."
        try:
            children = []
            if content:
                children.append(
                    {
                        "object": "block",
                        "type": "paragraph",
                        "paragraph": {
                            "rich_text": [{"type": "text", "text": {"content": content}}]
                        },
                    }
                )
            page = self._client.pages.create(
                parent={"page_id": parent_id},
                properties={
                    "title": {"title": [{"type": "text", "text": {"content": title}}]}
                },
                children=children,
            )
            return f"Страница создана: {title} (id: {page['id']})"
        except Exception as e:
            return f"Ошибка создания страницы: {e}"

    def _extract_title(self, item: dict) -> str:
        props = item.get("properties", {})
        for prop in props.values():
            if prop.get("type") == "title":
                title_parts = prop.get("title", [])
                if title_parts:
                    return title_parts[0].get("plain_text", "Без названия")
        return "Без названия"

    def _extract_block_text(self, block: dict) -> str:
        block_type = block.get("type", "")
        block_data = block.get(block_type, {})
        rich_text = block_data.get("rich_text", [])
        texts = [rt.get("plain_text", "") for rt in rich_text]
        return " ".join(texts)

    def get_tool_declarations(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "notion_search",
                "description": "Поиск в Notion по запросу.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Поисковый запрос."},
                    },
                    "required": ["query"],
                },
                "handler": self.search,
            },
            {
                "name": "notion_read_page",
                "description": "Прочитать содержимое страницы Notion по ID.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "page_id": {"type": "string", "description": "ID страницы Notion."},
                    },
                    "required": ["page_id"],
                },
                "handler": self.read_page,
            },
            {
                "name": "notion_create_page",
                "description": "Создать новую страницу в Notion.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "parent_id": {"type": "string", "description": "ID родительской страницы."},
                        "title": {"type": "string", "description": "Название страницы."},
                        "content": {"type": "string", "description": "Текст содержимого."},
                    },
                    "required": ["parent_id", "title"],
                },
                "handler": self.create_page,
            },
        ]
