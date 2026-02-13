"""Web browsing skill — fetch and extract text from web pages."""

import logging
from typing import Any

from ..base import BaseSkill

logger = logging.getLogger(__name__)


class WebBrowseSkill(BaseSkill):
    """Skill for browsing web pages and extracting content."""

    def __init__(self) -> None:
        self._timeout = 10
        self._max_content_length = 5000

    @property
    def name(self) -> str:
        return "web_browse"

    @property
    def description(self) -> str:
        return "Открытие веб-страниц и извлечение текста"

    @property
    def is_available(self) -> bool:
        try:
            import httpx  # noqa: F401
            import bs4  # noqa: F401
            return True
        except ImportError:
            return False

    def setup(self, config: dict[str, Any]) -> None:
        self._timeout = config.get("timeout", 10)
        self._max_content_length = config.get("max_content_length", 5000)

    def browse_url(self, url: str) -> str:
        """Fetch a URL and extract the main text content."""
        import httpx
        from bs4 import BeautifulSoup

        try:
            response = httpx.get(
                url,
                timeout=self._timeout,
                follow_redirects=True,
                headers={"User-Agent": "ReachyMiniAI/0.1 (robot assistant)"},
            )
            response.raise_for_status()

            soup = BeautifulSoup(response.text, "html.parser")

            # Remove script and style elements
            for tag in soup(["script", "style", "nav", "header", "footer", "aside"]):
                tag.decompose()

            # Extract text
            text = soup.get_text(separator="\n", strip=True)

            # Truncate
            if len(text) > self._max_content_length:
                text = text[: self._max_content_length] + "\n...[обрезано]"

            title = soup.title.string if soup.title else url
            return f"Страница: {title}\n\n{text}"

        except httpx.TimeoutException:
            return f"Таймаут при загрузке {url}"
        except httpx.HTTPStatusError as e:
            return f"HTTP ошибка {e.response.status_code} при загрузке {url}"
        except Exception as e:
            return f"Ошибка при загрузке {url}: {e}"

    def get_tool_declarations(self) -> list[dict[str, Any]]:
        return [
            {
                "name": "browse_url",
                "description": "Открыть веб-страницу и извлечь текстовое содержимое.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "URL страницы для открытия."},
                    },
                    "required": ["url"],
                },
                "handler": self.browse_url,
            },
        ]
