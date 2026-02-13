"""Deep research tool using Tavily API."""

import logging
from typing import Any

from ..background_jobs import BackgroundJobManager, JobStatus
from ..config import Config

logger = logging.getLogger(__name__)


class DeepResearchTool:
    """Tavily-based deep research, supports background execution."""

    def __init__(self, config: Config, job_manager: BackgroundJobManager) -> None:
        self._config = config
        self._client = None
        self._job_manager = job_manager

    def _ensure_client(self):
        if self._client is None:
            from tavily import TavilyClient

            self._client = TavilyClient(api_key=self._config.tavily_api_key)

    def search(self, query: str, max_results: int = 5) -> str:
        """Synchronous search for quick lookups."""
        if not self._config.tavily_api_key:
            return "Исследование недоступно: не задан TAVILY_API_KEY."
        self._ensure_client()
        try:
            results = self._client.search(
                query=query,
                max_results=max_results,
                search_depth="basic",
                include_answer=True,
            )
            return self._format_results(results)
        except Exception as e:
            logger.error(f"Tavily search error: {e}")
            return f"Research failed: {e}"

    def search_background(self, query: str, max_results: int = 10) -> str:
        """Launch a deep research job in the background."""
        self._ensure_client()
        client = self._client

        def _do_research() -> str:
            results = client.search(
                query=query,
                max_results=max_results,
                search_depth="advanced",
                include_answer=True,
            )
            return self._format_results(results)

        job_id = self._job_manager.submit(
            name=f"research:{query[:50]}",
            func=_do_research,
        )
        return f"Фоновое исследование запущено (ID: {job_id}). Используй check_research_status чтобы получить результаты."

    def check_status(self, job_id: str) -> str:
        """Check the status of a background research job."""
        status = self._job_manager.get_status(job_id)
        if status is None:
            return f"Задача {job_id} не найдена."
        if status.status == JobStatus.PENDING:
            return f"Задача {job_id} ещё выполняется..."
        if status.status == JobStatus.COMPLETED:
            return f"Задача {job_id} завершена. Результаты:\n{status.result}"
        if status.status == JobStatus.FAILED:
            return f"Задача {job_id} провалилась: {status.error}"
        if status.status == JobStatus.CANCELLED:
            return f"Задача {job_id} отменена."
        return f"Задача {job_id}: неизвестный статус."

    def cancel_job(self, job_id: str) -> str:
        """Cancel a background research job."""
        if self._job_manager.cancel(job_id):
            return f"Задача {job_id} отменена."
        return f"Не удалось отменить задачу {job_id}."

    def _format_results(self, results: dict[str, Any]) -> str:
        parts = []
        if "answer" in results and results["answer"]:
            parts.append(f"Краткий ответ: {results['answer']}")
        for r in results.get("results", []):
            title = r.get("title", "Без названия")
            url = r.get("url", "")
            content = r.get("content", "")[:300]
            parts.append(f"- [{title}]({url}): {content}")
        return "\n".join(parts) if parts else "Ничего не найдено."

    def get_tool_declarations(self) -> list[dict]:
        return [
            {
                "name": "deep_research",
                "description": "Поиск в интернете по теме. Используй для вопросов, на которые не можешь ответить из памяти.",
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
                "name": "deep_research_background",
                "description": "Запустить глубокое фоновое исследование. Возвращает ID задачи.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Тема исследования."},
                    },
                    "required": ["query"],
                },
                "handler": self.search_background,
            },
            {
                "name": "check_research_status",
                "description": "Проверить статус фонового исследования по ID задачи.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "job_id": {"type": "string", "description": "ID задачи."},
                    },
                    "required": ["job_id"],
                },
                "handler": self.check_status,
            },
            {
                "name": "cancel_research",
                "description": "Отменить фоновое исследование по ID задачи.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "job_id": {"type": "string", "description": "ID задачи."},
                    },
                    "required": ["job_id"],
                },
                "handler": self.cancel_job,
            },
        ]
