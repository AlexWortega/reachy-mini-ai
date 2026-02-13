"""Base class for all skill plugins."""

from abc import ABC, abstractmethod
from typing import Any, Callable


class BaseSkill(ABC):
    """Interface for skill plugins.

    Skills are MCP-like extensions that provide tool declarations
    to the LLM brain. Each skill can define one or more tools.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique skill name."""

    @property
    @abstractmethod
    def description(self) -> str:
        """Human-readable description."""

    def setup(self, config: dict[str, Any]) -> None:
        """Initialize the skill with configuration. Override if needed."""
        pass

    def teardown(self) -> None:
        """Clean up resources. Override if needed."""
        pass

    @abstractmethod
    def get_tool_declarations(self) -> list[dict[str, Any]]:
        """Return tool declarations for LLM registration.

        Each declaration is a dict with:
            - name: str
            - description: str
            - parameters: dict (JSON Schema)
            - handler: Callable[..., str]
        """

    @property
    def is_available(self) -> bool:
        """Check if the skill's dependencies are available."""
        return True
