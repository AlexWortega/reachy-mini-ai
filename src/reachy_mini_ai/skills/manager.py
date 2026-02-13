"""Skill manager — loads and registers skill plugins."""

import importlib
import logging
import os
from pathlib import Path
from typing import Any, Optional

import yaml

from ..llm_brain import LLMBrain
from .base import BaseSkill

logger = logging.getLogger(__name__)

# Registry of built-in skill classes by name
_BUILTIN_SKILLS: dict[str, str] = {
    "notion": "reachy_mini_ai.skills.builtin.notion_skill.NotionSkill",
    "web_browse": "reachy_mini_ai.skills.builtin.web_browse_skill.WebBrowseSkill",
}


class SkillManager:
    """Loads skills from config and registers their tools with the LLM brain."""

    def __init__(self, config_path: str) -> None:
        self._config_path = config_path
        self._skills: dict[str, BaseSkill] = {}

    def load_skills(self) -> None:
        """Load skills from the YAML config file."""
        config_path = Path(self._config_path)
        if not config_path.exists():
            logger.info(f"No skills config at {config_path}, using defaults.")
            self._load_default_skills()
            return

        with open(config_path) as f:
            skill_configs = yaml.safe_load(f)

        if not skill_configs or not isinstance(skill_configs, list):
            logger.info("Empty or invalid skills config.")
            return

        for skill_cfg in skill_configs:
            name = skill_cfg.get("name")
            enabled = skill_cfg.get("enabled", True)
            config = skill_cfg.get("config", {})

            if not name or not enabled:
                continue

            # Resolve environment variables in config
            config = self._resolve_env_vars(config)

            skill = self._instantiate_skill(name, skill_cfg.get("class"))
            if skill is None:
                continue

            try:
                skill.setup(config)
                if skill.is_available:
                    self._skills[name] = skill
                    logger.info(f"Loaded skill: {name}")
                else:
                    logger.warning(f"Skill '{name}' not available (missing dependencies).")
            except Exception as e:
                logger.error(f"Failed to setup skill '{name}': {e}")

    def _load_default_skills(self) -> None:
        """Load built-in skills with default config."""
        for name in _BUILTIN_SKILLS:
            skill = self._instantiate_skill(name)
            if skill:
                try:
                    skill.setup({})
                    if skill.is_available:
                        self._skills[name] = skill
                        logger.info(f"Loaded default skill: {name}")
                except Exception:
                    pass

    def _instantiate_skill(
        self, name: str, class_path: Optional[str] = None
    ) -> Optional[BaseSkill]:
        """Instantiate a skill by name or class path."""
        if class_path is None:
            class_path = _BUILTIN_SKILLS.get(name)
        if class_path is None:
            logger.warning(f"Unknown skill: {name}")
            return None

        try:
            module_path, class_name = class_path.rsplit(".", 1)
            module = importlib.import_module(module_path)
            skill_class = getattr(module, class_name)
            return skill_class()
        except Exception as e:
            logger.error(f"Failed to instantiate skill '{name}' ({class_path}): {e}")
            return None

    def register_all(self, llm_brain: LLMBrain) -> None:
        """Register all loaded skills' tools with the LLM brain."""
        for name, skill in self._skills.items():
            try:
                declarations = skill.get_tool_declarations()
                for decl in declarations:
                    llm_brain.register_tool(
                        name=decl["name"],
                        description=decl["description"],
                        parameters=decl["parameters"],
                        handler=decl["handler"],
                    )
                logger.info(
                    f"Registered {len(declarations)} tools from skill '{name}'"
                )
            except Exception as e:
                logger.error(f"Failed to register tools for skill '{name}': {e}")

    def teardown_all(self) -> None:
        for name, skill in self._skills.items():
            try:
                skill.teardown()
            except Exception as e:
                logger.error(f"Error tearing down skill '{name}': {e}")

    def list_skills(self) -> list[dict[str, str]]:
        return [
            {"name": name, "description": skill.description}
            for name, skill in self._skills.items()
        ]

    @staticmethod
    def _resolve_env_vars(config: dict[str, Any]) -> dict[str, Any]:
        """Replace ${ENV_VAR} patterns with actual environment variable values."""
        resolved = {}
        for key, value in config.items():
            if isinstance(value, str) and value.startswith("${") and value.endswith("}"):
                env_var = value[2:-1]
                resolved[key] = os.environ.get(env_var, "")
            else:
                resolved[key] = value
        return resolved
