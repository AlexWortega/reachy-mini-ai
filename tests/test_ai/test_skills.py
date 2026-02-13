"""Tests for skills system."""

import os
from unittest.mock import MagicMock

import pytest
import yaml

from reachy_mini_ai.skills.base import BaseSkill
from reachy_mini_ai.skills.manager import SkillManager


class MockSkill(BaseSkill):
    """A simple test skill."""

    @property
    def name(self) -> str:
        return "mock_skill"

    @property
    def description(self) -> str:
        return "A mock skill for testing"

    def get_tool_declarations(self):
        return [
            {
                "name": "mock_action",
                "description": "Does nothing",
                "parameters": {"type": "object", "properties": {}},
                "handler": lambda: "mock result",
            }
        ]


def test_base_skill_interface():
    skill = MockSkill()
    assert skill.name == "mock_skill"
    assert skill.description == "A mock skill for testing"
    assert skill.is_available is True
    assert len(skill.get_tool_declarations()) == 1


def test_base_skill_setup_teardown():
    skill = MockSkill()
    skill.setup({"key": "value"})  # Should not raise
    skill.teardown()  # Should not raise


def test_skill_manager_load_from_yaml(tmp_path):
    config = [
        {"name": "web_browse", "enabled": True, "config": {"timeout": 5}},
    ]
    config_path = str(tmp_path / "skills.yaml")
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    manager = SkillManager(config_path)
    manager.load_skills()
    skills = manager.list_skills()
    # web_browse may or may not load depending on httpx/bs4 availability
    # The test validates the loading mechanism works without error


def test_skill_manager_no_config(tmp_path):
    config_path = str(tmp_path / "nonexistent.yaml")
    manager = SkillManager(config_path)
    manager.load_skills()  # Should not raise, loads defaults


def test_skill_manager_register_all():
    manager = SkillManager("/tmp/fake.yaml")
    mock_skill = MockSkill()
    manager._skills["mock"] = mock_skill

    mock_brain = MagicMock()
    manager.register_all(mock_brain)
    mock_brain.register_tool.assert_called_once()
    call_args = mock_brain.register_tool.call_args
    assert call_args.kwargs["name"] == "mock_action"


def test_skill_manager_teardown():
    manager = SkillManager("/tmp/fake.yaml")
    mock_skill = MagicMock(spec=BaseSkill)
    manager._skills["mock"] = mock_skill
    manager.teardown_all()
    mock_skill.teardown.assert_called_once()


def test_resolve_env_vars(monkeypatch):
    monkeypatch.setenv("MY_KEY", "secret123")
    resolved = SkillManager._resolve_env_vars(
        {"api_key": "${MY_KEY}", "timeout": 10}
    )
    assert resolved["api_key"] == "secret123"
    assert resolved["timeout"] == 10


def test_resolve_env_vars_missing():
    resolved = SkillManager._resolve_env_vars({"api_key": "${NONEXISTENT_KEY}"})
    assert resolved["api_key"] == ""


def test_disabled_skill(tmp_path):
    config = [
        {"name": "notion", "enabled": False, "config": {}},
    ]
    config_path = str(tmp_path / "skills.yaml")
    with open(config_path, "w") as f:
        yaml.dump(config, f)

    manager = SkillManager(config_path)
    manager.load_skills()
    # Disabled skill should not be loaded
    assert "notion" not in manager._skills
