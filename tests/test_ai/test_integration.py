"""Integration test — verifies the app can be instantiated and basic flow works."""

import threading
import time

import pytest

from reachy_mini_ai.app import AppState, ReachyMiniAIAssistant
from reachy_mini_ai.config import Config


def test_app_instantiation():
    """Test that the app can be created with config."""
    config = Config(
        openrouter_api_key="test",
        db_path="/tmp/test_integration.db",
    )
    app = ReachyMiniAIAssistant(config=config)
    assert app._config.openrouter_api_key == "test"


def test_app_state_enum():
    """Test all states are defined."""
    assert AppState.IDLE.value == "idle"
    assert AppState.LISTENING.value == "listening"
    assert AppState.PROCESSING.value == "processing"
    assert AppState.SPEAKING.value == "speaking"
    assert AppState.GREETING_NEW_PERSON.value == "greeting_new_person"


def test_config_validation():
    """Test that missing keys are detected."""
    config = Config(openrouter_api_key="", openai_api_key="")
    missing = config.validate()
    assert len(missing) == 1


def test_full_subsystem_init(config):
    """Test that all subsystems can be initialized independently."""
    from reachy_mini_ai.background_jobs import BackgroundJobManager
    from reachy_mini_ai.expressions import ExpressionManager
    from reachy_mini_ai.interruption import InterruptionDetector
    from reachy_mini_ai.memory import MemoryStore

    memory = MemoryStore(config)
    memory.start()
    assert memory.count_facts() == 0

    jobs = BackgroundJobManager(config)
    assert len(jobs.list_jobs()) == 0

    interrupt = InterruptionDetector(config)
    assert not interrupt.is_interrupted

    expr = ExpressionManager()
    assert expr.list_emotions() == []

    memory.stop()
    jobs.shutdown()


def test_tools_registration(config):
    """Test that tools can be registered with LLM brain."""
    from reachy_mini_ai.background_jobs import BackgroundJobManager
    from reachy_mini_ai.expressions import ExpressionManager
    from reachy_mini_ai.llm_brain import LLMBrain
    from reachy_mini_ai.memory import MemoryStore
    from reachy_mini_ai.tools.deep_research import DeepResearchTool
    from reachy_mini_ai.tools.memory_tools import MemoryTools
    from reachy_mini_ai.tools.robot_control import RobotControlTool

    brain = LLMBrain(config)
    memory = MemoryStore(config)
    memory.start()
    jobs = BackgroundJobManager(config)
    expr = ExpressionManager()

    research = DeepResearchTool(config, jobs)
    robot = RobotControlTool(expr)
    mem_tools = MemoryTools(memory)

    total_tools = 0
    for provider in [research, robot, mem_tools]:
        decls = provider.get_tool_declarations()
        for d in decls:
            brain.register_tool(
                name=d["name"],
                description=d["description"],
                parameters=d["parameters"],
                handler=d["handler"],
            )
            total_tools += 1

    # research: 4 tools, robot: 5 tools, memory: 3 tools = 12
    assert total_tools == 12
    assert "deep_research" in brain._tools
    assert "move_head" in brain._tools
    assert "remember_fact" in brain._tools

    memory.stop()
    jobs.shutdown()
