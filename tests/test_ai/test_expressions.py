"""Tests for expressions module."""

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from reachy_mini_ai.expressions import ExpressionManager


@pytest.fixture
def expr_mgr():
    return ExpressionManager()


def test_list_emotions_before_start(expr_mgr):
    assert expr_mgr.list_emotions() == []
    assert expr_mgr.list_dances() == []


def test_nod(expr_mgr):
    mock_mini = MagicMock()
    with patch("reachy_mini.utils.create_head_pose", return_value=np.eye(4)):
        expr_mgr.nod(mock_mini)
    assert mock_mini.goto_target.call_count == 4


def test_shake_head(expr_mgr):
    mock_mini = MagicMock()
    with patch("reachy_mini.utils.create_head_pose", return_value=np.eye(4)):
        expr_mgr.shake_head(mock_mini)
    assert mock_mini.goto_target.call_count == 4


def test_wiggle_antennas(expr_mgr):
    mock_mini = MagicMock()
    expr_mgr.wiggle_antennas(mock_mini)
    # 3 cycles * 2 + 1 final = 7
    assert mock_mini.goto_target.call_count == 7


def test_idle_look(expr_mgr):
    mock_mini = MagicMock()
    with patch("reachy_mini.utils.create_head_pose", return_value=np.eye(4)):
        expr_mgr.idle_look(mock_mini)
    assert mock_mini.goto_target.call_count == 1


def test_play_emotion_not_loaded(expr_mgr):
    mock_mini = MagicMock()
    assert expr_mgr.play_emotion(mock_mini, "happy") is False
