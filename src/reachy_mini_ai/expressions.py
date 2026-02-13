"""Robot emotional expressions wrapping RecordedMoves."""

import logging
from typing import TYPE_CHECKING, Optional

import numpy as np

if TYPE_CHECKING:
    from reachy_mini.motion.recorded_move import RecordedMoves
    from reachy_mini.reachy_mini import ReachyMini

logger = logging.getLogger(__name__)


class ExpressionManager:
    """Manage robot expressions: emotions, gestures, idle behavior."""

    def __init__(self) -> None:
        self._emotions: Optional["RecordedMoves"] = None
        self._dances: Optional["RecordedMoves"] = None

    def start(self) -> None:
        from reachy_mini.motion.recorded_move import RecordedMoves

        try:
            self._emotions = RecordedMoves("pollen-robotics/reachy-mini-emotions-library")
            logger.info(f"Loaded emotions: {self._emotions.list_moves()}")
        except Exception as e:
            logger.warning(f"Could not load emotions library: {e}")
        try:
            self._dances = RecordedMoves("pollen-robotics/reachy-mini-dances-library")
            logger.info(f"Loaded dances: {self._dances.list_moves()}")
        except Exception as e:
            logger.warning(f"Could not load dances library: {e}")

    def list_emotions(self) -> list[str]:
        if self._emotions is None:
            return []
        return self._emotions.list_moves()

    def list_dances(self) -> list[str]:
        if self._dances is None:
            return []
        return self._dances.list_moves()

    def play_emotion(self, mini: "ReachyMini", emotion: str) -> bool:
        if self._emotions is None:
            return False
        try:
            move = self._emotions.get(emotion)
            mini.play_move(move, initial_goto_duration=0.5)
            return True
        except Exception as e:
            logger.error(f"Failed to play emotion '{emotion}': {e}")
            return False

    def nod(self, mini: "ReachyMini") -> None:
        from reachy_mini.utils import create_head_pose

        base = create_head_pose(degrees=True)
        down = create_head_pose(pitch=15, degrees=True)
        mini.goto_target(head=down, duration=0.25)
        mini.goto_target(head=base, duration=0.25)
        mini.goto_target(head=down, duration=0.25)
        mini.goto_target(head=base, duration=0.25)

    def shake_head(self, mini: "ReachyMini") -> None:
        from reachy_mini.utils import create_head_pose

        base = create_head_pose(degrees=True)
        left = create_head_pose(yaw=20, degrees=True)
        right = create_head_pose(yaw=-20, degrees=True)
        mini.goto_target(head=left, duration=0.2)
        mini.goto_target(head=right, duration=0.2)
        mini.goto_target(head=left, duration=0.2)
        mini.goto_target(head=base, duration=0.2)

    def wiggle_antennas(self, mini: "ReachyMini") -> None:
        for _ in range(3):
            mini.goto_target(
                antennas=[np.deg2rad(30), np.deg2rad(-30)], duration=0.15
            )
            mini.goto_target(
                antennas=[np.deg2rad(-30), np.deg2rad(30)], duration=0.15
            )
        mini.goto_target(antennas=[0.0, 0.0], duration=0.3)

    def idle_look(self, mini: "ReachyMini") -> None:
        from reachy_mini.utils import create_head_pose

        yaw = float(np.random.uniform(-5, 5))
        pitch = float(np.random.uniform(-3, 3))
        roll = float(np.random.uniform(-2, 2))
        pose = create_head_pose(yaw=yaw, pitch=pitch, roll=roll, degrees=True)
        mini.goto_target(head=pose, duration=2.0)
