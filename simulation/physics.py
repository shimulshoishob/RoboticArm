"""Physics backends. The controller talks only to ``PhysicsBackend``.

* KinematicBackend - no dependencies; joints track their commands perfectly, no objects/contacts.

The physics-based MuJoCoBackend lives in main.py.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from simulation.environment import Environment



class PhysicsBackend(ABC):
    supports_physics = False

    @abstractmethod
    def connect(self, env: Environment | None = None) -> None: ...

    @abstractmethod
    def set_targets(self, q5: np.ndarray, opening: float) -> None: ...

    @abstractmethod
    def step(self) -> None: ...

    @abstractmethod
    def read_state(self) -> tuple:
        """-> (q5 actual (rad), gripper opening actual 0..1)"""

    def get_contacts(self) -> list:
        return []

    def object_position(self, name: str):
        return None

    def disconnect(self) -> None:
        pass


class KinematicBackend(PhysicsBackend):
    """Perfect tracking, no physics. Useful for tests and machines without MuJoCo."""

    def __init__(self):
        self._q = np.zeros(5)
        self._opening = 1.0
        self.env: Environment | None = None

    def connect(self, env=None):
        self.env = env

    def set_targets(self, q5, opening):
        self._q, self._opening = np.asarray(q5, float).copy(), float(opening)

    def step(self):
        pass

    def read_state(self):
        return self._q.copy(), self._opening

    def object_position(self, name):
        return None if self.env is None else self.env.get(name).position
