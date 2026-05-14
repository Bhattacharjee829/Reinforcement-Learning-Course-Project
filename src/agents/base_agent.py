"""base_agent.py — abstract base class for all agents."""

from abc import ABC, abstractmethod
import numpy as np


class BaseAgent(ABC):
    def __init__(self, obs_dim, n_actions):
        self.obs_dim   = obs_dim
        self.n_actions = n_actions

    @abstractmethod
    def select_action(self, obs: np.ndarray, explore: bool = True) -> int: ...

    @abstractmethod
    def update(self, obs, action, reward, next_obs, done): ...

    @abstractmethod
    def save(self, path: str): ...

    @abstractmethod
    def load(self, path: str): ...


class RandomAgent(BaseAgent):
    """Uniformly random baseline — use to sanity-check environment."""
    def select_action(self, obs, explore=True):
        return np.random.randint(self.n_actions)
    def update(self, *a, **k): pass
    def save(self, path): pass
    def load(self, path): pass


class HeuristicAgent(BaseAgent):
    """
    Greedy baseline: always moves toward goal using relative-goal dims.
    Observation indices: rel_goal_x=14, rel_goal_y=15  (see drone_continuous_env.py)
    """
    def select_action(self, obs, explore=True):
        rgx, rgy = obs[14], obs[15]
        if abs(rgx) >= abs(rgy):
            return 3 if rgx > 0 else 2   # RIGHT / LEFT
        return 0 if rgy > 0 else 1       # UP / DOWN
    def update(self, *a, **k): pass
    def save(self, path): pass
    def load(self, path): pass
