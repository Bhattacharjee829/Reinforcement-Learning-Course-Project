"""
curriculum_wrapper.py — Curriculum wrapper for DroneContinuousEnv.

Stages 0-4:
  0: no obstacles, large goal radius (easiest)
  1: 25% obstacles, goal radius shrinks
  2: 50% obstacles
  3: 75% obstacles
  4: full obstacles (hardest)

Advances stage when rolling success rate >= success_threshold over success_window episodes.
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from collections import deque
from typing import Any, Optional


class CurriculumWrapper(gym.Wrapper):

    STAGE_OBS_FRAC  = [0.00, 0.25, 0.50, 0.75, 1.00]
    STAGE_WIND_FRAC = [0.00, 0.25, 0.50, 0.75, 1.00]
    # goal radius shrinks as curriculum advances
    STAGE_GOAL_RAD  = [10.0, 8.0, 6.0, 5.0, 5.0]

    def __init__(
        self,
        env: gym.Env,
        success_threshold: float = 0.70,
        success_window: int = 200,
        stage_episode_thresholds: Optional[list[int]] = None,
        verbose: bool = True,
    ):
        super().__init__(env)
        self.success_threshold   = success_threshold
        self.success_window      = success_window
        self.verbose             = verbose

        if stage_episode_thresholds is None:
            stage_episode_thresholds = [0, 500, 1500, 3000, 6000]
        self.stage_ep_thresholds = stage_episode_thresholds

        self.stage         = 0
        self.episode_count = 0
        self._success_buf  = deque(maxlen=success_window)

        self._full_obstacles = list(getattr(self.env.world, "obstacles", []))
        self._base_wind      = tuple(getattr(self.env.world, "wind", (0.0, 0.0)))
        self._base_goal_rad  = self.STAGE_GOAL_RAD[0]

        self._apply_stage(0)

    # ── stage management ──────────────────────────────────────────────────────

    def _apply_stage(self, stage: int):
        """Apply obstacle fraction and goal radius for this stage."""
        n_full = len(self._full_obstacles)
        n_keep = int(n_full * self.STAGE_OBS_FRAC[stage])
        self.env.world.obstacles = self._full_obstacles[:n_keep]

        wind_frac = self.STAGE_WIND_FRAC[stage]
        self.env.world.wind = (
            self._base_wind[0] * wind_frac,
            self._base_wind[1] * wind_frac,
        )

        # adjust goal radius on the base env
        self.env.goal_radius = self.STAGE_GOAL_RAD[stage]

    def _maybe_advance(self):
        if self.stage >= 4:
            return
        rolling = np.mean(self._success_buf) if self._success_buf else 0.0
        ep_ok   = self.episode_count >= self.stage_ep_thresholds[self.stage + 1]
        if ep_ok and rolling >= self.success_threshold:
            self.stage += 1
            self._apply_stage(self.stage)
            if self.verbose:
                print(f"\n  *** Curriculum stage → {self.stage} "
                      f"(ep={self.episode_count}, rolling_suc={rolling:.2f}) ***\n")

    # ── gym interface ─────────────────────────────────────────────────────────

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.episode_count += 1
        return obs, info

    def step(self, action: int):
        obs, reward, terminated, truncated, info = self.env.step(action)

        if terminated or truncated:
            self._success_buf.append(float(info.get("success", False)))
            self._maybe_advance()

        info["curriculum_stage"] = self.stage
        info["rolling_success"]  = float(np.mean(self._success_buf)
                                         if self._success_buf else 0.0)
        return obs, reward, terminated, truncated, info