"""
drone_continuous_env.py — Continuous 2D drone navigation environment.

State:  (x, y, vx, vy, battery, perception_quality, lidar[8], rel_gx, rel_gy, dist_goal)
Actions: 0=UP, 1=DOWN, 2=LEFT, 3=RIGHT, 4=HOVER

Key design choices (V3 final):
  - Dense progress reward: agent is rewarded every step for moving closer to goal
  - Configurable goal_radius (default 10.0) so stage-0 curriculum is learnable
  - Clear 'success' key in info dict (was bug in previous version)
  - Obstacles are rectangular buildings (NOT a gridworld)
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches


# ── WorldConfig ───────────────────────────────────────────────────────────────

class WorldConfig:
    """Defines the map: size, start, goal, obstacles, wind, zones."""

    def __init__(
        self,
        width: float = 100.0,
        height: float = 100.0,
        start: Tuple[float, float] = (5.0, 95.0),
        goal: Tuple[float, float] = (90.0, 10.0),
        wind: Tuple[float, float] = (0.0, 0.0),
        obstacles: Optional[List[Tuple[float, float, float, float]]] = None,
        low_info_zones: Optional[List[Tuple[float, float, float, float]]] = None,
        high_info_zones: Optional[List[Tuple[float, float, float, float]]] = None,
    ):
        self.width = width
        self.height = height
        self.start = start
        self.goal = goal
        self.wind = wind
        # Each obstacle: (x_min, y_min, x_max, y_max)
        self.obstacles = obstacles or []
        self.low_info_zones = low_info_zones or []
        self.high_info_zones = high_info_zones or []

    def is_obstacle(self, x: float, y: float) -> bool:
        for (x0, y0, x1, y1) in self.obstacles:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return True
        return False

    def get_zone(self, x: float, y: float) -> str:
        for (x0, y0, x1, y1) in self.low_info_zones:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return "low"
        for (x0, y0, x1, y1) in self.high_info_zones:
            if x0 <= x <= x1 and y0 <= y <= y1:
                return "high"
        return "normal"

    def get_perception_quality(self, x: float, y: float) -> float:
        zone = self.get_zone(x, y)
        return {"low": 0.1, "normal": 0.6, "high": 1.0}[zone]


# ── DroneContinuousEnv ────────────────────────────────────────────────────────

class DroneContinuousEnv(gym.Env):
    """
    Continuous 2D drone navigation.

    Observation (17-dim):
      [x/W, y/H, vx/ms, vy/ms, battery, percept_q,
       lidar×8, rel_gx, rel_gy, dist_goal_norm]

    Actions (discrete 5):
      0=UP, 1=DOWN, 2=LEFT, 3=RIGHT, 4=HOVER

    Reward shaping:
      - Dense progress:  +2.0 * (prev_dist - curr_dist) / diag    (every step)
      - Success bonus:   +200  when dist < goal_radius
      - Collision:       -100  + episode ends
      - Step penalty:    -0.3  (encourages efficiency)
      - Battery low:     -1.0  when battery < 0.15
    """

    metadata = {"render_modes": ["human", "rgb_array"]}

    ACTION_UP    = 0
    ACTION_DOWN  = 1
    ACTION_LEFT  = 2
    ACTION_RIGHT = 3
    ACTION_HOVER = 4
    NUM_ACTIONS  = 5
    OBS_DIM      = 17  # [x,y,vx,vy,bat,pq, lidar×8, rel_gx,rel_gy,dist]

    def __init__(
        self,
        world_config: Optional[WorldConfig] = None,
        world: Optional[WorldConfig] = None,          # backwards-compat alias
        render_mode: Optional[str] = None,
        max_steps: int = 800,
        goal_radius: float = 10.0,
        accel: float = 2.0,
        max_speed: float = 5.0,
        drag: float = 0.85,
        dt: float = 0.2,
        transition_noise_std: float = 0.1,
        battery_drain_per_step: float = 0.002,
        battery_drain_hover: float = 0.001,
        lidar_max_dist: float = 20.0,
        num_lidar_rays: int = 8,
        seed: Optional[int] = None,
    ):
        super().__init__()

        resolved = world_config if world_config is not None else world
        self.world = resolved if resolved is not None else WorldConfig()
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.goal_radius = goal_radius
        self.accel = accel
        self.max_speed = max_speed
        self.drag = drag
        self.dt = dt
        self.noise_std = transition_noise_std
        self.bat_drain = battery_drain_per_step
        self.bat_drain_hover = battery_drain_hover
        self.lidar_max = lidar_max_dist
        self.n_lidar = num_lidar_rays

        # diagonal of map for normalisation
        self._diag = np.hypot(self.world.width, self.world.height)

        self.action_space = spaces.Discrete(self.NUM_ACTIONS)
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self.OBS_DIM,), dtype=np.float32
        )

        self._rng = np.random.default_rng(seed)

        # mutable state (set in reset)
        self.x: float = 0.0
        self.y: float = 0.0
        self.vx: float = 0.0
        self.vy: float = 0.0
        self.battery: float = 1.0
        self._step_count: int = 0
        self._prev_dist: float = 0.0

    # ── reset ─────────────────────────────────────────────────────────────────

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        sx, sy = self.world.start
        # small random jitter around start
        self.x = float(np.clip(sx + self._rng.uniform(-3, 3), 0, self.world.width))
        self.y = float(np.clip(sy + self._rng.uniform(-3, 3), 0, self.world.height))
        self.vx = 0.0
        self.vy = 0.0
        self.battery = 1.0
        self._step_count = 0
        gx, gy = self.world.goal
        self._prev_dist = float(np.hypot(self.x - gx, self.y - gy))

        return self._obs(), {}

    # ── step ──────────────────────────────────────────────────────────────────

    def step(self, action: int):
        assert self.action_space.contains(action), f"Bad action {action}"

        # ── physics ──────────────────────────────────────────────────────────
        ax, ay = 0.0, 0.0
        if action == self.ACTION_UP:
            ay =  self.accel
        elif action == self.ACTION_DOWN:
            ay = -self.accel
        elif action == self.ACTION_LEFT:
            ax = -self.accel
        elif action == self.ACTION_RIGHT:
            ax =  self.accel
        # HOVER: ax=ay=0

        # wind perturbation
        wx, wy = self.world.wind
        ax += wx
        ay += wy

        # transition noise
        ax += self._rng.normal(0, self.noise_std)
        ay += self._rng.normal(0, self.noise_std)

        # integrate velocity
        self.vx = float(np.clip((self.vx + ax * self.dt) * self.drag,
                                -self.max_speed, self.max_speed))
        self.vy = float(np.clip((self.vy + ay * self.dt) * self.drag,
                                -self.max_speed, self.max_speed))

        # integrate position
        nx = self.x + self.vx * self.dt
        ny = self.y + self.vy * self.dt

        # wall collision: bounce & clip
        if nx < 0 or nx > self.world.width:
            self.vx *= -0.5
            nx = float(np.clip(nx, 0, self.world.width))
        if ny < 0 or ny > self.world.height:
            self.vy *= -0.5
            ny = float(np.clip(ny, 0, self.world.height))

        # check obstacle collision
        collision = self.world.is_obstacle(nx, ny)
        if not collision:
            self.x, self.y = nx, ny

        # battery
        drain = self.bat_drain_hover if action == self.ACTION_HOVER else self.bat_drain
        self.battery = max(0.0, self.battery - drain)

        self._step_count += 1

        # ── distances ────────────────────────────────────────────────────────
        gx, gy = self.world.goal
        curr_dist = float(np.hypot(self.x - gx, self.y - gy))
        success   = curr_dist < self.goal_radius

        # ── reward ───────────────────────────────────────────────────────────
        # dense progress reward (normalised by diagonal)
        progress = (self._prev_dist - curr_dist) / self._diag
        reward = 2.0 * progress

        # step penalty
        reward -= 0.3

        # battery penalty
        if self.battery < 0.15:
            reward -= 1.0

        # collision
        if collision:
            reward -= 100.0

        # success bonus
        if success:
            reward += 200.0

        self._prev_dist = curr_dist

        # ── termination ──────────────────────────────────────────────────────
        terminated = success or collision or self.battery <= 0
        truncated  = (self._step_count >= self.max_steps) and not terminated

        info = {
            "success":      bool(success),
            "collision":    bool(collision),
            "timeout":      bool(truncated),
            "dist_to_goal": curr_dist,
            "step":         self._step_count,
            "zone":         self.world.get_zone(self.x, self.y),
            "battery":      self.battery,
            "pq":           self.world.get_perception_quality(self.x, self.y),
        }

        return self._obs(), float(reward), terminated, truncated, info

    # ── observation ───────────────────────────────────────────────────────────

    def _obs(self) -> np.ndarray:
        W, H = self.world.width, self.world.height
        gx, gy = self.world.goal
        dist = float(np.hypot(self.x - gx, self.y - gy))
        pq = self.world.get_perception_quality(self.x, self.y)

        lidar = self._lidar()

        obs = np.array([
            self.x / W * 2 - 1,
            self.y / H * 2 - 1,
            self.vx / self.max_speed,
            self.vy / self.max_speed,
            self.battery * 2 - 1,
            pq * 2 - 1,
            *lidar,
            (gx - self.x) / W,
            (gy - self.y) / H,
            dist / self._diag,
        ], dtype=np.float32)

        return np.clip(obs, -1.0, 1.0)

    def _lidar(self) -> np.ndarray:
        """8-ray lidar, returns normalised [0,1] distances."""
        angles = np.linspace(0, 2 * np.pi, self.n_lidar, endpoint=False)
        dists = np.ones(self.n_lidar, dtype=np.float32)
        steps = 30
        for i, ang in enumerate(angles):
            dx = np.cos(ang)
            dy = np.sin(ang)
            for s in range(1, steps + 1):
                rx = self.x + dx * s * (self.lidar_max / steps)
                ry = self.y + dy * s * (self.lidar_max / steps)
                if (rx < 0 or rx > self.world.width or
                        ry < 0 or ry > self.world.height or
                        self.world.is_obstacle(rx, ry)):
                    dists[i] = s / steps
                    break
        return dists

    # ── render ────────────────────────────────────────────────────────────────

    def render(self):
        if self.render_mode == "rgb_array":
            fig, ax = plt.subplots(figsize=(5, 5))
            ax.set_xlim(0, self.world.width)
            ax.set_ylim(0, self.world.height)
            ax.set_facecolor("#1a1a2e")
            for (x0, y0, x1, y1) in self.world.obstacles:
                ax.add_patch(patches.Rectangle(
                    (x0, y0), x1-x0, y1-y0, color="#4a4e69"))
            gx, gy = self.world.goal
            ax.add_patch(plt.Circle((gx, gy), self.goal_radius,
                                    color="#06d6a0", alpha=0.3))
            ax.plot(gx, gy, "g*", markersize=14)
            ax.plot(self.x, self.y, "ro", markersize=8)
            ax.set_title(f"Step {self._step_count}", color="white")
            fig.patch.set_facecolor("#0f3460")
            fig.tight_layout()
            fig.canvas.draw()
            buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
            buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))
            plt.close(fig)
            return buf
        return None

    def close(self):
        plt.close("all")