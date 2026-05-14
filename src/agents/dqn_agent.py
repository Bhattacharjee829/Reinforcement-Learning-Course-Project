"""dqn_agent.py — Double DQN agent with EMA soft-target update."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import deque
from typing import Tuple, Optional


# ── Replay Buffer ─────────────────────────────────────────────────────────────

class ReplayBuffer:
    def __init__(self, capacity: int = 100_000):
        self.buf = deque(maxlen=capacity)

    def push(self, obs, action, reward, next_obs, done):
        self.buf.append((
            np.array(obs,      dtype=np.float32),
            int(action),
            float(reward),
            np.array(next_obs, dtype=np.float32),
            float(done),
        ))

    def sample(self, batch_size: int):
        batch = random.sample(self.buf, batch_size)
        obs, act, rew, nobs, done = zip(*batch)
        return (
            torch.tensor(np.array(obs),  dtype=torch.float32),
            torch.tensor(act,            dtype=torch.long),
            torch.tensor(rew,            dtype=torch.float32),
            torch.tensor(np.array(nobs), dtype=torch.float32),
            torch.tensor(done,           dtype=torch.float32),
        )

    def __len__(self):
        return len(self.buf)


# ── Q-Network ─────────────────────────────────────────────────────────────────

class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: list[int]):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for h in hidden:
            layers += [nn.Linear(in_dim, h), nn.ReLU()]
            in_dim = h
        layers.append(nn.Linear(in_dim, n_actions))
        self.net = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ── DQN Agent ─────────────────────────────────────────────────────────────────

class DQNAgent:
    """Double DQN with EMA soft-target update."""

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        hidden: list[int] = [256, 256],
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        eps_start: float = 1.0,
        eps_end: float = 0.05,
        eps_decay: float = 0.9995,
        buffer_capacity: int = 100_000,
        batch_size: int = 256,
        learning_starts: int = 1_000,
        grad_clip: float = 10.0,
        device: Optional[str] = None,
    ):
        self.n_actions      = n_actions
        self.gamma          = gamma
        self.tau            = tau
        self.eps            = eps_start
        self.eps_end        = eps_end
        self.eps_decay      = eps_decay
        self.batch_size     = batch_size
        self.learning_starts = learning_starts
        self.grad_clip      = grad_clip

        self.device = torch.device(
            device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.online = QNetwork(obs_dim, n_actions, hidden).to(self.device)
        self.target = QNetwork(obs_dim, n_actions, hidden).to(self.device)
        self.target.load_state_dict(self.online.state_dict())
        self.target.eval()

        self.optimizer = optim.Adam(self.online.parameters(), lr=lr)
        self.buffer    = ReplayBuffer(buffer_capacity)
        self.steps     = 0
        self.updates   = 0

    # ── action selection ──────────────────────────────────────────────────────

    def act(self, obs: np.ndarray, deterministic: bool = False) -> int:
        if not deterministic and random.random() < self.eps:
            return random.randrange(self.n_actions)
        t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            return int(self.online(t).argmax(dim=1).item())

    def decay_epsilon(self):
        self.eps = max(self.eps_end, self.eps * self.eps_decay)

    # ── learning step ─────────────────────────────────────────────────────────

    def learn(self) -> Optional[float]:
        if len(self.buffer) < self.learning_starts:
            return None
        if len(self.buffer) < self.batch_size:
            return None

        obs, act, rew, nobs, done = [t.to(self.device) for t in self.buffer.sample(self.batch_size)]

        with torch.no_grad():
            # Double DQN: online selects action, target evaluates it
            next_acts = self.online(nobs).argmax(dim=1, keepdim=True)
            next_q    = self.target(nobs).gather(1, next_acts).squeeze(1)
            target_q  = rew + self.gamma * next_q * (1 - done)

        curr_q = self.online(obs).gather(1, act.unsqueeze(1)).squeeze(1)
        loss   = nn.functional.smooth_l1_loss(curr_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), self.grad_clip)
        self.optimizer.step()

        # EMA soft update
        for p_o, p_t in zip(self.online.parameters(), self.target.parameters()):
            p_t.data.mul_(1 - self.tau).add_(self.tau * p_o.data)

        self.updates += 1
        return float(loss.item())

    def push(self, obs, action, reward, next_obs, done):
        self.buffer.push(obs, action, reward, next_obs, done)
        self.steps += 1

    # ── checkpoint I/O ───────────────────────────────────────────────────────

    def save(self, path: str):
        torch.save({
            "online": self.online.state_dict(),
            "target": self.target.state_dict(),
            "optim":  self.optimizer.state_dict(),
            "eps":    self.eps,
            "steps":  self.steps,
        }, path)

    def load(self, path: str, map_location: Optional[str] = None):
        loc = map_location or str(self.device)
        ckpt = torch.load(path, map_location=loc, weights_only=True)
        try:
            self.online.load_state_dict(ckpt["online"])
            self.target.load_state_dict(ckpt["target"])
            self.optimizer.load_state_dict(ckpt["optim"])
            self.eps   = ckpt.get("eps",   self.eps_end)
            self.steps = ckpt.get("steps", 0)
            print(f"  Loaded checkpoint: eps={self.eps:.4f}  steps={self.steps}")
        except Exception as e:
            print(f"  Warning: checkpoint load failed ({e}). Starting fresh.")