"""replay_buffer.py — fixed-size FIFO experience replay buffer."""

import numpy as np
import os
import pickle
from collections import deque


class ReplayBuffer:
    def __init__(self, capacity=50_000):
        assert capacity > 0, "Replay buffer capacity must be positive."
        self.capacity = capacity
        self.buf      = deque(maxlen=capacity)

    def push(self, obs, action, reward, next_obs, done):
        assert len(self.buf) <= self.capacity, \
            f"Buffer exceeded capacity {self.capacity}."   # deque handles eviction; guard for logic errors
        self.buf.append((
            np.array(obs,      np.float32),
            int(action),
            float(reward),
            np.array(next_obs, np.float32),
            float(done),
        ))
        if len(self.buf) == self.capacity:
            pass   # silent FIFO eviction handled by deque maxlen

    def sample(self, batch_size):
        assert len(self.buf) >= batch_size, \
            f"Not enough samples: have {len(self.buf)}, need {batch_size}."
        idx   = np.random.choice(len(self.buf), batch_size, replace=False)
        batch = [self.buf[i] for i in idx]
        obs, act, rew, nobs, done = zip(*batch)
        return (np.stack(obs), np.array(act, np.int64),
                np.array(rew, np.float32), np.stack(nobs),
                np.array(done, np.float32))

    def save(self, path: str):
        """Persist buffer contents to disk (pickle)."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"data": list(self.buf), "capacity": self.capacity}, f)
        print(f"  [ReplayBuffer] saved {len(self.buf)} transitions → {path}")

    def load(self, path: str):
        """Load buffer contents from disk."""
        with open(path, "rb") as f:
            obj = pickle.load(f)
        self.buf      = deque(obj["data"], maxlen=self.capacity)
        print(f"  [ReplayBuffer] loaded {len(self.buf)} transitions ← {path}")

    def __len__(self):
        return len(self.buf)

    def __repr__(self):
        return f"ReplayBuffer(size={len(self.buf)}/{self.capacity})"
