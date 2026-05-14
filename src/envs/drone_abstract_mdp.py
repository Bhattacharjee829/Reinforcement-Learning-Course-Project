"""
drone_abstract_mdp.py
Coarse discretization of the continuous drone map for tabular RL and DP.
It uses the same obstacle, zone, start, and goal configuration as DroneContinuousEnv.
"""

import numpy as np
from collections import defaultdict
from src.envs.world_config import WorldConfig


class DroneAbstractMDP:
    N_ACTIONS = 5

    _DELTA = {
        0: (-1, 0),
        1: (1, 0),
        2: (0, -1),
        3: (0, 1),
        4: (0, 0),
    }

    def __init__(
        self,
        world=None,
        rows=20,
        cols=20,
        n_batt=5,
        p_noise=0.1,
        r_goal=100.0,
        r_collision=-50.0,
        r_step=-1.0,
        r_high=2.0,
        r_low=-3.0,
        r_energy=-0.5,
    ):
        self.world = world or WorldConfig()
        self.rows = rows
        self.cols = cols
        self.n_batt = n_batt
        self.p_noise = p_noise

        self.cw = self.world.width / cols
        self.ch = self.world.height / rows

        self._obs_cells = set()
        self._low_cells = set()
        self._high_cells = set()

        for r in range(rows):
            for c in range(cols):
                cx = (c + 0.5) * self.cw
                cy = (r + 0.5) * self.ch

                if self.world.is_obstacle(cx, cy):
                    self._obs_cells.add((r, c))
                elif self.world.get_zone(cx, cy) == "low_info":
                    self._low_cells.add((r, c))
                elif self.world.get_zone(cx, cy) == "high_info":
                    self._high_cells.add((r, c))

        sx, sy = self.world.start
        gx, gy = self.world.goal

        self.start_rc = (int(sy / self.ch), int(sx / self.cw))
        self.goal_rc = (int(gy / self.ch), int(gx / self.cw))

        self.start = (self.start_rc[0], self.start_rc[1], n_batt - 1)
        self.start_state = self.start

        self._rw = {
            "goal": r_goal,
            "collision": r_collision,
            "step": r_step,
            "high": r_high,
            "low": r_low,
            "energy": r_energy,
        }

        self.T = {}
        self.R = {}

        self._build()

    def reset(self):
        return self.start_state

    def states(self):
        return list(self.T.keys())

    def is_terminal(self, s):
        r, c, _ = s
        return (r, c) == self.goal_rc or (r, c) in self._obs_cells

    def transitions(self, s, a):
        return self.T.get(s, {}).get(a, [])

    def reward(self, s, a):
        return self.R.get(s, {}).get(a, 0.0)

    def get_transitions(self, s, a):
        return self.transitions(s, a)

    def get_reward(self, s, a):
        return self.reward(s, a)

    def _build(self):
        for r in range(self.rows):
            for c in range(self.cols):
                if (r, c) in self._obs_cells:
                    continue

                for b in range(self.n_batt):
                    s = (r, c, b)
                    self.T[s] = {}
                    self.R[s] = {}

                    for a in range(self.N_ACTIONS):
                        trans, rew = self._tr(s, a)
                        self.T[s][a] = trans
                        self.R[s][a] = rew

    def _move(self, r, c, a):
        dr, dc = self._DELTA[a]

        nr = int(np.clip(r + dr, 0, self.rows - 1))
        nc = int(np.clip(c + dc, 0, self.cols - 1))

        if (nr, nc) in self._obs_cells:
            return r, c

        return nr, nc

    def _tr(self, s, a):
        r, c, b = s

        counts = defaultdict(float)
        counts[self._move(r, c, a)] += 1.0 - self.p_noise

        other_actions = [x for x in range(self.N_ACTIONS) if x != a]

        for other_action in other_actions:
            counts[self._move(r, c, other_action)] += self.p_noise / len(other_actions)

        if a != 4:
            nb = max(0, b - 1)
        else:
            nb = b

        trans = []

        for (nr, nc), prob in counts.items():
            trans.append((prob, (nr, nc, nb)))

        nr2, nc2 = self._move(r, c, a)

        rew = self._rw["step"] + self._rw["energy"]

        if (nr2, nc2) == self.goal_rc:
            rew = self._rw["goal"]
        elif (nr2, nc2) in self._obs_cells:
            rew = self._rw["collision"]
        elif (nr2, nc2) in self._high_cells:
            rew += self._rw["high"]
        elif (nr2, nc2) in self._low_cells:
            rew += self._rw["low"]

        return trans, rew

    def print_grid(self):
        print("")
        print(f"Abstract MDP ({self.rows} x {self.cols}) - same map as continuous env")

        for r in range(self.rows - 1, -1, -1):
            row = ""

            for c in range(self.cols):
                if (r, c) in self._obs_cells:
                    row += "#"
                elif (r, c) == self.goal_rc:
                    row += "G"
                elif (r, c) == self.start_rc:
                    row += "S"
                elif (r, c) in self._high_cells:
                    row += "+"
                elif (r, c) in self._low_cells:
                    row += "-"
                else:
                    row += "."

            print(row)

        print("# = obstacle, G = goal, S = start, + = high_info, - = low_info, . = free")