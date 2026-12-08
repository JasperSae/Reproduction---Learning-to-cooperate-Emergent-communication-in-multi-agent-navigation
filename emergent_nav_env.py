"""Cooperative 5x5 gridworld navigation with sender(s) and one receiver.

Episode flow:
  step 0: the sender(s) see the goal (one-hot) and each emit one symbol.
          Nothing moves and the episode cannot end here.
  step 1+: the receiver sees [one_hot(position), one_hot(msg_1), ..., one_hot(msg_M)]
           and moves (0=up, 1=down, 2=left, 3=right).
           Reaching the goal gives reward 1 and ends the episode.
           Otherwise the episode ends at random with probability p_term = 1 - gamma.

The sender reward is NOT handled here: the training loop should give every
sender the final episode reward (1 or 0) once the episode is over.
"""
from collections import deque

import gymnasium as gym
import numpy as np
from gymnasium import spaces
from gymnasium.envs.registration import register

GRID = 5
START = (2, 2)
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]  # up, down, left, right


# Wall cells for each layout from Figure 2
LAYOUTS = {
    "Pong":      ((0, 2), (1, 0), (1, 2), (1, 4), (2, 0), (2, 4), (3, 0), (3, 2), (3, 4), (4, 2)),
    "FourRoom":  ((0, 2), (2, 0), (2, 1), (2, 3), (2, 4), (4, 2)),
    "TwoRoom":   ((0, 2), (1, 2), (3, 2), (4, 2)),
    "Flower":    ((0, 2), (2, 0), (2, 4), (4, 2)),
    "EmptyRoom": (),
}


class EmergentNavEnv(gym.Env):
    def __init__(self, layout="Pong", num_senders=1, vocab_size=4, gamma=0.9):
        self.walls = LAYOUTS[layout]
        self.num_senders = num_senders
        self.vocab_size = vocab_size
        self.gamma = gamma
        self.p_term = 1.0 - gamma  # paper: p_term = 1 - gamma

        # every non-wall cell except the start can be a goal
        self.goals = [
            (r, c)
            for r in range(GRID)
            for c in range(GRID)
            if (r, c) not in self.walls and (r, c) != START
        ]

        cells = GRID * GRID
        self.observation_space = spaces.Dict({
            "phase": spaces.Discrete(2),  # 0 = sender turn, 1 = receiver turn
            "goal": spaces.Box(0.0, 1.0, (cells,), np.float32),
            "receiver": spaces.Box(0.0, 1.0, (cells + num_senders * vocab_size,), np.float32),
        })
        self.action_space = spaces.Dict({
            "message": spaces.MultiDiscrete([vocab_size] * num_senders),
            "move": spaces.Discrete(4),
        })

    # helpers
    def _one_hot_pos(self, pos):
        vec = np.zeros(GRID * GRID, dtype=np.float32)
        vec[pos[0] * GRID + pos[1]] = 1.0
        return vec

    def _obs(self):
        goal = np.zeros(GRID * GRID, dtype=np.float32)
        receiver = np.zeros(GRID * GRID + self.num_senders * self.vocab_size, dtype=np.float32)

        if self.t == 0:
            # sender turn: only the goal is visible
            goal = self._one_hot_pos(self.goal_pos)
            return {"phase": 0, "goal": goal, "receiver": receiver}

        # receiver turn: own position + every message (messages persist)
        receiver[:GRID * GRID] = self._one_hot_pos(self.pos)
        for i, m in enumerate(self.messages):
            receiver[GRID * GRID + i * self.vocab_size + m] = 1.0
        return {"phase": 1, "goal": goal, "receiver": receiver}

    def _info(self, goal_reached=False):
        # goal_pos is for analysis only, the receiver must never read it
        return {"goal_pos": self.goal_pos, "pos": self.pos, "goal_reached": goal_reached}

    # gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.pos = START
        self.t = 0
        self.messages = None
        if options and "goal_pos" in options:
            self.goal_pos = tuple(options["goal_pos"])
        else:
            self.goal_pos = self.goals[self.np_random.integers(len(self.goals))]
        return self._obs(), self._info()

    def step(self, action):
        # --- step 0: senders talk ---
        if self.t == 0:
            self.messages = np.atleast_1d(action["message"]).astype(int)
            self.t = 1
            return self._obs(), 0.0, False, False, self._info()

        # --- later steps: receiver moves (walls and borders block the move) ---
        dr, dc = MOVES[int(action["move"])]
        new_pos = (self.pos[0] + dr, self.pos[1] + dc)
        inside = 0 <= new_pos[0] < GRID and 0 <= new_pos[1] < GRID
        if inside and new_pos not in self.walls:
            self.pos = new_pos
        self.t += 1

        if self.pos == self.goal_pos:
            return self._obs(), 1.0, True, False, self._info(goal_reached=True)

        # episode can end at random with probability p_term = 1 - gamma
        random_end = bool(self.np_random.random() < self.p_term)
        return self._obs(), 0.0, random_end, False, self._info()

    def render(self):
        rows = []
        for r in range(GRID):
            row = ""
            for c in range(GRID):
                if (r, c) in self.walls:
                    row += "# "
                elif (r, c) == self.pos:
                    row += "R "
                elif (r, c) == self.goal_pos:
                    row += "G "
                else:
                    row += ". "
            rows.append(row)
        return "\n".join(rows)