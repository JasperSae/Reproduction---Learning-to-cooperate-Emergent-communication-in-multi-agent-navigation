from __future__ import annotations
from typing import Any
import gymnasium as gym
from gymnasium import spaces
import numpy as np

class EmergentNavEnv(gym.Env):
    """Cooperative 5x5 gridworld navigation task with sender(s) and one receiver.

    Episode flow:
    - t = 0 (phase 0): The sender(s) observe the one-hot goal vector (25,) and emit
      M discrete symbols, each in {0, ..., vocab_size - 1}. Senders do not observe
      the receiver position, and t = 0 never randomly terminates.
    - t > 0 (phase 1): The receiver observes [one_hot(pos), one_hot(m_1), ..., one_hot(m_M)]
      and takes one navigation action (0=up, 1=down, 2=left, 3=right). Messages persist
      until the episode ends. Reaching the goal yields reward 1.0 and terminates;
      otherwise the episode randomly terminates with probability p_term.
    """

    metadata = {"render_modes": ["ansi", "human"]}

    GRID_SIZE: int = 5
    START_POS: tuple[int, int] = (2, 2)
    WALLS: tuple[tuple[int, int], ...] = ()
    _ACTION_DELTAS: tuple[tuple[int, int], ...] = ((-1, 0), (1, 0), (0, -1), (0, 1))

    def __init__(
        self,
        num_senders: int = 1,
        vocab_size: int = 4,
        p_term: float = 0.1,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()
        if num_senders < 1:
            raise ValueError("num_senders must be >= 1")
        if vocab_size < 1:
            raise ValueError("vocab_size must be >= 1")
        if not 0.0 <= p_term <= 1.0:
            raise ValueError("p_term must be in [0.0, 1.0]")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"Unsupported render_mode: {render_mode}")

        self.num_senders = int(num_senders)
        self.vocab_size = int(vocab_size)
        self.p_term = float(p_term)
        self.render_mode = render_mode

        self._num_cells = self.GRID_SIZE * self.GRID_SIZE
        self._walls = set(self.WALLS)
        self._valid_goals = [
            (r, c)
            for r in range(self.GRID_SIZE)
            for c in range(self.GRID_SIZE)
            if (r, c) not in self._walls and (r, c) != self.START_POS
        ]
        if not self._valid_goals:
            raise ValueError("Layout must contain at least one valid goal cell.")

        receiver_obs_dim = self._num_cells + self.num_senders * self.vocab_size
        self.observation_space = spaces.Dict(
            {
                "phase": spaces.Discrete(2),
                "goal": spaces.Box(0.0, 1.0, shape=(self._num_cells,), dtype=np.float32),
                "receiver": spaces.Box(0.0, 1.0, shape=(receiver_obs_dim,), dtype=np.float32),
            }
        )
        self.action_space = spaces.Dict(
            {
                "message": spaces.MultiDiscrete([self.vocab_size] * self.num_senders),
                "move": spaces.Discrete(4),
            }
        )

        self.receiver_pos: tuple[int, int] = self.START_POS
        self.goal_pos: tuple[int, int] = self._valid_goals[0]
        self.messages: np.ndarray | None = None
        self.step_count: int = 0

    def _cell_index(self, pos: tuple[int, int]) -> int:
        return pos[0] * self.GRID_SIZE + pos[1]

    def _get_obs(self) -> dict[str, Any]:
        goal_vec = np.zeros(self._num_cells, dtype=np.float32)
        receiver_vec = np.zeros(
            self._num_cells + self.num_senders * self.vocab_size, dtype=np.float32
        )

        if self.step_count == 0:
            goal_vec[self._cell_index(self.goal_pos)] = 1.0
            phase = 0
        else:
            phase = 1
            receiver_vec[self._cell_index(self.receiver_pos)] = 1.0
            assert self.messages is not None
            offset = self._num_cells
            for i, msg in enumerate(self.messages):
                receiver_vec[offset + i * self.vocab_size + int(msg)] = 1.0

        return {"phase": phase, "goal": goal_vec, "receiver": receiver_vec}

    def _get_info(self, goal_reached: bool = False, random_termination: bool = False) -> dict[str, Any]:
        return {
            "step": self.step_count,
            "receiver_pos": self.receiver_pos,
            "goal_pos": self.goal_pos,
            "messages": None if self.messages is None else self.messages.copy(),
            "goal_reached": goal_reached,
            "random_termination": random_termination,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        super().reset(seed=seed)
        self.receiver_pos = self.START_POS
        self.messages = None
        self.step_count = 0

        if options is not None and "goal_pos" in options:
            goal = tuple(options["goal_pos"])
            if goal not in self._valid_goals:
                raise ValueError(f"Invalid goal_pos {goal} for {self.__class__.__name__}")
            self.goal_pos = goal
        else:
            idx = int(self.np_random.integers(len(self._valid_goals)))
            self.goal_pos = self._valid_goals[idx]

        return self._get_obs(), self._get_info()

    def step(
        self, action: dict[str, Any]
    ) -> tuple[dict[str, Any], float, bool, bool, dict[str, Any]]:
        if self.step_count == 0:
            msg = np.asarray(action["message"], dtype=np.int64)
            if msg.shape != (self.num_senders,):
                raise ValueError(f"Expected message shape {(self.num_senders,)}, got {msg.shape}")
            if np.any(msg < 0) or np.any(msg >= self.vocab_size):
                raise ValueError(f"Message symbols must be in [0, {self.vocab_size - 1}]")
            self.messages = msg.copy()
            self.step_count = 1
            return self._get_obs(), 0.0, False, False, self._get_info()

        move = int(action["move"])
        if not 0 <= move < 4:
            raise ValueError(f"Invalid move action {move}; expected 0..3")

        dr, dc = self._ACTION_DELTAS[move]
        nr, nc = self.receiver_pos[0] + dr, self.receiver_pos[1] + dc
        if 0 <= nr < self.GRID_SIZE and 0 <= nc < self.GRID_SIZE and (nr, nc) not in self._walls:
            self.receiver_pos = (nr, nc)

        self.step_count += 1

        if self.receiver_pos == self.goal_pos:
            return (
                self._get_obs(),
                1.0,
                True,
                False,
                self._get_info(goal_reached=True),
            )

        rand_term = bool(self.np_random.random() < self.p_term)
        return (
            self._get_obs(),
            0.0,
            rand_term,
            False,
            self._get_info(random_termination=rand_term),
        )

    def render(self) -> str | None:
        if self.render_mode is None:
            return None
        rows = []
        for r in range(self.GRID_SIZE):
            cells = []
            for c in range(self.GRID_SIZE):
                pos = (r, c)
                if pos in self._walls:
                    cells.append("#")
                elif pos == self.receiver_pos and pos == self.goal_pos:
                    cells.append("*")
                elif pos == self.receiver_pos:
                    cells.append("R")
                elif pos == self.goal_pos:
                    cells.append("G")
                else:
                    cells.append(".")
            rows.append(" ".join(cells))
        grid_str = "\n".join(rows)
        if self.render_mode == "human":
            print(grid_str)
            return None
        return grid_str


class PongEnv(EmergentNavEnv):
    """5x5 'Pong' layout from Figure 2 (14 non-start goal locations)."""

    WALLS = ((0, 2), (1, 0), (1, 2), (1, 4), (2, 0), (2, 4), (3, 0), (3, 2), (3, 4), (4, 2))


class FourRoomEnv(EmergentNavEnv):
    """5x5 'Four room' layout from Figure 2 (18 non-start goal locations)."""

    WALLS = ((0, 2), (2, 0), (2, 1), (2, 3), (2, 4), (4, 2))


class TwoRoomEnv(EmergentNavEnv):
    """5x5 'Two room' layout from Figure 2 (20 non-start goal locations)."""

    WALLS = ((0, 2), (1, 2), (3, 2), (4, 2))


class FlowerEnv(EmergentNavEnv):
    """5x5 'Flower' layout from Figure 2 (20 non-start goal locations)."""

    WALLS = ((0, 2), (2, 0), (2, 4), (4, 2))


class EmptyRoomEnv(EmergentNavEnv):
    """5x5 'Empty room' layout from Figure 2 (24 non-start goal locations)."""

    WALLS = ()