"""Contextual bandit sender with epsilon-greedy policy

Each sender observes the initial goal, selects a message, and learns
from the final episode reward using mini-batch RMSprop.

For M senders, we use independent instances with the same vocabulary
size N and epsilon but different random seeds. Together, they can
produce N**M distinct joint messages.
"""

import numpy as np


class Sender:
    def __init__(
        self,
        vocab_size=4,
        *,
        goal_size=25,
        epsilon=0.05,
        learning_rate=1e-3,
        batch_size=10,
        rms_decay=0.9,
        rms_epsilon=1e-10,
        seed=None,
    ):

        self.vocab_size = vocab_size
        self.epsilon = epsilon
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.rms_decay = rms_decay
        self.rms_epsilon = rms_epsilon
        self.rng = np.random.default_rng(seed)

        #  paper leaves initialization unspecified. We use Glorot uniform
        # weights, zero biases and RMSprop mean squares initialized to one
        limit = np.sqrt(6 / (goal_size + vocab_size))
        self.weights = self.rng.uniform(-limit, limit, (goal_size, vocab_size))
        self.bias = np.zeros(vocab_size)
        self._ms_weights = np.ones_like(self.weights)
        self._ms_bias = np.ones_like(self.bias)
        self._batch = []

    def q_values(self, goal):
        return goal @ self.weights + self.bias

    def select_action(self, goal, *, greedy=False):
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.vocab_size))
        return int(np.argmax(self.q_values(goal)))

    def update(self, goal, message, reward):
        """Called only at episode end, using the original goal and sent symbol.
        Return the mean squared loss before the update, or None while filling.
        """
        self._batch.append((goal.copy(), message, reward))
        if len(self._batch) < self.batch_size:
            return None

        goals, messages, rewards = zip(*self._batch)
        goals = np.stack(goals)
        values = self.q_values(goals)
        rows = np.arange(self.batch_size)
        errors = values[rows, messages] - rewards

        # L = mean((Q(c, m) - R_T)^2)
        grad_q = np.zeros_like(values)
        grad_q[rows, messages] = 2 * errors / self.batch_size
        self._rmsprop(self.weights, goals.T @ grad_q, self._ms_weights)
        self._rmsprop(self.bias, grad_q.sum(axis=0), self._ms_bias)
        self._batch.clear()
        return float(np.mean(errors**2))

    def _rmsprop(self, parameter, gradient, mean_square):
        """Uncentered RMSprop"""
        mean_square *= self.rms_decay
        mean_square += (1 - self.rms_decay) * gradient**2
        parameter -= self.learning_rate * gradient / np.sqrt(mean_square + self.rms_epsilon)
