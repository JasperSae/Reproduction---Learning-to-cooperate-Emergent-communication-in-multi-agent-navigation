"""Contextual bandit sender with epsilon-greedy policy

Each sender observes the initial goal, selects a message, and learns
from the final episode reward using mini-batch RMSprop.

For M senders, we use independent instances with the same vocabulary
size N and epsilon but different random seeds. Together, they can
produce N**M distinct joint messages.
"""

import numpy as np
import tensorflow as tf


class Sender:
    def __init__(
        self,
        vocab_size=4,
        *,
        goal_size=25,
        epsilon=0.05,
        learning_rate=1e-3,
        batch_size=10,
        rms_rho=0.9,
        rms_epsilon=1e-10,
        seed=None,
    ):

        self.vocab_size = vocab_size
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)

        if seed is not None:
            tf.keras.utils.set_random_seed(seed)

        # Single linear layer
        self.network = tf.keras.Sequential([
            tf.keras.Input(shape=(goal_size,)),
            tf.keras.layers.Dense(vocab_size),
        ])

        self.optimizer = tf.keras.optimizers.RMSprop(
            learning_rate=learning_rate,
            rho=rms_rho,
            epsilon=rms_epsilon,
        )

        self._batch = []

    def q_values(self, goal):
        return self.network(np.atleast_2d(goal)).numpy()[0]

    def select_action(self, goal, *, greedy=False):
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.vocab_size))

        return int(np.argmax(self.q_values(goal)))

    def update(self, goal, message, reward):
        """Called at the end of each episode."""

        self._batch.append((goal.copy(), message, reward))
        if len(self._batch) < self.batch_size:
            return None

        goals, messages, rewards = map(np.array, zip(*self._batch))
        rewards = rewards.astype(np.float32)
        # L = mean((R_T - Q(c, m))²)
        with tf.GradientTape() as tape:
            values = tf.gather(
                self.network(goals), messages, batch_dims=1
            )
            loss = tf.reduce_mean((values - rewards) ** 2)
        gradients = tape.gradient(
            loss, self.network.trainable_variables
        )
        self.optimizer.apply_gradients(
            zip(gradients, self.network.trainable_variables)
        )

        self._batch.clear()
        return float(loss)