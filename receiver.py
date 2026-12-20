"""Q-learning receiver with epsilon-greedy policy

Q(o, a) is a small neural network (one ReLU hidden layer) trained on the
temporal difference error with mini-batch RMSprop, implemented in TensorFlow.
"""

import numpy as np
import tensorflow as tf


class Receiver:
    def __init__(
        self,
        vocab_size=4,
        *,
        goal_size=25,
        hidden_size=64,
        gamma=0.9,
        epsilon=0.05,
        learning_rate=1e-3,
        batch_size=10,
        rms_rho=0.9,
        rms_epsilon=1e-10,
        seed=None,
    ):

        self.obs_size = goal_size + vocab_size
        self.gamma = gamma
        self.epsilon = epsilon
        self.batch_size = batch_size
        self.rng = np.random.default_rng(seed)
        tf.keras.utils.set_random_seed(seed)

        # paper leaves the architecture unspecified
        # uniform weights and zero biases
        self.network = tf.keras.Sequential([
            tf.keras.Input((self.obs_size,)),
            tf.keras.layers.Dense(hidden_size, activation="relu"),
            tf.keras.layers.Dense(4),
        ])
        self.optimizer = tf.keras.optimizers.RMSprop(learning_rate, rho=rms_rho, epsilon=rms_epsilon)
        self._batch = []

    def q_values(self, obs):
        return self.network(np.atleast_2d(obs)).numpy()[0]

    def select_action(self, obs, *, greedy=False):
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(4))
        return int(np.argmax(self.q_values(obs)))

    def update(self, obs, action, reward, next_obs, terminated):
        """Called after every receiver move.
        Return the mean squared loss before the update, or None while filling.
        """
        self._batch.append((obs, action, reward, next_obs, terminated))
        if len(self._batch) < self.batch_size:
            return None

        obs, actions, rewards, next_obs, terminated = map(np.array, zip(*self._batch))
        rewards = rewards.astype(np.float32)
        terminated = terminated.astype(np.float32)

        # L = mean((R_t + gamma * max_a Q(o_t+1, a) - Q(o_t, a_t))^2)
        targets = rewards + self.gamma * tf.reduce_max(self.network(next_obs), axis=1) * (1 - terminated)
        with tf.GradientTape() as tape:
            values = tf.gather(self.network(obs), actions, batch_dims=1)
            loss = tf.reduce_mean((values - targets) ** 2)
        gradients = tape.gradient(loss, self.network.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.network.trainable_variables))
        self._batch.clear()
        return float(loss)