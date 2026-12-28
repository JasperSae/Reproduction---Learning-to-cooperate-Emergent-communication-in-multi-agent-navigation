"""Graph-compiled training steps for the two reference agents."""

import numpy as np
import tensorflow as tf
from receiver import Receiver
from sender import Sender


class CompiledReceiver(Receiver):
    @tf.function
    def _infer(self, x):
        return self.network(x)

    def q_values(self, obs):
        return self._infer(np.atleast_2d(obs)).numpy()[0]

    def update(self, obs, action, reward, next_obs, terminated):
        self._batch.append((obs, action, reward, next_obs, terminated))
        if len(self._batch) < self.batch_size:
            return None
        x, a, r, y, done = map(np.array, zip(*self._batch))
        self._batch.clear()
        return float(self._learn(x, a, r.astype(np.float32), y, done.astype(np.float32)))

    @tf.function
    def _learn(self, x, actions, rewards, y, done):
        future = tf.reduce_max(self.network(y), axis=1)
        targets = rewards + self.gamma * future * (1 - done)
        with tf.GradientTape() as tape:
            values = tf.gather(self.network(x), actions, batch_dims=1)
            loss = tf.reduce_mean((values - targets) ** 2)
        variables = self.network.trainable_variables
        self.optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables))
        return loss


class CompiledSender(Sender):
    """Keep the original policy and batching, tracing only tensor operations."""

    @tf.function
    def _infer(self, x):
        return self.network(x)

    def q_values(self, goal):
        return self._infer(np.atleast_2d(goal)).numpy()[0]

    def update(self, goal, message, reward):
        self._batch.append((goal.copy(), message, reward))
        if len(self._batch) < self.batch_size:
            return None
        goals, messages, rewards = map(np.array, zip(*self._batch))
        self._batch.clear()
        return float(self._learn(goals, messages, rewards.astype(np.float32)))

    @tf.function
    def _learn(self, goals, messages, rewards):
        with tf.GradientTape() as tape:
            values = tf.gather(self.network(goals), messages, batch_dims=1)
            loss = tf.reduce_mean((values - rewards) ** 2)
        variables = self.network.trainable_variables
        self.optimizer.apply_gradients(zip(tape.gradient(loss, variables), variables))
        return loss
