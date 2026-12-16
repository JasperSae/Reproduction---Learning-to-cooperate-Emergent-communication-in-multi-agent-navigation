"""Run from Project_CGT with python -m unittest -v test_sender."""

import unittest

import numpy as np

from emergent_nav_env import GRID, EmergentNavEnv
from sender import Sender


def dummy_receiver(observation):
    """Test only. Repeat the direction encoded by the single four-symbol message."""
    message = observation[GRID * GRID:]
    return int(np.argmax(message))  # 0 up, 1 down, 2 left, 3 right


class TestSender(unittest.TestCase):

    def test_learns_messages_in_empty_room(self):
        env = EmergentNavEnv(layout="EmptyRoom", gamma=0.7)
        env.reset(seed=5)
        sender = Sender(vocab_size=env.vocab_size, seed=0)
        # the four adjacent cells, in the environment's move order.
        targets = [(1, 2), (3, 2), (2, 1), (2, 3)]

        for episode in range(40_000):
            target = targets[episode % len(targets)]
            obs, _ = env.reset(options={"goal_pos": target})
            goal = obs["goal"]  # Hidden after the communication step.
            message = sender.select_action(goal)
            obs, _, terminated, truncated, _ = env.step({"message": [message]})
            while not (terminated or truncated):
                move = dummy_receiver(obs["receiver"])
                obs, reward, terminated, truncated, _ = env.step({"move": move})
            sender.update(goal, message, reward)

        for direction, target in enumerate(targets):
            obs, _ = env.reset(options={"goal_pos": target})
            message = sender.select_action(obs["goal"], greedy=True)
            self.assertEqual(message, direction)
            obs, _, _, _, _ = env.step({"message": [message]})
            move = dummy_receiver(obs["receiver"])
            _, reward, terminated, _, _ = env.step({"move": move})
            self.assertTrue(terminated)
            self.assertEqual(reward, 1.0)
