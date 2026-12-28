"""Figure 3 experiments. With no arguments this only previews the plan."""

import argparse
from collections import deque
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from emergent_nav_env import EmergentNavEnv, LAYOUTS, MOVES, START
from sender import Sender

# Table 1. Use the italicized learning and exploration rates for reported runs.
CAPACITIES = (3, 4, 5, 8, 9, 16, 25, 27, 32, 36, 64)
GAMMAS = (0.7, 0.8, 0.9)
RATES = (1e-4, 5e-4, 1e-3)
EPS_S = (0.01, 0.05)
EPS_R = (0.01, 0.05, 0.1)
SEEDS = (42,)
STEPS = 20_000_000
LOG_EVERY = 100_000
RESULTS = Path(__file__).parent / "figure3_results"


def plan(*, gammas=GAMMAS, seeds=SEEDS):
    """Enumerate equal-vocabulary teams with C = N**M, plus both baselines."""
    teams = [(m, n) for m in range(1, 6) for n in range(2, max(CAPACITIES) + 1)
             if n**m in CAPACITIES]
    rows = []
    for layout, gamma, seed, lr, er in product(LAYOUTS, gammas, seeds, RATES, EPS_R):
        for (m, n), es in product(teams, EPS_S):
            rows.append((layout, gamma, seed, lr, er, f"{m}S-1R", m, n, es))
        rows.append((layout, gamma, seed, lr, er, "Random", 1, 4, None))
        rows.append((layout, gamma, seed, lr, er, "Q-learning", 0, 0, None))
    df = pd.DataFrame(rows, columns=["layout", "gamma", "seed", "learning_rate",
                                     "epsilon_r", "method", "M", "N", "epsilon_s"])
    df["C"] = (df.N ** df.M).where(df.epsilon_s.notna(), 0)
    return df.assign(steps_total=STEPS, log_every=LOG_EVERY, hidden_size=64, batch_size=10)


def optimal_return(env):
    """Average shortest-path success probability for uniform random goals."""
    distances = {START: 0}
    queue = deque([START])
    goals = set(env.goals)
    while queue:
        r, c = queue.popleft()
        for dr, dc in MOVES:
            pos = (r + dr, c + dc)
            if pos in goals and pos not in distances:
                distances[pos] = distances[r, c] + 1
                queue.append(pos)
    # Random termination acts as a discount on the optimal episode reward.
    # Goal arrival is checked before random termination, so d-1 survival events.
    return np.mean([env.gamma ** (distances[g] - 1) for g in env.goals])


def save_weights(run_id, senders, receiver):
    """Keep the final policies together by run ID and Sender position."""
    RESULTS.mkdir(exist_ok=True)
    for i, sender in enumerate(senders):
        weights, bias = sender.network.get_weights()
        np.savez(RESULTS / f"run_{run_id}_sender_{i}.npz",
                 weights=weights, bias=bias)
    receiver.network.save_weights(RESULTS / f"run_{run_id}_receiver.weights.h5")


def experiment(cfg, *, save_models=True):
    """Train one team or baseline and return its interval statistics."""
    from receiver import Receiver

    informed = cfg.method == "Q-learning"
    # The environment always has a communication phase. For the informed
    # baseline, a single one-hot block of length 25 carries the goal exactly.
    m, n = (1, 25) if informed else (cfg.M, cfg.N)
    env = EmergentNavEnv(cfg.layout, m, n, cfg.gamma)
    maximum = optimal_return(env)
    rng = np.random.default_rng(cfg.seed + 1)
    senders = []
    if cfg.C > 0:
        for i in range(m):
            senders.append(Sender(n, epsilon=cfg.epsilon_s, learning_rate=cfg.learning_rate,
                                  batch_size=cfg.batch_size, seed=cfg.seed + i + 1))
    receiver = Receiver(m * n, gamma=cfg.gamma, epsilon=cfg.epsilon_r,
                        learning_rate=cfg.learning_rate, batch_size=cfg.batch_size,
                        hidden_size=cfg.hidden_size, seed=cfg.seed + m + 1)
    obs, _ = env.reset(seed=cfg.seed)
    history = []
    successes = completed = 0
    for step in range(1, cfg.steps_total + 1):
        if obs["phase"] == 0:
            goal = obs["goal"]
            if informed:
                messages = [int(goal.argmax())]
            elif cfg.method == "Random":
                messages = [int(rng.integers(n))]
            else:
                messages = [s.select_action(goal) for s in senders]
            obs, _, _, _, _ = env.step({"message": messages})
        else:
            state = obs["receiver"]
            action = receiver.select_action(state)
            obs, reward, terminated, truncated, _ = env.step({"move": action})
            receiver.update(state, action, reward, obs["receiver"], terminated)
            if terminated or truncated:
                for sender, message in zip(senders, messages):
                    sender.update(goal, message, reward)
                successes += int(reward)
                completed += 1
                obs, _ = env.reset()

        if step % cfg.log_every == 0 or step == cfg.steps_total:
            mean = successes / completed if completed else np.nan
            history.append((step, completed, successes, mean, mean / maximum))
            successes = completed = 0
    env.close()
    if save_models:
        save_weights(cfg.Index, senders, receiver)
    return pd.DataFrame(history, columns=["steps", "episodes_in_interval", "successes",
                                          "Return", "Return*"]).assign(optimal_return=maximum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", nargs=2, type=int, metavar=("START", "STOP"),
                        help="Explicitly train zero-based run IDs in [START, STOP)")
    args = parser.parse_args()
    runs = plan()
    print(f"{len(runs):,} runs, {runs.steps_total.sum():,} steps total")
    if args.train is None:
        print(runs.head().to_string())
        return
    start, stop = args.train
    if not 0 <= start < stop <= len(runs):
        parser.error("Expected 0 <= START < STOP <= number of runs")
    RESULTS.mkdir(exist_ok=True)
    manifest = RESULTS / "plan.csv"
    if not manifest.exists():
        runs.to_csv(manifest, index=False)
    pd.testing.assert_frame_equal(pd.read_csv(manifest), runs)
    for cfg in runs.iloc[start:stop].itertuples():
        path = RESULTS / f"run_{cfg.Index}.csv"
        if path.exists():
            continue
        print(f"Training {cfg}", flush=True)
        result = experiment(cfg)
        temp = path.with_suffix(".tmp")
        result.to_csv(temp, index=False)
        temp.replace(path)


if __name__ == "__main__":
    main()
