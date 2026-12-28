"""Train or resume a single experiment. Each worker owns a complete run."""

import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED

from config import (
    EXPERIMENTS,
    GAMMA,
    LEARNING_RATE,
    RERUNS,
    SEEDS,
    transitions,
    add_seed_options,
    seed_selection,
)
from numba_training import INFORMED, RANDOM, TEAM, simulate
import numpy as np
import pandas as pd


def plan(name, seeds=None):
    """Select the same teams, baselines and row order as the reference Figure 3 plan."""
    import figure3_runs

    if name == "grid":
        # Reuse the complete reference grid, including its two receiver baselines.
        return figure3_runs.plan(seeds=seeds if seeds is not None else figure3_runs.SEEDS)

    epsilon = EXPERIMENTS[name]
    rows = figure3_runs.plan(gammas=[GAMMA], seeds=seeds if seeds is not None else SEEDS)
    selected = rows[
        (rows.learning_rate == LEARNING_RATE)
        & (rows.epsilon_r == epsilon)
        & ((rows.epsilon_s == epsilon) | (rows.C == 0))
    ]
    return selected.reset_index(drop=True)


def initialize(cfg):
    """Create Keras models on the main thread because initialization sets a global seed."""
    from figure3_runs import EmergentNavEnv, optimal_return
    from receiver import Receiver
    from sender import Sender

    mode = {"Random": RANDOM, "Q-learning": INFORMED}.get(cfg.method, TEAM)
    # The informed baseline encodes the exact goal as a single 25-symbol message.
    m, n = (1, 25) if mode == INFORMED else (cfg.M, cfg.N)
    env = EmergentNavEnv(cfg.layout, m, n, cfg.gamma)
    goals = np.array([5 * r + c for r, c in env.goals])
    moves = transitions(env.walls)
    maximum = optimal_return(env)
    env.close()

    # Each sender stores its 25 weight rows and a final row for the bias.
    senders = np.zeros((m, 26, n), dtype=np.float32)
    if mode == TEAM:
        for i in range(m):
            agent = Sender(n, seed=cfg.seed + i + 1)
            senders[i] = np.vstack(agent.network.get_weights())

    # A fixed-length tuple avoids compiling a different kernel for each team size.
    rngs = tuple(np.random.default_rng(cfg.seed + i + 1) for i in range(5))
    receiver = Receiver(m * n, seed=cfg.seed + m + 1, hidden_size=cfg.hidden_size)
    agents = (senders, *receiver.network.get_weights())
    inputs = (mode, goals, moves, np.random.default_rng(cfg.seed), rngs, receiver.rng)
    return maximum, inputs, agents


def train_one(cfg, job, path):
    maximum, inputs, agents = job
    counts = simulate(
        cfg.steps_total,
        cfg.log_every,
        cfg.learning_rate,
        cfg.batch_size,
        cfg.gamma,
        cfg.epsilon_s,
        cfg.epsilon_r,
        *inputs,
        *agents,
    )
    s, w, b, v, c = agents
    if not cfg.C:
        s = np.empty((0, 26, 0), dtype=np.float32)
    if not all(np.isfinite(a).all() for a in agents):
        raise ValueError(f"Non-finite model weights in run {cfg.Index}")

    # Only complete checkpoints get a .npz extension, so interrupted runs can restart.
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as file:
        np.savez_compressed(file, counts=counts, maximum=maximum, senders=s, w=w, b=b, v=v, c=c)
    temp.replace(path)


def train(rows, selected, data, workers):
    # The full manifest keeps checkpoint IDs stable across partial launches.
    data.mkdir(parents=True, exist_ok=True)
    manifest = data / "plan.csv"
    if manifest.exists():
        pd.testing.assert_frame_equal(rows, pd.read_csv(manifest))
    else:
        rows.to_csv(manifest, index=False)

    jobs = [(cfg, data / f"{cfg.Index:03d}.npz") for cfg in selected.itertuples()]
    missing = [(cfg, path) for cfg, path in jobs if not path.exists()]
    print(f"{len(missing)} new runs, {len(jobs) - len(missing)} already complete in {data}", flush=True)

    # Keep only a worker-sized batch of initialized networks in memory.
    pending = set()
    completed = 0
    with ThreadPoolExecutor(workers) as pool:
        for cfg, path in missing:
            pending.add(pool.submit(train_one, cfg, initialize(cfg), path))
            if len(pending) == workers:
                finished, pending = wait(pending, return_when=FIRST_COMPLETED)
                for task in finished:
                    task.result()
                completed += len(finished)
                print(f"{completed}/{len(missing)} new runs complete", flush=True)
        for task in pending:
            task.result()
    print(f"All {len(jobs)} selected runs are complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=[*EXPERIMENTS, "grid"])
    add_seed_options(parser)
    parser.add_argument("--workers", type=int, default=8, help="Maximum concurrent CPU runs")
    parser.add_argument("--start", type=int, default=0, help="First run ID, starting at zero")
    parser.add_argument(
        "--limit", type=int, help="Maximum number of plan rows, including completed runs"
    )
    parser.add_argument("--preview", action="store_true", help="Show the plan without training")
    args = parser.parse_args()
    seeds, folder = seed_selection(args, parser)
    rows = plan(args.experiment, seeds)
    if (
        not 0 <= args.start < len(rows)
        or args.workers < 1
        or (args.limit is not None and args.limit < 1)
    ):
        parser.error(f"Use --start 0 to {len(rows)-1}, positive --limit and positive --workers.")
    stop = args.start + args.limit if args.limit else len(rows)
    selected = rows.iloc[args.start : stop]
    print(
        f"{len(rows):,} runs planned for seeds {seeds}. Selected {len(selected):,} "
        f"(IDs {selected.index[0]}–{selected.index[-1]})."
    )
    if args.preview:
        print(selected.head().to_string())
    else:
        train(rows, selected, RERUNS / folder / args.experiment / "data", args.workers)
