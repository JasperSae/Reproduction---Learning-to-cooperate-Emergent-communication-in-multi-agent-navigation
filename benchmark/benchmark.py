"""Measure CPU training speed on identical navigation tasks. See README.md."""

from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter as clock
from types import SimpleNamespace
import csv
import multiprocessing as mp
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "experiments"), str(HERE.parent)]
os.environ.update(
    KERAS_HOME=str(HERE / ".cache/keras"),
    MPLCONFIGDIR=str(HERE / ".cache/mpl"),
    TF_CPP_MIN_LOG_LEVEL="2",
    TF_NUM_INTRAOP_THREADS="1",
    TF_NUM_INTEROP_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    MPLBACKEND="Agg",
)
TEAMS = [("EmptyRoom", 1, 4), ("Pong", 2, 2), ("FourRoom", 3, 3), ("Flower", 4, 2), ("TwoRoom", 5, 2)]
SEEDS = [42, 142, 242]
SHORT, LONG = 40_000, 20_000_000
METHODS = ["original", "graph", "numba"]
WORKERS = [1, 4, 8]
CASES = [(m, w, SHORT) for m in METHODS for w in WORKERS] + [("numba", w, LONG) for w in WORKERS]
CSV = HERE / "results.csv"
TEMP = HERE / "results.tmp"


def configs(steps):
    return [
        SimpleNamespace(
            Index=i,
            layout=layout,
            M=m,
            N=n,
            C=n**m,
            method=f"{m}S-1R",
            seed=seed,
            gamma=0.8,
            learning_rate=0.0005,
            epsilon_s=0.05,
            epsilon_r=0.05,
            batch_size=10,
            hidden_size=64,
            steps_total=steps,
            log_every=steps,
        )
        for i, (seed, (layout, m, n)) in enumerate((s, t) for s in SEEDS for t in TEAMS)
    ]


def setup():
    import tensorflow as tf

    tf.config.set_visible_devices([], "GPU")
    tf.get_logger().setLevel("ERROR")


def run_tf(cfg):
    import figure3_runs as fig

    start = clock()
    row = fig.experiment(cfg, save_models=False).iloc[0]
    return int(row.episodes_in_interval), int(row.successes), row.optimal_return, clock() - start


def tf_worker(method, barrier=None):
    setup()
    if method == "graph":
        import figure3_runs
        import receiver
        from compiled_agents import CompiledSender, CompiledReceiver

        figure3_runs.Sender = CompiledSender
        receiver.Receiver = CompiledReceiver
    run_tf(configs(100)[0])
    if barrier is not None:
        barrier.wait(timeout=180)


def tf_batch(method, workers, cases):
    # Separate processes isolate TensorFlow's global random seeds.
    if workers == 1:
        tf_worker(method)
        start = clock()
        values = []
        for i, cfg in enumerate(cases, 1):
            values.append(run_tf(cfg))
            print(f"{method} {i}/{len(cases)} in {clock()-start:.1f}s", flush=True)
        return values, start, clock()

    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(workers + 1)
    with ProcessPoolExecutor(
        workers, mp_context=ctx, initializer=tf_worker, initargs=(method, barrier)
    ) as pool:
        # Start every worker and wait until all have completed their warm-up.
        ready = [pool.submit(os.getpid) for _ in range(workers)]
        barrier.wait(timeout=180)
        for task in ready:
            task.result()
        start = clock()
        values = list(pool.map(run_tf, cases))
        return values, start, clock()


def run_numba(cfg, job):
    from numba_training import simulate

    maximum, inputs, agents = job
    start = clock()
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
    return int(counts[0, 0]), int(counts[0, 1]), maximum, clock() - start


def numba_batch(workers, cases):
    setup()
    from train import initialize

    warmup = configs(100)[0]
    run_numba(warmup, initialize(warmup))
    # Initialize on the main thread and overlap with training, as in experiments/train.py.
    with ThreadPoolExecutor(workers) as pool:
        start = clock()
        tasks = [pool.submit(run_numba, cfg, initialize(cfg)) for cfg in cases]
        values = [task.result() for task in tasks]
        return values, start, clock()


def measure(method, workers, steps):
    cases = configs(steps)
    begin = clock()
    if method == "numba":
        values, start, end = numba_batch(workers, cases)
    else:
        values, start, end = tf_batch(method, workers, cases)
    print(f"{method} x{workers}, {steps} steps: setup {start-begin:.2f}s, batch {end-start:.3f}s")
    records = []
    for cfg, (episodes, wins, maximum, duration) in zip(cases, values):
        records.append(
            dict(
                mode=method,
                workers=workers,
                **vars(cfg),
                episodes=episodes,
                successes=wins,
                normalized_return=wins / episodes / maximum,
                trial_s=duration,
                setup_s=start - begin,
                batch_s=end - start,
                batch_steps_per_s=len(cases) * steps / (end - start),
            )
        )
    with TEMP.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        if f.tell() == 0:
            writer.writeheader()
        writer.writerows(records)


def validate():
    """Compare short trajectories and all final parameters before measuring speed."""
    setup()
    import numpy as np
    import figure3_runs as fig
    import receiver
    from train import initialize
    from compiled_agents import CompiledReceiver, CompiledSender
    from unittest.mock import patch

    def capture(cfg):
        weights = []

        def record(_, senders, agent):
            weights.append(np.stack([np.vstack(s.network.get_weights()) for s in senders]))
            weights.extend(agent.network.get_weights())

        with patch.object(fig, "save_weights", record):
            row = fig.experiment(cfg).iloc[0]
        return (row.episodes_in_interval, row.successes), weights

    worst = 0
    for cfg in configs(100):
        expected, ref = capture(cfg)
        with patch.object(fig, "Sender", CompiledSender), patch.object(
            receiver, "Receiver", CompiledReceiver
        ):
            observed, graph = capture(cfg)
        job = initialize(cfg)
        actual = run_numba(cfg, job)[:2]
        assert expected == observed == actual, (cfg, expected, observed, actual)
        for params in [graph, job[2]]:
            for a, b in zip(ref, params):
                np.testing.assert_allclose(a, b, atol=1e-5, rtol=0)
                worst = max(worst, np.max(np.abs(a - b)))
    print("Validated 15 short runs, maximum absolute weight difference:", worst)


def run_all():
    # A fresh interpreter for each row keeps compilation and imports out of the next row.
    cmd = [sys.executable, "-Bu", str(Path(__file__).resolve())]
    subprocess.run(cmd + ["validate"], check=True)
    done = set()
    if TEMP.exists():
        with TEMP.open() as f:
            done = {(r["mode"], int(r["workers"]), int(r["steps_total"])) for r in csv.DictReader(f)}
    for case in CASES:
        if case not in done:
            subprocess.run(cmd + ["measure", *map(str, case)], check=True)
    from report import report

    report(TEMP)
    TEMP.replace(CSV)


if __name__ == "__main__":
    action = sys.argv[1] if len(sys.argv) > 1 else "report"
    if action == "all":
        run_all()
    elif action == "validate":
        validate()
    elif action == "measure":
        measure(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif action == "report":
        from report import report

        report(CSV)
    else:
        raise SystemExit("Choose validate, all or report.")
