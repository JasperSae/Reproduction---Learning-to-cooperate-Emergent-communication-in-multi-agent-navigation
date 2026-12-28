# Train navigation agents and generate Figures 3–6

Run commands from the repository root, the folder containing `figure3_runs.py`. Replace `MODE` with a name from the table. Square brackets indicate optional arguments.

## Training

```text
python experiments/train.py MODE [--seeds S ... | --num-seeds N] [--start ID] [--limit N] [--workers N] [--preview]
```

| Mode | Hyperparameters | Default seeds | Runs per seed |
|---|---|---|---:|
| `original` | γ = 0.8, learning rate = 0.0005, both exploration rates = 0.05 | 1542, 1642, 1742, 1842, 1942 | 120 |
| `low_exploration` | γ = 0.8, learning rate = 0.0005, both exploration rates = 0.01 | Same five seeds | 120 |
| `grid` | All 54 settings in [figure3_runs.py](../figure3_runs.py) | 42 | 6,210 |

Each run trains one team or baseline in one environment for 20 million steps. The grid shares baselines across sender exploration rates because the baselines have no learned sender.

| Option | What it controls |
|---|---|
| `--preview` | Print the run count and first few selected rows without training. |
| `--seeds S ...` | Use an explicit list of seeds, such as `--seeds 42 142`. |
| `--num-seeds N` | Generate N seeds starting from the mode’s first default seed, spaced 100 apart. Use this or `--seeds`. |
| `--start ID` | Start at this zero-based row of the plan. Defaults to 0. |
| `--limit N` | Select up to N consecutive rows, including completed runs. Omit to select all remaining rows. |
| `--workers N` | Allow up to N runs to train concurrently on the CPU. Defaults to 8. |

**Total runs and parallel workers are independent.** With `--limit 20 --workers 4`, the runner selects 20 rows and trains up to four at a time. As each worker finishes, it takes the next pending run. With `--limit 20` alone, up to eight run at once.

## Checkpoints and resuming

Training writes the full `plan.csv` and one numbered `.npz` per completed run under `experiments/reruns/`. Row 0 corresponds to `000.npz`. Keep the plan and checkpoints together.

Repeat a command to resume. Completed rows are skipped and interrupted runs restart from step zero. You can change `--workers` freely. To move to the next range, increase `--start`. Keep the same mode and seed list in the same order when resuming or plotting.

## Plotting

Training and plotting are separate. For `original` or `low_exploration`, use `--rerun` to read newly trained checkpoints. This flag never starts training.

```text
python experiments/plot_figures.py MODE --rerun [--seeds S ... | --num-seeds N]
```

For `grid`, select one hyperparameter combination at a time. The arguments to `--settings` are the discount factor, learning rate, sender exploration rate and receiver exploration rate, in that order. Omitting `--settings` selects `0.8 0.0005 0.05 0.05`.

```text
python experiments/plot_figures.py grid [--settings GAMMA RATE EPS_S EPS_R] [--seeds S ... | --num-seeds N]
```

All 120 matching runs per seed must be complete. Other grid settings can still be training. Each invocation saves Figures 3–6 as four PNGs and their CSV tables under `experiments/plots/reruns/`. The script prints the exact output path.
