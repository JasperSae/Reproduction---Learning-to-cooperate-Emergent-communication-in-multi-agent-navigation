# Reproduce Figures 3–6

These experiments reproduce the navigation task in [Kajić et al. (2020)](../2004.01097v2.pdf). Each run trains a new team in one of five gridworlds. The senders see the goal and send one symbol each. The receiver sees its position and the messages, then navigates until it reaches the goal or the episode ends randomly.

Run the commands below from the **repository root** with Python 3.11. The training scripts use TensorFlow to initialize the agents and Numba to run training on the CPU.

```sh
python -m pip install -r experiments/requirements.txt
```

## Train the agents

The current figures use seeds **42, 142 and 242**. Browse the [combined figures](plots/final/) or the individual results for [seed 42](plots/grid/42/), [seed 142](plots/grid/142/) and [seed 242](plots/grid/242/). Checkpoints and CSV tables stay local. If you already have the completed grids, skip to plotting.

```sh
python experiments/train.py grid --seeds 42 --preview
python experiments/train.py grid --seeds 42
python experiments/train.py grid --seeds 142
python experiments/train.py grid --seeds 242
```

Each seed takes 6,210 runs of 20 million steps each. To try one run first, add `--limit 1`. Repeat the command without the limit to finish the grid. The runner skips finished checkpoints and restarts interrupted runs from step zero.

| Option | Effect |
|---|---|
| `--preview` | Show the plan without starting training. |
| `--workers 4` | Train up to four models concurrently. The default is eight. |
| `--start 100 --limit 50` | Select run IDs 100–149, including any that already finished. |
| `--seeds 42 142 242` | Train a single joint plan. Use the same seed order when resuming. |
| `--num-seeds 3` | Equivalent to the three-seed list above. The default is seed 42 alone. |

Separate plans make it easier to add seeds later. A joint plan uses a different folder, so starting one after training individual seeds would repeat the work. To share checkpoints, copy the complete `data/` folder including `plan.csv` and the numbered NPZ files. Row zero corresponds to `000.npz`.

- Seed 42 uses `experiments/reruns/grid/data/`.
- Seed 142 uses `experiments/reruns/seeds-142/grid/data/`. Other individual seeds follow the same naming pattern.
- A joint plan uses a folder such as `experiments/reruns/seeds-42-142-242/grid/data/`.

## Generate the figures

This command produced the current four report figures from **18,630 completed runs**. It reads a matching joint plan if present, otherwise it combines separate seed folders.

```sh
python experiments/plot_figures.py grid --seeds 42 142 242 --final
```

The PNGs and selection tables go to `experiments/plots/grid/42-142-242/`. The `--final` flag also copies just the four PNGs to `experiments/plots/final/`. Omit it to explore another seed list without replacing the report figures. Plotting never starts training.

```sh
# Generate the figures for seed 242 alone.
python experiments/plot_figures.py grid --seeds 242

# Add a fourth seed later and refresh the report figures.
python experiments/train.py grid --seeds 342
python experiments/plot_figures.py grid --seeds 42 142 242 342 --final
```

To inspect one setting before a full grid finishes, use `--settings` with γ, learning rate, sender ε and receiver ε in that order. This needs the 120 matching runs per seed in one plan.

```sh
python experiments/plot_figures.py grid --seeds 42 --settings 0.8 0.0005 0.05 0.05
```

## How we select models

The [training plan](../figure3_runs.py) covers 22 communicating teams per layout. With M senders and N symbols per sender, channel capacity is C = Nᴹ. Each team has 54 settings across three discount factors, three learning rates, two sender exploration rates and three receiver exploration rates. The random-message and informed baselines each have 27 settings because neither trains a sender.

We score each run by pooling completed episodes over the **last million training steps**. We divide the fraction that reached the goal by the theoretical maximum for that layout and γ. The maximum averages the probability of surviving a shortest path over all possible goals. This normalization matters because the probability of random termination is 1 − γ.

The following rules describe our reproduction choices. The paper does not fully specify the selection window or how seeds were combined. These are training results, with no held-out test seed.

### Figure 3 · Learning and communication capacity

For each layout, team and γ, choose the learning and exploration rates with the highest mean score across the requested seeds. Select each baseline separately. Keep every seed at those rates and give γ = 0.7, 0.8 and 0.9 equal weight.

- **Top row** shows raw returns over the first 12 million steps, averaging four consecutive 100,000-step measurements per point. Each blue curve groups teams with the same sender count across capacities. Green uses random messages, red gives the receiver the goal directly and grey shows the theoretical maximum.
- **Bottom row** shows the final normalized scores averaged over teams with the same capacity. The faint curves show the other layouts.

Bands and error bars show pointwise 95% bootstrap intervals across seeds with the selected settings held fixed. One seed gives no interval. With two seeds the interval spans their observed range. Even three seeds give limited information about uncertainty.

### Figure 4 · What the senders communicate

For each layout and team, choose the **single highest normalized training score** across all requested seeds, discount factors and rates. This search uses the full grid, independently of Figure 3. Ties favor the lower seed, then the earlier plan row. We use the final weights and turn off exploration. These are best individual examples, not average policies.

Each cell shows the symbol sent for that goal. The first three rows show one sender with 3, 4 or 9 symbols. The last two rows show both senders from the same two-sender team with two symbols each. Compare the two rows together to read the joint message.

### Figure 5 · How the receiver interprets each message

Reuse the exact Empty Room checkpoint from Figure 4 with one sender and four symbols. Each panel holds one message fixed. Arrows show the receiver’s greedy action at each location. Colored cells are the goals assigned to that message by the sender.

### Figure 6 · How much each sender matters

Use all five-sender teams selected for Figure 3, covering five layouts, three γ values and every requested seed. For each model, compare 1,000 greedy baseline episodes with the same episodes after flipping one sender’s binary symbol at a time. Rank the percentage drops within each model, then average by rank. Rank 1 means the largest drop, so it can represent different senders in different models. Error bars use 10,000 bootstrap samples of whole models.

## Trace a plotted result

| Table | Contents |
|---|---|
| `runs.csv` | Figure 3 selections, hyperparameters and scores. |
| `selected_policies.csv` | The 20 checkpoints for Figures 4 and 5. |
| `scrambling.csv` | Figure 6 baseline returns, modified returns, drops and ranks. Join to `runs.csv` using `run`. |

Use `seed` and `checkpoint` to locate the original NPZ in the corresponding training plan. The combined table’s `run` ID can differ from the checkpoint number.
