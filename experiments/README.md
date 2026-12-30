# Reproduce Figures 3–6

These experiments reproduce the navigation task in [Kajić et al. (2020)](../2004.01097v2.pdf). Each run trains a new team in one of five gridworlds. The senders see the goal and send one symbol each. The receiver sees its position and the messages, then navigates until it reaches the goal or the episode ends randomly.

Run the commands below from the **repository root** with Python 3.11. The training scripts use TensorFlow to initialize the agents and Numba to run training on the CPU.

```sh
python -m pip install -r experiments/requirements.txt
```

## Train the agents

The current figures use seeds **42, 142 and 242**. Browse the [combined figures](plots/final/) or the 54 intermediate Figure 3 plots each for [seed 42](plots/intermediate/42/), [seed 142](plots/intermediate/142/) and [seed 242](plots/intermediate/242/). Checkpoints and CSV tables stay local. If you already have the completed grids, skip to plotting.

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
# Generate a local summary for seed 242 alone.
python experiments/plot_figures.py grid --seeds 242

# Add a fourth seed later and refresh the report figures.
python experiments/train.py grid --seeds 342
python experiments/plot_figures.py grid --seeds 42 142 242 342 --final
```

### Intermediate Figure 3 plots

To compare every setting before selecting the best runs, generate 54 plots per seed (162 total for the three seeds).

```sh
python experiments/plot_figures.py grid --seeds 42 142 242 --intermediate
```

Each PNG in `experiments/plots/intermediate/<seed>/` holds the hyperparameters fixed across all five layouts. For example, `figure3_g0.8_lr0.0005_s0.01_r0.05.png` uses γ = 0.8, learning rate 0.0005, sender ε = 0.01 and receiver ε = 0.05. Each plot shows the 100,000-step training measurements and the normalized return over the final million steps. The baselines are shared across sender exploration rates. Only these intermediate plots and the four combined report PNGs are intended for Git.

To inspect one setting before a full grid finishes, use `--settings` with γ, learning rate, sender ε and receiver ε in that order. This needs the 120 matching runs per seed in one plan.

```sh
python experiments/plot_figures.py grid --seeds 42 --settings 0.8 0.0005 0.05 0.05
```

## How we select models

The [training plan](../figure3_runs.py) covers 22 communicating teams per layout. With M senders and N symbols per sender, channel capacity is C = Nᴹ. Each team has 54 settings across three discount factors, three learning rates, two sender exploration rates and three receiver exploration rates. The random-message and informed baselines each have 27 settings because neither trains a sender.

| Training parameter | Values tested |
|---|---|
| Seeds | 42, 142, 242 |
| Layouts | Pong, Four Room, Two Room, Flower, Empty Room |
| Discount factor γ | 0.7, 0.8, 0.9 |
| RMSprop learning rate η | 0.0001, 0.0005, 0.001 |
| Sender exploration εs | 0.01, 0.05 |
| Receiver exploration εr | 0.01, 0.05, 0.10 |
| Receiver hidden layer | 64 ReLU units |
| Mini-batch size | 10 |
| Training budget | 20 million steps per run, logged every 100,000 steps |

The tables below record the settings behind the [current report figures](plots/final/) for seeds 42, 142 and 242. If you add seeds, refresh these tables from the new selection CSVs. The plotting command updates the images and CSVs only.

We score each run by pooling completed episodes over the **last million training steps**. We divide the fraction that reached the goal by the theoretical maximum for that layout and γ. The maximum averages the probability of surviving a shortest path over all possible goals. This normalization matters because the probability of random termination is 1 − γ.

The following rules describe our reproduction choices. The paper does not fully specify the selection window or how seeds were combined. These are training results, with no held-out test seed.

### Figure 3 · Learning and communication capacity

For each layout, team and γ, choose the learning and exploration rates with the highest mean score across the requested seeds. Select each baseline separately. Keep every seed at those rates and give γ = 0.7, 0.8 and 0.9 equal weight.

- **Top row** shows raw returns over the first 12 million steps, averaging four consecutive 100,000-step measurements per point. Each blue curve groups teams with the same sender count across capacities. Green uses random messages, red gives the receiver the goal directly and grey shows the theoretical maximum.
- **Bottom row** shows the final normalized scores averaged over teams with the same capacity. The faint curves show the other layouts.

Bands and error bars show pointwise 95% bootstrap intervals across seeds with the selected settings held fixed. One seed gives no interval. With two seeds the interval spans their observed range. Even three seeds give limited information about uncertainty.

**Selected configurations for Figure 3** · Each cell gives **η / εs / εr** for all three seeds. For example, `0.0001 / 0.05 / 0.01` means a learning rate of 0.0001, sender exploration of 0.05 and receiver exploration of 0.01. A dash means the baseline has no learned sender. Each table includes 22 teams and two baselines across five layouts, giving 360 runs per γ and **1,080 runs in total**. The baselines appear only in the upper panel.

<details>
<summary>γ = 0.7 · Show all selected rates</summary>

| Team (M × N) | C | Pong | Four Room | Two Room | Flower | Empty Room |
|---|---:|---|---|---|---|---|
| 1 × 3 | 3 | 0.0001 / 0.05 / 0.01 | 0.0005 / 0.05 / 0.01 | 0.0001 / 0.05 / 0.05 | 0.0005 / 0.05 / 0.01 | 0.0001 / 0.05 / 0.05 |
| 1 × 4 | 4 | 0.0005 / 0.01 / 0.01 | 0.0001 / 0.05 / 0.05 | 0.0001 / 0.01 / 0.1 | 0.0001 / 0.05 / 0.05 | 0.0005 / 0.05 / 0.01 |
| 1 × 5 | 5 | 0.0005 / 0.05 / 0.01 | 0.0001 / 0.05 / 0.05 | 0.0001 / 0.05 / 0.1 | 0.0005 / 0.05 / 0.01 | 0.0001 / 0.05 / 0.1 |
| 1 × 8 | 8 | 0.0005 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.05 | 0.001 / 0.01 / 0.05 | 0.001 / 0.05 / 0.05 |
| 1 × 9 | 9 | 0.0001 / 0.05 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.1 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.05 / 0.05 |
| 1 × 16 | 16 | 0.0001 / 0.01 / 0.1 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.05 |
| 1 × 25 | 25 | 0.0005 / 0.05 / 0.05 | 0.0005 / 0.05 / 0.05 | 0.0001 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.05 | 0.001 / 0.01 / 0.01 |
| 1 × 27 | 27 | 0.0001 / 0.01 / 0.05 | 0.0001 / 0.05 / 0.05 | 0.0005 / 0.05 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.01 |
| 1 × 32 | 32 | 0.0001 / 0.01 / 0.05 | 0.0001 / 0.05 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 |
| 1 × 36 | 36 | 0.0005 / 0.01 / 0.05 | 0.0001 / 0.05 / 0.05 | 0.0001 / 0.01 / 0.1 | 0.0001 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 |
| 1 × 64 | 64 | 0.0005 / 0.01 / 0.01 | 0.001 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.001 / 0.01 / 0.01 |
| 2 × 2 | 4 | 0.001 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.01 | 0.0001 / 0.05 / 0.05 | 0.0001 / 0.01 / 0.1 | 0.0005 / 0.05 / 0.01 |
| 2 × 3 | 9 | 0.0001 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.1 | 0.0001 / 0.05 / 0.05 | 0.0005 / 0.05 / 0.01 |
| 2 × 4 | 16 | 0.0001 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.001 / 0.05 / 0.01 |
| 2 × 5 | 25 | 0.0001 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.1 | 0.0001 / 0.01 / 0.1 | 0.0005 / 0.01 / 0.05 |
| 2 × 6 | 36 | 0.0001 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.05 / 0.01 | 0.0001 / 0.01 / 0.05 |
| 2 × 8 | 64 | 0.001 / 0.05 / 0.01 | 0.0001 / 0.01 / 0.05 | 0.001 / 0.01 / 0.01 | 0.001 / 0.05 / 0.01 | 0.0001 / 0.01 / 0.05 |
| 3 × 2 | 8 | 0.0005 / 0.01 / 0.01 | 0.0001 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.1 |
| 3 × 3 | 27 | 0.0005 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.05 | 0.0001 / 0.05 / 0.01 | 0.0001 / 0.01 / 0.1 | 0.0001 / 0.01 / 0.1 |
| 3 × 4 | 64 | 0.0001 / 0.05 / 0.01 | 0.0001 / 0.05 / 0.01 | 0.0001 / 0.05 / 0.01 | 0.0001 / 0.05 / 0.01 | 0.0001 / 0.05 / 0.01 |
| 4 × 2 | 16 | 0.0001 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.1 | 0.001 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.05 |
| 5 × 2 | 32 | 0.0005 / 0.01 / 0.01 | 0.0001 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.01 | 0.0001 / 0.01 / 0.05 |
| Random | — | 0.0001 / — / 0.1 | 0.0001 / — / 0.01 | 0.0001 / — / 0.01 | 0.0001 / — / 0.01 | 0.0001 / — / 0.01 |
| Q-learning | — | 0.0001 / — / 0.05 | 0.0001 / — / 0.1 | 0.0001 / — / 0.1 | 0.0001 / — / 0.1 | 0.0001 / — / 0.1 |

</details>

<details>
<summary>γ = 0.8 · Show all selected rates</summary>

| Team (M × N) | C | Pong | Four Room | Two Room | Flower | Empty Room |
|---|---:|---|---|---|---|---|
| 1 × 3 | 3 | 0.0001 / 0.05 / 0.05 | 0.0001 / 0.01 / 0.1 | 0.0001 / 0.05 / 0.05 | 0.0001 / 0.05 / 0.1 | 0.0005 / 0.05 / 0.01 |
| 1 × 4 | 4 | 0.0001 / 0.01 / 0.05 | 0.0001 / 0.05 / 0.05 | 0.0001 / 0.05 / 0.05 | 0.0005 / 0.05 / 0.01 | 0.0001 / 0.05 / 0.05 |
| 1 × 5 | 5 | 0.0001 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.1 | 0.001 / 0.05 / 0.01 | 0.0001 / 0.01 / 0.01 | 0.0001 / 0.01 / 0.05 |
| 1 × 8 | 8 | 0.0005 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.1 | 0.0005 / 0.05 / 0.05 | 0.0001 / 0.01 / 0.05 | 0.0005 / 0.05 / 0.01 |
| 1 × 9 | 9 | 0.0001 / 0.01 / 0.1 | 0.0005 / 0.01 / 0.05 | 0.001 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.001 / 0.01 / 0.01 |
| 1 × 16 | 16 | 0.001 / 0.01 / 0.01 | 0.0005 / 0.05 / 0.05 | 0.0001 / 0.01 / 0.1 | 0.001 / 0.01 / 0.1 | 0.0005 / 0.05 / 0.05 |
| 1 × 25 | 25 | 0.0005 / 0.05 / 0.05 | 0.0005 / 0.01 / 0.1 | 0.0005 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.1 | 0.001 / 0.01 / 0.01 |
| 1 × 27 | 27 | 0.0001 / 0.05 / 0.05 | 0.0001 / 0.01 / 0.1 | 0.0005 / 0.01 / 0.1 | 0.001 / 0.05 / 0.01 | 0.001 / 0.01 / 0.01 |
| 1 × 32 | 32 | 0.0001 / 0.01 / 0.05 | 0.0001 / 0.05 / 0.05 | 0.001 / 0.01 / 0.01 | 0.001 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.01 |
| 1 × 36 | 36 | 0.0005 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.05 | 0.0005 / 0.05 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 |
| 1 × 64 | 64 | 0.0001 / 0.05 / 0.05 | 0.0005 / 0.05 / 0.1 | 0.0005 / 0.05 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.05 / 0.05 |
| 2 × 2 | 4 | 0.0005 / 0.01 / 0.05 | 0.0001 / 0.05 / 0.05 | 0.0005 / 0.05 / 0.05 | 0.0001 / 0.01 / 0.05 | 0.0001 / 0.05 / 0.1 |
| 2 × 3 | 9 | 0.0001 / 0.01 / 0.01 | 0.001 / 0.01 / 0.1 | 0.0001 / 0.01 / 0.1 | 0.0001 / 0.05 / 0.05 | 0.0005 / 0.05 / 0.1 |
| 2 × 4 | 16 | 0.001 / 0.01 / 0.05 | 0.0005 / 0.05 / 0.01 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.05 |
| 2 × 5 | 25 | 0.0001 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.1 | 0.0001 / 0.01 / 0.05 |
| 2 × 6 | 36 | 0.0005 / 0.01 / 0.01 | 0.0001 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.05 | 0.0005 / 0.05 / 0.05 |
| 2 × 8 | 64 | 0.001 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.1 | 0.0001 / 0.01 / 0.1 | 0.0001 / 0.01 / 0.1 |
| 3 × 2 | 8 | 0.001 / 0.01 / 0.01 | 0.0001 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.05 | 0.0005 / 0.05 / 0.05 | 0.0001 / 0.01 / 0.05 |
| 3 × 3 | 27 | 0.0001 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.05 |
| 3 × 4 | 64 | 0.0001 / 0.01 / 0.05 | 0.001 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.1 | 0.001 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.01 |
| 4 × 2 | 16 | 0.0005 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.1 | 0.0001 / 0.01 / 0.1 | 0.0005 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.05 |
| 5 × 2 | 32 | 0.0005 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.01 | 0.001 / 0.05 / 0.01 | 0.001 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.01 |
| Random | — | 0.0005 / — / 0.05 | 0.0001 / — / 0.01 | 0.0001 / — / 0.01 | 0.0001 / — / 0.1 | 0.0001 / — / 0.01 |
| Q-learning | — | 0.0001 / — / 0.1 | 0.001 / — / 0.1 | 0.0001 / — / 0.1 | 0.001 / — / 0.05 | 0.001 / — / 0.05 |

</details>

<details>
<summary>γ = 0.9 · Show all selected rates</summary>

| Team (M × N) | C | Pong | Four Room | Two Room | Flower | Empty Room |
|---|---:|---|---|---|---|---|
| 1 × 3 | 3 | 0.001 / 0.01 / 0.01 | 0.0001 / 0.01 / 0.05 | 0.0001 / 0.05 / 0.05 | 0.0001 / 0.01 / 0.1 | 0.0001 / 0.05 / 0.05 |
| 1 × 4 | 4 | 0.001 / 0.01 / 0.01 | 0.0001 / 0.05 / 0.05 | 0.0001 / 0.05 / 0.05 | 0.0001 / 0.05 / 0.1 | 0.0005 / 0.01 / 0.01 |
| 1 × 5 | 5 | 0.001 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.05 | 0.0005 / 0.05 / 0.05 | 0.0001 / 0.01 / 0.1 |
| 1 × 8 | 8 | 0.001 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.01 | 0.0001 / 0.05 / 0.1 | 0.001 / 0.01 / 0.01 | 0.0001 / 0.01 / 0.1 |
| 1 × 9 | 9 | 0.0001 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.01 | 0.0001 / 0.01 / 0.05 | 0.001 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.01 |
| 1 × 16 | 16 | 0.0005 / 0.01 / 0.1 | 0.0001 / 0.01 / 0.05 | 0.0001 / 0.05 / 0.1 | 0.0001 / 0.01 / 0.1 | 0.0005 / 0.05 / 0.05 |
| 1 × 25 | 25 | 0.0001 / 0.01 / 0.05 | 0.001 / 0.01 / 0.01 | 0.001 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 |
| 1 × 27 | 27 | 0.0001 / 0.01 / 0.05 | 0.001 / 0.01 / 0.01 | 0.0001 / 0.01 / 0.1 | 0.001 / 0.01 / 0.01 | 0.0001 / 0.01 / 0.05 |
| 1 × 32 | 32 | 0.0001 / 0.01 / 0.1 | 0.0001 / 0.01 / 0.05 | 0.001 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 |
| 1 × 36 | 36 | 0.0001 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.1 | 0.0005 / 0.01 / 0.1 | 0.0001 / 0.01 / 0.1 | 0.001 / 0.01 / 0.01 |
| 1 × 64 | 64 | 0.0001 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.0001 / 0.05 / 0.1 | 0.0005 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.05 |
| 2 × 2 | 4 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.05 | 0.0001 / 0.01 / 0.1 |
| 2 × 3 | 9 | 0.0001 / 0.01 / 0.1 | 0.0005 / 0.01 / 0.1 | 0.001 / 0.01 / 0.05 | 0.0001 / 0.05 / 0.1 | 0.0001 / 0.01 / 0.1 |
| 2 × 4 | 16 | 0.0005 / 0.01 / 0.01 | 0.0001 / 0.01 / 0.1 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.01 | 0.0001 / 0.01 / 0.05 |
| 2 × 5 | 25 | 0.0001 / 0.01 / 0.1 | 0.0001 / 0.01 / 0.1 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 |
| 2 × 6 | 36 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.01 | 0.0001 / 0.01 / 0.1 | 0.0005 / 0.01 / 0.05 |
| 2 × 8 | 64 | 0.0005 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.05 |
| 3 × 2 | 8 | 0.0001 / 0.01 / 0.1 | 0.0001 / 0.01 / 0.1 | 0.0001 / 0.01 / 0.1 | 0.0001 / 0.01 / 0.1 | 0.0001 / 0.01 / 0.1 |
| 3 × 3 | 27 | 0.0001 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.01 | 0.0001 / 0.01 / 0.1 | 0.0005 / 0.01 / 0.1 | 0.0005 / 0.01 / 0.01 |
| 3 × 4 | 64 | 0.0005 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.01 | 0.001 / 0.01 / 0.01 | 0.001 / 0.01 / 0.01 | 0.0001 / 0.01 / 0.05 |
| 4 × 2 | 16 | 0.0005 / 0.01 / 0.01 | 0.0001 / 0.01 / 0.1 | 0.0005 / 0.01 / 0.1 | 0.0005 / 0.01 / 0.1 | 0.0005 / 0.01 / 0.01 |
| 5 × 2 | 32 | 0.0001 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.01 | 0.0001 / 0.01 / 0.1 | 0.0005 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.01 |
| Random | — | 0.0005 / — / 0.05 | 0.0005 / — / 0.01 | 0.0001 / — / 0.01 | 0.001 / — / 0.1 | 0.0001 / — / 0.01 |
| Q-learning | — | 0.0001 / — / 0.05 | 0.001 / — / 0.05 | 0.0005 / — / 0.1 | 0.0005 / — / 0.1 | 0.0005 / — / 0.1 |

</details>

### Figure 4 · What the senders communicate

For each layout and team, choose the **single highest normalized training score** across all requested seeds, discount factors and rates. This search uses the full grid, independently of Figure 3. Ties favor the lower seed, then the earlier plan row. We use the final weights and turn off exploration. These are best individual examples, not average policies.

Each cell shows the symbol sent for that goal. The first three rows show one sender with 3, 4 or 9 symbols. The last two rows show both senders from the same two-sender team with two symbols each. Compare the two rows together to read the joint message.

**Selected checkpoints for Figure 4** · Each row identifies one trained team. The two senders in the last two rows of the plot share a checkpoint. The rates below are training values. For plotting, exploration is disabled.

| Layout | M × N | C | Seed | γ | η | εs | εr | Checkpoint |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Pong | 1 × 3 | 3 | 142 | 0.7 | 0.0001 | 0.01 | 0.01 | `000.npz` |
| Pong | 1 × 4 | 4 | 42 | 0.7 | 0.0001 | 0.01 | 0.01 | `002.npz` |
| Pong | 1 × 9 | 9 | 142 | 0.8 | 0.0001 | 0.01 | 0.01 | `422.npz` |
| Pong | 2 × 2 | 4 | 42 | 0.8 | 0.0001 | 0.01 | 0.01 | `436.npz` |
| Four Room | 1 × 3 | 3 | 142 | 0.8 | 0.0001 | 0.05 | 0.01 | `1657.npz` |
| Four Room | 1 × 4 | 4 | 242 | 0.9 | 0.001 | 0.01 | 0.01 | `2348.npz` |
| Four Room | 1 × 9 | 9 | 142 | 0.9 | 0.0005 | 0.01 | 0.01 | `2216.npz` |
| Four Room | 2 × 2 | 4 | 242 | 0.9 | 0.0005 | 0.01 | 0.01 | `2230.npz` |
| Two Room | 1 × 3 | 3 | 42 | 0.9 | 0.0001 | 0.01 | 0.05 | `3358.npz` |
| Two Room | 1 × 4 | 4 | 142 | 0.9 | 0.0005 | 0.01 | 0.01 | `3452.npz` |
| Two Room | 1 × 9 | 9 | 42 | 0.7 | 0.0005 | 0.01 | 0.05 | `2676.npz` |
| Two Room | 2 × 2 | 4 | 242 | 0.9 | 0.0001 | 0.01 | 0.01 | `3334.npz` |
| Flower | 1 × 3 | 3 | 42 | 0.7 | 0.0001 | 0.05 | 0.01 | `3727.npz` |
| Flower | 1 × 4 | 4 | 242 | 0.8 | 0.0005 | 0.01 | 0.01 | `4280.npz` |
| Flower | 1 × 9 | 9 | 142 | 0.8 | 0.001 | 0.01 | 0.01 | `4424.npz` |
| Flower | 2 × 2 | 4 | 242 | 0.9 | 0.0001 | 0.01 | 0.05 | `4622.npz` |
| Empty Room | 1 × 3 | 3 | 42 | 0.9 | 0.0001 | 0.05 | 0.05 | `5843.npz` |
| Empty Room | 1 × 4 | 4 | 142 | 0.9 | 0.0001 | 0.01 | 0.05 | `5844.npz` |
| Empty Room | 1 × 9 | 9 | 42 | 0.8 | 0.001 | 0.01 | 0.01 | `5666.npz` |
| Empty Room | 2 × 2 | 4 | 242 | 0.9 | 0.0001 | 0.01 | 0.05 | `5864.npz` |

### Figure 5 · How the receiver interprets each message

Reuse the exact Empty Room checkpoint from Figure 4 with one sender and four symbols. Each panel holds one message fixed. Arrows show the receiver’s greedy action at each location. Colored cells are the goals assigned to that message by the sender.

**Selected checkpoint for Figure 5** · [Empty Room, M = 1, N = 4](plots/final/figure5.png) uses `5844.npz` from seed 142 with γ = 0.9, η = 0.0001, εs = 0.01 and εr = 0.05. All four panels use this same receiver with a different input symbol (0, 1, 2 or 3).

### Figure 6 · How much each sender matters

Use all five-sender teams selected for Figure 3, covering five layouts, three γ values and every requested seed. For each model, compare 1,000 greedy baseline episodes with the same episodes after flipping one sender’s binary symbol at a time. Rank the percentage drops within each model, then average by rank. Rank 1 means the largest drop, so it can represent different senders in different models. Error bars use 10,000 bootstrap samples of whole models.

**Selected configurations for Figure 6** · The five senders each have two symbols (M = 5, N = 2, C = 32). These are the same **η / εs / εr** settings as the 5 × 2 rows in Figure 3. Each cell represents three models, one per seed, giving **45 models** across the 15 cells.

| Layout | γ = 0.7 | γ = 0.8 | γ = 0.9 |
|---|---|---|---|
| Pong | 0.0005 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.01 | 0.0001 / 0.01 / 0.05 |
| Four Room | 0.0001 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.01 |
| Two Room | 0.0001 / 0.01 / 0.05 | 0.001 / 0.05 / 0.01 | 0.0001 / 0.01 / 0.1 |
| Flower | 0.0005 / 0.01 / 0.01 | 0.001 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.01 |
| Empty Room | 0.0001 / 0.01 / 0.05 | 0.0005 / 0.01 / 0.01 | 0.0005 / 0.01 / 0.01 |

## Trace a plotted result

| Table | Contents |
|---|---|
| `runs.csv` | Figure 3 selections, hyperparameters and scores. |
| `selected_policies.csv` | The 20 checkpoints for Figures 4 and 5. |
| `scrambling.csv` | Figure 6 baseline returns, modified returns, drops and ranks. Join to `runs.csv` using `run`. |

Use `seed` and `checkpoint` to locate the original NPZ in the corresponding training plan. The combined table’s `run` ID can differ from the checkpoint number.
