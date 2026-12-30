"""Generate Figures 3–6 from the saved model parameters, without training."""

import argparse
from shutil import copyfile
from config import RERUNS, OUTPUT, transitions, add_seed_options, seed_selection
from emergent_nav_env import LAYOUTS, EmergentNavEnv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D


TITLES = ["Pong", "Four room", "Two room", "Flower", "Empty room"]
INK = "#152639"
BLUE = "#4e86d5"
P = ["#ffb56e", "#a6daa1", "#ccc9ed", "#dcdde1", "#a2d4e4", "#f39b98", "#6bc0ab", "#e9d76a", "#b4a1c9"]
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.edgecolor": "#465765",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.titleweight": "bold",
    }
)


def read(data, i):
    # Separate seed folders can both contain a checkpoint named 000.npz.
    path = data[i] if isinstance(data, dict) else data / f"{i:03d}.npz"
    with np.load(path) as z:
        return {key: z[key] for key in z.files}


def load(folder, settings=None):
    """Match each row of plan.csv to its checkpoint by zero-based row number."""
    data = folder / "data"
    if not (data / "plan.csv").exists():
        raise SystemExit(f"No training plan in {data}. Run train.py {folder.name} first.")
    rows = pd.read_csv(data / "plan.csv")
    if settings:
        # Keep the original run IDs so the selected rows still point to the right files.
        gamma, rate, es, er = settings
        rows = rows[
            (rows.gamma == gamma)
            & (rows.learning_rate == rate)
            & (rows.epsilon_r == er)
            & ((rows.epsilon_s == es) | (rows.C == 0))
        ].copy()
        if rows.empty or not rows.C.any():
            raise SystemExit("These hyperparameters are absent from the grid.")
    curves = []
    summaries = []
    for i in rows.index:
        path = data / f"{i:03d}.npz"
        if not path.exists():
            raise SystemExit(f"Missing {path}. Finish training before plotting.")
        with np.load(path) as checkpoint:
            counts = checkpoint["counts"]
            maximum = float(checkpoint["maximum"])
        # Show the first 12M steps and score the last 1M by pooling complete episodes.
        episodes, successes = counts[-10:].sum(axis=0)
        raw = successes / episodes
        summaries.append((maximum, raw / maximum, counts[:, 0].sum(), raw))
        curves.append(counts[:120, 1] / counts[:120, 0])

    rows[["maximum", "score", "episodes", "raw"]] = pd.DataFrame(summaries, index=rows.index)
    steps = np.arange(1, 121) * 100_000
    return pd.concat([rows, pd.DataFrame(curves, columns=steps, index=rows.index)], axis=1), steps


def board(ax, layout, colors=None, labels=None):
    ax.set(xlim=(0, 5), ylim=(5, 0), aspect="equal", xticks=[], yticks=[])
    for edge in ax.spines.values():
        edge.set_visible(False)
    for i in range(25):
        r, c = divmod(i, 5)
        color = BLUE if (r, c) in LAYOUTS[layout] else (colors or {}).get(i, "white")
        ax.add_patch(Rectangle((c, r), 1, 1, fc=color, ec=INK, lw=0.6, clip_on=False))
        if labels and i in labels:
            ax.text(c + 0.5, r + 0.5, labels[i], ha="center", va="center", fontsize=9)


def bootstrap95(values):
    """Pointwise percentile intervals, resampling whole rows together."""
    values = np.asarray(values)
    if len(values) <= 2:
        # Exact bootstrap endpoints for two seeds. One observation has no spread.
        return values.min(axis=0), values.max(axis=0)
    rng = np.random.default_rng(9482)
    weights = rng.multinomial(len(values), np.full(len(values), 1 / len(values)), 10000)
    return np.percentile(weights @ values / len(values), [2.5, 97.5], axis=0)


def learning(rows, steps):
    """Figure 3. Average teams within each seed before bootstrapping seeds."""
    curves = rows.groupby(["layout", "method", "seed"])[list(steps)].mean()
    teams = rows[rows.C > 0]
    scores = teams.groupby(["layout", "seed", "C"]).score.mean()
    # All teams have the same discount factors, weighted equally.
    maxima = rows.groupby("layout").maximum.mean()
    colors = ["#003ba8", "#036dab", "#148ca4", "#5aa9bd", "#92bbd7", "#49a343", "#eb1749"]
    methods = [f"{i}S-1R" for i in range(1, 6)] + ["Random", "Q-learning"]
    styles = ["-", "--", "-.", ":", "-", "-", "-"]
    f, axes = plt.subplots(2, 5, figsize=(15.6, 6.6), sharey="row")
    f.subplots_adjust(left=0.055, right=0.99, bottom=0.105, top=0.85, hspace=0.95, wspace=0.12)
    x = steps / 1e6
    for i, layout in enumerate(LAYOUTS):
        top, bottom = axes[:, i]
        for ax in (top, bottom):
            ax.set_title(TITLES[i])
            ax.grid(axis="y", color="#dbe3eb", lw=0.7)
            ax.set_axisbelow(True)
            ax.tick_params(labelsize=9)
        for method, color, style in zip(methods, colors, styles):
            sample = curves.loc[(layout, method)]
            mean = sample.mean().values
            top.plot(x, mean, style, color=color, label=method, lw=1.35)
            if len(sample) > 1:
                lo, hi = bootstrap95(sample)
                top.fill_between(x, lo, hi, color=color, alpha=0.16)
        top.axhline(maxima[layout], color="#555555", label="Max", lw=1.35)
        top.set(xlim=(0, 12), xticks=[0, 4, 8, 12], ylim=(0, max(0.82, maxima.max() + 0.05)))

        # Keep capacities evenly spaced, with other environments shown in the background.
        sample = scores.loc[layout].unstack()
        pos = np.arange(len(sample.columns))
        for other in LAYOUTS:
            if other != layout:
                bottom.plot(
                    pos,
                    scores.loc[other].unstack().mean(),
                    "o-",
                    color="#9dacf0",
                    alpha=0.3,
                    ms=4,
                    label="Other environments" if not bottom.lines else None,
                )
        lo, hi = bootstrap95(sample)
        bottom.errorbar(
            pos,
            sample.mean(),
            yerr=[sample.mean() - lo, hi - sample.mean()] if len(sample) > 1 else None,
            fmt="o-",
            color="#176db3",
            ms=5,
            label="Return",
        )
        bottom.set_xticks(pos, sample.columns, fontsize=8)

    axes[0, 0].set_ylabel("Return")
    axes[1, 0].set_ylabel("Return*")
    axes[0, 2].set_xlabel("Steps (×10⁶)")
    axes[1, 2].set_xlabel("Communication channel capacity (C)")
    for ax, height in zip(axes[:, 2], [1, 0.5]):
        handles, labels = ax.get_legend_handles_labels()
        f.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, height),
            ncol=len(labels),
            frameon=False,
        )
    if rows.seed.nunique() > 1:
        note = "95% bootstrap intervals across seeds"
        if rows.seed.nunique() == 2:
            note += " (two seeds, equal to their range)"
        f.text(.5, .012, note, ha="center", fontsize=9)
    return f


def messages(z):
    """Greedy symbols for every goal. Row 25 contains the bias for each sender."""
    s = z["senders"]
    return np.argmax(s[:, :25, :] + s[:, 25:, :], axis=2).T


def actions(z, msg, n):
    # All 25 one-hot positions, with a fixed one-hot block for each sender.
    x = np.zeros((25, z["w"].shape[0]), np.float32)
    x[:, :25] = np.eye(25)
    for i, symbol in enumerate(msg):
        x[:, 25 + i * n + symbol] = 1
    return np.argmax(np.maximum(x @ z["w"] + z["b"], 0) @ z["v"] + z["c"], axis=1)


def select(rows):
    """Best individual normalized training return across all available runs."""
    rows = rows[rows.C > 0].sort_values(["score", "seed"], ascending=[False, True], kind="stable")
    selected = {}
    for layout in LAYOUTS:
        for m, n in [(1, 3), (1, 4), (1, 9), (2, 2)]:
            group = rows[(rows.layout == layout) & (rows.M == m) & (rows.N == n)]
            selected[layout, m, n] = group.index[0]
    return selected


def palette(n):
    return ["#9fd69b", "#dedddd"] if n == 2 else P


def sender_maps(data, selected):
    """Figure 4. Color each valid goal by its preferred symbol."""
    f, axes = plt.subplots(5, 5, figsize=(10, 9.9))
    f.subplots_adjust(left=0.117, right=0.99, top=0.95, bottom=0.02, hspace=0.19, wspace=0.13)
    for i, (m, n, s, label) in enumerate(
        [
            (1, 3, 0, "C = 3"),
            (1, 4, 0, "C = 4"),
            (1, 9, 0, "C = 9"),
            (2, 2, 0, "Sender 1\nC = 4"),
            (2, 2, 1, "Sender 2\nC = 4"),
        ]
    ):
        for j, layout in enumerate(LAYOUTS):
            ax = axes[i, j]
            ids = messages(read(data, selected[layout, m, n]))[:, s]
            valid = {
                p: int(ids[p]) for p in range(25) if p != 12 and divmod(p, 5) not in LAYOUTS[layout]
            }
            board(ax, layout, {p: palette(n)[k] for p, k in valid.items()}, valid)
            if i == 0:
                ax.set_title(TITLES[j], pad=9, fontsize=12)
            if j == 0:
                ax.text(
                    -0.09,
                    0.5,
                    label,
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=11,
                    weight="bold",
                )
    y = (axes[2, 0].get_position().y0 + axes[3, 0].get_position().y1) / 2
    f.add_artist(Line2D([0.016, 0.983], [y, y], transform=f.transFigure, color="#516779", lw=1))
    return f


def receiver_maps(data, selected):
    """Figure 5. Show receiver actions for the same Empty Room model as Figure 4."""
    z = read(data, selected["EmptyRoom", 1, 4])
    ids = messages(z)[:, 0]
    f, axes = plt.subplots(1, 4, figsize=(11, 3.2))
    f.subplots_adjust(left=0.01, right=0.99, bottom=0.035, top=0.85, wspace=0.14)
    for k, ax in enumerate(axes):
        moves = actions(z, [k], 4)
        board(ax, "EmptyRoom", {i: P[k] for i in range(25) if ids[i] == k and i != 12})
        ax.set_title(f"Message {k}", pad=9, fontsize=13)
        for i, a in enumerate(moves):
            r, c = divmod(i, 5)
            ax.plot(c + 0.5, r + 0.5, marker="^v<>"[a], color=INK, ms=10, markeredgewidth=0)
    return f


def evaluate_five(data, row):
    """Use matched goals, episode limits and coins. No exploration or weight updates."""
    z = read(data, row.Index)
    ids = messages(z)
    env = EmergentNavEnv(row.layout, 5, 2, row.gamma)
    # Keep test episodes identical when plotting a seed alone or in a joint grid.
    rng = np.random.default_rng([91377, row.seed, list(LAYOUTS).index(row.layout), round(10 * row.gamma)])
    goals = rng.choice([5 * r + c for r, c in env.goals], size=1000)
    limits = rng.geometric(1 - row.gamma, len(goals))
    # Enumerate 32 binary messages and the corresponding greedy grid transitions.
    codes = np.arange(32)
    bits = 1 << np.arange(5)
    transition = np.empty((32, 25), int)
    moves = transitions(env.walls)
    for code in codes:
        msg = ((code & bits) > 0).astype(int)
        transition[code] = moves[np.arange(25), actions(z, msg, 2)]

    def success(signals):
        pos = np.full(len(goals), 12)
        hit = np.zeros(len(goals), bool)
        for t in range(int(limits.max())):
            pos = transition[signals, pos]
            hit |= (limits > t) & (pos == goals)
        return hit.mean()

    original_codes = ids[goals] @ bits
    baseline = success(original_codes)
    if baseline == 0:
        raise ValueError("Undefined relative drop at zero baseline")
    records = []
    for i, bit in enumerate(bits):
        flipped = original_codes ^ bit
        score = success(flipped)
        records.append(dict(run=row.Index, layout=row.layout, seed=row.seed, gamma=row.gamma,
                            sender=i + 1, baseline=baseline, modified=score,
                            drop_pct=100 * (1 - score / baseline)))
    return records


def scramble(data, rows, out):
    """Flip one binary symbol, rank within models and bootstrap whole models."""
    records = []
    for row in rows.loc[rows.M == 5, ["layout", "seed", "gamma", "N"]].itertuples():
        if row.N != 2:
            raise ValueError("Figure 6 requires a binary vocabulary")
        records.extend(evaluate_five(data, row))
    df = pd.DataFrame(records)
    df["rank"] = df.groupby("run").drop_pct.rank(ascending=False, method="first").astype(int)
    df.to_csv(out / "scrambling.csv", index=False)
    matrix = df.pivot(index="run", columns="rank", values="drop_pct").to_numpy()
    return matrix.mean(axis=0), *bootstrap95(matrix)


def bars(stats):
    mean, lo, hi = stats
    f, ax = plt.subplots(figsize=(6, 4))
    f.subplots_adjust(left=0.15, right=0.98, bottom=0.16, top=0.96)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dfe6ed", lw=0.8)
    ax.bar(
        range(1, 6),
        mean,
        yerr=[mean - lo, hi - mean],
        capsize=5,
        width=0.76,
        color=["#1b4eaf", "#4885b8", "#74a6c8", "#a1c4db", "#c9deed"],
        error_kw=dict(ecolor=INK, elinewidth=1.6, capthick=1.6),
    )
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("Sender rank by performance drop", labelpad=7)
    ax.set_ylabel("Drop in performance (%)", labelpad=7)
    ax.set_title("Single-bit flips · 95% bootstrap intervals across models", fontsize=10)
    ax.set_ylim(0, max(10, np.ceil(hi.max() / 5) * 5 + 3))
    return f


def intermediate_figures(rows, steps):
    """Plot each seed and setting separately before hyperparameter selection."""
    keys = ["seed", "gamma", "learning_rate", "epsilon_r"]
    for (seed, gamma, rate, er), group in rows.groupby(keys):
        out = OUTPUT / "intermediate" / str(seed)
        out.mkdir(parents=True, exist_ok=True)
        for es in sorted(group.epsilon_s.dropna().unique()):
            # Random and informed baselines have no sender exploration rate.
            runs = group[(group.epsilon_s == es) | (group.C == 0)]
            if len(runs) != 120 or (runs.C == 0).sum() != 10:
                raise ValueError(f"Incomplete configuration for seed {seed}")
            fig = learning(runs, steps)
            fig.suptitle(
                f"Seed {seed}    ·    γ = {gamma}    ·    η = {rate}    ·    εs = {es}    ·    εr = {er}",
                y=1.04, weight="bold",
            )
            name = f"figure3_g{gamma}_lr{rate}_s{es}_r{er}.png"
            fig.savefig(out / name, dpi=135, bbox_inches="tight")
            plt.close(fig)
    print(f"Saved individual Figure 3 plots under {OUTPUT / 'intermediate'}")


def paper_grid(seeds, folder, final, intermediate):
    """Use a joint plan if present, otherwise combine separate completed grids."""
    source = RERUNS / folder / "grid"
    if (source / "data/plan.csv").exists():
        folders = [source]
    else:
        folders = [RERUNS / ("" if seed == 42 else f"seeds-{seed}") / "grid" for seed in seeds]
    frames, paths = [], {}
    for folder in folders:
        frame, steps = load(folder)
        frame["checkpoint"] = frame.index
        offset = len(paths)
        paths.update({offset+i: folder / "data" / f"{i:03d}.npz" for i in frame.index})
        frames.append(frame)
    rows = pd.concat(frames, ignore_index=True)
    team = ["layout", "method", "M", "N", "C", "gamma"]
    settings = team + ["learning_rate", "epsilon_s", "epsilon_r"]
    # Baselines have no sender epsilon. Retain them as independent groups.
    groups = rows.groupby(settings, dropna=False)
    if (set(rows.seed) != set(seeds) or len(rows) != 6210 * len(seeds)
            or groups.ngroups != 6210 or not groups.seed.nunique().eq(len(seeds)).all()
            or not rows.steps_total.eq(20_000_000).all() or not rows.log_every.eq(100_000).all()):
        raise ValueError("Expected complete matching 20M-step grids for the requested seeds")
    if intermediate:
        intermediate_figures(rows, steps)
        return
    means = groups.score.mean().reset_index()
    winners = means.loc[means.groupby(team).score.idxmax(), settings]
    chosen = rows.loc[pd.MultiIndex.from_frame(rows[settings]).isin(pd.MultiIndex.from_frame(winners))]
    if len(chosen) != 360 * len(seeds):
        raise ValueError("Expected 120 teams and baselines per gamma per seed")
    out = OUTPUT / "grid" / "-".join(map(str, seeds))
    # Match the spacing of the paper's training curves (four 100k bins).
    window = steps[3::4]
    means = chosen[list(steps)].to_numpy().reshape(len(chosen), -1, 4).mean(axis=2)
    chosen = chosen.drop(columns=list(steps))
    chosen[window] = means
    # Figures 4–5 search the full grid, independently of the winners for 3 and 6.
    render(paths, chosen, window, out, rows)
    if final:
        destination = OUTPUT / "final"
        destination.mkdir(exist_ok=True)
        for number in range(3, 7):
            name = f"figure{number}.png"
            copyfile(out / name, destination / name)
        print(f"Updated final plots in {destination}")


def render(data, rows, steps, out, examples):
    out.mkdir(exist_ok=True, parents=True)
    rows.drop(columns=list(steps)).to_csv(out / "runs.csv", index_label="run")
    selected = select(examples)
    policies = examples.loc[list(selected.values())]
    columns = ["layout", "M", "N", "seed", "gamma", "learning_rate", "epsilon_s", "epsilon_r", "score"]
    if "checkpoint" in policies:
        columns.insert(0, "checkpoint")
    policies[columns].to_csv(out / "selected_policies.csv", index_label="run")
    plots = [
        learning(rows, steps),
        sender_maps(data, selected),
        receiver_maps(data, selected),
        bars(scramble(data, rows, out)),
    ]
    for number, plot in enumerate(plots, start=3):
        plot.savefig(out / f"figure{number}.png", dpi=220, bbox_inches="tight", pad_inches=0.09)
        plt.close(plot)
    print(f"Figures 3–6 saved in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_seed_options(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--intermediate", action="store_true", help="Save all 54 Figure 3 plots per seed")
    mode.add_argument(
        "--settings",
        type=float,
        nargs=4,
        metavar=("GAMMA", "RATE", "EPS_S", "EPS_R"),
        help="Select one hyperparameter combination from the grid",
    )
    mode.add_argument("--final", action="store_true", help="Refresh plots/final from complete grids")
    args = parser.parse_args()
    seeds, folder = seed_selection(args, parser)
    if args.settings:
        source = RERUNS / folder / "grid"
        rows, steps = load(source, args.settings)
        tag = "_".join(map(str, args.settings))
        render(source / "data", rows, steps, OUTPUT / "reruns" / folder / "grid" / tag, rows)
    else:
        paper_grid(seeds, folder, args.final, args.intermediate)
