"""Check the matched cases and draw the benchmark from the saved measurements."""

from benchmark import CASES, HERE, LONG, METHODS, SHORT, WORKERS, configs
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NAMES = {"original": "TensorFlow", "graph": "tf.function", "numba": "Numba"}
COLORS = {"original": "#375984", "graph": "#137A73", "numba": "#C05320"}


def summarize(data):
    """Use elapsed batch time, since parallel trial durations overlap."""
    groups = data.groupby(["mode", "workers", "steps_total"])
    assert set(groups.groups) == set(CASES)
    summary = []
    for mode, workers, steps in CASES:
        batch = groups.get_group((mode, workers, steps)).sort_values("Index")
        expected = pd.DataFrame([vars(c) for c in configs(steps)])
        pd.testing.assert_frame_equal(batch[expected.columns].reset_index(drop=True), expected)
        assert batch.episodes.gt(0).all() and batch.successes.between(0, batch.episodes).all()
        assert batch.batch_s.nunique() == batch.setup_s.nunique() == 1
        assert np.isfinite(batch.normalized_return).all()
        serial = groups.get_group((mode, 1, steps)).sort_values("Index")
        np.testing.assert_array_equal(
            batch[["episodes", "successes"]], serial[["episodes", "successes"]]
        )
        base = groups.get_group(("original" if steps == SHORT else "numba", 1, steps))
        diff = batch.normalized_return.values - base.sort_values("Index").normalized_return.values
        elapsed = batch.batch_s.iloc[0]
        setup = batch.setup_s.iloc[0]
        summary.append(
            dict(
                mode=mode,
                workers=workers,
                steps=steps,
                setup=setup,
                batch=elapsed,
                total=setup + elapsed,
                speedup=base.batch_s.iloc[0] / elapsed,
                steps_per_s=steps * len(batch) / elapsed,
                score=batch.normalized_return.mean(),
                mean_abs_diff=np.abs(diff).mean(),
                max_abs_diff=np.abs(diff).max(),
            )
        )
    return pd.DataFrame(summary)


def seconds(v):
    return f"{v:,.2f} s" if v < 10 else f"{v:,.1f} s"


def report(path):
    summary = summarize(pd.read_csv(path))
    print(summary.round(6).to_string(index=False))
    short = summary[summary.steps == SHORT]
    long = summary[summary.steps == LONG]
    ink, muted = "#162C40", "#465F72"
    plt.rcParams.update(
        {
            "text.color": ink,
            "axes.labelcolor": ink,
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "axes.spines.bottom": False,
        }
    )
    fig = plt.figure(figsize=(13, 7.6), facecolor="white")
    fig.text(0.045, 0.932, "CPU training time by implementation", fontsize=23, weight="bold")
    fig.text(
        0.045,
        0.887,
        "Five teams × three seeds",
        fontsize=12,
        color=muted,
    )
    fig.text(0.045, 0.811, "40,000 steps per run", fontsize=15, weight="bold")
    fig.text(
        0.045,
        0.771,
        "Bars show elapsed time after warm-up on a logarithmic scale. Total includes setup and warm-up.",
        color=muted,
    )
    ax = fig.add_axes([0.232, 0.282, 0.42, 0.436])
    ax.set_xscale("log")
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#DCE5EC")
    ax.tick_params(length=0, colors=muted, pad=6)
    ax.set_yticks([])
    left = 10 ** np.floor(np.log10(short.batch.min()) - 0.05)
    ax.set_xlim(left, short.batch.max() * 1.25)
    ticks = [x for x in [0.01, 0.1, 1, 10, 100, 1000, 10000] if left <= x <= ax.get_xlim()[1]]
    ax.set_xticks(ticks, [f"{x:g} s" for x in ticks])
    ax.minorticks_off()
    pos = np.arange(9) + np.repeat([0, 0.35, 0.7], 3)
    ax.set_ylim(pos[-1] + 0.55, -0.55)
    trans = ax.get_yaxis_transform()
    for x, label in [
        (-0.44, "Method"),
        (-0.08, "Workers"),
        (1.21, "Warm"),
        (1.46, "Total"),
        (1.71, "Speedup"),
    ]:
        ax.text(
            x,
            -1.02,
            label,
            transform=trans,
            ha="left" if x == -0.44 else "right",
            fontsize=10,
            color=muted,
            weight="bold",
        )
    for y, row in zip(pos, short.itertuples()):
        color = COLORS[row.mode]
        ax.barh(y, row.batch - left, left=left, height=0.54, color=color)
        if row.workers == 1:
            ax.text(-0.44, y, NAMES[row.mode], va="center", color=color, transform=trans, weight="bold")
        for x, value in [
            (-0.08, str(row.workers)),
            (1.21, seconds(row.batch)),
            (1.46, seconds(row.total)),
            (1.71, f"{row.speedup:,.1f}×"),
        ]:
            ax.text(
                x,
                y,
                value,
                transform=trans,
                va="center",
                ha="right",
                weight="bold" if x == 1.71 else "normal",
            )
    fig.add_artist(plt.Line2D([0.045, 0.955], [0.227, 0.227], color="#DCE5EC"))
    fig.text(0.045, 0.17, "Numba at 20 million steps per run", fontsize=15, weight="bold")
    for x, row in zip([0.045, 0.362, 0.68], long.itertuples()):
        label = "worker" if row.workers == 1 else "workers"
        fig.text(x, 0.113, f"{row.workers} {label}", weight="bold", color=COLORS["numba"])
        fig.text(x, 0.06, seconds(row.batch), fontsize=19, weight="bold")
        fig.text(x + 0.14, 0.063, f"{row.speedup:.2f}×", fontsize=14, color=muted)
    fig.savefig(HERE / "comparison.png", dpi=170)
    plt.close(fig)
