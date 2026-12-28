"""Shared paths and settings for the two navigation experiments."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"  # Saved checkpoints, always read-only.
RERUNS = ROOT / "reruns"  # Fresh training with the TensorFlow agents.
OUTPUT = ROOT / "plots"
EXPERIMENTS = {"original": 0.05, "low_exploration": 0.01}
SEEDS = [1542, 1642, 1742, 1842, 1942]
GAMMA = 0.8
LEARNING_RATE = 0.0005

# Allow calls from either the repository root or this directory.
sys.path.insert(0, str(ROOT.parent))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/mpl"))
os.environ.setdefault("KERAS_HOME", str(ROOT / ".cache/keras"))
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from emergent_nav_env import GRID, MOVES


def transitions(walls):
    """Precompute destinations for all (position, action) pairs, including blocked moves."""
    import numpy as np

    moves = np.empty((GRID * GRID, len(MOVES)), dtype=int)
    for pos in range(GRID * GRID):
        row, col = divmod(pos, GRID)
        for action, (dr, dc) in enumerate(MOVES):
            r, c = row + dr, col + dc
            valid = 0 <= r < GRID and 0 <= c < GRID and (r, c) not in walls
            moves[pos, action] = GRID * r + c if valid else pos
    return moves


def add_seed_options(parser):
    """Reuse the same seed selection for training and plotting."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--seeds", nargs="+", type=int, help="Explicit seeds, e.g. --seeds 42 142")
    group.add_argument("--num-seeds", type=int, help="Number of seeds spaced 100 apart")


def seed_selection(args, parser):
    """Keep distinct seed lists in separate folders to avoid reusing unrelated run IDs."""
    default = [42] if args.experiment == "grid" else SEEDS
    seeds = args.seeds or default
    if args.num_seeds is not None:
        seeds = [default[0] + 100 * i for i in range(args.num_seeds)]
    if not seeds or len(set(seeds)) != len(seeds) or not all(0 <= s <= 2**32 - 7 for s in seeds):
        parser.error("Choose at least one unique seed between 0 and 4294967289.")
    if seeds == default:
        return seeds, Path()
    # Avoid very long paths when many seeds are requested.
    import hashlib

    label = "-".join(map(str, seeds))
    if len(label) > 80:
        label = hashlib.sha256(label.encode()).hexdigest()[:16]
    return seeds, Path("seeds-" + label)
