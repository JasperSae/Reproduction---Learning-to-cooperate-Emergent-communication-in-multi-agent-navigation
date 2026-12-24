

import argparse
from itertools import product
from pathlib import Path

import pandas as pd

from figure3_runs import EPS_R, EPS_S, RATES, experiment, plan

RESULTS = Path(__file__).parent / "extended_results" / "results.csv"
TEAMS = [(1, 3), (1, 4), (1, 9), (2, 2), (3, 3), (4, 2), (5, 2)]
GRID = list(product(RATES, EPS_S, EPS_R))
STAGES = [
    # Training steps, fresh seeds, candidates to retain
    (1_000_000, [442, 542, 642], 6),
    (4_000_000, [742, 842, 942, 1042], 4),
    (20_000_000, [1142, 1242, 1342, 1442], 1),
]


def summarize(cfg, history):
    returns = history["Return*"]
    return dict(candidate=GRID.index((cfg.learning_rate, cfg.epsilon_s, cfg.epsilon_r)),
                layout=cfg.layout, M=cfg.M, N=cfg.N, seed=cfg.seed, steps=cfg.steps_total,
                gamma=cfg.gamma, learning_rate=cfg.learning_rate,
                epsilon_s=cfg.epsilon_s, epsilon_r=cfg.epsilon_r,
                full=returns.mean(), tail=returns.tail(len(returns) // 5).mean())


def ranking(trials):
    keys = ["candidate", "learning_rate", "epsilon_s", "epsilon_r"]
    means = trials.groupby(keys, as_index=False)[["full", "tail"]].mean()
    means["score"] = 0.3 * means["full"] + 0.7 * means["tail"]
    return means.sort_values("score", ascending=False)


def stage_rankings(results):
    """Show each candidate's score and rank only for stages it reached."""
    keys = ["candidate", "learning_rate", "epsilon_s", "epsilon_r"]
    tables = []
    ranks = []
    for stage, (steps, _, _) in enumerate(STAGES, start=1):
        scores = ranking(results[results.steps == steps]).set_index(keys)["score"]
        rank = f"stage_{stage}_rank"
        ranks.append(rank)
        tables.append(pd.DataFrame({
            f"stage_{stage}_score": scores,
            rank: scores.rank(ascending=False, method="min").astype("Int64"),
        }))
    return pd.concat(tables, axis=1).reset_index().sort_values(ranks[::-1])


def search():
    candidates = GRID
    stages = []
    for steps, seeds, keep in STAGES:
        runs = plan(gammas=[0.8], seeds=seeds).assign(steps_total=steps)
        rows = []
        for cfg in runs.itertuples():
            rates = (cfg.learning_rate, cfg.epsilon_s, cfg.epsilon_r)
            if (cfg.M, cfg.N) in TEAMS and rates in candidates:
                history = experiment(cfg, save_models=False)
                rows.append(summarize(cfg, history))
        trials = pd.DataFrame(rows)
        stages.append(trials)
        candidates = [GRID[i] for i in ranking(trials).candidate.head(keep)]
    return pd.concat(stages, ignore_index=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=Path, metavar="NEW.csv")
    args = parser.parse_args()
    ranking_path = (args.train or RESULTS).with_name("ranking.csv")
    if args.train:
        if args.train.exists() or ranking_path.exists() or args.train == ranking_path:
            parser.error("Choose a new results filename in a folder without ranking.csv.")
        results = search()
        results.to_csv(args.train, index=False, mode="x")
    else:
        results = pd.read_csv(RESULTS)
    stage_rankings(results).to_csv(ranking_path, index=False)
    for steps, trials in results.groupby("steps"):
        print(f"\n{steps:,} steps per run")
        print(ranking(trials).to_string(index=False))
