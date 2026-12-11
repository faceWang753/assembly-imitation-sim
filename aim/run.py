"""Sweep methods, demonstration budgets and seeds; append one CSV row per evaluation. Finished rows are skipped on rerun."""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from aim.core import EXPERTS, METHODS, evaluate, train

FIELDS = ["task", "method", "episodes", "seed", "eval_noise", "eval_episodes", "success_rate", "train_seconds"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", default=list(EXPERTS), choices=list(EXPERTS))
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--episodes", nargs="+", type=int, default=[5, 10, 25, 50, 100])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--eval-noise", nargs="+", type=float, default=[0.0, 0.1, 0.2])
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--out", type=Path, default=Path("results/sweep.csv"))
    args = parser.parse_args()

    done = set()
    if args.out.exists():
        with args.out.open() as handle:
            done = {(r["task"], r["method"], int(r["episodes"]), int(r["seed"]), float(r["eval_noise"])) for r in csv.DictReader(handle)}
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="") as handle:
            csv.DictWriter(handle, FIELDS).writeheader()

    for task in args.tasks:
        for episodes in args.episodes:
            for method in args.methods:
                for seed in args.seeds:
                    todo = [n for n in args.eval_noise if (task, method, episodes, seed, n) not in done]
                    if not todo:
                        continue
                    started = time.time()
                    policy = train(method, task, episodes, seed)
                    train_seconds = round(time.time() - started, 1)
                    for noise in todo:
                        rate = evaluate(policy, task, seed, args.eval_episodes, noise)
                        row = dict(task=task, method=method, episodes=episodes, seed=seed, eval_noise=noise,
                                   eval_episodes=args.eval_episodes, success_rate=rate, train_seconds=train_seconds)
                        with args.out.open("a", newline="") as handle:
                            csv.DictWriter(handle, FIELDS).writerow(row)
                        print(f"{task} {method} n={episodes} seed={seed} noise={noise}: {rate:.2f} ({train_seconds}s train)", flush=True)


if __name__ == "__main__":
    main()
