"""Summarise sweep CSVs: one figure per task and a Markdown table of mean success rates."""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {"expert": "scripted expert", "bc": "BC", "dart": "BC + noisy demos", "dagger": "DAgger"}


def load(paths):
    cells = defaultdict(list)
    for path in paths:
        with open(path) as handle:
            for r in csv.DictReader(handle):
                cells[(r["task"], float(r["eval_noise"]), r["method"], int(r["episodes"]))].append(float(r["success_rate"]))
    return cells


def main() -> None:
    paths = sorted(Path("results").glob("*.csv")) if len(sys.argv) == 1 else sys.argv[1:]
    cells = load(paths)
    tasks = sorted({k[0] for k in cells})
    noises = sorted({k[1] for k in cells})
    lines = []
    for task in tasks:
        fig, axes = plt.subplots(1, len(noises), figsize=(4.2 * len(noises), 3.6), sharey=True)
        for ax, noise in zip(np.atleast_1d(axes), noises):
            for method, label in LABELS.items():
                budgets = sorted({k[3] for k in cells if k[:3] == (task, noise, method)})
                if not budgets:
                    continue
                mean = np.array([np.mean(cells[(task, noise, method, b)]) for b in budgets])
                std = np.array([np.std(cells[(task, noise, method, b)]) for b in budgets])
                style = dict(linestyle="--", color="gray") if method == "expert" else dict(marker="o")
                ax.plot(budgets, mean, label=label, **style)
                if method != "expert":
                    ax.fill_between(budgets, mean - std, mean + std, alpha=0.15)
                for b, m, s in zip(budgets, mean, std):
                    lines.append(f"| {task} | {noise} | {label} | {b} | {m:.2f} | {s:.2f} | {len(cells[(task, noise, method, b)])} |")
            ax.set_xscale("log")
            ax.set_xlabel("episodes with expert labels")
            ax.set_title(f"action noise at test time: {noise}")
            ax.set_ylim(-0.03, 1.03)
            ax.grid(alpha=0.3)
        np.atleast_1d(axes)[0].set_ylabel("success rate")
        np.atleast_1d(axes)[-1].legend(fontsize=8)
        fig.suptitle(task)
        fig.tight_layout()
        fig.savefig(f"results/{task}.png", dpi=130)
    header = "| task | test noise | method | episodes | mean success | std | seeds |\n|---|---|---|---|---|---|---|\n"
    Path("results/summary.md").write_text(header + "\n".join(lines) + "\n")
    print(header + "\n".join(lines))


if __name__ == "__main__":
    main()
