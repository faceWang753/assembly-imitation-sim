"""Why do noise-injected demonstrations hurt on assembly-v3? Vary the noise scale and whether the gripper channel is perturbed."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

from aim.core import EXPERTS, evaluate, fit, make_env, rollout

VARIANTS = {"clean": (0.0, True), "sigma0.1": (0.1, True), "sigma0.2": (0.2, True), "sigma0.2-arm-only": (0.2, False)}
FIELDS = ["task", "variant", "episodes", "seed", "demo_success", "demo_steps", "success_clean", "success_noise0.2"]


def main() -> None:
    task = "assembly-v3"
    budgets = [int(a) for a in sys.argv[1:]] or [10, 25]
    out = Path(f"results/diagnose-{'-'.join(map(str, budgets))}.csv")
    with out.open("w", newline="") as handle:
        csv.DictWriter(handle, FIELDS).writeheader()
    for episodes in budgets:
        for name, (sigma, gripper) in VARIANTS.items():
            for seed in range(3):
                rng = np.random.default_rng(seed)
                env = make_env(task, seed)
                expert = EXPERTS[task]()
                runs = [rollout(env, expert, rng, None, sigma, gripper) for _ in range(episodes)]
                env.close()
                obs = np.concatenate([r[0] for r in runs])
                act = np.concatenate([r[1] for r in runs])
                policy = fit(obs, act, seed)
                row = dict(task=task, variant=name, episodes=episodes, seed=seed,
                           demo_success=np.mean([r[2] for r in runs]), demo_steps=np.mean([len(r[0]) for r in runs]),
                           **{"success_clean": evaluate(policy, task, seed, 50, 0.0), "success_noise0.2": evaluate(policy, task, seed, 50, 0.2)})
                with out.open("a", newline="") as handle:
                    csv.DictWriter(handle, FIELDS).writerow(row)
                print(row, flush=True)


if __name__ == "__main__":
    main()
