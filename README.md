# assembly-imitation-sim

How many demonstrations does a robot need to learn an assembly step, and does the learned policy survive an imprecise actuator?

A small, CPU-only study on two Meta-World (MuJoCo, Sawyer arm) tasks: `assembly-v3` (place a ring over a peg) and `peg-insert-side-v3` (insert a peg into a side hole). Policies are trained by imitation from the scripted experts that ship with Meta-World, then tested with Gaussian noise added to every executed action, as a stand-in for actuator error.

## Result

![assembly-v3](results/assembly-v3.png)

On `assembly-v3`, plain behaviour cloning looks solved at 50 demonstrations and is not: it succeeds in 100% of noise-free trials and in 30% of trials with action noise 0.2, a level at which the scripted expert still succeeds 85% of the time. Training on demonstrations collected while the expert itself is perturbed raises that to 72% with the same number of episodes.

Success rate on `assembly-v3`, mean over 3 seeds, 50 evaluation episodes each:

| test-time action noise | method | 10 episodes | 25 | 50 | 100 |
|---|---|---|---|---|---|
| 0 | BC, clean demos | 0.88 | 0.70 | 1.00 | 1.00 |
| 0 | BC, noisy demos | 0.35 | 0.93 | 0.91 | 0.97 |
| 0 | DAgger | 0.63 | 0.86 | 0.93 | 0.99 |
| 0.2 | BC, clean demos | 0.21 | 0.20 | 0.30 | 0.38 |
| 0.2 | BC, noisy demos | 0.22 | 0.60 | 0.72 | 0.69 |
| 0.2 | DAgger | 0.21 | 0.24 | 0.35 | 0.41 |
| 0.2 | scripted expert | 0.85 | | | |

What the numbers say:

- **Noise-free success hides fragility.** Clean-demo BC and DAgger both reach 99-100% without noise and stay under 42% with it.
- **Noisy demonstrations trade accuracy for robustness, and the trade flips with data.** With 10 episodes they cost 53 points of noise-free success (0.35 vs 0.88). From 25 episodes on they cost little and raise the success rate under noise by a factor of 1.8 to 3.
- **DAgger does not help here.** It corrects the learner's own mistakes, which is a different distribution from actuator noise, and half of its budget goes to rollouts of a weak early policy.
- **The task matters more than the method.** On `peg-insert-side-v3` every method reaches 0.86-0.99 by 50 episodes at every noise level ([figure](results/peg-insert-side-v3.png), [full table](results/summary.md)). The insertion is forgiving; placing the ring is not.

### Does the gripper channel need noise?

No. Noise on the gripper command makes the expert drop the ring (demonstration success 0.79 vs 0.96 with noise on the arm only), and leaving it out gives the same robustness (`aim/diagnose.py`, 25 episodes, 3 seeds):

| demonstrations | expert success while demonstrating | policy, no noise | policy, noise 0.2 |
|---|---|---|---|
| clean | 1.00 | 0.70 | 0.20 |
| noise 0.1 | 0.96 | 0.71 | 0.42 |
| noise 0.2 | 0.79 | 0.93 | 0.60 |
| noise 0.2, arm only | 0.96 | 0.89 | 0.63 |

## Limits

- 3 seeds per cell. Some cells are unstable: clean-demo BC at 25 episodes is 0.70 +- 0.42 because one seed fails almost completely.
- State observations (object poses), not images. Scripted experts, not human teleoperation.
- One noise model (independent Gaussian per step). Real actuator error is correlated in time.
- A 2x256 MLP with fixed hyperparameters; nothing was tuned per method.
- Simulation only.

## Method

- Budget: the number of environment episodes for which the expert provides labels (5, 10, 25, 50, 100). Episodes are capped at 200 steps.
- **BC, clean demos**: the expert acts; the policy regresses its actions.
- **BC, noisy demos**: the expert acts with Gaussian noise (sigma 0.2) added to the executed action; the label is its noise-free action. This is the fixed-noise version of DART (Laskey et al., 2017).
- **DAgger** (Ross et al., 2011): half the budget is clean demonstrations; the rest is learner rollouts relabelled by the expert, in four rounds.
- Evaluation: 50 episodes with object placements from a separate seed, at action noise 0, 0.1 and 0.2.

## Reproduce

```
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m aim.run --tasks assembly-v3 --out results/assembly-v3.csv
python -m aim.run --tasks peg-insert-side-v3 --out results/peg-insert-side-v3.csv
python -m aim.diagnose 10 25
python -m aim.plot
```

The sweep takes about 75 minutes on a 2-core machine and resumes from the CSV if interrupted. Raw results are in `results/`.

Built with AI assistance (Claude Code).
