"""Imitation learning on Meta-World assembly tasks: behaviour cloning, noise-injected demonstrations and DAgger."""
from __future__ import annotations

import warnings

import gymnasium as gym
import metaworld  # noqa: F401  (registers the Meta-World environments)
import numpy as np
import torch
from metaworld import policies
from torch import nn

warnings.filterwarnings("ignore", category=UserWarning)
torch.set_num_threads(1)

EXPERTS = {
    "peg-insert-side-v3": policies.SawyerPegInsertionSideV3Policy,
    "assembly-v3": policies.SawyerAssemblyV3Policy,
}
METHODS = ("expert", "bc", "dart", "dagger")
MAX_STEPS = 200
EVAL_SEED_OFFSET = 10_000


def make_env(task: str, seed: int):
    return gym.make("Meta-World/MT1", env_name=task, seed=seed)


class Policy(nn.Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim),
        )
        self.register_buffer("mean", torch.zeros(obs_dim))
        self.register_buffer("std", torch.ones(obs_dim))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net((obs - self.mean) / self.std)

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        return self(x)[0].numpy().clip(-1, 1)


def rollout(env, expert, rng, actor: Policy | None = None, action_noise: float = 0.0, gripper_noise: bool = True):
    """Run one episode. `actor` picks the actions (the expert when None).

    Returns the visited observations, the expert's action at each of them,
    and whether the episode reached the success condition.
    """
    obs, _ = env.reset()
    observations, labels = [], []
    success = False
    for _ in range(MAX_STEPS):
        label = np.clip(expert.get_action(obs), -1, 1)
        observations.append(obs)
        labels.append(label)
        action = label if actor is None else actor.act(obs)
        if action_noise > 0:
            noise = rng.normal(0, action_noise, size=action.shape)
            if not gripper_noise:
                noise[3] = 0.0  # action = (dx, dy, dz, gripper effort)
            action = np.clip(action + noise, -1, 1)
        obs, _, terminated, truncated, info = env.step(action.astype(np.float32))
        if info.get("success", 0) > 0:
            success = True
            break
        if terminated or truncated:
            break
    return np.asarray(observations, np.float32), np.asarray(labels, np.float32), success


def collect(env, expert, episodes: int, rng, actor: Policy | None = None, action_noise: float = 0.0):
    obs, act = [], []
    for _ in range(episodes):
        o, a, _ = rollout(env, expert, rng, actor, action_noise)
        obs.append(o)
        act.append(a)
    return np.concatenate(obs), np.concatenate(act)


def fit(obs: np.ndarray, act: np.ndarray, seed: int, steps: int = 3000, batch: int = 256, lr: float = 1e-3) -> Policy:
    torch.manual_seed(seed)
    policy = Policy(obs.shape[1], act.shape[1])
    x, y = torch.as_tensor(obs), torch.as_tensor(act)
    policy.mean.copy_(x.mean(0))
    policy.std.copy_(x.std(0).clamp_min(0.01))
    optimizer = torch.optim.Adam(policy.parameters(), lr=lr)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(0, len(x), (batch,), generator=generator)
        loss = nn.functional.mse_loss(policy(x[idx]), y[idx])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return policy


def train(method: str, task: str, episodes: int, seed: int, dart_noise: float = 0.2, dagger_rounds: int = 4) -> Policy | None:
    """Train a policy from a budget of `episodes` environment episodes with expert labels.

    expert  no training; the scripted expert itself is evaluated as a reference
    bc      every episode is a clean expert demonstration
    dart    the expert acts with Gaussian action noise; labels are its clean actions
    dagger  half the budget is clean demonstrations, the rest are learner rollouts relabelled by the expert
    """
    if method == "expert":
        return None
    rng = np.random.default_rng(seed)
    env = make_env(task, seed)
    expert = EXPERTS[task]()
    if method == "bc":
        obs, act = collect(env, expert, episodes, rng)
    elif method == "dart":
        obs, act = collect(env, expert, episodes, rng, action_noise=dart_noise)
    elif method == "dagger":
        first = max(1, episodes // 2)
        obs, act = collect(env, expert, first, rng)
        rest = episodes - first
        for chunk in np.array_split(np.arange(rest), min(dagger_rounds, rest)) if rest else []:
            learner = fit(obs, act, seed)
            o, a = collect(env, expert, len(chunk), rng, actor=learner)
            obs, act = np.concatenate([obs, o]), np.concatenate([act, a])
    else:
        raise ValueError(f"unknown method {method!r}")
    env.close()
    return fit(obs, act, seed)


def evaluate(policy: Policy | None, task: str, seed: int, episodes: int, action_noise: float = 0.0) -> float:
    """Success rate on fresh object placements, optionally with Gaussian noise added to every executed action."""
    rng = np.random.default_rng(EVAL_SEED_OFFSET + seed)
    env = make_env(task, EVAL_SEED_OFFSET + seed)
    expert = EXPERTS[task]()
    wins = sum(rollout(env, expert, rng, policy, action_noise)[2] for _ in range(episodes))
    env.close()
    return wins / episodes
