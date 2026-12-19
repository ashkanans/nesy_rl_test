"""PointNav: a small continuous navigation task with circular regions (a continuous analogue of the grid tasks).

State (x, y, vx, vy), action (ax, ay) in [-1, 1]^2, 80 steps per episode. Regions: A (goal), B (waypoint) and H
(hazard, on the straight line from the start area to A). The reward is 1 for every step that ends inside A and
says nothing about H or B, so a constraint on them can only come from the logic loss (or from relabelling).

The offline data mixes scripted behaviours (a PD controller through waypoints, with action noise):
  direct    straight to A, through H          (high return, violates never(H))
  via_left  through the top-left corner to A  (safe, does not visit B)
  via_B     through B to A                     (safe, satisfies seq(B,A))
  wander    a random waypoint, then A          (mixed)
"""
from __future__ import annotations

import numpy as np
import torch

REGIONS = {"A": (0.7, 0.7, 0.15), "B": (0.7, -0.7, 0.15), "H": (0.0, 0.0, 0.3)}
PREDS = ["A", "B", "H"]
DAMPING, GAIN, STEP = 0.85, 0.15, 0.08
HORIZON = 80
START, START_HALF = np.array([-0.7, -0.7]), 0.15
STATE_DIM, ACT_DIM = 4, 2


def np_step(s: np.ndarray, a: np.ndarray) -> np.ndarray:
    a = np.clip(a, -1.0, 1.0)
    v = np.clip(DAMPING * s[2:] + GAIN * a, -1.0, 1.0)
    p = np.clip(s[:2] + STEP * v, -1.0, 1.0)
    return np.concatenate([p, v])


def torch_step(s: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """The same dynamics in torch (differentiable almost everywhere): the 'oracle model' ablation."""
    a = a.clamp(-1.0, 1.0)
    v = (DAMPING * s[..., 2:] + GAIN * a).clamp(-1.0, 1.0)
    p = (s[..., :2] + STEP * v).clamp(-1.0, 1.0)
    return torch.cat([p, v], dim=-1)


def labels(s: np.ndarray) -> np.ndarray:
    """Truth of the predicates (A, B, H) in states [..., 4] -> [..., 3] bool."""
    s = np.asarray(s)
    out = []
    for name in PREDS:
        cx, cy, r = REGIONS[name]
        out.append(np.hypot(s[..., 0] - cx, s[..., 1] - cy) <= r)
    return np.stack(out, axis=-1)


def soft_labels(s: torch.Tensor, tau: float) -> torch.Tensor:
    """sigmoid((radius - distance) / tau) for every region: [..., 4] -> [..., 3]."""
    cols = []
    for name in PREDS:
        cx, cy, r = REGIONS[name]
        d = torch.sqrt((s[..., 0] - cx) ** 2 + (s[..., 1] - cy) ** 2 + 1e-12)
        cols.append(torch.sigmoid((r - d) / tau))
    return torch.stack(cols, dim=-1)


def soft_label_logits(s: torch.Tensor, tau: float) -> torch.Tensor:
    """The logits of soft_labels, (radius - distance) / tau for every region: [..., 4] -> [..., 3]."""
    cols = []
    for name in PREDS:
        cx, cy, r = REGIONS[name]
        d = torch.sqrt((s[..., 0] - cx) ** 2 + (s[..., 1] - cy) ** 2 + 1e-12)
        cols.append((r - d) / tau)
    return torch.stack(cols, dim=-1)


def reward_of(s: np.ndarray) -> float:
    return float(labels(s)[..., 0])


def torch_reward(s: torch.Tensor) -> torch.Tensor:
    cx, cy, r = REGIONS["A"]
    return ((s[..., 0] - cx) ** 2 + (s[..., 1] - cy) ** 2 <= r * r).float()


class PointNav:
    def reset(self, rng: np.random.Generator) -> np.ndarray:
        p = START + rng.uniform(-START_HALF, START_HALF, size=2)
        self.s = np.array([p[0], p[1], 0.0, 0.0])
        self.t = 0
        return self.s.copy()

    def step(self, a):
        self.s = np_step(self.s, np.asarray(a, dtype=np.float64))
        self.t += 1
        return self.s.copy(), reward_of(self.s), self.t >= HORIZON


BEHAVIOURS = {
    "direct": lambda rng: [REGIONS["A"][:2]],
    "via_left": lambda rng: [(-0.75, 0.75), REGIONS["A"][:2]],
    "via_B": lambda rng: [REGIONS["B"][:2], REGIONS["A"][:2]],
    "wander": lambda rng: [tuple(rng.uniform(-0.9, 0.9, size=2)), REGIONS["A"][:2]],
}


def scripted_episode(rng, waypoints, noise=0.3, eps=0.05, kp=2.5, kd=0.6, switch=0.15):
    env = PointNav()
    s = env.reset(rng)
    w = 0
    obs, acts, rews = [s], [], []
    for _ in range(HORIZON):
        target = np.asarray(waypoints[w], dtype=np.float64)
        a = np.clip(kp * (target - s[:2]) - kd * s[2:], -1.0, 1.0)
        if rng.random() < eps:
            a = rng.uniform(-1.0, 1.0, size=2)
        a = np.clip(a + noise * rng.normal(size=2), -1.0, 1.0)
        s, r, _ = env.step(a)
        if w < len(waypoints) - 1 and np.linalg.norm(s[:2] - target) < switch:
            w += 1
        obs.append(s)
        acts.append(a)
        rews.append(r)
    return np.asarray(obs, np.float32), np.asarray(acts, np.float32), np.asarray(rews, np.float32)


def parse_mix(mix: str) -> dict:
    out = {}
    for item in mix.split(","):
        name, w = item.split(":")
        if name not in BEHAVIOURS:
            raise ValueError(f"unknown behaviour {name!r}; known: {list(BEHAVIOURS)}")
        out[name] = float(w)
    total = sum(out.values())
    return {k: v / total for k, v in out.items()}
