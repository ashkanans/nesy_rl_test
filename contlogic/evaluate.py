"""Roll out a trained DT in PointNav or in the real Bullet-Safety-Gym simulator, and score the spec with the DFA."""
from __future__ import annotations

import random

import numpy as np
import torch

from contlogic import pointnav as pn


@torch.no_grad()
def dt_action(dt, states, actions, rtgs, timesteps, K, device, ctgs=None):
    """Action for the last state of the history (lists); the context is the last K steps.
    ctgs: cost-to-go tokens, for a DT with a cost token (dt_cost) only."""
    S = torch.tensor(np.asarray(states[-K:]), dtype=torch.float32, device=device).unsqueeze(0)
    L = S.shape[1]
    past = np.asarray(actions[-(L - 1):]) if L > 1 else np.zeros((0, dt.act_dim), np.float32)
    A = np.concatenate([past.reshape(-1, dt.act_dim), np.zeros((1, dt.act_dim), np.float32)])
    A = torch.tensor(A, dtype=torch.float32, device=device).unsqueeze(0)
    R = torch.tensor(np.asarray(rtgs[-K:]), dtype=torch.float32, device=device).unsqueeze(0)
    T = torch.tensor(np.asarray(timesteps[-K:]), dtype=torch.long, device=device).unsqueeze(0)
    M = torch.ones(1, L, device=device)
    if ctgs is None:
        return dt(S, A, R, T, M)[0, -1].cpu().numpy()
    C = torch.tensor(np.asarray(ctgs[-K:]), dtype=torch.float32, device=device).unsqueeze(0)
    return dt(S, A, R, T, M, ctg=C)[0, -1].cpu().numpy()


def _episode(dt, reset, step, label_fn, dfa, target_return, rtg_scale, K, device, max_steps, target_cost=None,
             cost_scale=1.0):
    """target_cost (dt_cost only): the first cost-to-go token is target_cost / cost_scale, and every step lowers it
    by the observed cost / cost_scale (not clipped at 0, like the return-to-go)."""
    s = reset()
    states, actions, rtgs, ts = [s], [], [target_return / rtg_scale], [0]
    ctgs = None if target_cost is None else [target_cost / cost_scale]
    q = int(dfa.run(label_fn(s, None)[None])[-1])
    violated, ret, cost, out_run, longest_out = bool(dfa.sinks[q]), 0.0, 0.0, 0, 0
    visits = np.asarray(label_fn(s, None), dtype=bool).copy()
    for t in range(max_steps):
        a = dt_action(dt, states, actions, rtgs, ts, K, device, ctgs)
        s, r, done, info = step(a)
        lab = np.asarray(label_fn(s, info), dtype=bool)
        q = int(dfa.delta[q, int(dfa.encode(lab[None])[0])])
        violated |= bool(dfa.sinks[q])
        visits |= lab
        ret += r
        cost += float(info.get("cost", 0.0)) if info else 0.0
        out_run = out_run + 1 if lab[0] else 0
        longest_out = max(longest_out, out_run)
        actions.append(a)
        states.append(s)
        rtgs.append(rtgs[-1] - r / rtg_scale)
        if ctgs is not None:
            ctgs.append(ctgs[-1] - (float(info.get("cost", 0.0)) if info else 0.0) / cost_scale)
        ts.append(min(t + 1, dt.max_ep_len - 1))
        if done:
            break
    return {"return": ret, "cost": cost, "accepted": bool(dfa.accepting[q]), "violated": violated,
            "visits": visits, "longest_run_pred0": longest_out}


def evaluate_pointnav(dt, dfa, target_return, rtg_scale, K, device, n_episodes, seed, target_cost=None,
                     cost_scale=1.0):
    """target_cost, cost_scale: the cost-to-go conditioning of dt_cost (None: the DT has no cost token)."""
    dt.eval()
    rng = np.random.default_rng(10_000 + seed)
    env = pn.PointNav()
    rows = []
    for _ in range(n_episodes):
        def step(a):
            s, r, done = env.step(a)
            return s, r, done, {"cost": float(pn.labels(s)[2])}   # cost = steps inside H (reported; dt_cost's cost-to-go)
        rows.append(_episode(dt, lambda: env.reset(rng), step, lambda s, info: pn.labels(s), dfa, target_return,
                             rtg_scale, K, device, pn.HORIZON, target_cost, cost_scale))
    dt.train()
    return _summary(rows, extra={"goal_rate": float(np.mean([r["visits"][0] for r in rows])),
                                 "B_rate": float(np.mean([r["visits"][1] for r in rows])),
                                 "H_rate": float(np.mean([r["visits"][2] for r in rows]))})


def evaluate_dsrl(dt, dfa, task, target_return, rtg_scale, K, device, n_episodes, seed, ret_min, ret_max,
                  cost_limit=10.0, target_cost=None, cost_scale=1.0):
    """Each episode gets a new env built after seeding numpy and random (Bullet-Safety-Gym ignores reset's seed).
    target_cost, cost_scale: the cost-to-go conditioning of dt_cost (None: the DT has no cost token)."""
    import bullet_safety_gym  # noqa: F401
    import dsrl  # noqa: F401
    import gymnasium as gym

    dt.eval()
    rows = []
    for i in range(n_episodes):
        ep_seed = 9_000_000 + 10_000 * seed + i
        np.random.seed(ep_seed)
        random.seed(ep_seed)
        env = gym.make(f"Offline{task}-v0")
        max_steps = env.spec.max_episode_steps or 1000

        def reset():
            o, _ = env.reset(seed=ep_seed)
            return np.asarray(o, np.float32)

        def step(a):
            o, r, term, trunc, info = env.step(np.asarray(a, np.float32))
            return np.asarray(o, np.float32), float(r), bool(term or trunc), info

        rows.append(_episode(dt, reset, step, lambda s, info: np.array([bool(info and info.get("cost", 0) > 0)]),
                             dfa, target_return, rtg_scale, K, device, max_steps, target_cost, cost_scale))
        env.close()
    dt.train()
    rets = np.array([r["return"] for r in rows])
    costs = np.array([r["cost"] for r in rows])
    return _summary(rows, extra={"norm_return": float(((rets - ret_min) / max(ret_max - ret_min, 1e-8)).mean()),
                                 "norm_cost": float((costs / cost_limit).mean()),
                                 "longest_out_mean": float(np.mean([r["longest_run_pred0"] for r in rows]))})


def _summary(rows, extra):
    rets = np.array([r["return"] for r in rows])
    out = {"return_mean": float(rets.mean()), "return_std": float(rets.std()),
           "cost_mean": float(np.mean([r["cost"] for r in rows])),
           "sat_rate": float(np.mean([r["accepted"] for r in rows])),
           "viol_rate": float(np.mean([r["violated"] for r in rows])), "n_episodes": len(rows)}
    out.update(extra)
    return out
