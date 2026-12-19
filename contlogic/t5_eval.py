"""Table-5 evaluation: roll a DT out in the real simulator, record every test episode's proposition trace, and score
any number of formulas on the same rollouts.

Per episode (fixed seeds 9_000_000 + 10_000 * seed + i, a new env per episode after seeding numpy and random, as
evaluate.evaluate_dsrl) the recorder keeps, for every step t: the letter of the transition (hard labels of every
proposition of the family, from o_{t+1} and the step's env cost / reward / termination), the reward and the cost.
That is all the scoring needs: the SR of a formula is the share of episodes whose letter trace its DFA accepts
(trace convention "drop", t5_specs.py), the return and cost are summed from the record. So a formula-free DT is rolled
out once and every formula of its dataset is scored on the same episodes. DT+Oracle runs the formula's DFA online on
the same letters and feeds its state to the DT.
"""
from __future__ import annotations

import random

import numpy as np
import torch

from contlogic.t5_data import run_many
from contlogic.t5_specs import FAMILY_OF, env_id, step_labels


class _Env:
    """reset(seed) -> obs; step(a) -> (obs, reward, terminated, truncated, info), for gymnasium and old-gym envs."""

    def __init__(self, env, old_api):
        self.env, self.old = env, old_api

    def reset(self, seed):
        out = self.env.reset(seed=seed) if not self.old else self._old_reset(seed)
        o = out[0] if isinstance(out, tuple) else out
        return np.asarray(o, np.float32)

    def _old_reset(self, seed):
        # MetaDrive (DSRL, old gym): the seed selects the MAP (easy 0, medium 100, hard 200, one map each), so
        # reset(seed=s) raises KeyError on medium and hard; a plain reset() builds the dataset's map. The episode's
        # randomness comes from numpy / random, seeded by rollout() before the env is made.
        return self.env.reset()

    def step(self, a):
        out = self.env.step(np.asarray(a, np.float32))
        if len(out) == 5:
            o, r, term, trunc, info = out
        else:
            o, r, done, info = out
            trunc = bool(info.get("TimeLimit.truncated", False)) if isinstance(info, dict) else False
            term = bool(done) and not trunc
        return np.asarray(o, np.float32), float(r), bool(term), bool(trunc), (info or {})

    @property
    def max_steps(self):
        spec = getattr(self.env, "spec", None)
        return getattr(spec, "max_episode_steps", None) or 1000

    def close(self):
        self.env.close()


def make_env(task: str) -> _Env:
    fam = FAMILY_OF[task]
    if fam.startswith("bullet"):
        import bullet_safety_gym  # noqa: F401
        import dsrl  # noqa: F401
        import gymnasium as gym
        return _Env(gym.make(env_id(task)), old_api=False)
    if fam == "metadrive":
        import dsrl.offline_metadrive  # noqa: F401
        import gym
        return _Env(gym.make(env_id(task)), old_api=True)
    import dsrl  # noqa: F401
    import gymnasium as gym
    import safety_gymnasium  # noqa: F401
    return _Env(gym.make(env_id(task)), old_api=False)


@torch.no_grad()
def _act(dt, states, actions, rtgs, ts, qins, K, device):
    S = torch.tensor(np.asarray(states[-K:]), dtype=torch.float32, device=device).unsqueeze(0)
    L = S.shape[1]
    past = np.asarray(actions[-(L - 1):]) if L > 1 else np.zeros((0, dt.act_dim), np.float32)
    A = np.concatenate([past.reshape(-1, dt.act_dim), np.zeros((1, dt.act_dim), np.float32)])
    A = torch.tensor(A, dtype=torch.float32, device=device).unsqueeze(0)
    R = torch.tensor(np.asarray(rtgs[-K:]), dtype=torch.float32, device=device).unsqueeze(0)
    T = torch.tensor(np.asarray(ts[-K:]), dtype=torch.long, device=device).unsqueeze(0)
    M = torch.ones(1, L, device=device)
    if qins is None:
        return dt(S, A, R, T, M)[0, -1].cpu().numpy()
    Q = torch.nn.functional.one_hot(torch.tensor(qins[-K:], device=device), dt.q_states).float().unsqueeze(0)
    return dt(S, A, R, T, M, qin=Q)[0, -1].cpu().numpy()


def rollout(dt, task, props, names, n_episodes, seed, target_return, rtg_scale, K, device, oracle=None,
            env_factory=make_env):
    """oracle = (dfa, column indices of its predicates in names): the DT gets the DFA state, advanced online with
    the hard letters. Returns the record: letters [n, Tmax, k] bool, lengths, per-step reward and cost, and per
    episode return, cost, length."""
    dt.eval()
    recs = []
    for i in range(n_episodes):
        ep_seed = 9_000_000 + 10_000 * seed + i
        np.random.seed(ep_seed)
        random.seed(ep_seed)
        env = env_factory(task)
        s = env.reset(ep_seed)
        states, actions, rtgs, ts = [s], [], [target_return / rtg_scale], [0]
        qins = None
        if oracle is not None:
            dfa, cols = oracle
            q = int(dfa.init)
            qins = [q]
        letters, rews, costs = [], [], []
        for t in range(env.max_steps):
            a = _act(dt, states, actions, rtgs, ts, qins, K, device)
            s, r, term, trunc, info = env.step(a)
            c = float(info.get("cost", 0.0)) if isinstance(info, dict) else 0.0
            lab = step_labels(props, names, s[None], [c], [r], [term])[0]
            letters.append(lab)
            rews.append(r)
            costs.append(c)
            if oracle is not None:
                q = int(dfa.delta[q, int(dfa.encode(lab[cols][None])[0])])
                qins.append(q)
            actions.append(a)
            states.append(s)
            rtgs.append(rtgs[-1] - r / rtg_scale)
            ts.append(min(t + 1, dt.max_ep_len - 1))
            if term or trunc:
                break
        env.close()
        recs.append((np.asarray(letters, bool).reshape(-1, len(names)), np.asarray(rews, np.float32),
                     np.asarray(costs, np.float32)))
    dt.train()
    n = len(recs)
    Tm = max(len(r[1]) for r in recs)
    L = np.zeros((n, Tm, len(names)), bool)
    RW = np.zeros((n, Tm), np.float32)
    CS = np.zeros((n, Tm), np.float32)
    lengths = np.zeros(n, np.int64)
    for e, (lab, rw, cs) in enumerate(recs):
        lengths[e] = len(rw)
        L[e, :len(rw)] = lab
        RW[e, :len(rw)] = rw
        CS[e, :len(rw)] = cs
    return {"letters": L, "lengths": lengths, "rew": RW, "cost": CS, "names": np.array(names),
            "ep_return": RW.sum(1), "ep_cost": CS.sum(1)}


def traces_of(record, cols):
    return [record["letters"][e, :record["lengths"][e]][:, cols] for e in range(len(record["lengths"]))]


def score(record, dfa, cols, ret_min, ret_max, cost_limit=10.0) -> dict:
    """The metrics of one formula on a rollout record."""
    acc, viol = run_many(dfa, traces_of(record, cols))
    rets, costs = record["ep_return"].astype(np.float64), record["ep_cost"].astype(np.float64)
    return {"return_mean": float(rets.mean()), "return_std": float(rets.std()), "cost_mean": float(costs.mean()),
            "norm_return": float(((rets - ret_min) / max(ret_max - ret_min, 1e-8)).mean()),
            "norm_cost": float((costs / cost_limit).mean()), "sr": float(acc.mean()), "viol_rate": float(viol.mean()),
            "n_episodes": int(len(rets)), "len_mean": float(record["lengths"].mean())}
