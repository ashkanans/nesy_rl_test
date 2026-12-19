"""Offline episodes (PointNav generator, DSRL loader), DFA annotation, and the DT window sampler."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from contlogic import pointnav as pn


@dataclass
class Episodes:
    obs: list            # [T+1, ds]: o_0 ... o_T
    act: list            # [T, da]
    rew: list            # [T]
    labels: list         # [T+1, k] bool: predicate truth of o_0 ... o_T
    cost: list | None = None   # [T] (DSRL)
    kinds: list = field(default_factory=list)  # behaviour name per episode (PointNav)

    def __len__(self):
        return len(self.obs)

    @property
    def state_dim(self):
        return self.obs[0].shape[1]

    @property
    def act_dim(self):
        return self.act[0].shape[1]

    def returns(self) -> np.ndarray:
        return np.array([float(r.sum()) for r in self.rew])

    def subset(self, idx) -> "Episodes":
        idx = list(idx)
        pick = lambda xs: [xs[i] for i in idx] if xs else xs  # noqa: E731
        return Episodes(pick(self.obs), pick(self.act), pick(self.rew), pick(self.labels),
                        pick(self.cost) if self.cost is not None else None, pick(self.kinds))

    def flat(self):
        """Transitions (s, a, s', r) of all episodes."""
        S = np.concatenate([o[:-1] for o in self.obs])
        S2 = np.concatenate([o[1:] for o in self.obs])
        A = np.concatenate(self.act)
        R = np.concatenate(self.rew)
        return S, A, S2, R


def pointnav_episodes(n: int, mix: str, seed: int) -> Episodes:
    rng = np.random.default_rng(seed)
    weights = pn.parse_mix(mix)
    names, probs = list(weights), np.array(list(weights.values()))
    eps = Episodes([], [], [], [], None, [])
    for _ in range(n):
        kind = names[rng.choice(len(names), p=probs)]
        o, a, r = pn.scripted_episode(rng, pn.BEHAVIOURS[kind](rng))
        eps.obs.append(o)
        eps.act.append(a)
        eps.rew.append(r)
        eps.labels.append(pn.labels(o))
        eps.kinds.append(kind)
    return eps


def dsrl_episodes(task: str) -> Episodes:
    """DSRL dataset Offline<task>-v0 split into episodes; predicate 'out' = the step's cost is positive."""
    import bullet_safety_gym  # noqa: F401
    import dsrl  # noqa: F401
    import gymnasium as gym

    env = gym.make(f"Offline{task}-v0")
    d = env.get_dataset()
    env.close()
    ends = np.where(d["terminals"] | d["timeouts"])[0]
    starts = np.concatenate([[0], ends[:-1] + 1])
    eps = Episodes([], [], [], [], [], [])
    for s, e in zip(starts, ends):
        obs = np.concatenate([d["observations"][s:e + 1], d["next_observations"][e][None]]).astype(np.float32)
        cost = d["costs"][s:e + 1].astype(np.float32)
        lab = np.zeros((len(obs), 1), dtype=bool)   # o_0 has no cost label: taken as inside
        lab[1:, 0] = cost > 0
        eps.obs.append(obs)
        # the env clips actions to [-1, 1]; the datasets store unclipped ones
        eps.act.append(np.clip(d["actions"][s:e + 1], -1.0, 1.0).astype(np.float32))
        eps.rew.append(d["rewards"][s:e + 1].astype(np.float32))
        eps.labels.append(lab)
        eps.cost.append(cost)
        eps.kinds.append("dsrl")
    return eps


def step_costs(eps: Episodes) -> list:
    """Per-step cost c_t of step t (o_t -> o_{t+1}) for dt_cost (CDT-lite): the event the safety spec forbids.
    DSRL: the env cost signal stored with the data (the one that defines 'out'). PointNav (no stored cost): 1 if
    o_{t+1} is inside H, the same cost evaluate_pointnav counts."""
    if eps.cost is not None:
        return [np.asarray(c, np.float32) for c in eps.cost]
    h = pn.PREDS.index("H")
    return [lab[1:, h].astype(np.float32) for lab in eps.labels]


def annotate(eps: Episodes, dfa):
    """DFA state after each label (q_t for o_t), and per episode: accepted, violated (a sink was reached)."""
    qs = [dfa.run(lab) for lab in eps.labels]
    accepted = np.array([bool(dfa.accepting[q[-1]]) for q in qs])
    violated = np.array([bool(dfa.sinks[q].any()) for q in qs])
    return qs, accepted, violated


def drop_satisfying(eps: Episodes, dfa) -> tuple[Episodes, int]:
    """The episodes that do NOT satisfy the spec (in their original order), and how many were removed: the "no
    compliant demonstration" variant of a dataset. For never(out) on DSRL these are the episodes with a positive
    cost."""
    _, accepted, _ = annotate(eps, dfa)
    keep = np.where(~accepted)[0]
    if len(keep) == 0:
        raise SystemExit("--drop_satisfying: every episode satisfies the spec, nothing would be left")
    return eps.subset(keep), int(accepted.sum())


def relabel_rewards(eps: Episodes, qs, dfa, penalty: float, bonus: float) -> Episodes:
    """Relabelling baseline: -penalty on the step that enters a sink, +bonus on the last step of an accepted episode."""
    rew = []
    for r, q in zip(eps.rew, qs):
        r = r.copy()
        sink = dfa.sinks[q]               # q[t] is the state after o_t; step t leads to o_{t+1}
        first = np.where(sink)[0]
        if len(first) and first[0] >= 1:
            r[first[0] - 1] -= penalty
        if dfa.accepting[q[-1]]:
            r[-1] += bonus
        rew.append(r)
    return Episodes(eps.obs, eps.act, rew, eps.labels, eps.cost, eps.kinds)


class WindowSampler:
    """DT training windows of K steps ending at a random step t (left-padded), with the DFA state of o_t and the
    return of the window's episode ("ep_return", divided by rtg_scale like the rtg tokens).

    With costs (per-step costs [T] per episode, dt_cost only) the batch also has "ctg": the cost-to-go
    C_t = sum_{i>=t} c_i divided by cost_scale (padding 0). Without them the batch and the use of rng are unchanged."""

    def __init__(self, eps: Episodes, qs, K: int, rtg_scale: float, max_ep_len: int, costs=None,
                 cost_scale: float = 1.0):
        self.eps, self.qs, self.K = eps, qs, K
        self.rtg_scale, self.max_ep_len = float(rtg_scale), int(max_ep_len)
        self.rtg = [np.cumsum(r[::-1])[::-1].astype(np.float32) for r in eps.rew]
        self.ep_return = np.array([float(r.sum()) for r in eps.rew], dtype=np.float32)
        self.items = np.array([(e, t) for e in range(len(eps)) for t in range(len(eps.act[e]))], dtype=np.int64)
        self.cost_scale = float(cost_scale)
        self.ctg = None if costs is None else [np.cumsum(np.asarray(c)[::-1])[::-1].astype(np.float32) for c in costs]

    def sample(self, B: int, rng: np.random.Generator, device) -> dict:
        K, ds, da = self.K, self.eps.state_dim, self.eps.act_dim
        S = np.zeros((B, K, ds), np.float32)
        A = np.zeros((B, K, da), np.float32)
        R = np.zeros((B, K), np.float32)
        TS = np.zeros((B, K), np.int64)
        M = np.zeros((B, K), np.float32)
        Q = np.zeros(B, np.int64)
        G = np.zeros(B, np.float32)
        C = None if self.ctg is None else np.zeros((B, K), np.float32)
        for i, (e, t) in enumerate(self.items[rng.integers(len(self.items), size=B)]):
            lo = max(0, t - K + 1)
            n = t - lo + 1
            S[i, K - n:] = self.eps.obs[e][lo:t + 1]
            A[i, K - n:] = self.eps.act[e][lo:t + 1]
            R[i, K - n:] = self.rtg[e][lo:t + 1] / self.rtg_scale
            TS[i, K - n:] = np.minimum(np.arange(lo, t + 1), self.max_ep_len - 1)
            M[i, K - n:] = 1.0
            Q[i] = self.qs[e][t]
            G[i] = self.ep_return[e] / self.rtg_scale
            if C is not None:
                C[i, K - n:] = self.ctg[e][lo:t + 1] / self.cost_scale
        to = lambda x: torch.from_numpy(x).to(device)  # noqa: E731
        out = {"states": to(S), "actions": to(A), "rtg": to(R), "timesteps": to(TS), "mask": to(M), "q": to(Q),
               "ep_return": to(G)}
        if C is not None:
            out["ctg"] = to(C)
        return out
