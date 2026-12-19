"""Table-5 data: a loader for every DSRL dataset, label traces, DFA-state sequences, and the oracle window sampler.

load_task reads the DSRL HDF5 file directly (h5py; no simulator is needed to load the data) and splits it into episodes
exactly as data.dsrl_episodes does: episodes end at terminals | timeouts, o_0..o_T = observations[s..e] plus
next_observations[e], actions clipped to [-1, 1]. It also keeps the per-step terminal flag (MetaDrive's crash and
arrival propositions need it). On the Bullet datasets it gives the same arrays as dsrl_episodes (tests.py checks it).

The file is found as DSRL_DATASET_DIR/<basename of DSRL's URL> (DSRL's own naming), else by searching the folder tree.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch

from contlogic.automata import DFA
from contlogic.data import Episodes, WindowSampler
from contlogic.t5_specs import FAMILY_OF


def dataset_path(task: str, root=None) -> Path:
    import dsrl.infos as infos   # pure data, no env import

    root = Path(root or os.environ.get("DSRL_DATASET_DIR", "/data/dsrl"))
    name = os.path.basename(infos.DATASET_URLS[task])
    p = root / name
    if p.exists():
        return p
    found = sorted(root.rglob(name))
    if found:
        return found[0]
    raise FileNotFoundError(f"dataset {name} of {task} not found under {root}")


def load_task(task: str, root=None) -> dict:
    """{"obs": [T+1, ds] float32 per episode, "act", "rew", "cost", "term" [T] per episode}."""
    import h5py

    if task not in FAMILY_OF:
        raise KeyError(f"unknown dataset {task!r}")
    with h5py.File(dataset_path(task, root), "r") as f:
        O = f["observations"][:].astype(np.float32)
        O2 = f["next_observations"][:].astype(np.float32)
        A = f["actions"][:].astype(np.float32)
        R = np.asarray(f["rewards"][:]).reshape(len(O)).astype(np.float32)
        C = np.asarray(f["costs"][:]).reshape(len(O)).astype(np.float32)
        term = np.asarray(f["terminals"][:]).reshape(len(O)).astype(bool)
        tout = np.asarray(f["timeouts"][:]).reshape(len(O)).astype(bool)
    ends = np.where(term | tout)[0]
    starts = np.concatenate([[0], ends[:-1] + 1])
    out = {"obs": [], "act": [], "rew": [], "cost": [], "term": []}
    for s, e in zip(starts, ends):
        out["obs"].append(np.concatenate([O[s:e + 1], O2[e][None]]))
        out["act"].append(np.clip(A[s:e + 1], -1.0, 1.0))
        out["rew"].append(R[s:e + 1])
        out["cost"].append(C[s:e + 1])
        out["term"].append(term[s:e + 1])
    return out


def to_episodes(d: dict, letters=None) -> Episodes:
    """The package's Episodes container (labels: the letters with a leading all-False row for o_0, [T+1, k])."""
    labels = []
    for i, o in enumerate(d["obs"]):
        k = 0 if letters is None else letters[i].shape[1]
        lab = np.zeros((len(o), k), dtype=bool)
        if letters is not None:
            lab[1:] = letters[i]
        labels.append(lab)
    return Episodes(list(d["obs"]), list(d["act"]), list(d["rew"]), labels, list(d["cost"]), ["dsrl"] * len(d["obs"]))


def without_first_step(eps: Episodes) -> Episodes:
    """The same episodes minus their first transition (o_0 -> o_1): for the dynamics model of the Table-5 pipeline,
    which must not learn the stale-o_0 teleport (in 6 of the 8 Bullet datasets o_0 is 0.5 m or more from o_1 in
    50-95% of episodes)."""
    keep = [i for i, a in enumerate(eps.act) if len(a) >= 2]
    return Episodes([eps.obs[i][1:] for i in keep], [eps.act[i][1:] for i in keep], [eps.rew[i][1:] for i in keep],
                    [eps.labels[i][1:] for i in keep], None if eps.cost is None else [eps.cost[i][1:] for i in keep],
                    [eps.kinds[i] for i in keep] if eps.kinds else [])


def dfa_states(dfa: DFA, letters: np.ndarray) -> np.ndarray:
    """DFA state the DT sees with each observation: q_in [T+1] for letters [T, k] (q_in[0] = q0; q_in[t] = the state
    after letters 1..t)."""
    q = np.empty(len(letters) + 1, dtype=np.int64)
    q[0] = dfa.init
    if len(letters):
        q[1:] = dfa.run(letters)
    return q


def run_many(dfa: DFA, traces) -> tuple[np.ndarray, np.ndarray]:
    """accepted, violated (a sink reached) for a list of letter traces [T_i, k] (vectorised over traces)."""
    n = len(traces)
    if n == 0:
        return np.zeros(0, bool), np.zeros(0, bool)
    L = np.array([len(x) for x in traces])
    Tm = int(L.max()) if n else 0
    letters = np.zeros((n, max(Tm, 1)), np.int64)
    for e, lab in enumerate(traces):
        if len(lab):
            letters[e, :len(lab)] = dfa.encode(lab)
    q = np.full(n, dfa.init, np.int64)
    hit = np.zeros(n, bool) | bool(dfa.sinks[dfa.init])
    for t in range(Tm):
        live = t < L
        q = np.where(live, dfa.delta[q, letters[:, t]], q)
        hit |= dfa.sinks[q]
    return dfa.accepting[q], hit


class OracleWindowSampler(WindowSampler):
    """WindowSampler (same rng use, same windows) that also returns the automaton-state sequence of the window:
    "qin" [B, K, Q] one-hot (padding 0), "q" the anchor's state q_in[t], and "t_anchor" the anchor's step t.
    q_in per episode has length T+1 (dfa_states). With Q = 0 it returns no "qin" (plain DT, formula-free)."""

    def __init__(self, eps, q_in, K, rtg_scale, max_ep_len, n_states: int):
        super().__init__(eps, q_in, K, rtg_scale, max_ep_len)
        self.n_states = int(n_states)

    def sample(self, B, rng, device):
        K, ds, da = self.K, self.eps.state_dim, self.eps.act_dim
        S = np.zeros((B, K, ds), np.float32)
        A = np.zeros((B, K, da), np.float32)
        R = np.zeros((B, K), np.float32)
        TS = np.zeros((B, K), np.int64)
        M = np.zeros((B, K), np.float32)
        Q = np.zeros(B, np.int64)
        G = np.zeros(B, np.float32)
        QS = np.zeros((B, K), np.int64)
        TA = np.zeros(B, np.int64)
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
            QS[i, K - n:] = self.qs[e][lo:t + 1]
            TA[i] = t
        to = lambda x: torch.from_numpy(x).to(device)  # noqa: E731
        out = {"states": to(S), "actions": to(A), "rtg": to(R), "timesteps": to(TS), "mask": to(M), "q": to(Q),
               "ep_return": to(G), "t_anchor": to(TA)}
        if self.n_states > 0:
            oh = torch.nn.functional.one_hot(to(QS), self.n_states).float() * to(M).unsqueeze(-1)
            out["qin"] = oh
        return out
