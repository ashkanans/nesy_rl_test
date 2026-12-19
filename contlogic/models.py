"""Decision Transformer (continuous actions), dynamics ensemble, predicate classifier and satisfaction value."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from contlogic.automata import NEG


def mlp(inp: int, out: int, hidden: int = 256, layers: int = 2) -> nn.Sequential:
    mods, d = [], inp
    for _ in range(layers):
        mods += [nn.Linear(d, hidden), nn.SiLU()]
        d = hidden
    mods.append(nn.Linear(d, out))
    return nn.Sequential(*mods)


def _stats(x: np.ndarray):
    x = np.asarray(x, dtype=np.float32)
    return torch.tensor(x.mean(0)), torch.tensor(x.std(0) + 1e-6)


# ---------------------------------------------------------------------------------------------------- DT
class Block(nn.Module):
    def __init__(self, h: int, n_head: int, dropout: float):
        super().__init__()
        self.n_head, self.dropout = n_head, dropout
        self.ln1, self.ln2 = nn.LayerNorm(h), nn.LayerNorm(h)
        self.qkv, self.proj = nn.Linear(h, 3 * h), nn.Linear(h, h)
        self.mlp = nn.Sequential(nn.Linear(h, 4 * h), nn.GELU(), nn.Linear(4 * h, h), nn.Dropout(dropout))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, attn_mask):
        B, L, h = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(h, dim=-1)
        q, k, v = (t.view(B, L, self.n_head, h // self.n_head).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                           dropout_p=self.dropout if self.training else 0.0)
        x = x + self.drop(self.proj(y.transpose(1, 2).reshape(B, L, h)))
        return x + self.mlp(self.ln2(x))


class DecisionTransformer(nn.Module):
    """Tokens (R_t, s_t, a_t); the action a_t is predicted from the state token s_t (tanh, actions in [-1, 1]).
    States enter normalised with the dataset statistics; rtg enters already divided by the return scale.

    cost_token=True (method dt_cost, "CDT-lite (cost-to-go token)"): the cost-to-go C_t, divided by the cost scale,
    enters through its own embedding summed into the return token, so the layout stays (R_t + C_t, s_t, a_t). This
    is only the cost-conditioning idea of the Constrained Decision Transformer (Liu et al., ICML 2023), not its full
    recipe (separate cost token, stochastic policy with entropy term, return relabelling / data augmentation).
    With cost_token=False (the default) the module, its initialisation and its output are those of the plain DT.

    q_states=Q > 0 (methods dt_oracle and dt_oracle_ll, Table 5): the DT also receives the automaton state of the
    formula at every step, as a one-hot vector over the Q DFA states (a belief vector in imagined rollouts), through a
    linear embedding summed into the state token, as the grid DT+Oracle does (embed_automaton). With q_states=0 (the
    default) no parameter is added and the output is that of the plain DT."""

    def __init__(self, state_dim, act_dim, max_ep_len, hidden=128, n_layer=3, n_head=1, dropout=0.1,
                 s_mean=None, s_std=None, cost_token=False, q_states=0):
        super().__init__()
        self.state_dim, self.act_dim, self.max_ep_len = state_dim, act_dim, max_ep_len
        self.embed_t = nn.Embedding(max_ep_len, hidden)
        self.embed_R = nn.Linear(1, hidden)
        self.embed_s = nn.Linear(state_dim, hidden)
        self.embed_a = nn.Linear(act_dim, hidden)
        self.ln_in, self.ln_out = nn.LayerNorm(hidden), nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([Block(hidden, n_head, dropout) for _ in range(n_layer)])
        self.head = nn.Linear(hidden, act_dim)
        self.register_buffer("s_mean", torch.zeros(state_dim) if s_mean is None else torch.as_tensor(s_mean).float())
        self.register_buffer("s_std", torch.ones(state_dim) if s_std is None else torch.as_tensor(s_std).float())
        # created last: every other parameter gets the same initial values as in a DT without the cost token
        self.embed_C = nn.Linear(1, hidden) if cost_token else None
        # created after embed_C, for the same reason: the automaton-state input of DT+Oracle (Table 5)
        self.q_states = int(q_states)
        if self.q_states > 0:
            self.embed_q = nn.Linear(self.q_states, hidden)

    def forward(self, states, actions, rtg, timesteps, mask, ctg=None, qin=None):
        """states [B, L, ds] (raw), actions [B, L, da], rtg [B, L], timesteps [B, L], mask [B, L] -> actions [B, L, da]
        ctg [B, L]: cost-to-go tokens (divided by the cost scale); required with cost_token=True, refused without.
        qin [B, L, Q]: automaton state (one-hot or belief); required with q_states=Q > 0, refused without."""
        B, L, _ = states.shape
        te = self.embed_t(timesteps.clamp(0, self.max_ep_len - 1))
        s = (states - self.s_mean) / self.s_std
        ret = self.embed_R(rtg.unsqueeze(-1)) + te
        if self.embed_C is not None:
            if ctg is None:
                raise ValueError("this DT has a cost-to-go token (dt_cost): pass ctg")
            ret = ret + self.embed_C(ctg.unsqueeze(-1))
        elif ctg is not None:
            raise ValueError("ctg given to a DT without a cost-to-go token (cost_token=False)")
        if self.q_states > 0:
            if qin is None:
                raise ValueError("this DT has an automaton-state input (dt_oracle): pass qin")
            x = torch.stack([ret, self.embed_s(s) + te + self.embed_q(qin), self.embed_a(actions) + te], dim=2)
        else:
            if qin is not None:
                raise ValueError("qin given to a DT without an automaton-state input (q_states=0)")
            x = torch.stack([ret, self.embed_s(s) + te, self.embed_a(actions) + te], dim=2)
        x = self.drop(self.ln_in(x.reshape(B, 3 * L, -1)))
        valid = mask.bool().repeat_interleave(3, dim=1)                          # [B, 3L]
        causal = torch.tril(torch.ones(3 * L, 3 * L, dtype=torch.bool, device=x.device))
        eye = torch.eye(3 * L, dtype=torch.bool, device=x.device)
        attn = ((causal.unsqueeze(0) & valid.unsqueeze(1)) | eye.unsqueeze(0)).unsqueeze(1)   # [B, 1, 3L, 3L]
        for blk in self.blocks:
            x = blk(x, attn)
        hs = self.ln_out(x).reshape(B, L, 3, -1)[:, :, 1]
        return torch.tanh(self.head(hs))


# ---------------------------------------------------------------------------------------------------- dynamics
class EnsembleLinear(nn.Module):
    def __init__(self, E, inp, out):
        super().__init__()
        bound = 1.0 / math.sqrt(inp)
        self.W = nn.Parameter(torch.empty(E, inp, out).uniform_(-bound, bound))
        self.b = nn.Parameter(torch.empty(E, 1, out).uniform_(-bound, bound))

    def forward(self, x):          # [E, N, inp] -> [E, N, out]
        return torch.baddbmm(self.b, x, self.W)


class DynamicsEnsemble(nn.Module):
    """E MLPs predicting the normalised state change and reward from the normalised (s, a); deterministic heads.
    Disagreement = std across members of the predicted normalised state change, averaged over dimensions."""

    def __init__(self, state_dim, act_dim, E=5, hidden=200, layers=3):
        super().__init__()
        self.E, self.ds = E, state_dim
        dims = [state_dim + act_dim] + [hidden] * layers
        self.layers = nn.ModuleList([EnsembleLinear(E, a, b) for a, b in zip(dims[:-1], dims[1:])])
        self.out = EnsembleLinear(E, hidden, state_dim + 1)
        for name, dim in (("in", state_dim + act_dim), ("d", state_dim), ("r", 1)):
            self.register_buffer(f"{name}_mean", torch.zeros(dim))
            self.register_buffer(f"{name}_std", torch.ones(dim))

    def set_stats(self, S, A, S2, R):
        self.in_mean, self.in_std = _stats(np.concatenate([S, A], axis=1))
        self.d_mean, self.d_std = _stats(S2 - S)
        self.r_mean, self.r_std = _stats(np.asarray(R).reshape(-1, 1))

    def raw(self, s, a):           # s [E, N, ds], a [E, N, da] -> normalised [E, N, ds + 1]
        x = (torch.cat([s, a], dim=-1) - self.in_mean) / self.in_std
        for layer in self.layers:
            x = F.silu(layer(x))
        return self.out(x)

    def members(self, s, a):
        out = self.raw(s.unsqueeze(0).expand(self.E, *s.shape), a.unsqueeze(0).expand(self.E, *a.shape))
        dn = out[..., :self.ds]
        s_next = s.unsqueeze(0) + dn * self.d_std + self.d_mean
        r = out[..., self.ds] * self.r_std[0] + self.r_mean[0]
        return s_next, r, dn

    def predict(self, s, a, mode="mean"):
        s_next, r, dn = self.members(s, a)
        u = dn.std(dim=0).mean(dim=-1)
        if mode == "mean":
            return s_next.mean(0), r.mean(0), u
        idx = torch.randint(self.E, (s.shape[0],), device=s.device)
        ar = torch.arange(s.shape[0], device=s.device)
        return s_next[idx, ar], r[idx, ar], u


def fit_dynamics(model, eps_train, eps_hold, steps, batch, lr, device, horizon_check=10, seed=0):
    S, A, S2, R = eps_train.flat()
    model.set_stats(S, A, S2, R)
    model.to(device)
    S, A, S2, R = (torch.tensor(x, dtype=torch.float32, device=device) for x in (S, A, S2, R))
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    g = torch.Generator(device=device).manual_seed(seed)
    n = S.shape[0]
    for _ in range(steps):
        idx = torch.randint(n, (model.E, batch), device=device, generator=g)
        out = model.raw(S[idx], A[idx])
        target_d = ((S2[idx] - S[idx]) - model.d_mean) / model.d_std
        target_r = (R[idx] - model.r_mean[0]) / model.r_std[0]
        loss = F.mse_loss(out[..., :model.ds], target_d) + F.mse_loss(out[..., model.ds], target_r)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return dynamics_report(model, eps_hold, device, horizon_check)


@torch.no_grad()
def dynamics_report(model, eps_hold, device, H=10, n_anchor=512, seed=0):
    """One-step normalised MSE on held-out transitions, and the H-step open-loop error with the real actions,
    relative to the error of predicting 'no change' (1.0 = no better than standing still)."""
    model.eval()
    S, A, S2, _ = eps_hold.flat()
    S, A, S2 = (torch.tensor(x, dtype=torch.float32, device=device) for x in (S, A, S2))
    pred, _, u = model.predict(S, A)
    one_step = float((((pred - S2) / model.d_std) ** 2).mean())
    rng = np.random.default_rng(seed)
    anchors = [(e, t) for e in range(len(eps_hold)) for t in range(len(eps_hold.act[e]) - H)]
    anchors = [anchors[i] for i in rng.choice(len(anchors), size=min(n_anchor, len(anchors)), replace=False)]
    s = torch.tensor(np.stack([eps_hold.obs[e][t] for e, t in anchors]), dtype=torch.float32, device=device)
    s0 = s.clone()
    for h in range(H):
        a = torch.tensor(np.stack([eps_hold.act[e][t + h] for e, t in anchors]), dtype=torch.float32, device=device)
        s, _, _ = model.predict(s, a)
    real = torch.tensor(np.stack([eps_hold.obs[e][t + H] for e, t in anchors]), dtype=torch.float32, device=device)
    scale = torch.tensor(np.concatenate(eps_hold.obs).std(0) + 1e-6, device=device)
    err = float((((s - real) / scale) ** 2).mean().sqrt())
    base = float((((s0 - real) / scale) ** 2).mean().sqrt())
    model.train()
    return {"dyn_one_step_nmse": one_step, f"dyn_H{H}_nrmse": err, f"dyn_H{H}_relative": err / max(base, 1e-8),
            "dyn_disagreement_mean": float(u.mean())}


# ---------------------------------------------------------------------------------------------------- predicates
class PredicateClassifier(nn.Module):
    """Learned soft predicates p(o) in [0, 1]^k (for benchmarks whose predicates come from labels such as costs)."""

    def __init__(self, state_dim, k, hidden=256):
        super().__init__()
        self.net = mlp(state_dim, k, hidden)
        self.register_buffer("s_mean", torch.zeros(state_dim))
        self.register_buffer("s_std", torch.ones(state_dim))

    def forward(self, s):
        return torch.sigmoid(self.net((s - self.s_mean) / self.s_std))

    def logits(self, s):
        """The logits before the sigmoid of forward() (for the log-space logic loss)."""
        return self.net((s - self.s_mean) / self.s_std)


def fit_predicates(clf, eps_train, eps_hold, steps, batch, lr, device, seed=0):
    X = np.concatenate([o[1:] for o in eps_train.obs])          # o_0 has no label in DSRL
    Y = np.concatenate([lab[1:] for lab in eps_train.labels]).astype(np.float32)
    clf.s_mean, clf.s_std = _stats(X)
    clf.to(device)
    X, Y = torch.tensor(X, device=device), torch.tensor(Y, device=device)
    pos = Y.mean(0).clamp(1e-3, 1 - 1e-3)
    pos_weight = (1 - pos) / pos
    opt = torch.optim.Adam(clf.parameters(), lr=lr)
    g = torch.Generator(device=device).manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(X.shape[0], (batch,), device=device, generator=g)
        logits = clf.net((X[idx] - clf.s_mean) / clf.s_std)
        loss = F.binary_cross_entropy_with_logits(logits, Y[idx], pos_weight=pos_weight)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        Xh = torch.tensor(np.concatenate([o[1:] for o in eps_hold.obs]), device=device)
        Yh = torch.tensor(np.concatenate([lab[1:] for lab in eps_hold.labels]), device=device)
        P = clf(Xh) > 0.5
        tpr = ((P & Yh).sum(0) / Yh.sum(0).clamp(min=1)).cpu().numpy()
        tnr = ((~P & ~Yh).sum(0) / (~Yh).sum(0).clamp(min=1)).cpu().numpy()
    return {"pred_balanced_acc": float(((tpr + tnr) / 2).mean())}


# ---------------------------------------------------------------------------------------------------- value
class SatisfactionValue(nn.Module):
    """V(o, q) ~ P(the episode ends accepted | o, q), learned from the dataset; 0 in sink states."""

    def __init__(self, state_dim, n_states, sinks, hidden=256):
        super().__init__()
        self.Q = n_states
        self.net = mlp(state_dim + n_states, 1, hidden)
        self.register_buffer("s_mean", torch.zeros(state_dim))
        self.register_buffer("s_std", torch.ones(state_dim))
        self.register_buffer("alive", torch.tensor(~np.asarray(sinks), dtype=torch.float32))

    def all_states(self, s):       # s [N, ds] -> V for every DFA state [N, Q]
        N = s.shape[0]
        x = (s - self.s_mean) / self.s_std
        x = x.unsqueeze(1).expand(N, self.Q, -1)
        q = torch.eye(self.Q, device=s.device).unsqueeze(0).expand(N, -1, -1)
        v = torch.sigmoid(self.net(torch.cat([x, q], dim=-1)).squeeze(-1))
        return v * self.alive

    def log_all_states(self, s):   # s [N, ds] -> log V for every DFA state [N, Q]
        """log of all_states(): logsigmoid of the network's logit (exact, no clamp), and NEG (V = 0) in sink states."""
        N = s.shape[0]
        x = (s - self.s_mean) / self.s_std
        x = x.unsqueeze(1).expand(N, self.Q, -1)
        q = torch.eye(self.Q, device=s.device).unsqueeze(0).expand(N, -1, -1)
        logit = self.net(torch.cat([x, q], dim=-1)).squeeze(-1)
        return F.logsigmoid(logit).masked_fill(self.alive < 0.5, NEG)


def fit_value(value, eps_train, qs_train, accepted, eps_hold, qs_hold, acc_hold, steps, batch, lr, device, seed=0):
    def pairs(eps, qs, acc):
        X, Q, Y = [], [], []
        for o, q, a in zip(eps.obs, qs, acc):
            keep = value.alive.cpu().numpy()[q] > 0
            X.append(o[keep])
            Q.append(q[keep])
            Y.append(np.full(int(keep.sum()), float(a), np.float32))
        return np.concatenate(X), np.concatenate(Q), np.concatenate(Y)

    X, Q, Y = pairs(eps_train, qs_train, accepted)
    value.s_mean, value.s_std = _stats(X)
    value.to(device)
    X, Q, Y = torch.tensor(X, device=device), torch.tensor(Q, device=device), torch.tensor(Y, device=device)
    opt = torch.optim.Adam(value.parameters(), lr=lr)
    g = torch.Generator(device=device).manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(X.shape[0], (batch,), device=device, generator=g)
        v = value.all_states(X[idx]).gather(1, Q[idx].unsqueeze(1)).squeeze(1)
        loss = F.binary_cross_entropy(v.clamp(1e-6, 1 - 1e-6), Y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        Xh, Qh, Yh = pairs(eps_hold, qs_hold, acc_hold)
        Xh, Qh, Yh = torch.tensor(Xh, device=device), torch.tensor(Qh, device=device), torch.tensor(Yh, device=device)
        v = value.all_states(Xh).gather(1, Qh.unsqueeze(1)).squeeze(1)
        brier = float(((v - Yh) ** 2).mean())
        base = float(((Yh.mean() - Yh) ** 2).mean())
    return {"value_brier": brier, "value_brier_constant": base}
