"""Table-5 logic loss (DT+Oracle+LL) and the gradient-balanced convex weighting that makes alpha a real weight.

OracleLogicLoss is the imagined-rollout loss of logic_loss.ImaginedLogicLoss (log space, H steps through a learned
dynamics ensemble, soft DFA over predicate logits), with four changes for the oracle DT:
  1. The DT also receives the automaton state: in the real part of the window the one-hot of the true DFA state, in
     the imagined part the soft DFA belief b_h = exp(log b_h) (it sums to 1), so the closed-loop rollout runs the DT
     exactly as it is run at test time, with its automaton input.
  2. The soft DFA step is computed sparsely (sparse_log_step): exact, O(N Q 2^k) instead of the dense O(N Q^2 2^k),
     because counters make DFAs of 100-600 states (dwell(Lh,180): 362; recover(!goal,300) & never(haz): 604).
  3. Targets:
       potential  log p = logsumexp_q [log b_H(q) + log Phi(q)], Phi(q) = gamma^d(q), d(q) = fewest letters from q to
                  an accepting state, Phi = 0 in sinks (automata.potential_log). Automaton-only (nothing learned from
                  the data, so it also works for formulas no demonstration satisfies). For pure safety formulas
                  (every non-sink state accepting) it is the 'safe' target. The continuous analogue of the grid
                  loss's automaton potential.
       safe       log P(no sink within H)       value   log sum_q b_H(q) V(o_H, q) (learned from the data)
  4. Anchors whose window ends at t = 0 are not used: o_0 is stale in 6 of the 8 Bullet datasets (t5_specs.py).
Windows whose true DFA state is already a sink are skipped, as in the original loss (no continuation can satisfy the
formula; -log P(trace |= phi) is constant there).

Why alpha was inert, and the fix (GradBalancer). The paper's loss is L = alpha L_phi + (1 - alpha) L_D. In rounds 5-6
L_phi (-log p, 15-110) dwarfed L_D (action MSE, about 0.09); after clip_grad_norm_(0.25) every logic step was a
fixed-size step along grad L_phi whatever alpha was, and the other 3 of 4 steps were pure imitation. Any fixed
rescaling of L_phi (by H, by a constant) is right for one formula and wrong for the next, because -log p varies by
orders of magnitude across formulas, data and training. GradBalancer expresses L_phi in the units of L_D: with
running (bias-corrected EMA) norms n_D, n_phi of the two gradients,
    g = (1 - alpha) grad L_D + alpha (n_D / n_phi) grad L_phi,
which is the gradient of (1 - alpha) L_D + alpha c L_phi with c = n_D / n_phi a detached constant, i.e. the paper's
convex weighting of two losses of equal typical gradient size. alpha is then the share of the update direction that
comes from the logic term (alpha = 0: the plain imitation gradient exactly; alpha = 1: the logic gradient only), and
the clip (unchanged, 0.25) only bounds the step size. With the logic loss on every step (logic_every 1) no step is
pure imitation unless alpha = 0. A running norm (not the current batch's) keeps a vanishing logic gradient (an
already satisfied batch) small instead of blowing it up to full weight.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from contlogic.automata import NEG, potential_log


def sparse_log_step(log_b: torch.Tensor, lpv: torch.Tensor, dest: torch.Tensor) -> torch.Tensor:
    """log b'(r) = logsumexp over (q, v) with delta(q, v) = r of [log b(q) + log P(v)], exactly as
    SoftDFA.log_step, without the dense [N, Q*V, Q] tensor. log_b [N, Q], lpv [N, V], dest [Q*V] (delta flattened,
    index q*V + v). A per-target max (detached; it only stabilises) keeps every state's log mass exact even when it is
    far below the largest one, which a global max would underflow."""
    N, Q = log_b.shape
    x = (log_b.unsqueeze(2) + lpv.unsqueeze(1)).reshape(N, -1)                       # [N, Q*V]
    idx = dest.unsqueeze(0).expand(N, -1)
    m = torch.full((N, Q), NEG, dtype=x.dtype, device=x.device)
    m = m.scatter_reduce(1, idx, x.detach(), reduce="amax", include_self=True)
    y = torch.exp(x - m.gather(1, idx))
    s = torch.zeros((N, Q), dtype=x.dtype, device=x.device).scatter_add(1, idx, y)
    # s >= 1 for every state with an incoming transition (its max term is exp(0)); s = 0 only for states nothing
    # enters, where m stays NEG: log(1) + NEG = NEG, and the where() keeps log's gradient finite
    return torch.log(torch.where(s > 0, s, torch.ones_like(s))) + m


def log_valuation(logits: torch.Tensor, bits: torch.Tensor) -> torch.Tensor:
    """Predicate logits [N, k] -> log probability of each truth assignment [N, 2^k] (independent predicates)."""
    ls = torch.nn.functional.logsigmoid
    return ls(logits) @ bits.t() + ls(-logits) @ (1.0 - bits).t()


class OracleLogicLoss:
    def __init__(self, dfa, predicate_logits, dynamics, horizon, target="potential", value=None, gamma=0.9,
                 rtg_scale=1.0, max_ep_len=1000, imag_rtg="model", oracle=True, min_anchor_t=1, uncert_coef=0.0):
        if target not in ("potential", "safe", "value"):
            raise ValueError("target must be potential, safe or value")
        if target == "safe" and not dfa.sinks.any():
            raise ValueError(f"spec {dfa.name!r} has no sink: target 'safe' would be constant; use potential")
        if target == "value" and value is None:
            raise ValueError("target 'value' needs a SatisfactionValue")
        if not 0.0 < gamma <= 1.0:
            raise ValueError("gamma must be in (0, 1]")
        self.dfa, self.H, self.target, self.value = dfa, int(horizon), target, value
        self.predicate_logits, self.dynamics = predicate_logits, dynamics
        self.rtg_scale, self.max_ep_len, self.imag_rtg = float(rtg_scale), int(max_ep_len), imag_rtg
        self.oracle, self.min_anchor_t, self.uncert_coef = bool(oracle), int(min_anchor_t), float(uncert_coef)
        Q, V = dfa.Q, dfa.V
        self.dest = torch.tensor(np.asarray(dfa.delta).reshape(-1), dtype=torch.long)            # [Q*V]
        self.bits = torch.tensor([[float((v >> i) & 1) for i in range(dfa.k)] for v in range(V)])
        self.sink = torch.tensor(dfa.sinks, dtype=torch.float32)
        self.log_phi = torch.tensor(potential_log(dfa, gamma), dtype=torch.float32).clamp(min=NEG)
        self.Q = Q

    def to(self, device):
        for k in ("dest", "bits", "sink", "log_phi"):
            setattr(self, k, getattr(self, k).to(device))
        return self

    def log_onehot(self, q):
        oh = torch.nn.functional.one_hot(q.long(), self.Q).float()
        return torch.full_like(oh, NEG).masked_fill(oh > 0.5, 0.0)

    def _log_p(self, log_b, s):
        if self.target == "potential":
            return torch.logsumexp(log_b + self.log_phi, dim=-1)
        if self.target == "safe":
            return torch.logsumexp(log_b.masked_fill(self.sink > 0.5, NEG), dim=-1)
        return torch.logsumexp(log_b + self.value.log_all_states(s), dim=-1)

    def __call__(self, dt, batch, a_anchor):
        q_real = batch["q"]
        live = self.sink[q_real] < 0.5
        use = live & (batch["t_anchor"] >= self.min_anchor_t)
        stats = {"logic_live_frac": float(live.float().mean()), "logic_used_frac": float(use.float().mean())}
        if not bool(use.any()):
            return a_anchor.sum() * 0.0, stats
        idx = use.nonzero(as_tuple=True)[0]
        S, R, TS, M = batch["states"][idx], batch["rtg"][idx], batch["timesteps"][idx], batch["mask"][idx]
        A = torch.cat([batch["actions"][idx, :-1], a_anchor[idx].unsqueeze(1)], dim=1)
        QIN = batch["qin"][idx] if self.oracle else None
        log_b = self.log_onehot(q_real[idx])
        s, a, rtg, t = S[:, -1], A[:, -1], R[:, -1], TS[:, -1]
        uncert = []
        for h in range(self.H):
            s_next, r_hat, u = self.dynamics(s, a)
            log_b = sparse_log_step(log_b, log_valuation(self.predicate_logits(s_next), self.bits), self.dest)
            uncert.append(u)
            if h == self.H - 1:
                s = s_next
                break
            rtg_next = rtg - r_hat / self.rtg_scale if self.imag_rtg == "model" else rtg
            t_next = (t + 1).clamp(max=self.max_ep_len - 1)
            S = torch.cat([S[:, 1:], s_next.unsqueeze(1)], dim=1)
            A = torch.cat([A[:, 1:], torch.zeros_like(a).unsqueeze(1)], dim=1)
            R = torch.cat([R[:, 1:], rtg_next.unsqueeze(1)], dim=1)
            TS = torch.cat([TS[:, 1:], t_next.unsqueeze(1)], dim=1)
            M = torch.cat([M[:, 1:], torch.ones_like(M[:, :1])], dim=1)
            if self.oracle:
                QIN = torch.cat([QIN[:, 1:], log_b.exp().unsqueeze(1)], dim=1)
                a = dt(S, A, R, TS, M, qin=QIN)[:, -1]
            else:
                a = dt(S, A, R, TS, M)[:, -1]
            A = torch.cat([A[:, :-1], a.unsqueeze(1)], dim=1)
            s, rtg, t = s_next, rtg_next, t_next
        log_p = self._log_p(log_b, s)
        u_mean = torch.stack(uncert, dim=1).mean(dim=1)
        loss = -log_p.mean() + self.uncert_coef * u_mean.mean()
        p = log_p.detach().exp()
        stats.update({"logic_p": float(p.mean()), "logic_log_p": float(log_p.detach().mean()),
                      "logic_p_sink": float((log_b.detach().exp() @ self.sink).mean()),
                      "imag_disagreement": float(u_mean.detach().mean())})
        return loss, stats


class GradBalancer:
    """g = (1 - alpha) grad L_D + alpha (n_D / n_phi) grad L_phi, n = bias-corrected EMA of the gradient norms
    (beta 0.99). Writes g into p.grad; the caller clips and steps as before. mode 'none' is the raw paper weighting
    (1 - alpha) L_D + alpha L_phi in one backward pass, for comparison."""

    def __init__(self, alpha: float, beta: float = 0.99, mode: str = "grad"):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if mode not in ("grad", "none"):
            raise ValueError("mode must be grad or none")
        self.alpha, self.beta, self.mode = float(alpha), float(beta), mode
        self.m_d = self.m_l = 0.0
        self.t_d = self.t_l = 0

    def _ema(self, which, value):
        if which == "d":
            self.t_d += 1
            self.m_d = self.beta * self.m_d + (1 - self.beta) * value
            return self.m_d / (1 - self.beta ** self.t_d)
        self.t_l += 1
        self.m_l = self.beta * self.m_l + (1 - self.beta) * value
        return self.m_l / (1 - self.beta ** self.t_l)

    def scale(self):
        """Current n_D / n_phi (None before the first logic gradient)."""
        if self.t_l == 0 or self.m_l <= 0:
            return None
        return (self.m_d / (1 - self.beta ** self.t_d)) / (self.m_l / (1 - self.beta ** self.t_l))

    def backward(self, params, l_d, l_phi, used: bool) -> dict:
        params = [p for p in params if p.requires_grad]
        if self.mode == "none":
            for p in params:
                p.grad = None
            ((1 - self.alpha) * l_d + self.alpha * l_phi).backward()
            return {}
        g_d = torch.autograd.grad(l_d, params, retain_graph=used, allow_unused=True)
        g_d = [torch.zeros_like(p) if g is None else g for p, g in zip(params, g_d)]
        n_d = float(torch.sqrt(sum((g.double() ** 2).sum() for g in g_d)))
        hat_d = self._ema("d", n_d)
        stats = {"gnorm_d": n_d}
        g_l = None
        if used:
            g_l = torch.autograd.grad(l_phi, params, allow_unused=True)
            g_l = [torch.zeros_like(p) if g is None else g for p, g in zip(params, g_l)]
            n_l = float(torch.sqrt(sum((g.double() ** 2).sum() for g in g_l)))
            stats["gnorm_l"] = n_l
            if n_l > 0:
                hat_l = self._ema("l", n_l)
                dot = float(sum((a.double() * b.double()).sum() for a, b in zip(g_d, g_l)))
                stats["grad_cos"] = dot / max(n_d * n_l, 1e-30)
            else:
                g_l = None
        c = None
        if g_l is not None:
            c = hat_d / max(hat_l, 1e-30)
            stats["logic_scale"] = c
        for i, p in enumerate(params):
            g = (1.0 - self.alpha) * g_d[i]
            if c is not None and self.alpha > 0:
                g = g + (self.alpha * c) * g_l[i]
            p.grad = g
        return stats
