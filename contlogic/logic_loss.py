"""Logic loss through imagined rollouts of the policy in a (learned) model.

From the last step t of every training window (real history o_{t-K+1..t}, real DFA state q_t):
  1. the DT's action a_t is taken from the training forward pass (so the gradient reaches it);
  2. the model predicts o_{t+1}; the predicates give soft truth values; the soft DFA advances its belief;
  3. the imagined step is appended to the DT context and the DT is run again for a_{t+1} (closed loop);
  ... for H steps. The DFA belief b_H then gives the target:
  safe    -log P(no sink reached within H)            (safety part of the spec)
  accept  -log P(accepting state at step H)           (short tasks only)
  value   -log sum_q b_H(q) V(o_{t+H}, q)               (V: learned P(episode accepted | o, q); 0 in sinks)
An optional penalty on the ensemble disagreement along the rollout keeps the policy where the model is reliable.
Windows whose real DFA state is already a sink are skipped (nothing can be changed there).

Restarted monitor (restart_monitor=True; safe target only; off by default, which keeps the original computation
operation for operation): every window is used, and the soft DFA starts from the initial state q0 at the anchor
instead of the window's real state q_t, so windows past a violation (q_t a sink) also get a gradient. The loss is then
  -log P(no sink reached within the H imagined steps from the anchor)
a receding-horizon safety constraint: it no longer measures satisfaction of the whole-episode formula (an episode
that has already violated it cannot be repaired), only whether the next H steps would violate it on their own.
Refused with the accept and value targets, and for specs whose q0 is itself a sink (every window would be lost).
"logic_used_frac" (the share of windows the loss uses, 1.0 here) is logged next to "logic_live_frac" (the share whose
real state is not a sink).

Conditioning of the imagined rollout (imag_cond):
  data    the window's dataset return-to-go, and a_t from the training forward pass (as above)
  target  the return-to-go the DT sees at evaluation: every rtg token is shifted by (G_target - G_episode), which
          gives rtg'_t = G_target - sum_{i<t} r_i; a_t is recomputed by a DT forward pass on the shifted window
With "data" the loss shapes the policy in contexts the evaluation (conditioned on a high target return) never visits.

Lagrangian weight: instead of a fixed alpha, lambda * loss with lambda raised while the mean violation probability c
(1 - p: P(sink within H) for the safe target) is above delta, and lowered to 0 once it is below.

Log space (logspace=True; off by default, which keeps the original computation operation for operation):
the default path computes p in probability space and takes -log(max(p, eps)) with eps = 1e-4, after clamping the
predicate probabilities to [1e-6, 1 - 1e-6]. An imagined rollout that spends a few steps inside a forbidden region
has p far below eps, so the clamp gives exactly the anchors that head into a violation a zero gradient. In log
space the predicates give logits, log P(valuation) comes from logsigmoid, the DFA belief is kept as log b
(log b'(r) = logsumexp over (q, v) with delta(q, v) = r of [log b(q) + log P(v)]), and
  safe    log p = logsumexp of log b over the non-sink states
  accept  log p = logsumexp of log b over the accepting states
  value   log p = logsumexp over q of [log b(q) + log V(o_H, q)], with log V = logsigmoid of the value network's logit
          (exact, no clamp) and log V = NEG (V = 0) in sink states
and the loss is -mean(log p) with no clamp. One exception, accept only: a window from which no accepting state can be
reached within H has p = 0 exactly (log p = NEG); it gets the default path's constant log(eps) and no gradient.
"""
from __future__ import annotations

import math

import torch

from contlogic.automata import NEG, SoftDFA


def target_conditioned_rtg(rtg, ep_return, target_rtg, mask):
    """Dataset rtg tokens [B, L] -> the tokens the DT would see at evaluation after the same history.
    rtg_t = sum_{i>=t} r_i, so adding G_target - G_episode gives G_target - sum_{i<t} r_i (padding stays 0)."""
    return rtg + (target_rtg - ep_return).unsqueeze(1) * mask


class Lagrangian:
    """Projected dual ascent on the constraint c <= delta: lambda <- clip(lambda + lr * (c - delta), 0, lambda_max),
    once per logic step, with c (a detached batch mean) from that step."""

    def __init__(self, delta=0.02, lambda_init=0.1, lambda_lr=0.1, lambda_max=10.0):
        self.delta, self.lr, self.max = float(delta), float(lambda_lr), float(lambda_max)
        self.lam = min(max(float(lambda_init), 0.0), self.max)

    def update(self, c: float) -> float:
        self.lam = min(max(self.lam + self.lr * (float(c) - self.delta), 0.0), self.max)
        return self.lam


class ImaginedLogicLoss:
    def __init__(self, dfa, predicates, dynamics, horizon, target="safe", value=None, uncert_coef=0.0,
                 imag_rtg="model", rtg_scale=1.0, max_ep_len=1000, eps=1e-4, imag_cond="data", target_return=None,
                 logspace=False, predicate_logits=None, restart_monitor=False):
        if target not in ("safe", "accept", "value"):
            raise ValueError("target must be safe, accept or value")
        if restart_monitor and target != "safe":
            raise ValueError(f"restart_monitor needs target 'safe' (got {target!r}): restarting the monitor at every "
                             "window measures only the next H steps, not acceptance or the episode's value")
        if restart_monitor and bool(dfa.sinks[dfa.init]):
            raise ValueError(f"restart_monitor: the initial state of spec {dfa.name!r} is a sink, so every restarted "
                             "window would start violated")
        if target == "value" and value is None:
            raise ValueError("target 'value' needs a SatisfactionValue")
        if target == "safe" and not dfa.sinks.any():
            raise ValueError(f"spec {dfa.name!r} has no sink states: target 'safe' would be constant; use accept or value")
        if imag_cond not in ("data", "target"):
            raise ValueError("imag_cond must be data or target")
        if imag_cond == "target" and target_return is None:
            raise ValueError("imag_cond 'target' needs the evaluation target return")
        if logspace and predicate_logits is None:
            raise ValueError("logspace needs predicate_logits (states -> logits)")
        if logspace and target == "value" and not hasattr(value, "log_all_states"):
            raise ValueError("logspace with target 'value' needs a value model with log_all_states")
        self.soft = SoftDFA(dfa)
        self.dfa = dfa
        self.predicates = predicates      # callable: states [N, ds] -> probabilities [N, k]
        self.predicate_logits = predicate_logits    # callable: states [N, ds] -> logits [N, k] (logspace only)
        self.logspace = bool(logspace)
        self.dynamics = dynamics          # callable: (s [N, ds], a [N, da]) -> (s' [N, ds], r [N], disagreement [N])
        self.H, self.target, self.value = int(horizon), target, value
        self.uncert_coef, self.imag_rtg = float(uncert_coef), imag_rtg
        self.rtg_scale, self.max_ep_len, self.eps = float(rtg_scale), int(max_ep_len), eps
        self.imag_cond = imag_cond
        self.target_rtg = None if target_return is None else float(target_return) / self.rtg_scale
        self.restart_monitor = bool(restart_monitor)

    def to(self, device):
        self.soft = self.soft.to(device)
        return self

    def __call__(self, dt, batch, a_anchor, cond=None):
        """cond overrides imag_cond for this call (the end-of-training probe evaluates both)."""
        cond = cond or self.imag_cond
        sink = self.soft.sink
        live = sink[batch["q"]] < 0.5
        if self.restart_monitor:
            # every window, the monitor restarted at q0 (not a sink: checked in __init__)
            use = torch.ones_like(live)
            q_start = torch.full_like(batch["q"], self.dfa.init)
        else:
            use, q_start = live, batch["q"]
        if not bool(use.any()):
            z = a_anchor.sum() * 0.0
            return z, {"logic_live_frac": 0.0}
        idx = use.nonzero(as_tuple=True)[0]
        S = batch["states"][idx]
        R = batch["rtg"][idx]
        TS = batch["timesteps"][idx]
        M = batch["mask"][idx]
        if cond == "target":
            if self.target_rtg is None:
                raise ValueError("imag_cond 'target' needs the evaluation target return")
            R = target_conditioned_rtg(R, batch["ep_return"][idx], self.target_rtg, M)
            a0 = dt(S, batch["actions"][idx], R, TS, M)[:, -1]
        else:
            a0 = a_anchor[idx]
        A = torch.cat([batch["actions"][idx, :-1], a0.unsqueeze(1)], dim=1)
        if self.logspace:
            log_b = self.soft.log_onehot(q_start[idx])
        else:
            belief = self.soft.onehot(q_start[idx])
        s, a, rtg, t = S[:, -1], A[:, -1], R[:, -1], TS[:, -1]
        uncert = []
        for h in range(self.H):
            s_next, r_hat, u = self.dynamics(s, a)
            if self.logspace:
                log_b = self.soft.log_step(log_b, self.predicate_logits(s_next))
            else:
                belief = self.soft.step(belief, self.predicates(s_next))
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
            a = dt(S, A, R, TS, M)[:, -1]
            A = torch.cat([A[:, :-1], a.unsqueeze(1)], dim=1)
            s, rtg, t = s_next, rtg_next, t_next

        u_mean = torch.stack(uncert, dim=1).mean(dim=1)
        if self.logspace:
            log_p = self._log_p(log_b, s)
            p = log_p.detach().exp()
            p_sink = log_b.detach().exp() @ sink
            loss = -log_p.mean() + self.uncert_coef * u_mean.mean()
        else:
            p_sink = belief @ sink
            if self.target == "safe":
                p = 1.0 - p_sink
            elif self.target == "accept":
                p = belief @ self.soft.acc
            else:
                p = (belief * self.value.all_states(s)).sum(-1)
            loss = -torch.log(p.clamp(min=self.eps)).mean() + self.uncert_coef * u_mean.mean()
        stats = {"logic_live_frac": float(live.float().mean()), "logic_p": float(p.detach().mean()),
                 "logic_p_sink": float(p_sink.detach().mean()), "imag_disagreement": float(u_mean.detach().mean()),
                 "logic_c": float((1.0 - p).detach().mean()),
                 # share of anchors with p < eps: the default path gives them no gradient
                 "logic_p_lt_eps": float((p.detach() < self.eps).float().mean())}
        if self.restart_monitor:
            stats["logic_used_frac"] = float(use.float().mean())       # 1.0; logic_live_frac stays the real share
        return loss, stats

    def _log_p(self, log_b, s):
        """log p of the target from the log belief after H steps (log space; see the module docstring)."""
        if self.target == "safe":
            return self.soft.log_mass(log_b, 1.0 - self.soft.sink)
        if self.target == "value":
            return torch.logsumexp(log_b + self.value.log_all_states(s), dim=-1)
        log_p = self.soft.log_mass(log_b, self.soft.acc)
        # accept: no accepting state reachable within H means p = 0 exactly; constant log(eps) as in the default path
        return torch.where(log_p > NEG / 2, log_p, torch.full_like(log_p, math.log(self.eps)))


@torch.no_grad()
def probe_conditioning(dt, logic, batch):
    """Imagined satisfaction probability of the same anchors under both conditionings (DT in eval mode)."""
    was_training = dt.training
    dt.eval()
    a = dt(batch["states"], batch["actions"], batch["rtg"], batch["timesteps"], batch["mask"])[:, -1]
    out = {}
    for cond in ("data", "target"):
        _, stats = logic(dt, batch, a, cond=cond)
        out[f"logic_p_{cond}"] = stats.get("logic_p")
    out["probe_live_frac"] = stats.get("logic_live_frac")
    if "logic_used_frac" in stats:                              # restart_monitor only
        out["probe_used_frac"] = stats["logic_used_frac"]
    dt.train(was_training)
    return out
