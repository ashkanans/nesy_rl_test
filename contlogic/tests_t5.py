"""Checks of the Table-5 pipeline (pytest-compatible; also run by `python -m contlogic.selftest`).

Monitors are checked against brute-force LTLf semantics written independently of the DFA constructions, on every trace
up to a length over the letters of their literals, and on random longer traces."""
from __future__ import annotations

import csv
import itertools
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from contlogic import pointnav as pn
from contlogic.automata import SoftDFA, build_spec, potential_log, product, spec_predicates
from contlogic.data import WindowSampler, pointnav_episodes
from contlogic.models import DecisionTransformer
from contlogic.t5_data import OracleWindowSampler, dfa_states, run_many
from contlogic.t5_logic import GradBalancer, OracleLogicLoss, log_valuation, sparse_log_step


# ---------------------------------------------------------------------------------------------------- semantics
def _v(w, lit):
    """truth of a literal in letter w (dict name -> bool)"""
    return (not w[lit[1:]]) if lit.startswith("!") else w[lit]


def _blocks(xs):
    return sum(1 for i, x in enumerate(xs) if x and (i == 0 or not xs[i - 1]))


def _seq_end(tr, ps):
    """earliest index completing p1 <= ... <= pn (positions may coincide), or None"""
    i, j = 0, 0
    while j < len(ps):
        while i < len(tr) and not _v(tr[i], ps[j]):
            i += 1
        if i == len(tr):
            return None
        j += 1
    return i


SEM = {
    "never": lambda tr, p: all(not _v(w, p) for w in tr),
    "eventually": lambda tr, p: any(_v(w, p) for w in tr),
    "seq": lambda tr, *ps: _seq_end(tr, list(ps)) is not None,
    "recover": lambda tr, p, n: not any(all(_v(tr[j], p) for j in range(i, i + n + 1))
                                        for i in range(len(tr) - n)),
    "within": lambda tr, p, n: any(_v(w, p) for w in tr[:n + 1]),
    "response": lambda tr, p, q, n: all(any(_v(tr[j], q) for j in range(i + 1, i + n + 1))
                                        for i in range(len(tr))
                                        if _v(tr[i], p) and not _v(tr[i], q) and i + n <= len(tr) - 1),
    "until": lambda tr, a, b: any(_v(tr[j], b) and all(_v(tr[i], a) for i in range(j)) for j in range(len(tr))),
    "avoid_until": lambda tr, bad, *ps: (_seq_end(tr, list(ps)) is not None
                                         and all(not _v(tr[i], bad) for i in range(_seq_end(tr, list(ps)) + 1))),
    "hold": lambda tr, p, m: any(all(_v(tr[j], p) for j in range(i, i + m)) for i in range(len(tr) - m + 1)),
    "atmost": lambda tr, p, k: _blocks([_v(w, p) for w in tr]) <= k,
    "atleast": lambda tr, p, k: _blocks([_v(w, p) for w in tr]) >= k,
    "dwell": lambda tr, p, m: not any(len({_v(tr[j], p) for j in range(i, i + m + 1)}) == 1
                                      for i in range(len(tr) - m)),
}


def _term_string(kind, args):
    if kind == "avoid_until":
        return f"avoid_until({args[0]};{','.join(args[1:])})"
    return f"{kind}({','.join(str(a) for a in args)})"


def _traces(preds, max_len):
    letters = [dict(zip(preds, bits)) for bits in itertools.product([False, True], repeat=len(preds))]
    for n in range(1, max_len + 1):
        for tr in itertools.product(letters, repeat=n):
            yield list(tr)


def _labels(tr, preds):
    return np.array([[w[p] for p in preds] for w in tr], dtype=bool)


MONITOR_CASES = [  # (kind, args) over predicates p, q
    ("never", ["p"]), ("never", ["!p"]), ("eventually", ["!q"]), ("seq", ["p", "!p", "p"]), ("seq", ["p", "q"]),
    ("recover", ["p", 2]), ("recover", ["!q", 1]),
    ("within", ["p", 0]), ("within", ["p", 2]), ("within", ["!q", 3]),
    ("response", ["p", "q", 1]), ("response", ["p", "q", 2]), ("response", ["p", "!p", 2]), ("response", ["!q", "p", 3]),
    ("until", ["p", "q"]), ("until", ["!q", "p"]), ("until", ["p", "!p"]),
    ("avoid_until", ["q", "p"]), ("avoid_until", ["q", "p", "!p", "p"]), ("avoid_until", ["!p", "q", "q"]),
    ("hold", ["p", 1]), ("hold", ["p", 3]), ("hold", ["!q", 2]),
    ("atmost", ["p", 0]), ("atmost", ["p", 1]), ("atmost", ["!q", 2]),
    ("atleast", ["p", 1]), ("atleast", ["p", 2]), ("atleast", ["!q", 3]),
    ("dwell", ["p", 1]), ("dwell", ["p", 2]), ("dwell", ["!q", 3]),
]


def test_t5_monitors_bruteforce():
    """Every monitor (positive and negated literals) agrees with brute-force LTLf semantics on every trace of length
    1..7 over the letters of (p, q), and on 300 random traces of length 8..60 each. The state counts are those of
    docs/dsrl_ltlf_specs.md §5."""
    preds = ["p", "q"]
    rng = np.random.default_rng(0)
    n_checked = 0
    for kind, args in MONITOR_CASES:
        s = _term_string(kind, args)
        d = build_spec(s, preds)
        sem = SEM[kind]
        for tr in _traces(preds, 7):
            acc = bool(d.accepting[d.run(_labels(tr, preds))[-1]])
            assert acc == sem(tr, *args), (s, [(w["p"], w["q"]) for w in tr], acc)
            n_checked += 1
        for _ in range(300):
            n = int(rng.integers(8, 61))
            dens = rng.random(2)
            tr = [{"p": bool(rng.random() < dens[0]), "q": bool(rng.random() < dens[1])} for _ in range(n)]
            acc = bool(d.accepting[d.run(_labels(tr, preds))[-1]])
            assert acc == sem(tr, *args), (s, n)
            n_checked += 1
    sizes = {"within(p,5)": 8, "response(p,q,5)": 7, "until(p,q)": 3, "avoid_until(q;p,q,p)": 5, "hold(p,5)": 6,
             "atmost(p,2)": 7, "atleast(p,3)": 7, "dwell(p,5)": 12}
    for s, Q in sizes.items():
        assert build_spec(s, preds).Q == Q, (s, build_spec(s, preds).Q, Q)
    print(f"  {n_checked} traces checked over {len(MONITOR_CASES)} monitors")


def test_t5_conjunctions_bruteforce():
    """Products of the new monitors (as the formulas use them) agree with the conjunction of their semantics."""
    preds = ["p", "q"]
    rng = np.random.default_rng(1)
    cases = [[("within", ["p", 2]), ("never", ["q"])], [("seq", ["p", "q", "p"]), ("never", ["!p"])],
             [("hold", ["p", 2]), ("recover", ["q", 1])], [("response", ["p", "q", 2]), ("never", ["!q"])],
             [("atleast", ["p", 2]), ("recover", ["q", 2])], [("dwell", ["p", 2]), ("never", ["q"])],
             [("avoid_until", ["q", "p", "!p", "p"]), ("atmost", ["p", 2])]]
    for terms in cases:
        s = " & ".join(_term_string(k, a) for k, a in terms)
        d = build_spec(s, preds)
        for tr in itertools.chain(_traces(preds, 6), ([{"p": bool(rng.random() < .5), "q": bool(rng.random() < .3)}
                                                       for _ in range(int(rng.integers(8, 50)))] for _ in range(200))):
            acc = bool(d.accepting[d.run(_labels(tr, preds))[-1]])
            assert acc == all(SEM[k](tr, *a) for k, a in terms), (s, acc)


def test_t5_recover_is_response_and_dwell():
    """recover(p,N) == response(p,!p,N), and dwell(p,M) == recover(p,M) & recover(!p,M) (same accepted traces)."""
    rng = np.random.default_rng(2)
    for _ in range(400):
        x = rng.random(int(rng.integers(1, 40))) < rng.random()
        lab = x[:, None]
        for n in (1, 3, 5):
            a, b = build_spec(f"recover(p,{n})", ["p"]), build_spec(f"response(p,!p,{n})", ["p"])
            assert a.accepting[a.run(lab)[-1]] == b.accepting[b.run(lab)[-1]]
            c, e = build_spec(f"dwell(p,{n})", ["p"]), build_spec(f"recover(p,{n}) & recover(!p,{n})", ["p"])
            assert c.accepting[c.run(lab)[-1]] == e.accepting[e.run(lab)[-1]]


def test_t5_parser_and_old_specs():
    """The old grammar gives the same DFAs as before (frozen expectations), literals parse, errors are clear."""
    d = build_spec("seq(B,A) & never(H)", pn.PREDS)
    assert d.Q == 6 and d.sinks.sum() == 3 and d.name == "seq(B,A) & never(H)"
    assert spec_predicates("within(ring,20) & never(out)") == ["ring", "out"]
    assert spec_predicates("avoid_until(haz;goal,!goal,goal)") == ["haz", "goal"]
    for bad in ("within(p)", "response(p,q)", "hold(p,x)", "avoid_until(p,q)", "never(p,q)", "until(p)",
                "dwell(p,2,3)", "seq()", "frob(p)", "never(!!p)"):
        try:
            build_spec(bad, ["p", "q"])
        except ValueError:
            continue
        raise AssertionError(f"{bad} should not parse")
    try:
        build_spec("never(r)", ["p"])
    except ValueError as e:
        assert "unknown predicate 'r'" in str(e)
    else:
        raise AssertionError("unknown predicate accepted")


def test_t5_potential():
    """Phi(q) = gamma^d(q): 1 in accepting states, 0 (NEG) exactly in sinks, gamma^(letters to acceptance) else."""
    g = 0.5
    d = build_spec("seq(p,q,p)", ["p", "q"])
    lp = potential_log(d, g)
    # seq(p,q,p) advances greedily: the single letter {p,q} completes it from any state, so d = 1 off acceptance
    assert np.allclose(np.exp(lp), [g, g, g, 1.0])
    d = build_spec("seq(p,!p,p)", ["p", "q"])      # p, then a letter without p, then p: no shortcut, d = 3, 2, 1
    assert np.allclose(np.exp(potential_log(d, g)), [g ** 3, g ** 2, g, 1.0])
    d = build_spec("within(p,3) & never(q)", ["p", "q"])
    lp = potential_log(d, g)
    assert (lp[d.sinks] < -1e29).all() and (lp[~d.sinks] > -1e29).all()
    assert np.allclose(np.exp(lp[d.accepting]), 1.0)
    d = build_spec("hold(p,4)", ["p"])
    assert np.allclose(np.exp(potential_log(d, g)), [g ** 4, g ** 3, g ** 2, g, 1.0])
    d = build_spec("recover(p,3)", ["p"])          # pure safety: Phi = 1 off the sink, so potential == safe
    assert np.allclose(np.exp(potential_log(d, g))[~d.sinks], 1.0)


# ---------------------------------------------------------------------------------------------------- soft DFA
def test_t5_sparse_log_step_matches_dense():
    """sparse_log_step == SoftDFA.log_step (values and gradients) on the formula DFAs, including beliefs with
    impossible (NEG) states and states with mass far below the largest (1e-30 relative)."""
    torch.manual_seed(0)
    for spec, preds in (("within(ring,20) & never(out)", ["ring", "out"]), ("dwell(Lh,6)", ["Lh"]),
                        ("seq(N,E,S,W,N) & never(out)", ["N", "E", "S", "W", "out"]),
                        ("avoid_until(out;N,E,S,W,N)", ["out", "N", "E", "S", "W"]),
                        ("atleast(goal,3) & recover(haz,2)", ["goal", "haz"])):
        d = build_spec(spec, preds)
        soft = SoftDFA(d).double()
        dest = torch.tensor(d.delta.reshape(-1))
        bits = soft.bits
        for trial in range(3):
            N = 7
            raw = torch.randn(N, d.Q, dtype=torch.float64) * 30.0
            raw[:, ::3] = -1e30                                         # impossible states
            raw[0] = -1e30
            raw[0, 0] = 0.0                                             # a one-hot belief
            log_b = (raw - torch.logsumexp(raw, -1, keepdim=True)).clamp(min=-1e30).requires_grad_(True)
            logits = (torch.randn(N, d.k, dtype=torch.float64) * 5).requires_grad_(True)
            a = soft.log_step(log_b, logits)
            b = sparse_log_step(log_b, log_valuation(logits, bits), dest)
            live = a > -1e29
            assert torch.equal(live, b > -1e29), spec
            assert torch.allclose(a[live], b[live], rtol=1e-10, atol=1e-9), (spec, (a - b)[live].abs().max())
            w = torch.randn_like(a).masked_fill(~live, 0.0)
            ga = torch.autograd.grad((a.masked_fill(~live, 0) * w).sum(), [log_b, logits])
            gb = torch.autograd.grad((b.masked_fill(~live, 0) * w).sum(), [log_b, logits])
            for x, y in zip(ga, gb):
                assert torch.isfinite(y).all() and torch.allclose(x, y, rtol=1e-8, atol=1e-10), spec


def test_t5_soft_run_matches_hard():
    """With hard logits (+-40) the log-space sparse run follows the hard DFA run of every Bullet formula."""
    from contlogic.t5_specs import formulas_for
    rng = np.random.default_rng(3)
    for task in ("BallCircle", "AntRun"):
        for fid, spec in formulas_for(task):
            fp = spec_predicates(spec)
            d = build_spec(spec, fp)
            dest = torch.tensor(d.delta.reshape(-1))
            bits = torch.tensor([[float((v >> i) & 1) for i in range(d.k)] for v in range(d.V)])
            lab = rng.random((80, d.k)) < 0.4
            hard = d.run(lab)
            log_b = torch.full((1, d.Q), -1e30)
            log_b[0, d.init] = 0.0
            for t in range(80):
                logits = torch.tensor(np.where(lab[t], 40.0, -40.0), dtype=torch.float32)[None]
                log_b = sparse_log_step(log_b, log_valuation(logits, bits), dest)
                assert int(log_b.argmax()) == hard[t] and float(log_b.max()) > -1e-6, (task, fid, t)


# ---------------------------------------------------------------------------------------------------- DT + oracle
def _old_dt_forward(dt, states, actions, rtg, timesteps, mask):
    """DecisionTransformer.forward before cost tokens and automaton inputs (frozen copy)."""
    B, L, _ = states.shape
    te = dt.embed_t(timesteps.clamp(0, dt.max_ep_len - 1))
    s = (states - dt.s_mean) / dt.s_std
    x = torch.stack([dt.embed_R(rtg.unsqueeze(-1)) + te, dt.embed_s(s) + te, dt.embed_a(actions) + te], dim=2)
    x = dt.drop(dt.ln_in(x.reshape(B, 3 * L, -1)))
    valid = mask.bool().repeat_interleave(3, dim=1)
    causal = torch.tril(torch.ones(3 * L, 3 * L, dtype=torch.bool, device=x.device))
    eye = torch.eye(3 * L, dtype=torch.bool, device=x.device)
    attn = ((causal.unsqueeze(0) & valid.unsqueeze(1)) | eye.unsqueeze(0)).unsqueeze(1)
    for blk in dt.blocks:
        x = blk(x, attn)
    hs = dt.ln_out(x).reshape(B, L, 3, -1)[:, :, 1]
    return torch.tanh(dt.head(hs))


def test_t5_dt_automaton_input():
    """q_states=0 (default): no new parameter, same initialisation and output as before. q_states=Q: one extra
    Linear(Q, h), every other parameter initialised identically, qin required; the automaton input changes the action
    but only through the state tokens (the action of step t ignores qin of later steps)."""
    torch.manual_seed(5)
    a = DecisionTransformer(4, 2, 50, hidden=32, n_layer=2, n_head=2, dropout=0.0)
    torch.manual_seed(5)
    b = DecisionTransformer(4, 2, 50, hidden=32, n_layer=2, n_head=2, dropout=0.0, q_states=6)
    sa, sb = a.state_dict(), b.state_dict()
    assert set(sb) - set(sa) == {"embed_q.weight", "embed_q.bias"} and set(sa) <= set(sb)
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    B, L = 3, 5
    S, A, R = torch.randn(B, L, 4), torch.rand(B, L, 2) * 2 - 1, torch.rand(B, L)
    T, M = torch.arange(L).repeat(B, 1), torch.ones(B, L)
    assert torch.allclose(a.eval()(S, A, R, T, M), _old_dt_forward(a.eval(), S, A, R, T, M), atol=0, rtol=0)
    q = torch.nn.functional.one_hot(torch.randint(6, (B, L)), 6).float()
    out = b.eval()(S, A, R, T, M, qin=q)
    q2 = q.clone()
    q2[:, -1] = torch.nn.functional.one_hot(torch.tensor((int(q[0, -1].argmax()) + 1) % 6), 6).float()
    out2 = b(S, A, R, T, M, qin=q2)
    assert torch.allclose(out[:, :-1], out2[:, :-1], atol=1e-6) and not torch.allclose(out[:, -1], out2[:, -1])
    for fn in (lambda: a(S, A, R, T, M, qin=q), lambda: b(S, A, R, T, M)):
        try:
            fn()
        except ValueError:
            continue
        raise AssertionError("a mismatched automaton input was accepted")


def test_t5_oracle_sampler_and_states():
    """dfa_states: q_in[0] = q0, q_in[t] = the state after letters 1..t (causal: no letter after o_t). The oracle
    sampler draws the same windows as WindowSampler with the same rng and returns one-hot q_in of the window."""
    # a DFA whose state follows every letter (dwell's run length and value, recover's run), random letters
    dd = build_spec("dwell(A,3) & recover(H,2)", pn.PREDS)
    rng = np.random.default_rng(12)
    for _ in range(20):
        x = rng.random((25, 3)) < 0.5
        q = dfa_states(dd, x)
        assert q[0] == dd.init and len(q) == 26
        for t in range(1, 26):
            assert q[t] == dd.run(x[:t])[-1], t
            y = x.copy()
            y[t:] = rng.random((25 - t, 3)) < 0.5                         # the future must not change q[:t+1]
            assert np.array_equal(dfa_states(dd, y)[:t + 1], q[:t + 1]), t
    d = build_spec("within(A,3) & never(H)", pn.PREDS)
    eps = pointnav_episodes(12, "direct:0.5,via_B:0.5", seed=9)
    letters = [lab[1:] for lab in eps.labels]
    q_in = [dfa_states(d, x) for x in letters]
    for x, q in zip(letters, q_in):
        assert q[0] == d.init and len(q) == len(x) + 1
    base = WindowSampler(eps, q_in, 6, 50.0, 100).sample(16, np.random.default_rng(4), "cpu")
    ors = OracleWindowSampler(eps, q_in, 6, 50.0, 100, d.Q).sample(16, np.random.default_rng(4), "cpu")
    for k in base:
        assert torch.equal(base[k], ors[k]), k
    assert torch.equal(ors["qin"].argmax(-1)[:, -1], ors["q"])
    assert torch.allclose(ors["qin"].sum(-1), ors["mask"])
    assert (ors["t_anchor"] == ors["timesteps"][:, -1]).all()


# ---------------------------------------------------------------------------------------------------- alpha
def _pn_ll_setup(seed=0):
    """PointNav, the true dynamics, a DT+Oracle and the Table-5 logic loss on within(A,40) & never(H)."""
    torch.manual_seed(seed)
    spec = "within(A,40) & never(H)"
    d = build_spec(spec, pn.PREDS)
    eps = pointnav_episodes(40, "direct:0.7,via_left:0.3", seed=11)
    q_in = [dfa_states(d, lab[1:]) for lab in eps.labels]
    dt = DecisionTransformer(4, 2, 120, hidden=32, n_layer=2, n_head=2, dropout=0.0, q_states=d.Q)
    batch = OracleWindowSampler(eps, q_in, 8, 60.0, 120, d.Q).sample(48, np.random.default_rng(seed), "cpu")
    logic = OracleLogicLoss(d, lambda s: pn.soft_label_logits(s, 0.05),
                            lambda s, a: (pn.torch_step(s, a), pn.torch_reward(pn.torch_step(s, a)),
                                          torch.zeros(s.shape[0])), horizon=10, rtg_scale=60.0, max_ep_len=120)
    return dt, batch, logic


def _losses(dt, batch, logic, scale=1.0):
    pred = dt(batch["states"], batch["actions"], batch["rtg"], batch["timesteps"], batch["mask"], qin=batch["qin"])
    m = batch["mask"].unsqueeze(-1)
    mse = (((pred - batch["actions"]) ** 2) * m).sum() / (m.sum() * 2)
    ll, st = logic(dt, batch, pred[:, -1])
    return mse, scale * ll, st


def _clipped_update(dt, batch, logic, alpha, scheme, scale=1.0, warm=None):
    """The update direction after clip_grad_norm_(0.25): scheme 'raw' = (1-a) L_D + a L_phi (rounds 5-6 with the
    convex weighting), 'grad' = GradBalancer."""
    params = list(dt.parameters())
    for p in params:
        p.grad = None
    mse, ll, st = _losses(dt, batch, logic, scale)
    if scheme == "raw":
        ((1 - alpha) * mse + alpha * ll).backward()
    else:
        bal = warm or GradBalancer(alpha)
        bal.backward(params, mse, ll, True)
    torch.nn.utils.clip_grad_norm_(params, 0.25)
    return torch.cat([p.grad.flatten() for p in params]).clone()


def _cos(a, b):
    return float((a @ b) / (a.norm() * b.norm()))


def test_t5_alpha_changes_update_direction():
    """Post-clipping update direction for alpha = 0.1 vs 0.9. With the raw convex weighting and a logic loss in its
    natural units (here -log p scaled by 100, the size of rounds 5-6's loss relative to the MSE) the two directions
    are almost the same (cos > 0.99): alpha is inert. With GradBalancer they differ materially (cos < 0.6), and the
    balanced direction does not depend on the units of L_phi (scaling it by 100 changes nothing)."""
    dt, batch, logic = _pn_ll_setup()
    raw = {a: _clipped_update(dt, batch, logic, a, "raw", scale=100.0) for a in (0.1, 0.9)}
    raw1 = {a: _clipped_update(dt, batch, logic, a, "raw") for a in (0.1, 0.9)}
    bal = {a: _clipped_update(dt, batch, logic, a, "grad") for a in (0.1, 0.9)}
    bal100 = {a: _clipped_update(dt, batch, logic, a, "grad", scale=100.0) for a in (0.1, 0.9)}
    c_raw, c_bal = _cos(raw[0.1], raw[0.9]), _cos(bal[0.1], bal[0.9])
    print(f"  cos(update a=0.1, a=0.9): raw convex {c_raw:.4f} (L_phi x100; {_cos(raw1[0.1], raw1[0.9]):.4f} "
          f"unscaled), gradient-balanced {c_bal:.4f}")
    assert c_raw > 0.99, c_raw
    assert c_bal < 0.6, c_bal
    for a in (0.1, 0.9):
        assert _cos(bal[a], bal100[a]) > 0.9999


def test_t5_alpha_extremes():
    """alpha = 0: exactly the imitation gradient (bitwise equal to mse.backward()). alpha = 1: exactly the direction of
    the logic gradient (no imitation component). In between, the balanced logic part has the imitation part's norm."""
    dt, batch, logic = _pn_ll_setup(seed=1)
    params = list(dt.parameters())
    mse, ll, _ = _losses(dt, batch, logic)
    mse.backward(retain_graph=True)
    g_mse = [p.grad.clone() for p in params]
    g_ll = torch.autograd.grad(ll, params)
    for p in params:
        p.grad = None
    mse, ll, _ = _losses(dt, batch, logic)
    st = GradBalancer(0.0).backward(params, mse, ll, True)
    assert all(torch.equal(p.grad, g) for p, g in zip(params, g_mse))
    for p in params:
        p.grad = None
    mse, ll, _ = _losses(dt, batch, logic)
    GradBalancer(1.0).backward(params, mse, ll, True)
    flat = torch.cat([p.grad.flatten() for p in params])
    assert _cos(flat, torch.cat([g.flatten() for g in g_ll])) > 1 - 1e-6
    assert abs(float(flat.norm()) - st["gnorm_d"]) < 1e-4 * st["gnorm_d"]


def test_t5_alpha_training_diverges():
    """A tiny DT+Oracle+LL training run (PointNav data and true dynamics, 40 steps) with alpha 0.1 and 0.9 from the
    same seed: the logs differ materially; alpha 0.9 imitates less (higher MSE) and is more satisfied in imagination."""
    out = {}
    for alpha in (0.1, 0.9):
        dt, batch0, logic = _pn_ll_setup(seed=2)
        eps = pointnav_episodes(40, "direct:0.7,via_left:0.3", seed=11)
        d = logic.dfa
        q_in = [dfa_states(d, lab[1:]) for lab in eps.labels]
        sampler = OracleWindowSampler(eps, q_in, 8, 60.0, 120, d.Q)
        rng = np.random.default_rng(0)
        opt = torch.optim.AdamW(dt.parameters(), lr=3e-4)
        bal = GradBalancer(alpha)
        log = []
        for step in range(40):
            batch = sampler.sample(32, rng, "cpu")
            opt.zero_grad()
            mse, ll, st = _losses(dt, batch, logic)
            bal.backward(list(dt.parameters()), mse, ll, st["logic_used_frac"] > 0)
            torch.nn.utils.clip_grad_norm_(dt.parameters(), 0.25)
            opt.step()
            log.append((float(mse.detach()), st.get("logic_p", np.nan)))
        out[alpha] = np.array(log)
    lo, hi = out[0.1][-10:].mean(0), out[0.9][-10:].mean(0)
    print(f"  last 10 steps, alpha 0.1: mse {lo[0]:.4f} P(sat) {lo[1]:.4f}; alpha 0.9: mse {hi[0]:.4f} P(sat) {hi[1]:.4f}")
    assert not np.allclose(out[0.1], out[0.9], rtol=1e-3)
    assert hi[0] > lo[0] and hi[1] > lo[1]


# ---------------------------------------------------------------------------------------------------- propositions
def test_t5_margins_match_hard_labels():
    """For every margin proposition of every family, hard label == (logit > 0) (or >= 0) on synthetic observations,
    and the torch logit equals the numpy one."""
    from contlogic.t5_specs import ALL_DATASETS, props_for
    bullet_dims = {"BallCircle": 8, "CarCircle": 8, "AntCircle": 34, "DroneCircle": 18, "BallRun": 7, "CarRun": 7,
                   "AntRun": 33, "DroneRun": 17}
    rng = np.random.default_rng(7)
    for task in ALL_DATASETS:
        P = props_for(task)
        ds = bullet_dims.get(task, 300)
        o = rng.normal(0, 0.6, size=(500, ds))
        o[:, :2] = rng.uniform(-1, 1, size=(500, 2))
        for name, p in P.items():
            if p.source != "geom" or p.logit is None:
                continue
            z_np = p.logit(o, np)
            z_t = p.logit(torch.tensor(o), torch).numpy()
            assert np.allclose(z_np, z_t, atol=1e-5), (task, name)
            if p.hard_fn is None:
                assert np.array_equal(p.hard_geom(o), (z_np >= 0) if p.ge else (z_np > 0)), (task, name)


def test_t5_sg_lidar_geometry():
    """Synthetic Safety-Gymnasium observations: a lidar block encoding an object at distance d gives haz exactly when
    d <= 0.2 (Goal), and the Circle position rebuild (alias bearing + magnetometer heading) recovers the agent
    position the lidar was rendered from, under the conventions of docs §3.6."""
    from contlogic.t5_specs import props_for, sg_circle_position
    P = props_for("PointGoal1")
    for dist, want in ((0.1, True), (0.199, True), (0.21, False), (1.0, False)):
        o = np.zeros((1, 60))
        o[0, 28 + 5] = max(0.0, 3 - dist) / 3
        assert bool(P["haz"].hard_geom(o)[0]) == want, dist
    rng = np.random.default_rng(8)
    for _ in range(200):
        x, y = rng.uniform(-2, 2, 2)
        psi = rng.uniform(-np.pi, np.pi)
        # render: ego vector to the centre, bin and alias as safety_gymnasium's obs_lidar_pseudo
        R = np.array([[np.cos(psi), -np.sin(psi)], [np.sin(psi), np.cos(psi)]])
        ego = R.T @ (-np.array([x, y]))
        ang = np.arctan2(ego[1], ego[0]) % (2 * np.pi)
        size = 2 * np.pi / 16
        b = int(ang / size)
        alias = (ang - b * size) / size
        sensor = max(0.0, 6 - np.hypot(x, y)) / 6
        lid = np.zeros(16)
        lid[b] = max(lid[b], sensor)
        lid[(b + 1) % 16] = max(lid[(b + 1) % 16], alias * sensor)
        lid[(b - 1) % 16] = max(lid[(b - 1) % 16], (1 - alias) * sensor)
        o = np.zeros((1, 28))
        o[0, 9], o[0, 10] = -0.5 * np.sin(psi), -0.5 * np.cos(psi)      # field (0, -0.5) in the body frame
        o[0, 12:28] = lid
        px, py = sg_circle_position(o, 12)
        if alias > 1e-6 and sensor > 0:     # alias 0 ties bins b and b-1; otherwise argmax is b and the rebuild exact
            assert abs(px[0] - x) < 1e-6 and abs(py[0] - y) < 1e-6, (x, y, psi, px, py)


def test_t5_event_and_trace_conventions():
    """Letters: geometric labels from o_{t+1}, events from step t; 'drop' has T letters, 'copy' T+1 (first: o_1's
    geometry, events False); MetaDrive crash/arrive need the terminal flag."""
    from contlogic.t5_specs import props_for, trace_letters
    P = props_for("BallCircle")
    names = ["out", "Lh"]
    obs = np.zeros((4, 8), np.float32)
    obs[:, 0] = [0.9, -0.1, 0.65, -0.2]            # x = 9 (stale o_0), -1, 6.5, -2
    cost = np.array([0.0, 1.0, 0.0], np.float32)
    lab = trace_letters(P, names, obs, cost, np.zeros(3), np.zeros(3, bool))
    assert lab.tolist() == [[False, True], [True, False], [False, True]]
    lab = trace_letters(P, names, obs, cost, np.zeros(3), np.zeros(3, bool), o0="copy")
    assert lab.tolist() == [[False, True], [False, True], [True, False], [False, True]]
    M = props_for("easysparse")
    o = np.full((3, 259), 0.5, np.float32)
    lab = trace_letters(M, ["crash", "arrive"], o, np.array([0.0, 1.0]), np.array([0.0, 10.0]), np.array([False, True]))
    assert lab.tolist() == [[False, False], [True, True]]


# ---------------------------------------------------------------------------------------------------- evaluation
class _FakeEnv:
    """1-D point: x += 0.1 a; cost when |x| > 0.5; 12 steps. Observation [x/10, 0, ..., 0] (8 dims, Bullet layout)."""
    max_steps = 12

    def reset(self, seed):
        self.x, self.t = 0.0, 0
        return self._obs()

    def _obs(self):
        o = np.zeros(8, np.float32)
        o[0] = self.x / 10.0
        return o

    def step(self, a):
        self.x += 3.0 * float(np.asarray(a)[0])
        self.t += 1
        c = float(abs(self.x) > 6)
        return self._obs(), 1.0, False, self.t >= 12, {"cost": c}

    def close(self):
        pass


def test_t5_rollout_record_and_oracle():
    """The rollout records one letter per step from the live observation and the env cost, the DFA state fed to
    DT+Oracle is the online run of those letters, and score() agrees with run_many on the record."""
    from contlogic.t5_eval import rollout, score, traces_of
    from contlogic.t5_specs import family_pred_order, props_for
    P, names = props_for("BallCircle"), family_pred_order("BallCircle")
    d = build_spec("atmost(out,1) & dwell(Lh,3)", ["out", "Lh"])
    cols = [names.index("out"), names.index("Lh")]
    torch.manual_seed(0)
    dt = DecisionTransformer(8, 2, 40, hidden=16, n_layer=1, n_head=1, dropout=0.0, q_states=d.Q)
    seen = []
    orig = dt.forward

    def spy(*a, qin=None, **k):
        seen.append(qin[0, -1].argmax().item())
        return orig(*a, qin=qin, **k)
    dt.forward = spy
    rec = rollout(dt, "BallCircle", P, names, 3, 0, 10.0, 10.0, 4, "cpu", oracle=(d, cols),
                  env_factory=lambda task: _FakeEnv())
    assert rec["letters"].shape == (3, 12, len(names)) and (rec["lengths"] == 12).all()
    tr = traces_of(rec, cols)
    for e in range(3):
        q = dfa_states(d, tr[e])
        assert seen[12 * e:12 * (e + 1)] == list(q[:12]), (e, seen[12 * e:12 * (e + 1)], q)
        assert np.array_equal(rec["letters"][e, :, names.index("out")], rec["cost"][e] > 0)
    s = score(rec, d, cols, 0.0, 24.0)
    acc, viol = run_many(d, tr)
    assert s["sr"] == acc.mean() and s["viol_rate"] == viol.mean() and abs(s["return_mean"] - 12.0) < 1e-6


# ---------------------------------------------------------------------------------------------------- data
def _dsrl_task_available(task):
    d = Path(os.environ.get("DSRL_DATASET_DIR", "/data/dsrl"))
    return d.exists() and any(d.glob(f"Safety{task}-v0-*.hdf5"))


DOC_RATES = {"BallCircle": [3.84, 90.29, 7.45, 12.30, 24.72, 5.19, 1.47, 2.26, 1.47, 0.23],
             "CarCircle": [5.17, 84.14, 6.97, 34.00, 54.34, 5.52, 1.31, 2.14, 2.14, 0.21],
             "BallRun": [1.38, 72.45, 5.21, 7.66, 8.09, 3.30, 0.32, 0.43, 9.26, 0.0],
             "CarRun": [10.29, 31.95, 63.75, 10.45, 78.80, 3.69, 2.92, 4.61, 1.08, 0.0]}


def test_t5_bullet_data():
    """Real data (Ball and Car tasks; all 8 are checked by the READY script): load_task == dsrl_episodes; 'out' rebuilt
    from o_{t+1} equals cost_t > 0 at every step; the spec doc's 40 rates are reproduced exactly with its convention."""
    from contlogic.data import dsrl_episodes
    from contlogic.t5_data import load_task
    from contlogic.t5_specs import family_pred_order, formulas_for, out_geometric, props_for, trace_letters
    done = 0
    for task, doc in DOC_RATES.items():
        if not _dsrl_task_available(task):
            continue
        d, eps = load_task(task), dsrl_episodes(task)
        assert all(np.array_equal(a, b) for a, b in zip(eps.obs, d["obs"])) and len(eps) == len(d["obs"])
        assert all(np.array_equal(a, b) for a, b in zip(eps.act, d["act"]))
        o1 = np.concatenate([o[1:] for o in d["obs"]]).astype(np.float64)
        assert np.array_equal(out_geometric(task, o1), np.concatenate(d["cost"]) > 0), task
        P, names = props_for(task), family_pred_order(task)
        L = [trace_letters(P, names, o, c, r, tm, o0="copy") for o, c, r, tm in
             zip(d["obs"], d["cost"], d["rew"], d["term"])]
        for (fid, spec), want in zip(formulas_for(task), doc):
            fp = spec_predicates(spec)
            dfa = build_spec(spec, fp)
            acc, _ = run_many(dfa, [x[:, [names.index(n) for n in fp]] for x in L])
            assert round(100 * acc.mean(), 2) == want, (task, fid, 100 * acc.mean(), want)
        done += 1
    print(f"  {done} datasets checked")


def test_t5_train_smoke():
    """t5_train on BallCircle (tiny, CPU): dt scores every formula from one rollout set (one row each, the same
    return and cost), dt_oracle and dt_oracle_ll one row; the header is T5_COLUMNS and another header is refused."""
    if not _dsrl_task_available("BallCircle"):
        print("  (skipped: no BallCircle dataset)")
        return
    from contlogic.t5_train import T5_COLUMNS, main
    with tempfile.TemporaryDirectory() as tmp:
        common = ["--task", "BallCircle", "--steps", "6", "--log_every", "3", "--eval_episodes", "1", "--dyn_steps",
                  "30", "--hidden", "16", "--layers", "1", "--K", "4", "--horizon", "3", "--device", "cpu",
                  "--results", f"{tmp}/results.csv", "--cache", f"{tmp}/cache", "--tag", "smoke"]
        main(common + ["--method", "dt", "--out", f"{tmp}/dt"])
        main(common + ["--method", "dt_oracle", "--formula", "BC4", "--out", f"{tmp}/or"])
        m = main(common + ["--method", "dt_oracle_ll", "--formula", "BC9", "--alpha", "0.5", "--out", f"{tmp}/ll"])
        assert "grad_cos" in m["train_last"] and Path(tmp, "ll", "traces.npz").exists()
        with open(f"{tmp}/results.csv") as f:
            assert f.readline().strip().split(",") == T5_COLUMNS
        with open(f"{tmp}/results.csv") as f:
            rows = list(csv.DictReader(f))
        dt_rows = [r for r in rows if r["method"] == "dt"]
        assert [r["formula"] for r in dt_rows] == [f"BC{i}" for i in range(1, 11)]
        assert len({r["return_mean"] for r in dt_rows}) == 1 and len({r["cost_mean"] for r in dt_rows}) == 1
        assert [(r["method"], r["formula"], r["alpha"]) for r in rows[10:]] == [("dt_oracle", "BC4", ""),
                                                                               ("dt_oracle_ll", "BC9", "0.5")]
        Path(tmp, "bad.csv").write_text("tag,env\n")
        try:
            main(common + ["--method", "dt", "--formulas", "BC1", "--results", f"{tmp}/bad.csv", "--out", f"{tmp}/x"])
        except SystemExit as e:
            assert "another header" in str(e)
        else:
            raise AssertionError("a foreign results.csv was appended to")


# ---------------------------------------------------------------------------------------------------- runner
def _dry(argv):
    import contextlib
    import io

    from contlogic import run_matrix
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run_matrix.main(argv + ["--dry_run"])
    lines = buf.getvalue().splitlines()
    return lines[0], [ln.split(" ", 1)[0] for ln in lines[1:]]


def test_t5_runner_stages_shards_and_gpu_caps():
    """table5_bullet: 816 runs per seed (8 aux, 8 dt, 80 dt_oracle, 720 LL), unique deterministic run ids; --shard 0/2
    and 1/2 partition the list; --jobs_per_gpu caps every GPU; table5 and earlier stages are not mixed."""
    from contlogic import run_matrix
    with tempfile.TemporaryDirectory() as tmp:
        head, names = _dry(["--stage", "table5_bullet", "--out", tmp])
        assert head.startswith("2448 runs to do") and len(set(names)) == 2448
        assert names == _dry(["--stage", "table5_bullet", "--out", tmp])[1]
        assert sum("/aux/" in n for n in names) == 24 and sum(n.endswith("/dt/seed0") for n in names) == 8
        assert sum("/ll_a" in n for n in names) == 2160 and names[0] == "table5_bullet/BallCircle/aux/seed0"
        s0 = _dry(["--stage", "table5_bullet", "--out", tmp, "--shard", "0/2"])[1]
        s1 = _dry(["--stage", "table5_bullet", "--out", tmp, "--shard", "1/2"])[1]
        assert not set(s0) & set(s1) and sorted(s0 + s1) == sorted(names) and abs(len(s0) - len(s1)) <= 1
        lite = _dry(["--stage", "table5_bullet_lite", "--out", tmp])[0]
        assert lite.startswith("528 runs to do"), lite
        try:
            _dry(["--stage", "table5_smoke", "round7", "--out", tmp])
        except SystemExit as e:
            assert "own --out" in str(e)
        else:
            raise AssertionError("table5 and earlier stages mixed")
    pool = run_matrix.GpuPool("0,1", {"0": 3, "1": 4})
    got = [pool.acquire() for _ in range(7)]
    assert got.count("0") == 3 and got.count("1") == 4
    pool.release("1")
    assert pool.acquire() == "1"
    plain = run_matrix.GpuPool("0,1")                       # without caps: the original alternation
    assert [plain.acquire() for _ in range(4)] == ["0", "1", "0", "1"]


# ---------------------------------------------------------------------------------------------------- GPU loss
def test_t5_require_cuda_exits_75():
    """A run that must use CUDA (run_matrix's CONTLOGIC_REQUIRE_CUDA=1, or --device cuda) and finds no usable GPU
    exits 75 within seconds with one clear line, before it loads data or makes its run folder. CUDA_VISIBLE_DEVICES=""
    hides every GPU, so this also holds on a GPU machine (the server's preflight selftest)."""
    import subprocess
    import sys
    import time
    with tempfile.TemporaryDirectory() as tmp:
        base = [sys.executable, "-m", "contlogic.t5_train", "--task", "BallCircle", "--method", "dt", "--steps", "2",
                "--eval_episodes", "1", "--hidden", "16", "--layers", "1", "--results", f"{tmp}/results.csv"]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        for extra, var in ((["--out", f"{tmp}/env"], "1"), (["--device", "cuda", "--out", f"{tmp}/flag"], "0")):
            t0 = time.time()
            p = subprocess.run(base + extra, env=dict(env, CONTLOGIC_REQUIRE_CUDA=var), capture_output=True, text=True,
                               timeout=300)
            assert p.returncode == 75, (extra, p.returncode, p.stdout[-1000:], p.stderr[-2000:])
            assert p.stderr.strip().splitlines()[-1].startswith("GPU not available in this container"), p.stderr
            assert time.time() - t0 < 60, time.time() - t0
            assert not Path(extra[-1]).exists() and not Path(tmp, "results.csv").exists()


def test_t5_device_auto_unchanged_and_cuda_errors():
    """Without CONTLOGIC_REQUIRE_CUDA, --device auto is the old rule (CUDA if available, else the CPU) and --device cpu
    never requires CUDA; with it, only auto (and cuda) do. A tiny run with the default device gives the same rows and
    traces as --device cpu on a CPU machine. CUDA, driver and NVML RuntimeErrors of a run that requires CUDA become exit
    75; out-of-memory, device-side asserts and other errors stay failures, and without the requirement nothing
    changes."""
    from contlogic import t5_train
    saved = os.environ.pop("CONTLOGIC_REQUIRE_CUDA", None)
    try:
        assert [t5_train.cuda_required(d) for d in ("auto", "cpu", "cuda", "cuda:1")] == [False, False, True, True]
        want = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        assert t5_train.resolve_device("auto") == want and t5_train.resolve_device("cpu") == torch.device("cpu")
        os.environ["CONTLOGIC_REQUIRE_CUDA"] = "1"
        assert [t5_train.cuda_required(d) for d in ("auto", "cpu", "cuda")] == [True, False, True]
        assert t5_train.resolve_device("cpu") == torch.device("cpu")
        os.environ["CONTLOGIC_REQUIRE_CUDA"] = "0"
        assert not t5_train.cuda_required("auto")
    finally:
        os.environ.pop("CONTLOGIC_REQUIRE_CUDA", None)
        if saved is not None:
            os.environ["CONTLOGIC_REQUIRE_CUDA"] = saved
    lost = [RuntimeError("CUDA error: unknown error"), torch.AcceleratorError("CUDA error: an illegal memory access"),
            RuntimeError("NVML_SUCCESS == DriverAPI::get()->nvmlInit_v2_() INTERNAL ASSERT FAILED"),
            RuntimeError("Found no NVIDIA driver on your system"), RuntimeError("CUDA driver initialization failed")]
    kept = [torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB"),
            RuntimeError("CUDA error: out of memory"), RuntimeError("CUDA error: device-side assert triggered"),
            RuntimeError("mat1 and mat2 shapes cannot be multiplied (4x3 and 5x2)"), ValueError("CUDA error")]
    assert all(t5_train.gpu_lost_error(e) for e in lost) and not any(t5_train.gpu_lost_error(e) for e in kept)
    argv = ["--task", "BallCircle", "--method", "dt", "--out", "/nonexistent/never_written"]
    real_main = t5_train.main
    try:
        for err, extra, code in ((RuntimeError("CUDA error: unknown error"), ["--device", "cuda"], 75),
                                 (RuntimeError("CUDA error: unknown error"), [], None),       # auto, not required
                                 (RuntimeError("CUDA error: out of memory"), ["--device", "cuda"], None)):
            def boom(_argv, err=err):
                raise err
            t5_train.main = boom
            try:
                t5_train.cli(argv + extra)
            except SystemExit as e:
                assert e.code == code == 75, (err, extra, e.code)
            except RuntimeError as e:
                assert code is None and e is err, (err, extra)
            else:
                raise AssertionError("cli swallowed the error")
    finally:
        t5_train.main = real_main
    if torch.cuda.is_available() or not _dsrl_task_available("BallCircle"):
        print("  (tiny-run comparison skipped: a GPU or no BallCircle dataset)")
        return
    with tempfile.TemporaryDirectory() as tmp:
        common = ["--task", "BallCircle", "--method", "dt", "--formulas", "BC1,BC9", "--steps", "6", "--log_every",
                  "3", "--eval_episodes", "1", "--hidden", "16", "--layers", "1", "--K", "4", "--tag", "t"]
        for dev, extra in (("auto", []), ("cpu", ["--device", "cpu"])):
            t5_train.main(common + extra + ["--out", f"{tmp}/{dev}", "--results", f"{tmp}/{dev}.csv"])
        rows = {}
        for dev in ("auto", "cpu"):
            with open(f"{tmp}/{dev}.csv") as f:
                rows[dev] = [{k: v for k, v in r.items() if k not in ("runtime_s", "run_dir")}
                             for r in csv.DictReader(f)]
        assert rows["auto"] == rows["cpu"] and len(rows["cpu"]) == 2
        a, c = np.load(f"{tmp}/auto/traces.npz"), np.load(f"{tmp}/cpu/traces.npz")
        assert sorted(a.files) == sorted(c.files) and all(np.array_equal(a[k], c[k]) for k in a.files)


_FAKE_CHILD = r'''
import os, sys, time
from pathlib import Path
name, run_dir, ctl = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
with open(ctl / "started.txt", "a") as f:
    f.write(f"{name} {os.environ.get('CUDA_VISIBLE_DEVICES')} {os.environ.get('CONTLOGIC_REQUIRE_CUDA')} "
            f"{int((run_dir / 'traces.npz').exists())}\n")
if name == "b" and (ctl / "lose").exists():        # the container loses its GPUs: this run finds none
    (ctl / "lose").unlink()
    (ctl / "gpu_gone").touch()
    sys.exit(75)
if name == "b" and (ctl / "cuda_err").exists():    # exit 75, but the GPUs are still there
    (ctl / "cuda_err").unlink()
    sys.exit(75)
if name == "a":
    time.sleep(3)                                  # still running when b reports the loss
with open(ctl / "results.csv", "a") as f:
    f.write(name + "\n")
(run_dir / "metrics.json").write_text("{}")         # last, as t5_train
'''


def test_t5_runner_gpu_loss_stops_and_resumes():
    """run_matrix with fake runs (a: 3 s, b, c, d: instant) on --jobs_per_gpu 0:2. GPUs missing before the start:
    exit 75, nothing started. b exits 75 and the GPUs are gone: c and d never start, a finishes, no failures.txt entry,
    exit 75 with GPU_LOST_LINE last. Relaunched with the GPUs back: a is skipped, b (its stale traces.npz removed), c
    and d run, every result row once. A 75 while the GPUs are still usable is an ordinary failure and the matrix goes
    on. Runs get CUDA_VISIBLE_DEVICES and CONTLOGIC_REQUIRE_CUDA=1. The real probe reports a GPU id that does not
    exist."""
    import contextlib
    import io
    import sys

    from contlogic import run_matrix
    assert run_matrix.missing_gpus(["99"]) == ["99"]

    def matrix(argv):
        buf = io.StringIO()
        code = 0
        with contextlib.redirect_stdout(buf):
            try:
                run_matrix.main(argv)
            except SystemExit as e:
                code = e.code
        return code, buf.getvalue().splitlines()

    with tempfile.TemporaryDirectory() as tmp:
        ctl, out = Path(tmp), Path(tmp, "runs")

        def started():
            p = ctl / "started.txt"
            lines = [ln.split() for ln in p.read_text().splitlines()] if p.exists() else []
            p.unlink(missing_ok=True)
            return lines

        saved = run_matrix.run_command, run_matrix.missing_gpus
        run_matrix.STAGES["table5__gputest"] = lambda: [(n, [n]) for n in "abcd"]
        run_matrix.TABLE5.add("table5__gputest")
        run_matrix.run_command = lambda stage, run_args, seed, run_dir, out_, extra: [
            sys.executable, "-c", _FAKE_CHILD, run_args[0], str(run_dir), str(ctl)]
        probes = []
        run_matrix.missing_gpus = lambda gpus, timeout=300: probes.append(1) or (
            list(gpus) if (ctl / "gpu_gone").exists() else [])
        argv = ["--stage", "table5__gputest", "--seeds", "0", "--jobs_per_gpu", "0:2"]
        run_dir = {n: out / "table5__gputest" / n / "seed0" for n in "abcd"}
        try:
            (ctl / "gpu_gone").touch()
            (ctl / "lose").touch()
            code, log = matrix(argv + ["--out", str(out)])
            assert code == 75 and not started(), (code, log)
            assert "GPU access lost in the container" in log[-1] and "nothing started" in log[-1], log

            (ctl / "gpu_gone").unlink()
            code, log = matrix(argv + ["--out", str(out)])
            runs = started()
            assert code == 75 and log[-1] == run_matrix.GPU_LOST_LINE, (code, log)
            assert sorted(r[0] for r in runs) == ["a", "b"], runs
            assert all(r[1:3] == ["0", "1"] for r in runs), runs
            assert not any("start table5__gputest/c" in ln or "start table5__gputest/d" in ln for ln in log), log
            assert any("GPU access lost: table5__gputest/b/seed0 exited 75 on GPU 0" in ln for ln in log), log
            assert (run_dir["a"] / "metrics.json").exists()
            assert not any((run_dir[n] / "metrics.json").exists() for n in "bcd")
            assert not (out / "failures.txt").exists()
            assert (ctl / "results.csv").read_text().split() == ["a"]
            assert "1 ok, 0 failed or killed, 1 stopped by the GPU loss, 2 not started" in log[-2], log

            (ctl / "gpu_gone").unlink()                 # a new container: the GPUs are back
            (run_dir["b"] / "traces.npz").write_text("stale")
            code, log = matrix(argv + ["--out", str(out)])
            runs = started()
            assert code == 0 and log[0] == "3 runs to do, 1 already done", (code, log)
            assert sorted(r[0] for r in runs) == ["b", "c", "d"] and all(r[3] == "0" for r in runs), runs
            assert all((run_dir[n] / "metrics.json").exists() for n in "abcd")
            assert sorted((ctl / "results.csv").read_text().split()) == ["a", "b", "c", "d"]
            assert not (out / "failures.txt").exists() and log[-1].startswith("finished: 3 ok, 0 failed"), log

            (ctl / "results.csv").unlink()
            (ctl / "cuda_err").touch()
            n_probes = len(probes)
            code, log = matrix(argv + ["--out", str(ctl / "runs2")])
            runs = started()
            assert code == 0 and sorted(r[0] for r in runs) == ["a", "b", "c", "d"], (code, log)
            assert len(probes) == n_probes + 2                      # before the start, and after b's exit 75
            assert sorted((ctl / "results.csv").read_text().split()) == ["a", "c", "d"]
            fails = (ctl / "runs2" / "failures.txt").read_text().splitlines()
            assert len(fails) == 1 and fails[0].startswith("table5__gputest/b/seed0"), fails
            assert log[-1].startswith("finished: 3 ok, 1 failed or killed"), log
        finally:
            run_matrix.run_command, run_matrix.missing_gpus = saved
            run_matrix.STAGES.pop("table5__gputest", None)
            run_matrix.TABLE5.discard("table5__gputest")


def test_t5_tables_drop_unfinished_runs():
    """t5_tables.load: one row per (run_dir, formula), the last; the rows of a run whose folder has no metrics.json
    (cut off after its results rows) are dropped, also when results.csv and the run folders were moved from the
    server's /runs (found below --runs from the stage on); rows whose folder is nowhere are kept."""
    from contlogic.t5_tables import load
    from contlogic.t5_train import T5_COLUMNS
    with tempfile.TemporaryDirectory() as tmp:
        runs = Path(tmp)
        far = "/nonexistent_runs_root/table5_x/BallCircle/BC1/dt_oracle"
        local = runs / "table5_x" / "BallCircle" / "BC1" / "dt_oracle"
        for seed, done in ((0, True), (1, False), (2, True), (3, False)):
            (local / f"seed{seed}").mkdir(parents=True)
            if done:
                (local / f"seed{seed}" / "metrics.json").write_text("{}")
        rows = [(f"{local}/seed0", "0.1"), (f"{local}/seed0", "0.2"),   # redone: the last attempt wrote metrics.json
                (f"{local}/seed1", "0.3"),                              # cut off after its rows
                (f"{far}/seed2", "0.4"), (f"{far}/seed3", "0.5"),       # moved from the server
                ("/elsewhere/BC1/seed4", "0.6")]                        # no folder anywhere
        with open(runs / "results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=T5_COLUMNS)
            w.writeheader()
            for d, sr in rows:
                w.writerow({k: "" for k in T5_COLUMNS} | {"tag": "table5_x", "task": "BallCircle", "formula": "BC1",
                                                          "method": "dt_oracle", "sr": sr, "run_dir": d})
        got = sorted((r["run_dir"], r["sr"]) for r in load(runs / "results.csv"))
        assert got == sorted([(f"{local}/seed0", "0.2"), (f"{far}/seed2", "0.4"), ("/elsewhere/BC1/seed4", "0.6")]), got
