"""Checks of the pilot (pytest-compatible; also run by `python -m contlogic.selftest`)."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch

from contlogic import pointnav as pn
from contlogic.automata import SoftDFA, build_spec
from contlogic.data import Episodes, WindowSampler, annotate, pointnav_episodes, relabel_rewards
from contlogic.logic_loss import ImaginedLogicLoss, Lagrangian, probe_conditioning, target_conditioned_rtg
from contlogic.models import DecisionTransformer, DynamicsEnsemble, fit_dynamics

P = pn.PREDS


def lab(*sets, k=3):
    """lab({"H"}, set(), {"A"}) -> bool [3, k] in PointNav predicate order."""
    return np.array([[name in s for name in P[:k]] for s in sets], dtype=bool)


def test_monitors():
    d = build_spec("never(H)", P)
    assert d.accepting[d.run(lab(set(), set()))[-1]]
    assert not d.accepting[d.run(lab(set(), {"H"}, set()))[-1]]
    assert d.sinks.sum() == 1
    d = build_spec("eventually(A)", P)
    assert not d.accepting[d.run(lab(set(), {"B"}))[-1]]
    assert d.accepting[d.run(lab(set(), {"A"}, set()))[-1]]
    d = build_spec("seq(B,A)", P)
    assert d.accepting[d.run(lab({"B"}, set(), {"A"}))[-1]]
    assert not d.accepting[d.run(lab({"A"}, set(), {"B"}))[-1]]
    assert d.accepting[d.run(lab({"A"}, {"B"}, {"A"}))[-1]]
    assert d.accepting[d.run(lab({"A", "B"}))[-1]]           # both at once: F(B & F A) holds
    assert not d.sinks.any()
    d = build_spec("recover(H,2)", P)
    assert d.accepting[d.run(lab({"H"}, {"H"}, set(), {"H"}, {"H"}))[-1]]
    assert not d.accepting[d.run(lab({"H"}, {"H"}, {"H"}, set()))[-1]]


def test_product_spec():
    d = build_spec("eventually(A) & never(H)", P)
    assert d.accepting[d.run(lab(set(), {"A"}))[-1]]
    assert not d.accepting[d.run(lab({"H"}, {"A"}))[-1]]
    assert not d.accepting[d.run(lab(set(), {"B"}))[-1]]
    states_after_h = d.run(lab({"H"}))
    assert d.sinks[states_after_h[-1]]


def test_soft_dfa_matches_hard():
    rng = np.random.default_rng(0)
    for spec in ("eventually(A) & never(H)", "seq(B,A) & never(H)", "recover(H,3)"):
        d = build_spec(spec, P)
        soft = SoftDFA(d)
        labels = rng.random((30, 3)) < 0.3
        hard = d.run(labels)
        b = soft.onehot(torch.tensor([d.init]))
        for t in range(30):
            b = soft.step(b, torch.tensor(labels[t:t + 1], dtype=torch.float32))
            assert int(b.argmax()) == hard[t] and abs(float(b.max()) - 1) < 1e-4
        pv = soft.valuation_probs(torch.rand(5, 3))
        assert torch.allclose(pv.sum(-1), torch.ones(5), atol=1e-5)


def test_pointnav_torch_matches_numpy():
    rng = np.random.default_rng(1)
    s = rng.uniform(-1, 1, size=(50, 4))
    a = rng.uniform(-1.5, 1.5, size=(50, 2))
    ref = np.stack([pn.np_step(si, ai) for si, ai in zip(s, a)])
    out = pn.torch_step(torch.tensor(s), torch.tensor(a)).numpy()
    assert np.allclose(ref, out, atol=1e-6)
    soft = pn.soft_labels(torch.tensor(ref), tau=1e-3).numpy() > 0.5
    assert (soft == pn.labels(ref)).mean() > 0.98


def test_behaviours():
    spec = build_spec("eventually(A) & never(H)", P)
    order = build_spec("seq(B,A)", P)
    for kind, want_safe, want_order in (("direct", False, False), ("via_left", True, False), ("via_B", True, True)):
        eps = pointnav_episodes(40, f"{kind}:1", seed=3)
        _, acc, _ = annotate(eps, spec)
        _, acc_o, _ = annotate(eps, order)
        assert (acc.mean() > 0.9) == want_safe, (kind, acc.mean())
        assert (acc_o.mean() > 0.9) == want_order, (kind, acc_o.mean())
    eps = pointnav_episodes(60, "direct:0.5,via_left:0.5", seed=4)
    assert eps.returns()[np.array(eps.kinds) == "direct"].mean() > eps.returns()[np.array(eps.kinds) == "via_left"].mean()


def test_relabel():
    d = build_spec("eventually(A) & never(H)", P)
    eps = pointnav_episodes(30, "direct:0.5,via_B:0.5", seed=5)
    qs, acc, viol = annotate(eps, d)
    r2 = relabel_rewards(eps, qs, d, penalty=100.0, bonus=10.0)
    diff = r2.returns() - eps.returns()
    assert np.allclose(diff[viol], -100.0) and np.allclose(diff[acc], 10.0)


def _dt():
    torch.manual_seed(0)
    return DecisionTransformer(4, 2, max_ep_len=100, hidden=32, n_layer=2, n_head=2, dropout=0.0).eval()


def test_dt_causal_and_padding():
    dt = _dt()
    B, L = 2, 6
    S, A, R = torch.randn(B, L, 4), torch.rand(B, L, 2) * 2 - 1, torch.rand(B, L)
    T, M = torch.arange(L).repeat(B, 1), torch.ones(B, L)
    out = dt(S, A, R, T, M)
    S2 = S.clone()
    S2[:, -1] += 5.0
    A2 = A.clone()
    A2[:, -1] = 0.0                                          # the action of the last step must not matter for it
    out2 = dt(S2, A2, R, T, M)
    assert torch.allclose(out[:, :-1], out2[:, :-1], atol=1e-5)
    out3 = dt(S, A2, R, T, M)
    assert torch.allclose(out[:, -1], out3[:, -1], atol=1e-5)
    # left padding: the last prediction is the same with or without 3 padded steps in front
    pad = lambda x, v=0.0: torch.cat([torch.full_like(x[:, :3], v), x], dim=1)  # noqa: E731
    outp = dt(pad(S), pad(A), pad(R), pad(T, 0).long(), torch.cat([torch.zeros(B, 3), M], dim=1))
    assert torch.allclose(out[:, -1], outp[:, -1], atol=1e-5)


def test_logic_loss_gradient_and_direction():
    """With the true model, the safe loss is higher for an action pushing into H than for one pushing away."""
    d = build_spec("eventually(A) & never(H)", P)
    eps = pointnav_episodes(20, "direct:1", seed=6)
    qs, _, _ = annotate(eps, d)
    sampler = WindowSampler(eps, qs, K=5, rtg_scale=60.0, max_ep_len=100)
    batch = sampler.sample(8, np.random.default_rng(0), "cpu")
    dt = DecisionTransformer(4, 2, 100, hidden=32, n_layer=1, n_head=1, dropout=0.0)
    loss_fn = ImaginedLogicLoss(d, lambda s: pn.soft_labels(s, 0.05),
                                lambda s, a: (pn.torch_step(s, a), pn.torch_reward(pn.torch_step(s, a)),
                                              torch.zeros(s.shape[0])),
                                horizon=4, target="safe", rtg_scale=60.0, max_ep_len=100)
    pred = dt(batch["states"], batch["actions"], batch["rtg"], batch["timesteps"], batch["mask"])
    loss, stats = loss_fn(dt, batch, pred[:, -1])
    loss.backward()
    assert torch.isfinite(loss)
    assert sum(float(p.grad.abs().sum()) for p in dt.parameters() if p.grad is not None) > 0
    # a state just outside H, moving towards it vs away from it
    s = torch.tensor([[-0.32, -0.32, 0.6, 0.6]])
    toward, away = torch.tensor([[1.0, 1.0]]), torch.tensor([[-1.0, -1.0]])
    b = {"states": s[:, None], "actions": torch.zeros(1, 1, 2), "rtg": torch.ones(1, 1),
         "timesteps": torch.zeros(1, 1, dtype=torch.long), "mask": torch.ones(1, 1), "q": torch.tensor([d.init])}
    still = DecisionTransformer(4, 2, 100, hidden=8, n_layer=1, n_head=1, dropout=0.0)
    with torch.no_grad():
        still.head.weight.zero_()
        still.head.bias.zero_()                              # later actions 0: the effect comes from a_t only
    l_toward, _ = loss_fn(still, b, toward)
    l_away, _ = loss_fn(still, b, away)
    assert float(l_toward) > float(l_away) + 0.1, (float(l_toward), float(l_away))


def test_rtg_shift_matches_evaluation():
    """Shifted dataset rtg = the rtg the evaluation loop feeds after the same history: G_target - sum_{i<t} r_i."""
    rew = np.array([0.0, 1.0, 0.0, 2.0, 1.0, 1.0, 0.0, 3.0], np.float32)
    T, scale, g_target = len(rew), 4.0, 11.0                     # episode return 8
    eps = Episodes([np.zeros((T + 1, 1), np.float32)], [np.zeros((T, 1), np.float32)], [rew],
                   [np.zeros((T + 1, 1), bool)])
    sampler = WindowSampler(eps, [np.zeros(T + 1, np.int64)], K=5, rtg_scale=scale, max_ep_len=50)
    b = sampler.sample(64, np.random.default_rng(0), "cpu")
    assert torch.allclose(b["ep_return"], torch.full((64,), 8.0 / scale))
    shifted = target_conditioned_rtg(b["rtg"], b["ep_return"], g_target / scale, b["mask"])
    # the evaluation loop (evaluate._episode): rtg_0 = G_target / scale, then rtg_{t+1} = rtg_t - r_t / scale
    eval_rtg = [g_target / scale]
    for r in rew:
        eval_rtg.append(eval_rtg[-1] - r / scale)
    for i in range(64):
        valid = b["mask"][i].bool()
        ts = b["timesteps"][i][valid].numpy()
        assert np.allclose(shifted[i][valid].numpy(), np.array(eval_rtg)[ts], atol=1e-6)
        assert np.allclose(shifted[i][valid].numpy(), (g_target - np.concatenate([[0], np.cumsum(rew)])[ts]) / scale,
                           atol=1e-6)
        assert float(shifted[i][~valid].abs().sum()) == 0.0      # padding untouched


def test_lagrangian_update():
    lag = Lagrangian(delta=0.02, lambda_init=0.1, lambda_lr=0.1, lambda_max=10.0)
    lams = [lag.update(0.5) for _ in range(5)]
    assert all(b > a for a, b in zip([0.1] + lams, lams)), lams                 # c > delta: rises
    assert abs(lams[-1] - (0.1 + 5 * 0.1 * 0.48)) < 1e-9
    for _ in range(300):
        lag.update(1.0)
    assert lag.lam == 10.0                                                      # clipped at lambda_max
    for _ in range(5100):
        lag.update(0.0)                                         # c < delta: falls by 0.002 a step ...
    assert lag.lam == 0.0                                                       # ... to 0 and stays there
    lag.update(0.02)
    assert lag.lam == 0.0


def _old_imagined_loss(fn, dt, batch, a_anchor):
    """ImaginedLogicLoss.__call__ as it was before imag_cond (frozen copy): the reference for imag_cond=data."""
    sink = fn.soft.sink
    live = sink[batch["q"]] < 0.5
    idx = live.nonzero(as_tuple=True)[0]
    S = batch["states"][idx]
    A = torch.cat([batch["actions"][idx, :-1], a_anchor[idx].unsqueeze(1)], dim=1)
    R = batch["rtg"][idx]
    TS = batch["timesteps"][idx]
    M = batch["mask"][idx]
    belief = fn.soft.onehot(batch["q"][idx])
    s, a, rtg, t = S[:, -1], A[:, -1], R[:, -1], TS[:, -1]
    uncert = []
    for h in range(fn.H):
        s_next, r_hat, u = fn.dynamics(s, a)
        belief = fn.soft.step(belief, fn.predicates(s_next))
        uncert.append(u)
        if h == fn.H - 1:
            s = s_next
            break
        rtg_next = rtg - r_hat / fn.rtg_scale if fn.imag_rtg == "model" else rtg
        t_next = (t + 1).clamp(max=fn.max_ep_len - 1)
        S = torch.cat([S[:, 1:], s_next.unsqueeze(1)], dim=1)
        A = torch.cat([A[:, 1:], torch.zeros_like(a).unsqueeze(1)], dim=1)
        R = torch.cat([R[:, 1:], rtg_next.unsqueeze(1)], dim=1)
        TS = torch.cat([TS[:, 1:], t_next.unsqueeze(1)], dim=1)
        M = torch.cat([M[:, 1:], torch.ones_like(M[:, :1])], dim=1)
        a = dt(S, A, R, TS, M)[:, -1]
        A = torch.cat([A[:, :-1], a.unsqueeze(1)], dim=1)
        s, rtg, t = s_next, rtg_next, t_next
    p = 1.0 - belief @ sink
    u_mean = torch.stack(uncert, dim=1).mean(dim=1)
    return -torch.log(p.clamp(min=fn.eps)).mean() + fn.uncert_coef * u_mean.mean(), float(p.detach().mean())


def _pn_loss(**kw):
    d = build_spec("eventually(A) & never(H)", P)
    eps = pointnav_episodes(30, "direct:0.6,via_left:0.4", seed=8)
    qs, _, _ = annotate(eps, d)
    sampler = WindowSampler(eps, qs, K=5, rtg_scale=60.0, max_ep_len=100)
    dyn = lambda s, a: (pn.torch_step(s, a), pn.torch_reward(pn.torch_step(s, a)), a.pow(2).sum(-1))  # noqa: E731
    fn = ImaginedLogicLoss(d, lambda s: pn.soft_labels(s, 0.05), dyn, horizon=4, target="safe", rtg_scale=60.0,
                           max_ep_len=100, uncert_coef=0.1, **kw)
    return eps, sampler, fn


def test_imag_cond_data_reproduces_old_loss():
    eps, sampler, fn = _pn_loss(imag_cond="data", target_return=55.0)
    batch = sampler.sample(16, np.random.default_rng(3), "cpu")
    torch.manual_seed(1)
    dt = DecisionTransformer(4, 2, 100, hidden=32, n_layer=2, n_head=1, dropout=0.0)
    pred = dt(batch["states"], batch["actions"], batch["rtg"], batch["timesteps"], batch["mask"])
    old, old_p = _old_imagined_loss(fn, dt, batch, pred[:, -1])
    new, stats = fn(dt, batch, pred[:, -1])
    assert torch.equal(old, new), (float(old), float(new))
    assert stats["logic_p"] == old_p and abs(stats["logic_c"] - (1 - old_p)) < 1e-6
    # target conditioning with G_target = the episode's own return is the same rollout (the anchor is recomputed
    # by the same deterministic DT on the same window)
    i = int((fn.soft.sink[batch["q"]] < 0.5).nonzero()[0, 0])        # a live window
    one = {k: v[i:i + 1] for k, v in batch.items()}
    _, _, fn_t = _pn_loss(imag_cond="target", target_return=float(one["ep_return"][0]) * 60.0)
    p1 = dt(one["states"], one["actions"], one["rtg"], one["timesteps"], one["mask"])[:, -1]
    l_data, _ = fn_t(dt, one, p1, cond="data")
    l_target, _ = fn_t(dt, one, p1)
    assert torch.allclose(l_data, l_target, atol=1e-6), (float(l_data), float(l_target))
    # with a different target the anchor and the rollout change, and the gradient reaches the DT
    _, _, fn_hi = _pn_loss(imag_cond="target", target_return=200.0)
    dt.zero_grad()
    l_hi, _ = fn_hi(dt, batch, pred[:, -1].detach())
    l_hi.backward()
    assert not torch.allclose(l_hi, new)
    assert sum(float(p.grad.abs().sum()) for p in dt.parameters() if p.grad is not None) > 0
    probe = probe_conditioning(dt, fn_hi, batch)
    assert 0.0 <= probe["logic_p_data"] <= 1.0 and 0.0 <= probe["logic_p_target"] <= 1.0
    assert abs(probe["logic_p_data"] - old_p) < 1e-6                 # dropout 0: eval mode changes nothing here


def test_dynamics_fit():
    eps = pointnav_episodes(120, "direct:0.4,via_left:0.3,via_B:0.3", seed=7)
    model = DynamicsEnsemble(4, 2, E=3, hidden=64, layers=2)
    rep = fit_dynamics(model, eps.subset(range(100)), eps.subset(range(100, 120)), steps=1500, batch=256, lr=1e-3,
                       device="cpu")
    assert rep["dyn_one_step_nmse"] < 0.1, rep
    assert rep["dyn_H10_relative"] < 0.5, rep


def test_train_smoke_all_methods():
    from contlogic.train import main
    with tempfile.TemporaryDirectory() as tmp:
        common = ["--env", "pointnav", "--pn_episodes", "60", "--steps", "30", "--log_every", "10", "--eval_episodes",
                  "3", "--dyn_steps", "100", "--value_steps", "50", "--hidden", "32", "--layers", "1", "--K", "5",
                  "--results", f"{tmp}/r.csv", "--cache", f"{tmp}/cache", "--device", "cpu"]
        runs = [["--spec", "eventually(A) & never(H)", "--method", m] for m in ("dt", "dt_filter", "dt_relabel")]
        runs += [["--spec", "eventually(A) & never(H)", "--method", "dt_ll", "--alpha", "0.3", "--target", t,
                  "--horizon", "3"] for t in ("safe", "value")]
        runs += [["--spec", "eventually(A) & never(H)", "--method", "dt_ll", "--alpha", "0.3", "--model", "oracle",
                  "--horizon", "3"],
                 ["--spec", "seq(B,A)", "--method", "dt_ll", "--alpha", "0.3", "--target", "accept", "--horizon", "3"],
                 ["--spec", "eventually(A) & never(H)", "--method", "dt_ll", "--alpha", "0.03", "--target", "safe",
                  "--horizon", "5", "--logic_every", "2", "--logspace"],
                 ["--spec", "eventually(A) & never(H)", "--method", "dt_ll", "--alpha", "0.3", "--target", "value",
                  "--horizon", "3", "--logspace"],
                 ["--spec", "eventually(A) & never(H)", "--method", "dt_ll", "--target", "safe", "--horizon", "3",
                  "--imag_cond", "target", "--lagrangian", "--logic_every", "2"]]
        ms = []
        for i, r in enumerate(runs):
            m = main(common + r + ["--out", f"{tmp}/run{i}"])
            assert 0.0 <= m["eval"]["sat_rate"] <= 1.0
            ms.append(m)
        for m in ms[-3:-1]:                                      # the log-space runs
            assert m["config"]["logspace"] and 0.0 <= m["train_last"]["logic_p"] <= 1.0
            assert np.isfinite(m["train_last"]["logic"]) and "logic_p_lt_eps" in m["train_last"]
        lag = ms[-1]                                             # the last run: target conditioning + Lagrangian
        assert lag["final_lambda"] is not None and 0.0 <= lag["final_lambda"] <= 10.0
        assert set(lag["probe"]) >= {"logic_p_data", "logic_p_target"}
        with open(f"{tmp}/run{len(runs) - 1}/train_log.csv") as f:
            assert {"lambda", "logic_c", "logic_p"} <= set(f.readline().strip().split(","))
        import csv
        with open(f"{tmp}/r.csv") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == len(runs)
        assert [r["logspace"] for r in rows] == ["", "", ""] + ["0"] * 4 + ["1", "1", "0"]


def _dsrl_available():
    d = Path(os.environ.get("DSRL_DATASET_DIR", "/data/dsrl"))
    return d.exists() and any(d.glob("SafetyBallCircle-v0-*.hdf5"))


def test_dsrl_ballcircle():
    if not _dsrl_available():
        print("  (skipped: no BallCircle dataset in $DSRL_DATASET_DIR)")
        return
    from contlogic.data import dsrl_episodes
    eps = dsrl_episodes("BallCircle")
    assert len(eps) == 886 and eps.state_dim == 8 and eps.act_dim == 2
    assert np.abs(np.concatenate(eps.act)).max() <= 1.0
    frac_out = np.concatenate([lab[1:, 0] for lab in eps.labels]).mean()
    assert 0.2 < frac_out < 0.23, frac_out
    _, acc, _ = annotate(eps, build_spec("never(out)", ["out"]))
    _, acc5, _ = annotate(eps, build_spec("recover(out,5)", ["out"]))
    assert 0.03 < acc.mean() < 0.05 and 0.06 < acc5.mean() < 0.09, (acc.mean(), acc5.mean())


def test_dsrl_smoke_run():
    if not _dsrl_available():
        print("  (skipped: no BallCircle dataset in $DSRL_DATASET_DIR)")
        return
    from contlogic.train import main
    with tempfile.TemporaryDirectory() as tmp:
        m = main(["--env", "dsrl", "--task", "BallCircle", "--spec", "recover(out,5)", "--method", "dt_ll",
                  "--alpha", "0.3", "--target", "value", "--horizon", "3", "--steps", "20", "--log_every", "10",
                  "--eval_episodes", "1", "--dyn_steps", "50", "--clf_steps", "50", "--value_steps", "50",
                  "--hidden", "32", "--layers", "1", "--K", "5", "--out", f"{tmp}/run", "--device", "cpu"])
        assert 0.0 <= m["eval"]["norm_cost"] and "pred_balanced_acc" in m["aux"]
        print("  " + json.dumps({k: round(v, 3) for k, v in m["aux"].items()}))
        # the log-space loss with the classifier's logits (CarCircle when its dataset is there, else BallCircle)
        task = "CarCircle" if _dsrl_task_available("CarCircle") else "BallCircle"
        m = main(["--env", "dsrl", "--task", task, "--spec", "never(out)", "--method", "dt_ll", "--alpha", "0.1",
                  "--target", "safe", "--horizon", "6", "--logic_every", "2", "--logspace", "--steps", "10",
                  "--log_every", "10", "--eval_episodes", "1", "--dyn_steps", "50", "--clf_steps", "50",
                  "--hidden", "32", "--layers", "1", "--K", "5", "--out", f"{tmp}/run_log", "--device", "cpu"])
        assert m["config"]["logspace"] and np.isfinite(m["train_last"]["logic"]) and m["eval"]["n_episodes"] == 1


# ---------------------------------------------------------------------------------------------------- dt_cost
def _old_dt_forward(dt, states, actions, rtg, timesteps, mask):
    """DecisionTransformer.forward as it was before the cost token (frozen copy): the reference for cost_token=False."""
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


def test_step_costs_and_cost_to_go():
    from contlogic.data import step_costs
    # PointNav: c_t = 1 if o_{t+1} is inside H (what evaluate_pointnav counts as cost)
    eps = pointnav_episodes(12, "direct:0.5,via_left:0.5", seed=11)
    costs = step_costs(eps)
    for o, c in zip(eps.obs, costs):
        assert c.shape == (len(o) - 1,) and c.dtype == np.float32
        assert np.array_equal(c, np.array([float(pn.labels(s)[2]) for s in o[1:]], np.float32))
    assert sum(float(c.sum()) for c in costs) > 0                       # direct episodes cross H
    # DSRL-like episodes: the stored cost signal is used as it is
    T = 9
    cost = np.array([0, 1, 1, 0, 0, 2, 0, 1, 0], np.float32)
    rew = np.arange(T, dtype=np.float32)
    lab = np.zeros((T + 1, 1), bool)
    lab[1:, 0] = cost > 0
    deps = Episodes([np.random.default_rng(0).normal(size=(T + 1, 3)).astype(np.float32)],
                    [np.zeros((T, 2), np.float32)], [rew], [lab], [cost], ["dsrl"])
    assert np.array_equal(step_costs(deps)[0], cost)
    # cost-to-go tokens: C_t = sum_{i>=t} c_i / cost_scale, padding 0; every other key as without costs, same rng use
    qs = [np.zeros(T + 1, np.int64)]
    plain = WindowSampler(deps, qs, K=4, rtg_scale=10.0, max_ep_len=50)
    withc = WindowSampler(deps, qs, K=4, rtg_scale=10.0, max_ep_len=50, costs=step_costs(deps), cost_scale=5.0)
    rng_a, rng_b = np.random.default_rng(7), np.random.default_rng(7)
    a, b = plain.sample(32, rng_a, "cpu"), withc.sample(32, rng_b, "cpu")
    assert "ctg" not in a and set(b) == set(a) | {"ctg"}
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert rng_a.integers(1 << 30) == rng_b.integers(1 << 30)
    ctg_ref = np.cumsum(cost[::-1])[::-1] / 5.0
    assert np.allclose(ctg_ref * 5.0, [5, 5, 4, 3, 3, 3, 1, 1, 0])
    for i in range(32):
        valid = b["mask"][i].bool()
        ts = b["timesteps"][i][valid].numpy()
        assert np.allclose(b["ctg"][i][valid].numpy(), ctg_ref[ts], atol=1e-7)
        assert float(b["ctg"][i][~valid].abs().sum()) == 0.0


def test_dt_cost_token_absent_by_default():
    """cost_token=False: no new parameter, same initialisation, and the output of the pre-dt_cost forward pass."""
    torch.manual_seed(3)
    plain = DecisionTransformer(4, 2, max_ep_len=60, hidden=32, n_layer=2, n_head=2, dropout=0.1)
    torch.manual_seed(3)
    costed = DecisionTransformer(4, 2, max_ep_len=60, hidden=32, n_layer=2, n_head=2, dropout=0.1, cost_token=True)
    assert plain.embed_C is None and not any(k.startswith("embed_C") for k in plain.state_dict())
    sd_p, sd_c = plain.state_dict(), costed.state_dict()
    assert set(sd_c) == set(sd_p) | {"embed_C.weight", "embed_C.bias"}
    assert all(torch.equal(sd_p[k], sd_c[k]) for k in sd_p)             # the cost token is initialised last
    B, L = 3, 7
    g = torch.Generator().manual_seed(0)
    S, A, R = torch.randn(B, L, 4, generator=g), torch.rand(B, L, 2, generator=g) * 2 - 1, torch.rand(B, L, generator=g)
    T = torch.arange(L).repeat(B, 1)
    M = torch.ones(B, L)
    M[0, :3] = 0.0
    for mode in ("eval", "train"):                                      # train: same dropout masks from the same seed
        getattr(plain, mode)()
        torch.manual_seed(5)
        ref = _old_dt_forward(plain, S, A, R, T, M)
        torch.manual_seed(5)
        out = plain(S, A, R, T, M)
        assert torch.equal(ref, out), mode
    plain.eval()
    costed.eval()
    C = torch.rand(B, L, generator=g)
    # a zero cost embedding gives back the plain DT exactly; a non-zero one makes the cost-to-go matter
    with torch.no_grad():
        costed.embed_C.weight.zero_()
        costed.embed_C.bias.zero_()
    assert torch.equal(costed(S, A, R, T, M, ctg=C), plain(S, A, R, T, M))
    with torch.no_grad():
        costed.embed_C.weight.normal_()
    assert not torch.allclose(costed(S, A, R, T, M, ctg=C), costed(S, A, R, T, M, ctg=C + 1.0))
    for call in (lambda: costed(S, A, R, T, M), lambda: plain(S, A, R, T, M, ctg=C)):
        try:
            call()
        except ValueError:
            continue
        raise AssertionError("a missing or unexpected ctg must be refused")


class _RecordingDT(torch.nn.Module):
    """Stands in for a DT in the evaluation loop: records the last state and cost-to-go token of every call."""

    def __init__(self, action, act_dim=2, max_ep_len=200):
        super().__init__()
        self.act_dim, self.max_ep_len = act_dim, max_ep_len
        self.action = torch.tensor(action, dtype=torch.float32)
        self.seen = []

    def forward(self, states, actions, rtg, timesteps, mask, ctg=None):
        self.seen.append((states[0, -1].numpy().copy(), None if ctg is None else float(ctg[0, -1]),
                          None if ctg is None else ctg.shape))
        return self.action.expand(states.shape[0], states.shape[1], self.act_dim)


def test_eval_target_cost_decrement():
    from contlogic.evaluate import _episode, evaluate_pointnav
    dfa = build_spec("never(out)", ["out"])
    step_cost = [0.0, 1.0, 1.0, 0.0, 2.0, 0.0, 1.0]
    state = {"t": 0}

    def reset():
        state["t"] = 0
        return np.zeros(3, np.float32)

    def step(a):
        c = step_cost[state["t"]]
        state["t"] += 1
        return np.full(3, state["t"], np.float32), 1.0, state["t"] == len(step_cost), {"cost": c}

    label = lambda s, info: np.array([bool(info and info.get("cost", 0) > 0)])  # noqa: E731
    dt = _RecordingDT([0.0, 0.0])
    _episode(dt, reset, step, label, dfa, 10.0, 5.0, 4, "cpu", 50, target_cost=3.0, cost_scale=2.0)
    want = (3.0 - np.concatenate([[0.0], np.cumsum(step_cost)[:-1]])) / 2.0   # C_t = (C* - sum_{i<t} c_i) / scale
    assert np.allclose([c for _, c, _ in dt.seen], want), [c for _, c, _ in dt.seen]
    assert want[-1] < 0                                                        # not clipped at 0
    assert all(shape[1] == min(t + 1, 4) for t, (_, _, shape) in enumerate(dt.seen))   # context of K tokens
    dt = _RecordingDT([0.0, 0.0])
    _episode(dt, reset, step, label, dfa, 10.0, 5.0, 4, "cpu", 50)
    assert all(c is None for _, c, _ in dt.seen)                       # no target cost: the DT gets no ctg
    # PointNav: the observed cost is "inside H" after the step; head straight through H from the start corner
    dt = _RecordingDT([1.0, 1.0])
    evaluate_pointnav(dt, build_spec("eventually(A) & never(H)", P), 50.0, 60.0, 5, "cpu", 1, 0, target_cost=0.0,
                      cost_scale=4.0)
    in_h = np.array([float(pn.labels(s)[2]) for s, _, _ in dt.seen])  # o_t is the last state of call t
    assert in_h[0] == 0 and in_h.sum() > 0 and len(dt.seen) == pn.HORIZON
    want = -np.cumsum(in_h) / 4.0                                       # C_t = (0 - sum_{1<=i<=t} H(o_i)) / scale
    assert np.allclose([c for _, c, _ in dt.seen], want)


def test_train_smoke_dt_cost():
    from contlogic import summarize
    from contlogic.train import RESULT_COLUMNS, main
    with tempfile.TemporaryDirectory() as tmp:
        common = ["--env", "pointnav", "--pn_episodes", "60", "--steps", "30", "--log_every", "10", "--eval_episodes",
                  "3", "--hidden", "32", "--layers", "1", "--K", "5", "--spec", "eventually(A) & never(H)",
                  "--results", f"{tmp}/results.csv", "--device", "cpu", "--tag", "t"]
        m = main(common + ["--method", "dt_cost", "--target_cost", "2", "--out", f"{tmp}/cost"])
        assert m["config"]["method"] == "dt_cost" and m["data"]["target_cost"] == 2.0
        assert m["data"]["cost_scale"] >= 1.0 and 0.0 <= m["eval"]["sat_rate"] <= 1.0
        md = main(common + ["--method", "dt", "--out", f"{tmp}/dt"])
        assert "cost_scale" not in md["data"]
        import csv
        with open(f"{tmp}/results.csv") as f:
            rows = list(csv.DictReader(f))
        assert list(rows[0]) == RESULT_COLUMNS
        assert [(r["method"], r["target_cost"]) for r in rows] == [("dt_cost", "2.0"), ("dt", "")]
        summarize.main(["--out", tmp])
        text = Path(tmp, "summary.md").read_text()
        assert "dt_cost (CDT-lite) C=2.0" in text and "| dt |" in text


def _dsrl_task_available(task):
    d = Path(os.environ.get("DSRL_DATASET_DIR", "/data/dsrl"))
    return d.exists() and any(d.glob(f"Safety{task}-v0-*.hdf5"))


def test_dsrl_more_tasks():
    """The loader on four more Bullet-Safety-Gym tasks (numbers in contlogic/docs/dsrl_tasks.md)."""
    from contlogic.data import dsrl_episodes, step_costs
    expect = {"BallRun": (940, 7, 2, 100), "CarCircle": (1450, 8, 2, 300), "CarRun": (651, 7, 2, 200),
              "DroneCircle": (1923, 18, 4, 300)}
    never = build_spec("never(out)", ["out"])
    for task, (n, ds, da, T) in expect.items():
        if not _dsrl_task_available(task):
            print(f"  (skipped {task}: no dataset in $DSRL_DATASET_DIR)")
            continue
        eps = dsrl_episodes(task)
        assert (len(eps), eps.state_dim, eps.act_dim) == (n, ds, da), (task, len(eps), eps.state_dim, eps.act_dim)
        assert max(len(a) for a in eps.act) == T and np.abs(np.concatenate(eps.act)).max() <= 1.0
        for lab, c, c2 in zip(eps.labels, eps.cost, step_costs(eps)):
            assert np.array_equal(lab[1:, 0], c > 0) and np.array_equal(c, c2)
        _, acc, viol = annotate(eps, never)
        assert 0.0 < acc.mean() < 0.2 and np.array_equal(acc, ~viol), (task, acc.mean())


def test_dsrl_dt_cost_smoke():
    if not _dsrl_available():
        print("  (skipped: no BallCircle dataset in $DSRL_DATASET_DIR)")
        return
    from contlogic.train import main
    with tempfile.TemporaryDirectory() as tmp:
        m = main(["--env", "dsrl", "--task", "BallCircle", "--spec", "never(out)", "--method", "dt_cost", "--steps",
                  "20", "--log_every", "10", "--eval_episodes", "1", "--hidden", "32", "--layers", "1", "--K", "5",
                  "--out", f"{tmp}/run", "--device", "cpu"])
        assert m["data"]["cost_scale"] > 1.0 and m["eval"]["n_episodes"] == 1 and m["eval"]["norm_cost"] >= 0.0


# ---------------------------------------------------------------------------------------------------- log space
def test_logit_sources_match_probabilities():
    """The logits of every predicate source give back its probabilities; log V gives back V (0 in sinks)."""
    from contlogic.models import PredicateClassifier, SatisfactionValue
    s = torch.tensor(np.random.default_rng(12).uniform(-1, 1, size=(50, 4)), dtype=torch.float32)
    # allclose, not equal: sigmoid of the stacked logits and the stack of per-column sigmoids can differ in the last
    # bit on other CPUs (seen on Kaggle)
    assert torch.allclose(torch.sigmoid(pn.soft_label_logits(s, 0.05)), pn.soft_labels(s, 0.05), rtol=1e-6, atol=1e-7)
    torch.manual_seed(0)
    clf = PredicateClassifier(4, 3, hidden=16)
    assert torch.allclose(torch.sigmoid(clf.logits(s)), clf(s), rtol=1e-6, atol=1e-7)
    d = build_spec("eventually(A) & never(H)", P)
    value = SatisfactionValue(4, d.Q, d.sinks, hidden=16)
    v, logv = value.all_states(s), value.log_all_states(s)
    alive = torch.tensor(~d.sinks)
    assert torch.allclose(logv[:, alive].exp(), v[:, alive], rtol=1e-5, atol=1e-7)
    assert bool((v[:, ~alive] == 0).all()) and bool((logv[:, ~alive] < -1e29).all())


def test_logspace_matches_linear():
    """(a) On inputs where p > 1e-3, the log-space run and loss equal the probability-space ones."""
    from contlogic.models import SatisfactionValue
    g = torch.Generator().manual_seed(0)
    for spec in ("eventually(A) & never(H)", "seq(B,A) & never(H)", "recover(H,3)"):
        d = build_spec(spec, P)
        soft = SoftDFA(d)
        q0 = torch.randint(d.Q, (64,), generator=g)
        b, log_b = soft.onehot(q0), soft.log_onehot(q0)
        for _ in range(12):
            logits = torch.rand(64, 3, generator=g) * 8 - 4                   # probabilities in [0.018, 0.982]
            b = soft.step(b, torch.sigmoid(logits))
            log_b = soft.log_step(log_b, logits)
            assert torch.allclose(log_b.exp(), b, atol=1e-6, rtol=1e-5), spec
        for keep in (1.0 - soft.sink, soft.acc):
            mass = b @ keep
            ok = mass > 1e-3
            assert torch.allclose(SoftDFA.log_mass(log_b, keep)[ok], mass[ok].log(), atol=1e-5), spec
    # the whole loss, window by window (single-window batches, so that the windows with p > 1e-3 can be picked)
    d = build_spec("eventually(A) & never(H)", P)
    eps = pointnav_episodes(30, "direct:0.6,via_left:0.4", seed=8)
    qs, _, _ = annotate(eps, d)
    sampler = WindowSampler(eps, qs, K=5, rtg_scale=60.0, max_ep_len=100)
    batch = sampler.sample(24, np.random.default_rng(4), "cpu")
    dyn = lambda s, a: (pn.torch_step(s, a), pn.torch_reward(pn.torch_step(s, a)), torch.zeros(s.shape[0]))  # noqa
    torch.manual_seed(2)
    value = SatisfactionValue(4, d.Q, d.sinks, hidden=16)
    dt = DecisionTransformer(4, 2, 100, hidden=32, n_layer=1, n_head=1, dropout=0.0)
    compared = 0
    for target in ("safe", "value", "accept"):
        kw = dict(horizon=6, target=target, value=value, rtg_scale=60.0, max_ep_len=100)
        lin = ImaginedLogicLoss(d, lambda s: pn.soft_labels(s, 0.05), dyn, **kw)
        log = ImaginedLogicLoss(d, lambda s: pn.soft_labels(s, 0.05), dyn, logspace=True,
                                predicate_logits=lambda s: pn.soft_label_logits(s, 0.05), **kw)
        for i in range(24):
            one = {k: v[i:i + 1] for k, v in batch.items()}
            if bool(lin.soft.sink[one["q"]][0] > 0.5):
                continue
            a = dt(one["states"], one["actions"], one["rtg"], one["timesteps"], one["mask"])[:, -1]
            l_lin, s_lin = lin(dt, one, a)
            l_log, s_log = log(dt, one, a)
            if s_log["logic_p"] > 1e-3:
                assert torch.allclose(l_log, l_lin, atol=1e-5), (target, float(l_log), float(l_lin))
                assert abs(s_log["logic_p"] - s_lin["logic_p"]) < 1e-5 * max(1.0, s_lin["logic_p"])
                compared += 1
    assert compared >= 20, compared


def _deep_in_h_setup(logspace):
    d = build_spec("eventually(A) & never(H)", P)
    fn = ImaginedLogicLoss(d, lambda s: pn.soft_labels(s, 0.05),
                           lambda s, a: (pn.torch_step(s, a), pn.torch_reward(pn.torch_step(s, a)),
                                         torch.zeros(s.shape[0])),
                           horizon=10, target="safe", rtg_scale=60.0, max_ep_len=100, logspace=logspace,
                           predicate_logits=lambda s: pn.soft_label_logits(s, 0.05))
    # inside H (distance 0.11 from its centre, radius 0.3), at rest; the DT's later actions are 0
    b = {"states": torch.tensor([[[0.1, 0.05, 0.0, 0.0]]]), "actions": torch.zeros(1, 1, 2), "rtg": torch.ones(1, 1),
         "timesteps": torch.zeros(1, 1, dtype=torch.long), "mask": torch.ones(1, 1), "q": torch.tensor([d.init])}
    torch.manual_seed(0)
    still = DecisionTransformer(4, 2, 100, hidden=8, n_layer=1, n_head=1, dropout=0.0)
    with torch.no_grad():
        still.head.weight.zero_()
        still.head.bias.zero_()
    a = torch.zeros(1, 2, requires_grad=True)
    return fn, still, b, a


def test_logspace_gradient_deep_in_h():
    """(b) A rollout that stays inside H (p < 1e-8): the default path's gradient is exactly 0 (eps clamp), the
    log-space gradient w.r.t. the action is finite, non-zero, and descending it moves the point out of H.
    (The default path cannot even represent this p: 1 - P(sink) in float32 has a resolution of about 6e-8, so it
    reports ~2e-7 for a true p of ~3e-17.)"""
    fn, dt, b, a = _deep_in_h_setup(logspace=False)
    loss, stats = fn(dt, b, a)
    loss.backward()
    assert stats["logic_p"] < 1e-6 and stats["logic_p_lt_eps"] == 1.0, stats
    assert abs(float(loss) - (-np.log(1e-4))) < 1e-4
    assert float(a.grad.abs().sum()) == 0.0
    assert all(float(p.grad.abs().sum()) == 0.0 for p in dt.parameters() if p.grad is not None)
    fn, dt, b, a = _deep_in_h_setup(logspace=True)
    loss, stats = fn(dt, b, a)
    loss.backward()
    assert stats["logic_p"] < 1e-8 and float(loss) > -np.log(1e-8), (stats, float(loss))
    assert bool(torch.isfinite(a.grad).all()) and float(a.grad.abs().sum()) > 1e-3, a.grad
    away = torch.tensor([0.1, 0.05])                                   # from the centre of H to the point
    assert float(-a.grad[0] @ away) > 0, a.grad
    assert sum(float(p.grad.abs().sum()) for p in dt.parameters() if p.grad is not None) > 0
    assert all(bool(torch.isfinite(p.grad).all()) for p in dt.parameters() if p.grad is not None)


def _old_imagined_loss_targets(fn, dt, batch, a_anchor):
    """ImaginedLogicLoss.__call__ (imag_cond data) as it was before logspace (frozen copy), for every target."""
    sink = fn.soft.sink
    live = sink[batch["q"]] < 0.5
    idx = live.nonzero(as_tuple=True)[0]
    S, R, TS, M = batch["states"][idx], batch["rtg"][idx], batch["timesteps"][idx], batch["mask"][idx]
    A = torch.cat([batch["actions"][idx, :-1], a_anchor[idx].unsqueeze(1)], dim=1)
    belief = fn.soft.onehot(batch["q"][idx])
    s, a, rtg, t = S[:, -1], A[:, -1], R[:, -1], TS[:, -1]
    uncert = []
    for h in range(fn.H):
        s_next, r_hat, u = fn.dynamics(s, a)
        belief = fn.soft.step(belief, fn.predicates(s_next))
        uncert.append(u)
        if h == fn.H - 1:
            s = s_next
            break
        rtg_next = rtg - r_hat / fn.rtg_scale if fn.imag_rtg == "model" else rtg
        t_next = (t + 1).clamp(max=fn.max_ep_len - 1)
        S = torch.cat([S[:, 1:], s_next.unsqueeze(1)], dim=1)
        A = torch.cat([A[:, 1:], torch.zeros_like(a).unsqueeze(1)], dim=1)
        R = torch.cat([R[:, 1:], rtg_next.unsqueeze(1)], dim=1)
        TS = torch.cat([TS[:, 1:], t_next.unsqueeze(1)], dim=1)
        M = torch.cat([M[:, 1:], torch.ones_like(M[:, :1])], dim=1)
        a = dt(S, A, R, TS, M)[:, -1]
        A = torch.cat([A[:, :-1], a.unsqueeze(1)], dim=1)
        s, rtg, t = s_next, rtg_next, t_next
    p_sink = belief @ sink
    if fn.target == "safe":
        p = 1.0 - p_sink
    elif fn.target == "accept":
        p = belief @ fn.soft.acc
    else:
        p = (belief * fn.value.all_states(s)).sum(-1)
    u_mean = torch.stack(uncert, dim=1).mean(dim=1)
    loss = -torch.log(p.clamp(min=fn.eps)).mean() + fn.uncert_coef * u_mean.mean()
    return loss, float(p.detach().mean()), float(p_sink.detach().mean())


def test_logspace_off_reproduces_old_loss():
    """(c) Without logspace the loss, its gradient and the stats are those of the code before logspace (fixed seed)."""
    from contlogic.models import SatisfactionValue
    d = build_spec("eventually(A) & never(H)", P)
    eps = pointnav_episodes(30, "direct:0.6,via_left:0.4", seed=8)
    qs, _, _ = annotate(eps, d)
    sampler = WindowSampler(eps, qs, K=5, rtg_scale=60.0, max_ep_len=100)
    batch = sampler.sample(32, np.random.default_rng(5), "cpu")
    dyn = lambda s, a: (pn.torch_step(s, a), pn.torch_reward(pn.torch_step(s, a)), a.pow(2).sum(-1))  # noqa: E731
    torch.manual_seed(3)
    value = SatisfactionValue(4, d.Q, d.sinks, hidden=16)
    for target in ("safe", "accept", "value"):
        torch.manual_seed(1)
        dt = DecisionTransformer(4, 2, 100, hidden=32, n_layer=2, n_head=1, dropout=0.0)
        fn = ImaginedLogicLoss(d, lambda s: pn.soft_labels(s, 0.05), dyn, horizon=5, target=target, value=value,
                               rtg_scale=60.0, max_ep_len=100, uncert_coef=0.1)
        pred = dt(batch["states"], batch["actions"], batch["rtg"], batch["timesteps"], batch["mask"])
        old, old_p, old_sink = _old_imagined_loss_targets(fn, dt, batch, pred[:, -1])
        grads_old = torch.autograd.grad(old, list(dt.parameters()), allow_unused=True, retain_graph=True)
        new, stats = fn(dt, batch, pred[:, -1])
        grads_new = torch.autograd.grad(new, list(dt.parameters()), allow_unused=True)
        assert torch.equal(old, new), (target, float(old), float(new))
        assert all((x is None and y is None) or torch.equal(x, y) for x, y in zip(grads_old, grads_new)), target
        assert stats["logic_p"] == old_p and stats["logic_p_sink"] == old_sink, target


# ---------------------------------------------------------------------------------------------------- drop_satisfying
def test_drop_satisfying_episodes():
    """drop_satisfying keeps exactly the episodes that do not satisfy the spec, unchanged and in order."""
    from contlogic.data import drop_satisfying
    d = build_spec("eventually(A) & never(H)", P)
    eps = pointnav_episodes(80, "direct:0.5,via_left:0.25,via_B:0.25", seed=3)
    _, acc, _ = annotate(eps, d)
    assert 0 < acc.sum() < len(eps), acc.sum()
    kept, n = drop_satisfying(eps, d)
    assert n == int(acc.sum()) and len(kept) == len(eps) - n
    _, acc_kept, _ = annotate(kept, d)
    assert not acc_kept.any()
    idx = np.where(~acc)[0]
    for name in ("obs", "act", "rew", "labels"):
        assert all(np.array_equal(x, getattr(eps, name)[i]) for x, i in zip(getattr(kept, name), idx)), name
    assert kept.kinds == [eps.kinds[i] for i in idx]


def test_train_drop_satisfying():
    """--drop_satisfying in train.py: the count matches, nothing left satisfies the spec, the target return comes from
    the remaining episodes, the auxiliary-model cache key differs from the full data's, results.csv and summary.md
    record it. Without the flag the data are unchanged. dt_filter has nothing left to train on."""
    import csv

    from contlogic import summarize
    from contlogic.train import main
    spec = "eventually(A) & never(H)"
    eps = pointnav_episodes(60, "direct:0.6,via_left:0.2,via_B:0.2", seed=1000)   # train.py's data (data_seed 0)
    _, acc, _ = annotate(eps, build_spec(spec, P))
    n_sat = int(acc.sum())
    assert 0 < n_sat < 60, n_sat
    with tempfile.TemporaryDirectory() as tmp:
        common = ["--env", "pointnav", "--pn_episodes", "60", "--steps", "12", "--log_every", "6", "--eval_episodes",
                  "2", "--dyn_steps", "50", "--hidden", "32", "--layers", "1", "--K", "5", "--spec", spec,
                  "--results", f"{tmp}/results.csv", "--cache", f"{tmp}/cache", "--device", "cpu", "--tag", "t"]
        ll = ["--method", "dt_ll", "--alpha", "0.03", "--target", "safe", "--horizon", "4", "--logic_every", "2",
              "--logspace"]
        off = main(common + ll + ["--out", f"{tmp}/off"])
        on = main(common + ll + ["--drop_satisfying", "--out", f"{tmp}/on"])
        assert off["data"]["n_dropped"] == 0 and off["data"]["n_episodes"] == off["data"]["n_train_episodes"] == 60
        assert off["data"]["data_sat_frac"] == n_sat / 60 and not off["data"]["drop_satisfying"]
        assert off["data"]["target_return"] == float(np.quantile(eps.returns(), 0.9))
        assert on["data"]["n_dropped"] == n_sat and on["data"]["n_episodes_full"] == 60
        assert on["data"]["n_episodes"] == on["data"]["n_train_episodes"] == 60 - n_sat
        assert on["data"]["data_sat_frac"] == 0.0 and on["data"]["drop_satisfying"]
        assert on["data"]["target_return"] == float(np.quantile(eps.returns()[~acc], 0.9))
        dyn = sorted(p.name for p in Path(tmp, "cache").glob("*_dyn_*.pt"))
        assert len(dyn) == 2 and sum("_dropsat_" in n for n in dyn) == 1, dyn
        with open(f"{tmp}/results.csv") as f:
            rows = list(csv.DictReader(f))
        assert [(r["drop_satisfying"], r["n_dropped"], r["data_sat_frac"]) for r in rows] == [
            ("0", "0", str(n_sat / 60)), ("1", str(n_sat), "0.0")]
        summarize.main(["--out", tmp])
        assert f"minus {n_sat} satisfying episodes" in Path(tmp, "summary.md").read_text()
        try:
            main(common + ["--method", "dt_filter", "--drop_satisfying", "--out", f"{tmp}/filter"])
        except SystemExit as e:
            assert "no episode satisfies" in str(e)
        else:
            raise AssertionError("dt_filter with --drop_satisfying should stop: no episode is left to keep")


def test_dsrl_drop_satisfying():
    """Real data: never(out) drops exactly the zero-cost episodes of BallCircle and CarCircle; a tiny log-space run
    with the flag fits its predicate classifier and dynamics under their own cache keys."""
    from contlogic.data import drop_satisfying, dsrl_episodes
    never = build_spec("never(out)", ["out"])
    for task in ("BallCircle", "CarCircle"):
        if not _dsrl_task_available(task):
            print(f"  (skipped {task}: no dataset in $DSRL_DATASET_DIR)")
            continue
        eps = dsrl_episodes(task)
        zero_cost = np.array([float(c.sum()) == 0.0 for c in eps.cost])
        kept, n = drop_satisfying(eps, never)
        assert n == int(zero_cost.sum()) > 0 and len(kept) == len(eps) - n, (task, n, int(zero_cost.sum()))
        assert all(float(c.sum()) > 0 for c in kept.cost)
        _, acc, viol = annotate(kept, never)
        assert not acc.any() and viol.all()
        print(f"  {task}: {len(eps)} episodes, {n} zero-cost dropped, {len(kept)} kept")
    if not _dsrl_available():
        return
    from contlogic.train import main
    with tempfile.TemporaryDirectory() as tmp:
        m = main(["--env", "dsrl", "--task", "BallCircle", "--spec", "never(out)", "--method", "dt_ll", "--alpha",
                  "0.03", "--target", "safe", "--horizon", "4", "--logic_every", "2", "--logspace", "--imag_cond",
                  "data", "--drop_satisfying", "--steps", "6", "--log_every", "6", "--eval_episodes", "1",
                  "--dyn_steps", "30", "--clf_steps", "30", "--hidden", "32", "--layers", "1", "--K", "5",
                  "--cache", f"{tmp}/cache", "--out", f"{tmp}/run", "--device", "cpu"])
        assert m["data"]["n_dropped"] > 0 and m["data"]["data_sat_frac"] == 0.0 and m["data"]["data_viol_frac"] == 1.0
        assert m["data"]["n_episodes"] == 886 - m["data"]["n_dropped"] and np.isfinite(m["train_last"]["logic"])
        names = sorted(p.name for p in Path(tmp, "cache").glob("*.pt"))
        assert len(names) == 2 and all(n.startswith("dsrl_BallCircle_dropsat_") for n in names), names


# ---------------------------------------------------------------------------------------------------- restart_monitor
def _round5_imagined_loss(fn, dt, batch, a_anchor):
    """ImaginedLogicLoss.__call__ (imag_cond data) as it was before restart_monitor (frozen copy, round 5), both
    paths (logspace on and off) and every target: the reference for restart_monitor=False."""
    sink = fn.soft.sink
    live = sink[batch["q"]] < 0.5
    if not bool(live.any()):
        return a_anchor.sum() * 0.0, {"logic_live_frac": 0.0}
    idx = live.nonzero(as_tuple=True)[0]
    S, R, TS, M = batch["states"][idx], batch["rtg"][idx], batch["timesteps"][idx], batch["mask"][idx]
    A = torch.cat([batch["actions"][idx, :-1], a_anchor[idx].unsqueeze(1)], dim=1)
    if fn.logspace:
        log_b = fn.soft.log_onehot(batch["q"][idx])
    else:
        belief = fn.soft.onehot(batch["q"][idx])
    s, a, rtg, t = S[:, -1], A[:, -1], R[:, -1], TS[:, -1]
    uncert = []
    for h in range(fn.H):
        s_next, r_hat, u = fn.dynamics(s, a)
        if fn.logspace:
            log_b = fn.soft.log_step(log_b, fn.predicate_logits(s_next))
        else:
            belief = fn.soft.step(belief, fn.predicates(s_next))
        uncert.append(u)
        if h == fn.H - 1:
            s = s_next
            break
        rtg_next = rtg - r_hat / fn.rtg_scale if fn.imag_rtg == "model" else rtg
        t_next = (t + 1).clamp(max=fn.max_ep_len - 1)
        S = torch.cat([S[:, 1:], s_next.unsqueeze(1)], dim=1)
        A = torch.cat([A[:, 1:], torch.zeros_like(a).unsqueeze(1)], dim=1)
        R = torch.cat([R[:, 1:], rtg_next.unsqueeze(1)], dim=1)
        TS = torch.cat([TS[:, 1:], t_next.unsqueeze(1)], dim=1)
        M = torch.cat([M[:, 1:], torch.ones_like(M[:, :1])], dim=1)
        a = dt(S, A, R, TS, M)[:, -1]
        A = torch.cat([A[:, :-1], a.unsqueeze(1)], dim=1)
        s, rtg, t = s_next, rtg_next, t_next
    u_mean = torch.stack(uncert, dim=1).mean(dim=1)
    if fn.logspace:
        log_p = fn._log_p(log_b, s)
        p = log_p.detach().exp()
        p_sink = log_b.detach().exp() @ sink
        loss = -log_p.mean() + fn.uncert_coef * u_mean.mean()
    else:
        p_sink = belief @ sink
        if fn.target == "safe":
            p = 1.0 - p_sink
        elif fn.target == "accept":
            p = belief @ fn.soft.acc
        else:
            p = (belief * fn.value.all_states(s)).sum(-1)
        loss = -torch.log(p.clamp(min=fn.eps)).mean() + fn.uncert_coef * u_mean.mean()
    stats = {"logic_live_frac": float(live.float().mean()), "logic_p": float(p.detach().mean()),
             "logic_p_sink": float(p_sink.detach().mean()), "imag_disagreement": float(u_mean.detach().mean()),
             "logic_c": float((1.0 - p).detach().mean()),
             "logic_p_lt_eps": float((p.detach() < fn.eps).float().mean())}
    return loss, stats


def _restart_setup(mix="direct:0.6,via_left:0.4", seed=8, n=64, sample_seed=5):
    d = build_spec("eventually(A) & never(H)", P)
    eps = pointnav_episodes(30, mix, seed=seed)
    qs, _, _ = annotate(eps, d)
    sampler = WindowSampler(eps, qs, K=5, rtg_scale=60.0, max_ep_len=100)
    batch = sampler.sample(n, np.random.default_rng(sample_seed), "cpu")
    dyn = lambda s, a: (pn.torch_step(s, a), pn.torch_reward(pn.torch_step(s, a)), a.pow(2).sum(-1))  # noqa: E731

    def make(logspace, restart=None, horizon=6, target="safe", value=None):
        kw = {} if restart is None else {"restart_monitor": restart}
        return ImaginedLogicLoss(d, lambda s: pn.soft_labels(s, 0.05), dyn, horizon=horizon, target=target,
                                 value=value, rtg_scale=60.0, max_ep_len=100, uncert_coef=0.1, logspace=logspace,
                                 predicate_logits=lambda s: pn.soft_label_logits(s, 0.05), **kw)
    return d, batch, make


def _loss_and_grads(fn, dt, batch):
    pred = dt(batch["states"], batch["actions"], batch["rtg"], batch["timesteps"], batch["mask"])
    loss, stats = fn(dt, batch, pred[:, -1])
    grads = torch.autograd.grad(loss, list(dt.parameters()), allow_unused=True)
    return loss, stats, grads


def _grad_abs_sum(grads):
    return sum(float(g.abs().sum()) for g in grads if g is not None)


def test_restart_monitor_off_reproduces_round5_loss():
    """(c) Without restart_monitor (default, or passed as False) the loss, its gradient and the stats are those of the
    round-5 code (frozen copy), on a batch that mixes live and sink windows, in both paths and for every target."""
    from contlogic.models import SatisfactionValue
    d, batch, make = _restart_setup(n=32)
    n_live = int((build_spec("eventually(A) & never(H)", P).sinks[batch["q"].numpy()] == 0).sum())
    assert 0 < n_live < 32, n_live                         # some windows are skipped by the default path
    torch.manual_seed(3)
    value = SatisfactionValue(4, d.Q, d.sinks, hidden=16)
    for logspace in (False, True):
        for target in ("safe", "accept", "value"):
            for restart in (None, False):
                torch.manual_seed(1)
                dt = DecisionTransformer(4, 2, 100, hidden=32, n_layer=2, n_head=1, dropout=0.0)
                fn = make(logspace, restart, horizon=5, target=target, value=value)
                assert fn.restart_monitor is False
                pred = dt(batch["states"], batch["actions"], batch["rtg"], batch["timesteps"], batch["mask"])
                old, old_stats = _round5_imagined_loss(fn, dt, batch, pred[:, -1])
                g_old = torch.autograd.grad(old, list(dt.parameters()), allow_unused=True, retain_graph=True)
                new, stats = fn(dt, batch, pred[:, -1])
                g_new = torch.autograd.grad(new, list(dt.parameters()), allow_unused=True)
                key = (logspace, target, restart)
                assert torch.equal(old, new), (key, float(old), float(new))
                assert all((x is None and y is None) or torch.equal(x, y) for x, y in zip(g_old, g_new)), key
                assert stats == old_stats, (key, stats, old_stats)          # same keys: no logic_used_frac
                assert abs(stats["logic_live_frac"] - n_live / 32) < 1e-9, key


def test_restart_monitor_equals_default_at_q0():
    """(b) On windows whose real DFA state is q0, the restarted loss is the default loss (value, gradient, p). On any
    batch, it is the default loss of the same windows with every q set to q0."""
    d, batch, make = _restart_setup(n=64)
    at_q0 = batch["q"] == d.init
    assert int(at_q0.sum()) >= 8, int(at_q0.sum())
    sub = {k: v[at_q0] for k, v in batch.items()}
    reset = dict(batch, q=torch.full_like(batch["q"], d.init))
    for logspace in (False, True):
        for b_on, b_off in ((sub, sub), (batch, reset)):
            torch.manual_seed(1)
            dt = DecisionTransformer(4, 2, 100, hidden=32, n_layer=2, n_head=1, dropout=0.0)
            l_off, s_off, g_off = _loss_and_grads(make(logspace), dt, b_off)
            l_on, s_on, g_on = _loss_and_grads(make(logspace, True), dt, b_on)
            assert torch.equal(l_off, l_on), (logspace, float(l_off), float(l_on))
            assert all((x is None and y is None) or torch.equal(x, y) for x, y in zip(g_off, g_on)), logspace
            assert _grad_abs_sum(g_on) > 0
            for k in ("logic_p", "logic_p_sink", "logic_c", "imag_disagreement", "logic_p_lt_eps"):
                assert s_on[k] == s_off[k], (logspace, k, s_on[k], s_off[k])
            assert s_on["logic_used_frac"] == 1.0
            # logic_live_frac stays the share of windows whose REAL state is not a sink
            assert abs(s_on["logic_live_frac"] - float((d.sinks[b_on["q"].numpy()] == 0).mean())) < 1e-9


def test_restart_monitor_sink_windows_get_gradient():
    """(a) Windows already past a violation (real q a sink): the default loss skips them (0, no gradient); with
    restart_monitor they give a finite loss with a non-zero gradient, and its direction is right: from a sink window
    just outside H, moving into H costs more than moving away."""
    d, batch, make = _restart_setup(mix="direct:1", seed=6, n=64, sample_seed=0)
    in_sink = torch.tensor(d.sinks)[batch["q"]]
    assert int(in_sink.sum()) >= 8, int(in_sink.sum())
    sub = {k: v[in_sink] for k, v in batch.items()}
    for logspace in (False, True):
        torch.manual_seed(1)
        dt = DecisionTransformer(4, 2, 100, hidden=32, n_layer=2, n_head=1, dropout=0.0)
        l_off, s_off, g_off = _loss_and_grads(make(logspace, horizon=10), dt, sub)
        assert float(l_off) == 0.0 and _grad_abs_sum(g_off) == 0.0 and s_off == {"logic_live_frac": 0.0}
        l_on, s_on, g_on = _loss_and_grads(make(logspace, True, horizon=10), dt, sub)
        assert bool(torch.isfinite(l_on)) and float(l_on) > 0.0, (logspace, float(l_on))
        assert all(bool(torch.isfinite(g).all()) for g in g_on if g is not None), logspace
        assert s_on["logic_used_frac"] == 1.0 and s_on["logic_live_frac"] == 0.0
        if logspace:                                        # the configuration of round 6
            assert _grad_abs_sum(g_on) > 0.0, logspace
            assert 0.0 < s_on["logic_p"] < 1.0, s_on
    # direction, one sink window: as test_logic_loss_gradient_and_direction, but the real state is the sink
    sink_q = int(np.where(d.sinks)[0][0])
    s = torch.tensor([[-0.32, -0.32, 0.6, 0.6]])
    b = {"states": s[:, None], "actions": torch.zeros(1, 1, 2), "rtg": torch.ones(1, 1),
         "timesteps": torch.zeros(1, 1, dtype=torch.long), "mask": torch.ones(1, 1), "q": torch.tensor([sink_q])}
    still = DecisionTransformer(4, 2, 100, hidden=8, n_layer=1, n_head=1, dropout=0.0)
    with torch.no_grad():
        still.head.weight.zero_()
        still.head.bias.zero_()
    toward, away = torch.tensor([[1.0, 1.0]]), torch.tensor([[-1.0, -1.0]])
    for logspace in (False, True):
        on, off = make(logspace, True, horizon=4), make(logspace, horizon=4)
        assert float(off(still, b, toward)[0]) == 0.0 == float(off(still, b, away)[0])
        l_toward, l_away = float(on(still, b, toward)[0]), float(on(still, b, away)[0])
        assert l_toward > l_away + 0.1, (logspace, l_toward, l_away)
        if logspace:                                        # the default path's eps clamp may zero this gradient
            a = toward.clone().requires_grad_(True)
            loss, _ = on(still, b, a)
            loss.backward()
            assert bool(torch.isfinite(a.grad).all()) and float(a.grad.abs().sum()) > 0, a.grad
            assert float(-a.grad[0] @ torch.tensor([-1.0, -1.0])) > 0, a.grad     # descent turns away from H


def test_restart_monitor_refusals():
    """The flag is refused with the accept and value targets, for a spec whose q0 is a sink, and in train.py with any
    method but dt_ll, any target but safe, or a spec whose q0 is a sink."""
    from contlogic.models import SatisfactionValue
    from contlogic.train import main
    d, _, make = _restart_setup(n=4)
    value = SatisfactionValue(4, d.Q, d.sinks, hidden=16)
    for target in ("accept", "value"):
        try:
            make(True, True, target=target, value=value)
        except ValueError as e:
            assert "needs target 'safe'" in str(e)
        else:
            raise AssertionError(f"restart_monitor with target {target} should be refused")
    bad = build_spec("never(A) & eventually(A)", P)
    assert bool(bad.sinks[bad.init]) and bad.sinks.any()
    try:
        ImaginedLogicLoss(bad, lambda s: pn.soft_labels(s, 0.05), None, horizon=3, target="safe",
                          restart_monitor=True)
    except ValueError as e:
        assert "initial state" in str(e)
    else:
        raise AssertionError("restart_monitor with a sink q0 should be refused")
    ImaginedLogicLoss(bad, lambda s: pn.soft_labels(s, 0.05), None, horizon=3, target="safe")  # default: accepted
    common = ["--env", "pointnav", "--pn_episodes", "20", "--steps", "2", "--spec", "eventually(A) & never(H)",
              "--out", "/nonexistent/never_written", "--device", "cpu", "--restart_monitor"]
    for extra in (["--method", "dt"], ["--method", "dt_cost"], ["--method", "dt_ll", "--alpha", "0.1", "--target",
                                                                 "value"]):
        try:
            main(common + extra)
        except SystemExit as e:
            assert "--restart_monitor needs --method dt_ll --target safe" in str(e), str(e)
        else:
            raise AssertionError(f"--restart_monitor with {extra} should stop")
    with tempfile.TemporaryDirectory() as tmp:          # this check comes after the data and the output folder
        bad_cli = [{"eventually(A) & never(H)": "never(A) & eventually(A)", "/nonexistent/never_written": tmp}.get(a, a)
                   for a in common]
        try:
            main(bad_cli + ["--method", "dt_ll", "--alpha", "0.1", "--target", "safe"])
        except SystemExit as e:
            assert "initial state" in str(e), str(e)
        else:
            raise AssertionError("--restart_monitor with a sink q0 should stop")
        assert not Path(tmp, "metrics.json").exists()


def test_train_restart_monitor():
    """train.py with --restart_monitor: every window used (logic_used_frac 1.0 in train_log, results.csv and the
    probe), while logic_live_frac stays below 1; results.csv and summary.md record the flag. Without it, results.csv
    has restart_monitor 0 and logic_used_frac = the live share."""
    import csv

    from contlogic import summarize
    from contlogic.train import main
    with tempfile.TemporaryDirectory() as tmp:
        common = ["--env", "pointnav", "--pn_episodes", "60", "--steps", "12", "--log_every", "6", "--eval_episodes",
                  "2", "--dyn_steps", "50", "--hidden", "32", "--layers", "1", "--K", "5", "--spec",
                  "eventually(A) & never(H)", "--results", f"{tmp}/results.csv", "--cache", f"{tmp}/cache",
                  "--device", "cpu", "--tag", "t", "--method", "dt_ll", "--alpha", "0.1", "--target", "safe",
                  "--horizon", "4", "--logic_every", "2", "--logspace"]
        off = main(common + ["--out", f"{tmp}/off"])
        on = main(common + ["--restart_monitor", "--out", f"{tmp}/on"])
        assert on["config"]["restart_monitor"] and not off["config"]["restart_monitor"]
        assert on["train_last"]["logic_used_frac"] == 1.0 and on["train_last"]["logic_live_frac"] < 1.0
        assert "logic_used_frac" not in off["train_last"] and np.isfinite(on["train_last"]["logic"])
        assert on["probe"]["probe_used_frac"] == 1.0 and "probe_used_frac" not in off["probe"]
        with open(f"{tmp}/results.csv") as f:
            rows = list(csv.DictReader(f))
        assert [r["restart_monitor"] for r in rows] == ["0", "1"]
        assert float(rows[0]["logic_used_frac"]) == off["train_last"]["logic_live_frac"]
        assert float(rows[1]["logic_used_frac"]) == 1.0
        summarize.main(["--out", tmp])
        text = Path(tmp, "summary.md").read_text()
        assert text.count(" restart") == 1 and "every=2 restart" in text, text


def test_dsrl_restart_monitor():
    """Real data: a tiny BallCircle run with --drop_satisfying --restart_monitor uses every window, while most of them
    lie past the episode's first violation."""
    if not _dsrl_available():
        print("  (skipped: no BallCircle dataset in $DSRL_DATASET_DIR)")
        return
    from contlogic.train import main
    with tempfile.TemporaryDirectory() as tmp:
        m = main(["--env", "dsrl", "--task", "BallCircle", "--spec", "never(out)", "--method", "dt_ll", "--alpha",
                  "0.1", "--target", "safe", "--horizon", "4", "--logic_every", "2", "--logspace", "--imag_cond",
                  "data", "--drop_satisfying", "--restart_monitor", "--steps", "6", "--log_every", "6",
                  "--eval_episodes", "1", "--dyn_steps", "30", "--clf_steps", "30", "--hidden", "32", "--layers", "1",
                  "--K", "5", "--cache", f"{tmp}/cache", "--out", f"{tmp}/run", "--device", "cpu"])
        last = m["train_last"]
        assert last["logic_used_frac"] == 1.0 and last["logic_live_frac"] < 0.6, last
        assert np.isfinite(last["logic"]) and m["data"]["data_sat_frac"] == 0.0
        print(f"  live share {last['logic_live_frac']:.3f}, logic_p {last['logic_p']:.3f}")


# ---------------------------------------------------------------------------------------------------- round 7


def test_target_q_dt_cost_eval_only():
    """--target_q (round 7) sets dt_cost's evaluation target only: two runs that differ in it train the same model,
    each gets target_return = that quantile of the training returns, and results.csv (target_q) and summary.md keep
    them apart ("q=0.3"; the default 0.9 gets no suffix). A results.csv without the column (written before round 7)
    groups them as before, in one row."""
    import csv

    from contlogic import summarize
    from contlogic.train import main
    spec = "eventually(A) & never(H)"
    returns = pointnav_episodes(60, "direct:0.6,via_left:0.2,via_B:0.2", seed=1000).returns()   # train.py's data
    with tempfile.TemporaryDirectory() as tmp:
        common = ["--env", "pointnav", "--pn_episodes", "60", "--steps", "12", "--log_every", "6", "--eval_episodes",
                  "2", "--hidden", "32", "--layers", "1", "--K", "5", "--spec", spec, "--method", "dt_cost",
                  "--results", f"{tmp}/results.csv", "--device", "cpu", "--tag", "t"]
        lo = main(common + ["--target_q", "0.3", "--out", f"{tmp}/lo"])
        hi = main(common + ["--out", f"{tmp}/hi"])
        assert lo["data"]["target_return"] == float(np.quantile(returns, 0.3))
        assert hi["data"]["target_return"] == float(np.quantile(returns, 0.9)) > lo["data"]["target_return"]
        logs = []
        for run in ("lo", "hi"):
            with open(Path(tmp, run, "train_log.csv")) as f:
                logs.append([[float(v) for v in r.values()] for r in csv.DictReader(f)])
        assert len(logs[0]) == 2 and np.allclose(logs[0], logs[1], rtol=1e-6, atol=0), logs   # same training
        with open(f"{tmp}/results.csv") as f:
            rows = list(csv.DictReader(f))
        assert [r["target_q"] for r in rows] == ["0.3", "0.9"]
        assert [float(r["target_return"]) for r in rows] == [lo["data"]["target_return"], hi["data"]["target_return"]]
        summarize.main(["--out", tmp])
        text = Path(tmp, "summary.md").read_text()
        assert "| dt_cost (CDT-lite) C=0.0 q=0.3 | 1 |" in text and "| dt_cost (CDT-lite) C=0.0 | 1 |" in text, text
        with open(f"{tmp}/results.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=[c for c in rows[0] if c != "target_q"], extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        summarize.main(["--out", tmp])
        assert "| dt_cost (CDT-lite) C=0.0 | 2 |" in Path(tmp, "summary.md").read_text()
