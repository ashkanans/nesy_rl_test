"""One run: build the data, train a DT (optionally with the logic loss), evaluate, write metrics.

Methods:
  dt          plain DT on all the data (conditioned on a high return)
  dt_filter   DT on the episodes that satisfy the spec only
  dt_relabel  DT on all the data with relabelled rewards (penalty when the spec is irrecoverably violated, bonus
              when it is satisfied): a baseline that needs the same labels as the logic loss
  dt_ll       DT on all the data + alpha * logic loss through imagined rollouts (contlogic/logic_loss.py);
              with --lagrangian, + lambda * logic loss, lambda adapted to keep the imagined violation below --delta
  dt_cost     CDT-lite (cost-to-go token): DT on all the data, also conditioned on the cost-to-go (the core idea of
              the Constrained Decision Transformer, Liu et al. 2023, without its stochastic policy and data
              augmentation). Cost per step: DSRL's cost signal (= label out), PointNav's "inside H". Evaluated with
              the same target return and a target cost-to-go of --target_cost, lowered by the observed cost

--drop_satisfying (any method, both envs; off by default) removes every episode that satisfies --spec right after
loading, so the windows, the auxiliary models, rtg_scale and the target return all come from the rest. DSRL's
norm_return still uses the full dataset's min and max return.

--restart_monitor (dt_ll with --target safe only; off by default) uses every training window and restarts the soft
DFA at q0 at the anchor, instead of skipping the windows already past a violation: a per-window (receding-horizon)
safety constraint, -log P(no sink within H imagined steps from here), not whole-episode satisfaction.

Example:
  python -m contlogic.train --env pointnav --spec "eventually(A) & never(H)" --method dt_ll --alpha 0.3 \
      --horizon 10 --target safe --out runs/x --results runs/results.csv
  python -m contlogic.train --env pointnav --spec "eventually(A) & never(H)" --method dt_ll --target safe \
      --horizon 10 --imag_cond target --lagrangian --logic_every 4 --out runs/y
  python -m contlogic.train --env pointnav --spec "eventually(A) & never(H)" --method dt_ll --alpha 0.03 \
      --target safe --horizon 25 --logic_every 8 --logspace --out runs/z
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from contlogic import pointnav as pn
from contlogic.automata import build_spec
from contlogic.data import (WindowSampler, annotate, drop_satisfying, dsrl_episodes, pointnav_episodes,
                            relabel_rewards, step_costs)
from contlogic.evaluate import evaluate_dsrl, evaluate_pointnav
from contlogic.logic_loss import ImaginedLogicLoss, Lagrangian, probe_conditioning
from contlogic.models import (DecisionTransformer, DynamicsEnsemble, PredicateClassifier, SatisfactionValue,
                              fit_dynamics, fit_predicates, fit_value)

RESULT_COLUMNS = [
    "tag", "env", "task", "spec", "method", "alpha", "weighting", "horizon", "target", "model", "model_mode",
    "uncert_coef", "tau", "imag_cond", "lagrangian", "delta", "logic_every", "mix", "steps", "seed",
    "n_train_episodes", "data_sat_frac", "data_viol_frac", "target_return", "return_mean", "norm_return", "cost_mean",
    "norm_cost", "sat_rate", "viol_rate", "goal_rate", "B_rate", "H_rate", "final_mse", "final_logic", "logic_p",
    "logic_c", "final_lambda", "logic_p_data", "logic_p_target", "imag_disagreement", "dyn_H10_relative",
    "pred_balanced_acc", "value_brier", "runtime_s", "run_dir",
    "target_cost",          # dt_cost only; last, so that rows of older results.csv files keep their columns
    "logspace",             # dt_ll only (1 = log-space loss); after target_cost for the same reason
    "drop_satisfying",      # 1 = the satisfying episodes were removed (round 5); last for the same reason
    "n_dropped",            # how many episodes --drop_satisfying removed (0 without it)
    "restart_monitor",      # dt_ll only (1 = monitor restarted at q0 at every window, round 6); last for the same reason
    "logic_used_frac",      # dt_ll only: share of windows the last logged logic steps used (live windows without it)
    "target_q",             # quantile of the training returns used as the target return (round 7); last, same reason
]


def get_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", choices=["pointnav", "dsrl"], default="pointnav")
    p.add_argument("--task", default="BallCircle", help="DSRL task (without Offline/-v0)")
    p.add_argument("--spec", required=True)
    p.add_argument("--method", choices=["dt", "dt_filter", "dt_relabel", "dt_ll", "dt_cost"], default="dt")
    p.add_argument("--alpha", type=float, default=0.0, help="logic loss weight")
    p.add_argument("--weighting", choices=["additive", "convex"], default="additive",
                   help="additive: mse + alpha * logic; convex: (1 - alpha) * mse + alpha * logic")
    p.add_argument("--horizon", type=int, default=10)
    p.add_argument("--target", choices=["safe", "accept", "value"], default="safe")
    p.add_argument("--model", choices=["learned", "oracle"], default="learned", help="oracle: PointNav only")
    p.add_argument("--model_mode", choices=["mean", "random"], default="mean")
    p.add_argument("--uncert_coef", type=float, default=0.0)
    p.add_argument("--imag_rtg", choices=["model", "constant"], default="model")
    p.add_argument("--imag_cond", choices=["data", "target"], default="data",
                   help="return-to-go of the imagined rollouts: the window's dataset rtg, or the evaluation target "
                        "(rtg shifted by G_target - G_episode, anchor action recomputed)")
    p.add_argument("--lagrangian", action="store_true",
                   help="weight the logic loss by an adaptive lambda instead of --alpha (additive)")
    p.add_argument("--delta", type=float, default=0.02, help="--lagrangian: allowed mean violation probability")
    p.add_argument("--lambda_init", type=float, default=0.1)
    p.add_argument("--lambda_lr", type=float, default=0.1)
    p.add_argument("--lambda_max", type=float, default=10.0)
    p.add_argument("--logspace", action="store_true",
                   help="dt_ll: log-space logic loss (predicate logits, log-space DFA belief, -log p without the eps "
                        "clamp); off: the original probability-space loss")
    p.add_argument("--restart_monitor", action="store_true",
                   help="dt_ll, --target safe only: use every window and start the soft DFA at q0 at the anchor "
                        "(windows past a violation get a gradient too): -log P(no sink within H steps from here), a "
                        "per-window safety constraint instead of whole-episode satisfaction")
    p.add_argument("--tau", type=float, default=0.05, help="softness of the PointNav region predicates")
    p.add_argument("--relabel_scale", type=float, default=0.5, help="dt_relabel: penalty = bonus = scale * max return")
    p.add_argument("--target_cost", type=float, default=0.0,
                   help="dt_cost: cost-to-go the DT is conditioned on at the start of an evaluation episode")
    # data
    p.add_argument("--pn_episodes", type=int, default=1000)
    p.add_argument("--pn_mix", default="direct:0.6,via_left:0.2,via_B:0.2")
    p.add_argument("--data_seed", type=int, default=0)
    p.add_argument("--drop_satisfying", action="store_true",
                   help="remove every episode that satisfies --spec before anything is computed from the data "
                        "(windows, auxiliary models, target return): no compliant demonstration is left")
    p.add_argument("--holdout_frac", type=float, default=0.1, help="episodes held out to check the auxiliary models")
    # DT
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--K", type=int, default=20)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--logic_every", type=int, default=1)
    # auxiliary models
    p.add_argument("--dyn_steps", type=int, default=20000)
    p.add_argument("--dyn_ensemble", type=int, default=5)
    p.add_argument("--clf_steps", type=int, default=5000)
    p.add_argument("--value_steps", type=int, default=10000)
    # evaluation and output
    p.add_argument("--target_q", type=float, default=0.9,
                   help="target return = this quantile of the training returns: the evaluation's first return-to-go "
                        "(and dt_ll --imag_cond target's in imagination); the training of the other methods ignores it")
    p.add_argument("--eval_episodes", type=int, default=None, help="default 100 (PointNav) / 20 (DSRL)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--results", default=None, help="CSV to append one row to")
    p.add_argument("--cache", default=None, help="folder for auxiliary models shared across runs")
    p.add_argument("--tag", default="")
    p.add_argument("--device", default="auto")
    p.add_argument("--save_model", action="store_true")
    p.add_argument("--log_every", type=int, default=500)
    return p


@contextlib.contextmanager
def file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def cached(cache_dir, key, build, fit):
    """Build a module, then load it from cache_dir/key.pt or fit it (fit returns a diagnostics dict) and save it."""
    module = build()
    if cache_dir is None:
        return module, fit(module)
    path = Path(cache_dir) / f"{key}.pt"
    with file_lock(path.with_suffix(".lock")):
        if path.exists():
            blob = torch.load(path, map_location="cpu")
            module.load_state_dict(blob["state"])
            return module, blob["report"]
        report = fit(module)
        torch.save({"state": {k: v.cpu() for k, v in module.state_dict().items()}, "report": report}, path)
        return module, report


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main(argv=None):
    args = get_parser().parse_args(argv)
    if args.restart_monitor and (args.method != "dt_ll" or args.target != "safe"):
        raise SystemExit(f"--restart_monitor needs --method dt_ll --target safe (got {args.method}, {args.target})")
    t0 = time.time()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    # several runs share the machine: more CPU threads per run makes them spin and slows every run down
    torch.set_num_threads(int(os.environ.get("CONTLOGIC_THREADS", "2")))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)

    # ------------------------------------------------------------------ data and spec
    if args.env == "pointnav":
        eps = pointnav_episodes(args.pn_episodes, args.pn_mix, seed=1000 + args.data_seed)
        preds = pn.PREDS
        data_key = "pn_" + hashlib.md5(f"{args.pn_episodes}|{args.pn_mix}|{args.data_seed}".encode()).hexdigest()[:10]
    else:
        eps = dsrl_episodes(args.task)
        preds = ["out"]
        data_key = f"dsrl_{args.task}"
    dfa = build_spec(args.spec, preds)
    if args.restart_monitor and bool(dfa.sinks[dfa.init]):
        # checked again by ImaginedLogicLoss; here it stops the run before the auxiliary models are fitted
        raise SystemExit(f"--restart_monitor: the initial state of spec {args.spec!r} is a sink")
    # DSRL's norm_return keeps the min and max return of the FULL dataset, so that it stays comparable with runs on
    # the original data when --drop_satisfying removes episodes (without the flag these are the same returns)
    full_returns = eps.returns()
    n_episodes_full, n_dropped = len(eps), 0
    if args.drop_satisfying:
        eps, n_dropped = drop_satisfying(eps, dfa)
        # the auxiliary models are fitted on the reduced data: their cache keys must differ from the full data's.
        # Which episodes are dropped depends on the spec, so the key has the spec too.
        data_key += "_dropsat_" + hashlib.md5(args.spec.encode()).hexdigest()[:8]
    qs, accepted, violated = annotate(eps, dfa)
    if args.drop_satisfying and accepted.any():
        raise RuntimeError("--drop_satisfying left satisfying episodes in the data")
    returns = eps.returns()
    rtg_scale = float(np.abs(returns).max()) or 1.0
    max_ep_len = max(len(a) for a in eps.act) + args.horizon + 2

    # episodes held out only to check the auxiliary models (the DT always trains on all its episodes)
    perm = np.random.default_rng(12345).permutation(len(eps))
    n_hold = max(1, int(args.holdout_frac * len(eps)))
    hold_idx, fit_idx = perm[:n_hold], perm[n_hold:]
    eps_hold, eps_fit = eps.subset(hold_idx), eps.subset(fit_idx)

    train_eps, train_qs = eps, qs
    if args.method == "dt_filter":
        keep = np.where(accepted)[0]
        if len(keep) == 0:
            raise SystemExit(f"dt_filter: no episode satisfies {args.spec!r}")
        train_eps, train_qs = eps.subset(keep), [qs[i] for i in keep]
    elif args.method == "dt_relabel":
        scale = args.relabel_scale * float(np.abs(returns).max())
        train_eps = relabel_rewards(eps, qs, dfa, penalty=scale, bonus=scale)
        rtg_scale = float(np.abs(train_eps.returns()).max()) or 1.0
    train_returns = train_eps.returns()
    target_return = float(np.quantile(train_returns, args.target_q))
    # dt_cost, CDT-lite (cost-to-go token): per-step costs of the training episodes, and the cost scale (the largest
    # episode cost, as rtg_scale is the largest episode return)
    train_costs, cost_scale = None, 1.0
    if args.method == "dt_cost":
        train_costs = step_costs(train_eps)
        cost_scale = float(max(float(c.sum()) for c in train_costs)) or 1.0

    info = {"n_episodes": len(eps), "n_train_episodes": len(train_eps), "data_sat_frac": float(accepted.mean()),
            "data_viol_frac": float(violated.mean()), "return_quantiles": np.quantile(returns, [0, .5, .9, 1]).tolist(),
            "dfa_states": dfa.Q, "dfa_sinks": int(dfa.sinks.sum()), "rtg_scale": rtg_scale,
            "target_return": target_return, "drop_satisfying": bool(args.drop_satisfying),
            "n_episodes_full": n_episodes_full, "n_dropped": n_dropped}
    if train_costs is not None:
        ep_costs = np.array([float(c.sum()) for c in train_costs])
        info.update({"cost_scale": cost_scale, "target_cost": args.target_cost,
                     "cost_quantiles": np.quantile(ep_costs, [0, .5, .9, 1]).tolist(),
                     "zero_cost_frac": float((ep_costs == 0).mean())})
    if eps.kinds and eps.kinds[0] != "dsrl":
        info["behaviour_counts"] = {k: int(sum(1 for x in eps.kinds if x == k)) for k in sorted(set(eps.kinds))}
    print(json.dumps({"data": info}), flush=True)

    # ------------------------------------------------------------------ DT
    s_mean = np.concatenate(train_eps.obs).mean(0)
    s_std = np.concatenate(train_eps.obs).std(0) + 1e-6
    dt = DecisionTransformer(eps.state_dim, eps.act_dim, max_ep_len, args.hidden, args.layers, args.heads,
                             args.dropout, s_mean, s_std, cost_token=train_costs is not None).to(device)
    sampler = WindowSampler(train_eps, train_qs, args.K, rtg_scale, max_ep_len, costs=train_costs,
                            cost_scale=cost_scale)

    # ------------------------------------------------------------------ logic loss and its auxiliary models
    logic, aux, lagr = None, {}, None
    if args.method == "dt_ll" and (args.alpha > 0 or args.lagrangian):
        if args.env == "pointnav":
            tau = args.tau
            predicates = lambda s: pn.soft_labels(s, tau)  # noqa: E731
            predicate_logits = lambda s: pn.soft_label_logits(s, tau)  # noqa: E731
        else:
            clf, rep = cached(args.cache, f"{data_key}_pred_s{args.seed}",
                              lambda: PredicateClassifier(eps.state_dim, len(preds)),
                              lambda m: fit_predicates(m, eps_fit, eps_hold, args.clf_steps, 512, 1e-3, device, args.seed))
            clf = clf.to(device).eval().requires_grad_(False)
            aux.update(rep)
            predicates, predicate_logits = clf, clf.logits
        if args.model == "oracle":
            if args.env != "pointnav":
                raise SystemExit("--model oracle exists for PointNav only")
            dynamics = lambda s, a: (pn.torch_step(s, a), pn.torch_reward(pn.torch_step(s, a)),  # noqa: E731
                                     torch.zeros(s.shape[0], device=s.device))
        else:
            dyn, rep = cached(args.cache, f"{data_key}_dyn_E{args.dyn_ensemble}_n{args.dyn_steps}_s{args.seed}",
                              lambda: DynamicsEnsemble(eps.state_dim, eps.act_dim, E=args.dyn_ensemble),
                              lambda m: fit_dynamics(m, eps_fit, eps_hold, args.dyn_steps, 256, 1e-3, device,
                                                     seed=args.seed))
            dyn = dyn.to(device).eval().requires_grad_(False)
            aux.update(rep)
            mode = args.model_mode
            dynamics = lambda s, a: dyn.predict(s, a, mode)  # noqa: E731
        value = None
        if args.target == "value":
            spec_key = hashlib.md5(args.spec.encode()).hexdigest()[:8]
            value, rep = cached(args.cache, f"{data_key}_value_{spec_key}_s{args.seed}",
                                lambda: SatisfactionValue(eps.state_dim, dfa.Q, dfa.sinks),
                                lambda m: fit_value(m, eps_fit, [qs[i] for i in fit_idx], accepted[fit_idx], eps_hold,
                                                    [qs[i] for i in hold_idx], accepted[hold_idx], args.value_steps,
                                                    512, 1e-3, device, args.seed))
            value = value.to(device).eval().requires_grad_(False)
            aux.update(rep)
        logic = ImaginedLogicLoss(dfa, predicates, dynamics, args.horizon, args.target, value, args.uncert_coef,
                                  args.imag_rtg, rtg_scale, max_ep_len, imag_cond=args.imag_cond,
                                  target_return=target_return, logspace=args.logspace,
                                  predicate_logits=predicate_logits, restart_monitor=args.restart_monitor).to(device)
        if args.lagrangian:
            lagr = Lagrangian(args.delta, args.lambda_init, args.lambda_lr, args.lambda_max)
        print(json.dumps({"aux": aux}), flush=True)

    # ------------------------------------------------------------------ training
    opt = torch.optim.AdamW(dt.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 1000))
    log_rows, acc = [], {}
    for step in range(1, args.steps + 1):
        batch = sampler.sample(args.batch, rng, device)
        pred = dt(batch["states"], batch["actions"], batch["rtg"], batch["timesteps"], batch["mask"],
                  ctg=batch.get("ctg"))                  # "ctg" only in dt_cost batches
        m = batch["mask"].unsqueeze(-1)
        mse = (((pred - batch["actions"]) ** 2) * m).sum() / (m.sum() * eps.act_dim)
        loss, lstats = mse, {}
        if logic is not None and step % args.logic_every == 0:
            ll, lstats = logic(dt, batch, pred[:, -1])
            lstats["logic"] = float(ll.detach())
            if lagr is not None:
                lstats["lambda"] = lagr.lam              # the weight this step's gradient used
                loss = mse + lagr.lam * ll
                if "logic_c" in lstats:                  # no live window: nothing measured, lambda unchanged
                    lagr.update(lstats["logic_c"])
            else:
                loss = (1 - args.alpha) * mse + args.alpha * ll if args.weighting == "convex" else mse + args.alpha * ll
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dt.parameters(), 0.25)
        opt.step()
        sched.step()
        for k, v in {"mse": float(mse.detach()), **lstats}.items():
            acc.setdefault(k, []).append(v)
        if step % args.log_every == 0 or step == args.steps:
            row = {"step": step, **{k: float(np.mean(v)) for k, v in acc.items()}}
            log_rows.append(row)
            acc = {}
            print(json.dumps(row), flush=True)

    # ------------------------------------------------------------------ evaluation
    cost_cond = {} if train_costs is None else {"target_cost": args.target_cost, "cost_scale": cost_scale}
    if args.env == "pointnav":
        ev = evaluate_pointnav(dt, dfa, target_return, rtg_scale, args.K, device, args.eval_episodes or 100, args.seed,
                               **cost_cond)
    else:
        ev = evaluate_dsrl(dt, dfa, args.task, target_return, rtg_scale, args.K, device, args.eval_episodes or 20,
                           args.seed, float(full_returns.min()), float(full_returns.max()), **cost_cond)
    # after the evaluation, so that it is unchanged: imagined satisfaction of one fixed batch of training anchors
    # with the dataset's return-to-go and with the evaluation target
    probe = {}
    if logic is not None:
        probe = probe_conditioning(dt, logic, sampler.sample(512, np.random.default_rng(20_000 + args.seed), device))
    final_lambda = None if lagr is None else lagr.lam
    runtime = time.time() - t0
    print(json.dumps({"eval": ev, "probe": probe, "final_lambda": final_lambda, "runtime_s": runtime}), flush=True)

    last = log_rows[-1] if log_rows else {}
    metrics = {"config": vars(args), "data": info, "aux": aux, "eval": ev, "train_last": last, "probe": probe,
               "final_lambda": final_lambda, "runtime_s": runtime}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with open(out / "train_log.csv", "w", newline="") as f:
        keys = sorted({k for r in log_rows for k in r}, key=lambda k: (k != "step", k))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(log_rows)
    if args.save_model:
        torch.save(dt.state_dict(), out / "dt.pt")

    if args.results:
        row = {"tag": args.tag, "env": args.env, "task": args.task if args.env == "dsrl" else "",
               "spec": args.spec, "method": args.method, "alpha": args.alpha, "weighting": args.weighting,
               "horizon": args.horizon, "target": args.target, "model": args.model, "model_mode": args.model_mode,
               "uncert_coef": args.uncert_coef, "tau": args.tau, "imag_cond": args.imag_cond,
               "lagrangian": int(args.lagrangian), "delta": args.delta if args.lagrangian else "",
               "logic_every": args.logic_every, "mix": args.pn_mix if args.env == "pointnav" else "",
               "steps": args.steps, "seed": args.seed, "n_train_episodes": len(train_eps),
               "data_sat_frac": info["data_sat_frac"], "data_viol_frac": info["data_viol_frac"],
               "target_return": target_return, "final_mse": last.get("mse"), "final_logic": last.get("logic"),
               "logic_p": last.get("logic_p"), "logic_c": last.get("logic_c"), "final_lambda": final_lambda,
               "logic_p_data": probe.get("logic_p_data"), "logic_p_target": probe.get("logic_p_target"),
               "imag_disagreement": last.get("imag_disagreement"),
               "dyn_H10_relative": aux.get("dyn_H10_relative"), "pred_balanced_acc": aux.get("pred_balanced_acc"),
               "value_brier": aux.get("value_brier"), "runtime_s": round(runtime, 1), "run_dir": str(out),
               "target_cost": args.target_cost if train_costs is not None else "",
               "logspace": int(args.logspace) if args.method == "dt_ll" else "",
               "drop_satisfying": int(args.drop_satisfying), "n_dropped": n_dropped,
               "restart_monitor": int(args.restart_monitor) if args.method == "dt_ll" else "",
               "logic_used_frac": last.get("logic_used_frac", last.get("logic_live_frac")),
               "target_q": args.target_q}
        row.update({k: ev.get(k) for k in ("return_mean", "norm_return", "cost_mean", "norm_cost", "sat_rate",
                                           "viol_rate", "goal_rate", "B_rate", "H_rate")})
        path = Path(args.results)
        with file_lock(path.with_suffix(".lock")):
            new = not path.exists()
            with open(path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
                if new:
                    w.writeheader()
                w.writerow({k: row.get(k) for k in RESULT_COLUMNS})
    return metrics


if __name__ == "__main__":
    main(sys.argv[1:])
