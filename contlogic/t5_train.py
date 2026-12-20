"""One Table-5 run on a DSRL dataset: DT, DT+Oracle or DT+Oracle+LL, scored on the dataset's LTLf formulas.

Methods (docs/dsrl_ltlf_specs.md gives the formulas; t5_specs.py implements them):
  dt            plain DT (formula-free). Trained once per dataset and seed; its test rollouts are scored on EVERY
                formula of the dataset (one results row per formula), from the recorded proposition traces.
  dt_oracle     DT that also receives the ground-truth automaton state of --formula (one-hot, summed into the state
                token), in training (from the dataset's labels) and at test time (the DFA run online on the hard labels).
  dt_oracle_ll  dt_oracle + the logic loss, L = alpha L_phi + (1 - alpha) L_D with gradient-balanced weighting
                (t5_logic.GradBalancer): alpha is the share of the update direction from the logic term.
  aux           only fits and caches the auxiliary models of a dataset and seed (dynamics ensemble, learned
                predicate classifiers); no DT, no results row. Lets the runner fit them before the LL runs need them.

Trace convention: one letter per transition (labels of o_1..o_T); o_0 gives none (stale in 6 of the 8 Bullet
datasets). The dynamics model of the LL runs is fitted without the o_0 -> o_1 transitions, and the loss does not use
anchors at t = 0 (t5_specs.py, t5_logic.py).

Example:
  python -m contlogic.t5_train --task BallCircle --method dt_oracle_ll --formula BC9 --alpha 0.3 \
      --out runs/x --results runs/results.csv --cache runs/cache
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from contlogic.automata import build_spec, spec_predicates
from contlogic.models import DecisionTransformer, DynamicsEnsemble, PredicateClassifier, SatisfactionValue
from contlogic.models import _stats, fit_dynamics, fit_value
from contlogic.t5_data import OracleWindowSampler, dfa_states, load_task, run_many, to_episodes, without_first_step
from contlogic.t5_eval import rollout, score
from contlogic.t5_logic import GradBalancer, OracleLogicLoss
from contlogic.t5_specs import FAMILY_OF, family_pred_order, formula, formulas_for, props_for, soft_kind, trace_letters
from contlogic.train import file_lock, seed_everything

T5_COLUMNS = [
    "tag", "task", "family", "formula", "spec", "method", "alpha", "horizon", "target", "potential_gamma", "balance",
    "logic_every", "steps", "seed", "eval_episodes", "n_train_episodes", "dfa_states", "data_sat_frac",
    "target_return", "return_mean", "return_std", "norm_return", "cost_mean", "norm_cost", "sr", "viol_rate",
    "final_mse", "final_logic", "logic_p", "logic_used_frac", "grad_cos", "logic_scale", "dyn_H10_relative",
    "pred_balanced_acc", "value_brier", "runtime_s", "run_dir",
]


def get_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", required=True, help="DSRL dataset name (BallCircle, PointGoal1, AntVelocity, easysparse)")
    p.add_argument("--method", choices=["dt", "dt_oracle", "dt_oracle_ll", "aux"], required=True)
    p.add_argument("--formula", default=None, help="formula id (BC1 .. BC10, BR1 .., SGG1 ..); dt_oracle* only")
    p.add_argument("--formulas", default=None, help="dt only: comma-separated formula ids to score (default all)")
    p.add_argument("--alpha", type=float, default=0.0)
    p.add_argument("--balance", choices=["grad", "none"], default="grad",
                   help="grad: gradient-balanced convex weighting (default); none: raw (1-a) L_D + a L_phi")
    p.add_argument("--balance_beta", type=float, default=0.99)
    p.add_argument("--horizon", type=int, default=25)
    p.add_argument("--target", choices=["potential", "safe", "value"], default="potential")
    p.add_argument("--potential_gamma", type=float, default=0.9)
    p.add_argument("--logic_every", type=int, default=1)
    p.add_argument("--uncert_coef", type=float, default=0.0)
    p.add_argument("--data_dir", default=None, help="DSRL datasets (default $DSRL_DATASET_DIR or /data/dsrl)")
    p.add_argument("--holdout_frac", type=float, default=0.1)
    # DT
    p.add_argument("--steps", type=int, default=18000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--K", type=int, default=20)
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--heads", type=int, default=1)
    p.add_argument("--dropout", type=float, default=0.1)
    # auxiliary models
    p.add_argument("--dyn_steps", type=int, default=20000)
    p.add_argument("--dyn_ensemble", type=int, default=5)
    p.add_argument("--clf_steps", type=int, default=5000)
    p.add_argument("--value_steps", type=int, default=10000)
    # evaluation and output
    p.add_argument("--target_q", type=float, default=0.9)
    p.add_argument("--eval_episodes", type=int, default=50)
    p.add_argument("--cost_limit", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", required=True)
    p.add_argument("--results", default=None)
    p.add_argument("--cache", default=None)
    p.add_argument("--tag", default="")
    p.add_argument("--device", default="auto")
    p.add_argument("--save_model", action="store_true")
    p.add_argument("--log_every", type=int, default=500)
    return p


# GPU runs of run_matrix must not fall back to the CPU: a container that lost its GPUs (the nvidia-container-toolkit
# issue after a host `systemctl daemon-reload`) made every later run train on the CPU, 100x slower, with no error.
# run_matrix sets CONTLOGIC_REQUIRE_CUDA=1 for every run it gives a GPU; --device cuda requires it too. Such a run that
# finds no usable GPU, at the start or through a CUDA error later, exits with GPU_LOST_EXIT, which run_matrix reads as
# "the container lost its GPUs", not as a failed experiment. The default --device auto without the variable is
# unchanged.
GPU_LOST_EXIT = os.EX_TEMPFAIL       # 75
GPU_MISSING_MSG = "GPU not available in this container"


def cuda_required(device_arg):
    """True when the run must use CUDA: --device cuda[:i], or CONTLOGIC_REQUIRE_CUDA=1 with --device auto."""
    if device_arg.startswith("cuda"):
        return True
    return device_arg == "auto" and os.environ.get("CONTLOGIC_REQUIRE_CUDA") == "1"


def resolve_device(device_arg):
    """The torch device of a run; exits with GPU_LOST_EXIT if CUDA is required and not usable."""
    if not cuda_required(device_arg):
        return torch.device("cuda" if (device_arg == "auto" and torch.cuda.is_available()) else
                            ("cpu" if device_arg == "auto" else device_arg))
    name = "cuda" if device_arg == "auto" else device_arg
    try:
        ok = torch.cuda.is_available()
        if ok:
            torch.zeros(1, device=name)          # creates the CUDA context: is_available alone can be optimistic
    except RuntimeError:
        ok = False
    if not ok:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "<unset>")
        print(f"{GPU_MISSING_MSG} (CUDA required, CUDA_VISIBLE_DEVICES={visible}); exit {GPU_LOST_EXIT}",
              file=sys.stderr, flush=True)
        raise SystemExit(GPU_LOST_EXIT)
    return torch.device(name)


def gpu_lost_error(e):
    """A RuntimeError from CUDA, the driver or NVML that can mean the GPU went away. Out-of-memory and device-side
    asserts are excluded: they are this run's own failures (run_matrix also re-checks that the GPUs are gone before it
    stops)."""
    if not isinstance(e, RuntimeError) or isinstance(e, getattr(torch, "OutOfMemoryError", ())):
        return False
    msg = str(e)
    if "out of memory" in msg or "device-side assert" in msg:
        return False
    if isinstance(e, getattr(torch, "AcceleratorError", ())):
        return True
    return any(s in msg for s in ("CUDA error", "cudaError", "CUDA driver", "NVML", "CUDA-capable device",
                                  "CUDA initialization", "NVIDIA driver", "CUBLAS_STATUS", "CUDNN_STATUS"))


def cli(argv=None):
    """main() as a command: a CUDA error of a run that requires CUDA becomes exit GPU_LOST_EXIT."""
    args = get_parser().parse_args(argv)
    try:
        main(argv)
    except RuntimeError as e:
        if not (cuda_required(args.device) and gpu_lost_error(e)):
            raise
        traceback.print_exc()
        print(f"GPU access lost during the run ({type(e).__name__}: {str(e).splitlines()[0] if str(e) else ''}); "
              f"exit {GPU_LOST_EXIT}", file=sys.stderr, flush=True)
        raise SystemExit(GPU_LOST_EXIT) from None


def cached(cache_dir, key, build, fit):
    """train.cached with an atomic write (a temporary file, then os.replace): a run stopped while saving (docker stop,
    a crash) leaves no half-written cache file for the next runs of the same dataset and seed to load."""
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
        tmp = path.with_name(f"{path.name}.tmp{os.getpid()}")
        torch.save({"state": {k: v.cpu() for k, v in module.state_dict().items()}, "report": report}, tmp)
        os.replace(tmp, path)
        return module, report


def fit_classifier(clf, X, Y, X_hold, Y_hold, steps, batch, lr, device, seed=0):
    """A PredicateClassifier on (o_{t+1}, label of letter t), class-balanced as models.fit_predicates."""
    clf.s_mean, clf.s_std = _stats(X)
    clf.to(device)
    X, Y = torch.tensor(X, device=device), torch.tensor(Y.astype(np.float32), device=device)
    pos = Y.mean(0).clamp(1e-3, 1 - 1e-3)
    opt = torch.optim.Adam(clf.parameters(), lr=lr)
    g = torch.Generator(device=device).manual_seed(seed)
    for _ in range(steps):
        idx = torch.randint(X.shape[0], (batch,), device=device, generator=g)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            clf.net((X[idx] - clf.s_mean) / clf.s_std), Y[idx], pos_weight=(1 - pos) / pos)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        P = clf(torch.tensor(X_hold, device=device)) > 0.5
        Yh = torch.tensor(Y_hold, device=device).bool()
        tpr = ((P & Yh).sum(0) / Yh.sum(0).clamp(min=1)).cpu().numpy()
        tnr = ((~P & ~Yh).sum(0) / (~Yh).sum(0).clamp(min=1)).cpu().numpy()
    return {"pred_balanced_acc": float(((tpr + tnr) / 2).mean())}


def predicate_logit_fn(props, names, clfs):
    """states [N, ds] -> logits [N, k] for the formula's predicates (margins / tau, or classifier logits)."""
    parts = []
    for n in names:
        kind, p = soft_kind(props, n)
        parts.append(("m", p.logit) if kind == "margin" else ("c", clfs[p.name]))

    def f(s):
        cols = [fn(s, torch) if k == "m" else fn.logits(s)[:, 0] for k, fn in parts]
        return torch.stack(cols, dim=-1)
    return f


def main(argv=None):
    args = get_parser().parse_args(argv)
    if args.method in ("dt_oracle", "dt_oracle_ll") and not args.formula:
        raise SystemExit(f"--method {args.method} needs --formula")
    if args.method == "dt_oracle_ll" and not 0.0 <= args.alpha <= 1.0:
        raise SystemExit("--alpha must be in [0, 1] (L = alpha L_phi + (1 - alpha) L_D)")
    t0 = time.time()
    device = resolve_device(args.device)
    torch.set_num_threads(int(os.environ.get("CONTLOGIC_THREADS", "2")))
    # flush float32 denormals to zero (CPU): the soft DFA belief exp(log b) has masses like e^-100 when margins are
    # large, and denormal arithmetic on x86 made a logic step up to 10x slower; values below 1e-38 change nothing here
    torch.set_flush_denormal(True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)
    rng = np.random.default_rng(args.seed)

    # ------------------------------------------------------------------ data, propositions, formulas
    task, fam = args.task, FAMILY_OF[args.task]
    d = load_task(task, args.data_dir)
    props = props_for(task)
    names = family_pred_order(task)
    letters = [trace_letters(props, names, o, c, r, tm) for o, c, r, tm in zip(d["obs"], d["cost"], d["rew"], d["term"])]
    eps = to_episodes(d, letters)
    returns = eps.returns()
    rtg_scale = float(np.abs(returns).max()) or 1.0
    max_ep_len = max(len(a) for a in eps.act) + args.horizon + 2
    target_return = float(np.quantile(returns, args.target_q))
    perm = np.random.default_rng(12345).permutation(len(eps))
    n_hold = max(1, int(args.holdout_frac * len(eps)))
    hold_idx, fit_idx = perm[:n_hold], perm[n_hold:]

    if args.method == "dt":
        chosen = formulas_for(task)
        if args.formulas:
            want = args.formulas.split(",")
            chosen = [(f, s) for f, s in chosen if f in want]
    elif args.method == "aux":
        chosen = []
    else:
        chosen = [(args.formula, formula(task, args.formula))]
    fdfa = {}
    for fid, spec in chosen:
        fp = spec_predicates(spec)
        dfa = build_spec(spec, fp)
        cols = [names.index(n) for n in fp]
        acc, _ = run_many(dfa, [lab[:, cols] for lab in letters])
        fdfa[fid] = (spec, fp, dfa, cols, float(acc.mean()))
    info = {"task": task, "family": fam, "n_episodes": len(eps), "rtg_scale": rtg_scale, "target_return": target_return,
            "props": names, "formulas": {f: {"spec": v[0], "preds": v[1], "states": v[2].Q, "sinks": int(v[2].sinks.sum()),
                                             "data_sat_frac": v[4]} for f, v in fdfa.items()},
            "return_quantiles": np.quantile(returns, [0, .5, .9, 1]).tolist()}
    print(json.dumps({"data": info}), flush=True)

    oracle = args.method in ("dt_oracle", "dt_oracle_ll")
    fid = args.formula if oracle else None
    if oracle:
        spec, fp, dfa, cols, _ = fdfa[fid]
        q_in = [dfa_states(dfa, lab[:, cols]) for lab in letters]
    else:
        dfa, cols = None, None
        q_in = [np.zeros(len(o), np.int64) for o in eps.obs]

    # ------------------------------------------------------------------ auxiliary models (LL, or the aux method)
    aux, logic = {}, None
    need_aux = args.method == "aux" or (args.method == "dt_oracle_ll" and args.alpha > 0)
    if need_aux:
        eps_fit, eps_hold = eps.subset(fit_idx), eps.subset(hold_idx)
        dyn_key = f"t5_{task}_dyn_E{args.dyn_ensemble}_n{args.dyn_steps}_skip0_s{args.seed}"
        dyn, rep = cached(args.cache, dyn_key, lambda: DynamicsEnsemble(eps.state_dim, eps.act_dim, E=args.dyn_ensemble),
                          lambda m: fit_dynamics(m, without_first_step(eps_fit), without_first_step(eps_hold),
                                                 args.dyn_steps, 256, 1e-3, device, seed=args.seed))
        dyn = dyn.to(device).eval().requires_grad_(False)
        aux.update(rep)
        # learned predicates: the formula's (LL), or every learned one of the family (aux)
        want = fp if args.method == "dt_oracle_ll" else names
        learned = sorted({soft_kind(props, n)[1].name for n in want if soft_kind(props, n)[0] == "learned"})
        clfs = {}
        for name in learned:
            j = names.index(name)
            X = np.concatenate([o[1:] for o in eps_fit.obs])
            Y = np.concatenate([lab[1:, j:j + 1] for lab in eps_fit.labels])
            Xh = np.concatenate([o[1:] for o in eps_hold.obs])
            Yh = np.concatenate([lab[1:, j:j + 1] for lab in eps_hold.labels])
            clf, crep = cached(args.cache, f"t5_{task}_clf_{name}_n{args.clf_steps}_s{args.seed}",
                               lambda: PredicateClassifier(eps.state_dim, 1),
                               lambda m: fit_classifier(m, X, Y, Xh, Yh, args.clf_steps, 512, 1e-3, device, args.seed))
            clfs[name] = clf.to(device).eval().requires_grad_(False)
            aux[f"pred_balanced_acc_{name}"] = crep["pred_balanced_acc"]
        if learned:
            aux["pred_balanced_acc"] = float(np.mean([aux[f"pred_balanced_acc_{n}"] for n in learned]))
        if args.method == "dt_oracle_ll":
            value = None
            if args.target == "value":
                acc_all = np.array([bool(dfa.accepting[q[-1]]) for q in q_in])
                vkey = hashlib.md5(spec.encode()).hexdigest()[:8]
                value, vrep = cached(args.cache, f"t5_{task}_value_{fid}_{vkey}_n{args.value_steps}_s{args.seed}",
                                     lambda: SatisfactionValue(eps.state_dim, dfa.Q, dfa.sinks),
                                     lambda m: fit_value(m, eps_fit, [q_in[i] for i in fit_idx], acc_all[fit_idx],
                                                         eps_hold, [q_in[i] for i in hold_idx], acc_all[hold_idx],
                                                         args.value_steps, 512, 1e-3, device, args.seed))
                value = value.to(device).eval().requires_grad_(False)
                aux.update(vrep)
            logic = OracleLogicLoss(dfa, predicate_logit_fn(props, fp, clfs), lambda s, a: dyn.predict(s, a, "mean"),
                                    args.horizon, args.target, value, args.potential_gamma, rtg_scale, max_ep_len,
                                    oracle=True, uncert_coef=args.uncert_coef).to(device)
        print(json.dumps({"aux": aux}), flush=True)
    if args.method == "aux":
        (out / "metrics.json").write_text(json.dumps({"config": vars(args), "data": info, "aux": aux,
                                                      "runtime_s": time.time() - t0}, indent=2))
        return {"aux": aux}

    # ------------------------------------------------------------------ DT
    s_mean = np.concatenate(eps.obs).mean(0)
    s_std = np.concatenate(eps.obs).std(0) + 1e-6
    dt = DecisionTransformer(eps.state_dim, eps.act_dim, max_ep_len, args.hidden, args.layers, args.heads,
                             args.dropout, s_mean, s_std, q_states=dfa.Q if oracle else 0).to(device)
    sampler = OracleWindowSampler(eps, q_in, args.K, rtg_scale, max_ep_len, dfa.Q if oracle else 0)
    opt = torch.optim.AdamW(dt.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 1000))
    balancer = GradBalancer(args.alpha, args.balance_beta, args.balance) if logic is not None else None
    log_rows, acc_stats = [], {}
    for step in range(1, args.steps + 1):
        batch = sampler.sample(args.batch, rng, device)
        pred = dt(batch["states"], batch["actions"], batch["rtg"], batch["timesteps"], batch["mask"],
                  qin=batch.get("qin"))
        m = batch["mask"].unsqueeze(-1)
        mse = (((pred - batch["actions"]) ** 2) * m).sum() / (m.sum() * eps.act_dim)
        lstats = {}
        opt.zero_grad()
        if logic is not None and step % args.logic_every == 0:
            ll, lstats = logic(dt, batch, pred[:, -1])
            used = lstats.get("logic_used_frac", 0.0) > 0
            lstats["logic"] = float(ll.detach())
            lstats.update(balancer.backward(dt.parameters(), mse, ll, used))
        else:
            mse.backward()
        torch.nn.utils.clip_grad_norm_(dt.parameters(), 0.25)
        opt.step()
        sched.step()
        for k, v in {"mse": float(mse.detach()), **lstats}.items():
            acc_stats.setdefault(k, []).append(v)
        if step % args.log_every == 0 or step == args.steps:
            row = {"step": step, **{k: float(np.mean(v)) for k, v in acc_stats.items()}}
            log_rows.append(row)
            acc_stats = {}
            print(json.dumps(row), flush=True)

    # ------------------------------------------------------------------ evaluation
    record = rollout(dt, task, props, names, args.eval_episodes, args.seed, target_return, rtg_scale, args.K, device,
                     oracle=(dfa, cols) if oracle else None)
    np.savez_compressed(out / "traces.npz", **record)
    evals = {f: score(record, v[2], v[3], float(returns.min()), float(returns.max()), args.cost_limit)
             for f, v in fdfa.items()}
    runtime = time.time() - t0
    print(json.dumps({"eval": evals, "runtime_s": runtime}), flush=True)
    last = log_rows[-1] if log_rows else {}
    metrics = {"config": vars(args), "data": info, "aux": aux, "eval": evals, "train_last": last, "runtime_s": runtime}
    with open(out / "train_log.csv", "w", newline="") as f:
        keys = sorted({k for r in log_rows for k in r}, key=lambda k: (k != "step", k))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(log_rows)
    if args.save_model:
        torch.save(dt.state_dict(), out / "dt.pt")
    if args.results:
        rows = []
        for f, v in fdfa.items():
            ev = evals[f]
            ll_run = args.method == "dt_oracle_ll"
            rows.append({"tag": args.tag, "task": task, "family": fam, "formula": f, "spec": v[0], "method": args.method,
                         "alpha": args.alpha if ll_run else "", "horizon": args.horizon if ll_run else "",
                         "target": args.target if ll_run else "",
                         "potential_gamma": args.potential_gamma if ll_run and args.target == "potential" else "",
                         "balance": args.balance if ll_run else "", "logic_every": args.logic_every if ll_run else "",
                         "steps": args.steps, "seed": args.seed, "eval_episodes": args.eval_episodes,
                         "n_train_episodes": len(eps), "dfa_states": v[2].Q, "data_sat_frac": v[4],
                         "target_return": target_return, **{k: ev[k] for k in ("return_mean", "return_std",
                                                                               "norm_return", "cost_mean", "norm_cost",
                                                                               "sr", "viol_rate")},
                         "final_mse": last.get("mse"), "final_logic": last.get("logic"), "logic_p": last.get("logic_p"),
                         "logic_used_frac": last.get("logic_used_frac"), "grad_cos": last.get("grad_cos"),
                         "logic_scale": last.get("logic_scale"), "dyn_H10_relative": aux.get("dyn_H10_relative"),
                         "pred_balanced_acc": aux.get("pred_balanced_acc"), "value_brier": aux.get("value_brier"),
                         "runtime_s": round(runtime, 1), "run_dir": str(out)})
        path = Path(args.results)
        with file_lock(path.with_suffix(".lock")):
            new = not path.exists() or path.stat().st_size == 0
            if not new:
                with open(path) as f:
                    header = f.readline().strip().split(",")
                if header != T5_COLUMNS:
                    raise SystemExit(f"{path} has another header (not a Table-5 results file); use another --results")
            with open(path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=T5_COLUMNS)
                if new:
                    w.writeheader()
                for r in rows:
                    w.writerow({k: r.get(k) for k in T5_COLUMNS})
    # written last: run_matrix treats a run with metrics.json as finished, so its results rows must already exist
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    cli(sys.argv[1:])
