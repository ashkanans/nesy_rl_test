"""Per-step cost of the Table-5 methods on this machine, and the run time of the table5 matrices it implies.

  python -m contlogic.t5_bench --task BallCircle --formula BC9            # measure (full-size model, H 25)
  python -m contlogic.t5_bench --estimate --s_ll 0.15 --s_dt 0.02 --gpus 2 --per_gpu 4

Measuring: the full-size DT (hidden 128, 3 layers, K 20, batch 64), DT+Oracle, and DT+Oracle+LL (H 25, logic loss on
every step, gradient balancing), with an unfitted dynamics ensemble (the cost does not depend on the fit). On a GPU
the LL step is launch-bound (25 sequential DT passes and their backward), so it barely depends on the number of
anchors or the DFA size; run several copies at once (the server script's bench step does) to see the slowdown from
sharing one GPU. --all_anchors makes every anchor count (the worst case).

Estimating: wall time of a matrix = sum over runs of (steps x s/step + overhead) / (gpus x per_gpu), with s/step
measured under that concurrency. Overheads per run: data load + evaluation (50 episodes), --overhead_s; each
dataset-seed's aux run (dynamics fit) is counted as 600 s.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch


def measure(args):
    from contlogic.automata import build_spec, spec_predicates
    from contlogic.models import DecisionTransformer, DynamicsEnsemble
    from contlogic.t5_data import OracleWindowSampler, dfa_states, load_task, to_episodes
    from contlogic.t5_logic import GradBalancer, OracleLogicLoss
    from contlogic.t5_specs import family_pred_order, formula, props_for, trace_letters
    from contlogic.t5_train import predicate_logit_fn

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else
                          ("cpu" if args.device == "auto" else args.device))
    t0 = time.time()
    d = load_task(args.task, args.data_dir)
    P, names = props_for(args.task), family_pred_order(args.task)
    L = [trace_letters(P, names, o, c, r, tm) for o, c, r, tm in zip(d["obs"], d["cost"], d["rew"], d["term"])]
    eps = to_episodes(d, L)
    load_s = time.time() - t0
    spec = formula(args.task, args.formula)
    fp = spec_predicates(spec)
    dfa = build_spec(spec, fp)
    cols = [names.index(n) for n in fp]
    q_in = [dfa_states(dfa, x[:, cols]) for x in L]
    if args.all_anchors:     # every anchor live: every window's real state q0 (a timing worst case)
        q_in = [np.full_like(q, dfa.init) for q in q_in]
    mel = max(len(a) for a in eps.act) + args.horizon + 2
    S, A, S2, R = eps.flat()
    dyn = DynamicsEnsemble(eps.state_dim, eps.act_dim, E=5)
    dyn.set_stats(S, A, S2, R)
    dyn = dyn.to(device).eval().requires_grad_(False)
    out = {"task": args.task, "formula": args.formula, "dfa_states": dfa.Q, "device": str(device), "load_s": load_s}
    for method in ("dt", "dt_oracle", "dt_oracle_ll"):
        torch.manual_seed(0)
        Q = dfa.Q if method != "dt" else 0
        dt = DecisionTransformer(eps.state_dim, eps.act_dim, mel, 128, 3, 1, 0.1, q_states=Q).to(device)
        samp = OracleWindowSampler(eps, q_in, 20, float(np.abs(eps.returns()).max()), mel, Q)
        opt = torch.optim.AdamW(dt.parameters(), lr=1e-4)
        logic = None
        if method == "dt_oracle_ll":
            logic = OracleLogicLoss(dfa, predicate_logit_fn(P, fp, {}), lambda s, a: dyn.predict(s, a),
                                    args.horizon, rtg_scale=1000.0, max_ep_len=mel).to(device)
        bal = GradBalancer(0.5)
        rng = np.random.default_rng(0)
        n = args.steps if logic else 5 * args.steps
        times, used = [], []
        for step in range(n + args.warmup):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            b = samp.sample(64, rng, device)
            pred = dt(b["states"], b["actions"], b["rtg"], b["timesteps"], b["mask"], qin=b.get("qin"))
            m = b["mask"].unsqueeze(-1)
            mse = (((pred - b["actions"]) ** 2) * m).sum() / (m.sum() * eps.act_dim)
            opt.zero_grad()
            if logic is not None:
                ll, st = logic(dt, b, pred[:, -1])
                bal.backward(list(dt.parameters()), mse, ll, st["logic_used_frac"] > 0)
                used.append(st["logic_used_frac"])
            else:
                mse.backward()
            torch.nn.utils.clip_grad_norm_(dt.parameters(), 0.25)
            opt.step()
            if device.type == "cuda":
                torch.cuda.synchronize()
            if step >= args.warmup:
                times.append(time.perf_counter() - t1)
        out[f"{method}_s_per_step"] = float(np.median(times))
        if device.type == "cuda":         # peak memory of one run of this method (for sizing runs per GPU)
            out[f"{method}_cuda_peak_gb"] = torch.cuda.max_memory_allocated() / 1e9
            torch.cuda.reset_peak_memory_stats()
        if used:
            out["logic_used_frac"] = float(np.mean(used))
    print(json.dumps(out), flush=True)
    return out


def estimate(s_dt, s_or, s_ll, gpus, per_gpu, steps=18000, overhead_s=150.0, seeds=3, n_datasets=8):
    """Wall hours of table5_bullet (full) and table5_bullet_lite, from per-step seconds measured at per_gpu
    concurrent runs per GPU."""
    slots = gpus * per_gpu
    rows = {}
    for name, n_f, n_a in (("table5_bullet (10 formulas x 9 alphas)", 10, 9), ("table5_bullet_lite (5 x 3)", 5, 3)):
        runs_ll = n_datasets * n_f * n_a * seeds
        runs_or = n_datasets * n_f * seeds
        runs_dt = n_datasets * seeds
        proc_s = (runs_ll * (steps * s_ll + overhead_s) + runs_or * (steps * s_or + overhead_s)
                  + runs_dt * (steps * s_dt + overhead_s) + n_datasets * seeds * 600.0)
        rows[name] = {"runs": runs_ll + runs_or + runs_dt + n_datasets * seeds, "ll_runs": runs_ll,
                      "process_hours": proc_s / 3600, "wall_hours": proc_s / 3600 / slots,
                      "wall_days": proc_s / 86400 / slots}
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", default="BallCircle")
    p.add_argument("--formula", default="BC9")
    p.add_argument("--steps", type=int, default=20, help="timed LL steps (5x as many for dt, dt_oracle)")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--horizon", type=int, default=25)
    p.add_argument("--all_anchors", action="store_true")
    p.add_argument("--device", default="auto")
    p.add_argument("--data_dir", default=None)
    p.add_argument("--estimate", action="store_true", help="only print the matrix estimate from the --s_* values")
    p.add_argument("--s_dt", type=float, default=None)
    p.add_argument("--s_or", type=float, default=None)
    p.add_argument("--s_ll", type=float, default=None)
    p.add_argument("--gpus", type=int, default=2)
    p.add_argument("--per_gpu", type=int, default=4)
    p.add_argument("--overhead_s", type=float, default=150.0, help="per run: data load + 50 test episodes")
    args = p.parse_args(argv)
    if args.estimate:
        if args.s_dt is None or args.s_ll is None:
            raise SystemExit("--estimate needs --s_dt and --s_ll (and optionally --s_or)")
        rows = estimate(args.s_dt, args.s_or if args.s_or is not None else args.s_dt, args.s_ll, args.gpus,
                        args.per_gpu, overhead_s=args.overhead_s)
    else:
        torch.set_num_threads(int(os.environ.get("CONTLOGIC_THREADS", "2")))
        torch.set_flush_denormal(True)        # see t5_train.py
        m = measure(args)
        rows = estimate(m["dt_s_per_step"], m["dt_oracle_s_per_step"], m["dt_oracle_ll_s_per_step"], args.gpus,
                        args.per_gpu, overhead_s=args.overhead_s)
    for name, r in rows.items():
        print(f"{name}: {r['runs']} runs ({r['ll_runs']} LL), {r['process_hours']:.0f} process-hours, "
              f"{r['wall_hours']:.0f} h = {r['wall_days']:.1f} days on {args.gpus} GPU(s) x {args.per_gpu} runs",
              flush=True)


if __name__ == "__main__":
    main()
