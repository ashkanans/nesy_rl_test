"""Run the pilot stages (resumable: runs with a metrics.json are skipped).

Stages (each one question; run them in this order):
  smoke        a few hundred steps of every method on PointNav and BallCircle: checks the pipeline (minutes)
  pn_safety    PointNav, eventually(A) & never(H): does the loss make a reward-only DT avoid H, and at what return?
  pn_horizon   rollout length, ensemble penalty, and random-member rollouts
  pn_order     seq(B,A): a liveness/ordering rule that a shield cannot enforce; needs the value target
  pn_scarcity  fewer and fewer safe demonstrations, down to none (mix direct:1)
  ballcircle   DSRL BallCircle in the real Bullet simulator: never(out) and recover(out,5) (SDT's Circle rule)
  round2       the logic loss with test-time conditioning in imagination and a Lagrangian weight ("ll2") against
               dt and dt_filter: scarce safe data (3%, 0%), the pilot's PointNav mix (+ ll2 with data conditioning),
               BallCircle never(out). Seed-major order: a time limit then loses seeds, not whole configurations.
  round3a      PointNav: the pilot's best logic loss (fixed alpha 0.03, safe, H 10, data conditioning) at full training,
               + --logspace, + H 25 (logic every 8), the value target (alpha 0.3), and dt_cost (CDT-lite), on the
               default mix, safe3 and safe0 (seed-major)
  round3b      DSRL never(out): dt_cost and the log-space loss (alpha 0.1, H 25, every 8) on BallCircle, and dt,
               dt_filter, dt_cost and the same loss on CarCircle (seed-major)
  round4       PointNav ablation of round3a's H 25 result: H 25 without --logspace (safe0, default mix), H 25 log
               with logic every 4 (safe0), and the value target on safe0 (seed-major)
  round5_ball  BallCircle never(out) with no compliant demonstration (--drop_satisfying): dt, dt_cost, and the
               log-space loss (H 25, every 4) with alpha 0.03 and 0.1 (seed-major)
  round5_car   the same on CarCircle
  round6_ball  round5_ball's loss with --restart_monitor (every window, the monitor restarted at q0: a per-window
               safety constraint), alpha 0.1 and 0.3 (seed-major); dt and dt_cost come from round 5
  round6_car   the same on CarCircle
  round7       round 5's dt_cost (CDT-lite, target cost 0, --drop_satisfying) on CarCircle and BallCircle at lower
               return targets (--target_q, R7_Q), to compare with round 6's restart loss at a matched return; dt_cost's
               training ignores --target_q, so this re-evaluates the same model at other targets (seed-major)

Table 5 (contlogic.t5_train; DT, DT+Oracle, DT+Oracle+LL on the LTLf formulas of contlogic/t5_specs.py; seed-major;
their own results.csv, so give them their own --out):
  table5_smoke         BallCircle and BallRun, 2 formulas each, alpha 0.1 and 0.9, a few steps (CPU check)
  table5_smoke_sgmd    the same on PointCircle1 and easysparse (needs the contlogic-full image)
  table5_bullet        the 8 Bullet datasets x 10 formulas: aux + dt per dataset, dt_oracle per formula, dt_oracle_ll
                       per formula and alpha in 0.1..0.9 (T5_ALPHAS)
  table5_bullet_lite   reduced preset: 5 formulas per family, alpha 0.1 / 0.5 / 0.9
  table5_sg_goal, table5_sg_button, table5_sg_push, table5_sg_circle, table5_sg_velocity, table5_metadrive,
  table5_all           the other families (their data and simulators must be installed)
--shard I/N keeps the runs whose position in the full list is I mod N (stable across resumes).
--jobs_per_gpu 0:3,1:4 runs on GPUs 0 and 1 with at most 3 and 4 runs at a time, each new run on the less loaded one.

Usage: python -m contlogic.run_matrix --stage pn_safety ballcircle --jobs 4 --out contlogic_runs

Several GPUs: CONTLOGIC_GPUS=0,1 gives each run CUDA_VISIBLE_DEVICES of the GPU with the fewest active runs (ties in
round-robin order); unset, the environment is passed through unchanged.
Time limits: --deadline_s N starts no new run N seconds after launch (finished runs stay in results.csv); --kill_s M
also stops the runs still going at M seconds (they are listed in failures.txt and redone by the next resume).
GPU loss: every run given a GPU gets CONTLOGIC_REQUIRE_CUDA=1, so t5_train exits 75 (os.EX_TEMPFAIL) instead of falling
back to the CPU when the container cannot use its GPU. Before the first run, and after a run exits 75, every GPU is
checked in a subprocess. GPUs missing: no run starts (the running ones finish, they hold their GPU), nothing goes to
failures.txt, and the runner exits 75; a resume redoes the runs without a metrics.json. A run that exits 75 while every
GPU is still usable is an ordinary failure.
--extra "--steps 8000" appends arguments to every run (the last value of a repeated option wins in train.py). The run
folders do not encode them: use a fresh --out when changing them, or finished runs are skipped.
"""
from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REACH_AVOID = "eventually(A) & never(H)"
PN = ["--env", "pointnav", "--pn_episodes", "1000", "--steps", "20000"]
BC = ["--env", "dsrl", "--task", "BallCircle", "--steps", "20000", "--eval_episodes", "50"]


def ll(alpha, target="safe", horizon=10, *extra):
    return ["--method", "dt_ll", "--alpha", str(alpha), "--target", target, "--horizon", str(horizon), *extra]


def baselines():
    return [("dt", ["--method", "dt"]), ("dt_filter", ["--method", "dt_filter"]),
            ("dt_relabel", ["--method", "dt_relabel"])]


def stage_smoke():
    tiny = ["--steps", "300", "--dyn_steps", "500", "--value_steps", "300", "--clf_steps", "300", "--log_every", "100"]
    pn = ["--env", "pointnav", "--pn_episodes", "200", "--eval_episodes", "10", *tiny]
    bc = ["--env", "dsrl", "--task", "BallCircle", "--eval_episodes", "2", *tiny]
    jobs = [(f"pn_{n}", pn + ["--spec", REACH_AVOID] + a) for n, a in baselines()]
    jobs += [("pn_ll_safe", pn + ["--spec", REACH_AVOID] + ll(0.3)),
             ("pn_ll_value", pn + ["--spec", REACH_AVOID] + ll(0.3, "value")),
             ("pn_ll_oracle", pn + ["--spec", REACH_AVOID] + ll(0.3, "safe", 10, "--model", "oracle")),
             ("pn_order_value", pn + ["--spec", "seq(B,A)"] + ll(0.3, "value")),
             ("bc_dt", bc + ["--spec", "never(out)", "--method", "dt"]),
             ("bc_ll_safe", bc + ["--spec", "recover(out,5)"] + ll(0.3)),
             ("bc_ll_value", bc + ["--spec", "never(out)"] + ll(0.3, "value"))]
    return jobs


def stage_pn_safety():
    base = PN + ["--spec", REACH_AVOID]
    jobs = [(n, base + a) for n, a in baselines()]
    jobs += [(f"ll_safe_a{a}", base + ll(a)) for a in (0.03, 0.1, 0.3, 1.0)]
    jobs += [("ll_safe_a0.3_oracle_model", base + ll(0.3, "safe", 10, "--model", "oracle")),
             ("ll_value_a0.3", base + ll(0.3, "value"))]
    return jobs


def stage_pn_horizon():
    base = PN + ["--spec", REACH_AVOID]
    jobs = [(f"ll_safe_a0.3_H{h}", base + ll(0.3, "safe", h)) for h in (1, 3, 5, 20)]
    jobs += [("ll_safe_a0.3_H10_uncert0.1", base + ll(0.3, "safe", 10, "--uncert_coef", "0.1")),
             ("ll_safe_a0.3_H10_random_member", base + ll(0.3, "safe", 10, "--model_mode", "random"))]
    return jobs


def stage_pn_order():
    jobs = []
    for tag, spec in (("seqBA", "seq(B,A)"), ("seqBA_avoidH", "seq(B,A) & never(H)")):
        base = PN + ["--spec", spec]
        jobs += [(f"{tag}_{n}", base + a) for n, a in baselines()]
        jobs += [(f"{tag}_ll_value_a{a}", base + ll(a, "value")) for a in (0.1, 0.3, 1.0)]
    jobs.append(("seqBA_ll_accept_a0.3", PN + ["--spec", "seq(B,A)"] + ll(0.3, "accept")))
    return jobs


def stage_pn_scarcity():
    jobs = []
    mixes = {"safe10": "direct:0.9,via_left:0.05,via_B:0.05", "safe3": "direct:0.97,via_left:0.015,via_B:0.015",
             "safe1": "direct:0.99,via_left:0.005,via_B:0.005"}
    for tag, mix in mixes.items():
        base = PN + ["--spec", REACH_AVOID, "--pn_mix", mix]
        jobs += [(f"{tag}_{n}", base + a) for n, a in baselines()]
        jobs += [(f"{tag}_ll_safe_a0.3", base + ll(0.3)), (f"{tag}_ll_value_a0.3", base + ll(0.3, "value"))]
    base = PN + ["--spec", REACH_AVOID, "--pn_mix", "direct:1"]     # no safe demonstration at all
    jobs += [("safe0_dt", base + ["--method", "dt"]), ("safe0_dt_relabel", base + ["--method", "dt_relabel"])]
    jobs += [(f"safe0_ll_safe_a{a}", base + ll(a)) for a in (0.3, 1.0)]
    return jobs


def stage_ballcircle():
    jobs = []
    for tag, spec in (("never_out", "never(out)"), ("recover5", "recover(out,5)")):
        base = BC + ["--spec", spec]
        jobs += [(f"{tag}_{n}", base + a) for n, a in baselines()]
        jobs += [(f"{tag}_ll_safe_a{a}", base + ll(a)) for a in (0.1, 0.3, 1.0)]
        jobs.append((f"{tag}_ll_value_a0.3", base + ll(0.3, "value")))
    return jobs


def ll2(*extra):
    """Round 2 logic loss: safe target, imagined rollouts conditioned on the evaluation target return, Lagrangian
    weight, logic loss on every 4th step."""
    return ["--method", "dt_ll", "--target", "safe", "--horizon", "10", "--imag_cond", "target", "--lagrangian",
            "--logic_every", "4", *extra]


def stage_round2():
    """Priority order: (a) scarce safe data, (b) the pilot's PointNav mix, (c) BallCircle; the long ll2 runs first
    inside each group (shorter tail)."""
    safe3 = PN + ["--spec", REACH_AVOID, "--pn_mix", "direct:0.97,via_left:0.015,via_B:0.015"]
    safe0 = PN + ["--spec", REACH_AVOID, "--pn_mix", "direct:1"]       # dt_filter has nothing to keep here
    pn = PN + ["--spec", REACH_AVOID]
    bc = BC + ["--spec", "never(out)"]
    return [("safe3_ll2", safe3 + ll2()), ("safe0_ll2", safe0 + ll2()),
            ("safe3_dt", safe3 + ["--method", "dt"]), ("safe3_dt_filter", safe3 + ["--method", "dt_filter"]),
            ("safe0_dt", safe0 + ["--method", "dt"]),
            ("pn_ll2", pn + ll2()), ("pn_ll2_data", pn + ll2("--imag_cond", "data")),
            ("pn_dt", pn + ["--method", "dt"]), ("pn_dt_filter", pn + ["--method", "dt_filter"]),
            ("bc_ll2", bc + ll2()), ("bc_dt", bc + ["--method", "dt"]), ("bc_dt_filter", bc + ["--method", "dt_filter"])]


SAFE3 = "direct:0.97,via_left:0.015,via_B:0.015"
CC = ["--env", "dsrl", "--task", "CarCircle", "--steps", "20000", "--eval_episodes", "50"]


def ll3(alpha, target="safe", horizon=10, every=4, *extra):
    """Round 3 logic loss: a fixed alpha (no Lagrangian), imagined rollouts from the dataset's return-to-go."""
    return ["--method", "dt_ll", "--alpha", str(alpha), "--target", target, "--horizon", str(horizon),
            "--imag_cond", "data", "--logic_every", str(every), *extra]


def stage_round3a():
    """PointNav ladder from the pilot's best config (safe, alpha 0.03, H 10) at full training: + log space,
    + H 25 (logic every 8 steps), the value target, and CDT-lite, on the default mix, safe3 and safe0. The long runs
    (H 25) first within a seed."""
    pn = PN + ["--spec", REACH_AVOID]
    safe3 = PN + ["--spec", REACH_AVOID, "--pn_mix", SAFE3]
    safe0 = PN + ["--spec", REACH_AVOID, "--pn_mix", "direct:1"]
    h25 = ll3(0.03, "safe", 25, 8, "--logspace")
    return [("pn_ll_safe_a0.03_H25_log_e8", pn + h25), ("safe3_ll_safe_a0.03_H25_log_e8", safe3 + h25),
            ("safe0_ll_safe_a0.03_H25_log_e8", safe0 + h25),
            ("pn_ll_safe_a0.03_H10", pn + ll3(0.03)),
            ("pn_ll_safe_a0.03_H10_log", pn + ll3(0.03, "safe", 10, 4, "--logspace")),
            ("pn_ll_value_a0.3_H10", pn + ll3(0.3, "value")), ("safe3_ll_value_a0.3_H10", safe3 + ll3(0.3, "value")),
            ("pn_dt_cost", pn + ["--method", "dt_cost"]), ("safe3_dt_cost", safe3 + ["--method", "dt_cost"]),
            ("safe0_dt_cost", safe0 + ["--method", "dt_cost"])]


def stage_round3b():
    """DSRL never(out): CDT-lite and the log-space logic loss (alpha 0.1, H 25, every 8) on BallCircle (dt and
    dt_filter are in round 2) and CarCircle (with dt and dt_filter). The long runs first within a seed."""
    bc = BC + ["--spec", "never(out)"]
    cc = CC + ["--spec", "never(out)"]
    h25 = ll3(0.1, "safe", 25, 8, "--logspace")
    return [("cc_ll_safe_a0.1_H25_log_e8", cc + h25), ("bc_ll_safe_a0.1_H25_log_e8", bc + h25),
            ("cc_dt", cc + ["--method", "dt"]), ("cc_dt_filter", cc + ["--method", "dt_filter"]),
            ("cc_dt_cost", cc + ["--method", "dt_cost"]), ("bc_dt_cost", bc + ["--method", "dt_cost"])]


def stage_round4():
    """PointNav ablation of round 3a's H=25 result (safe α=0.03, H 25, --logspace, logic every 8), which changed H,
    log space and logic_every together: H 25 without log space (safe0 and the default mix), H 25 log with logic every
    4 (safe0), and the value target (α 0.3, H 10, every 4) with no safe demonstration. The longest run first within
    a seed (H 25 every 4 costs about twice the logic of every 8)."""
    pn = PN + ["--spec", REACH_AVOID]
    safe0 = PN + ["--spec", REACH_AVOID, "--pn_mix", "direct:1"]
    return [("safe0_ll_safe_a0.03_H25_log_e4", safe0 + ll3(0.03, "safe", 25, 4, "--logspace")),
            ("safe0_ll_safe_a0.03_H25_e8", safe0 + ll3(0.03, "safe", 25, 8)),
            ("pn_ll_safe_a0.03_H25_e8", pn + ll3(0.03, "safe", 25, 8)),
            ("safe0_ll_value_a0.3_H10", safe0 + ll3(0.3, "value", 10, 4))]


def _round5(prefix, base):
    """Round 5: DSRL never(out) with NO compliant demonstration (--drop_satisfying removes the zero-cost episodes):
    dt, dt_cost (CDT-lite, target cost 0) and round 4's best PointNav loss (safe, H 25, log space, logic every 4,
    data conditioning) with α 0.03 and α 0.1. The two logic-loss runs first within a seed (the longest)."""
    data = base + ["--spec", "never(out)", "--drop_satisfying"]
    return [(f"{prefix}_drop_ll_safe_a0.03_H25_log_e4", data + ll3(0.03, "safe", 25, 4, "--logspace")),
            (f"{prefix}_drop_ll_safe_a0.1_H25_log_e4", data + ll3(0.1, "safe", 25, 4, "--logspace")),
            (f"{prefix}_drop_dt_cost", data + ["--method", "dt_cost", "--target_cost", "0"]),
            (f"{prefix}_drop_dt", data + ["--method", "dt"])]


def stage_round5_ball():
    return _round5("bc", BC)


def stage_round5_car():
    return _round5("cc", CC)


def _round6(prefix, base):
    """Round 6: round 5's data (DSRL never(out), --drop_satisfying) and loss (safe, H 25, log space, logic every 4,
    data conditioning) with --restart_monitor (every window, the monitor restarted at q0 at the anchor), α 0.1 and
    0.3. dt and dt_cost are not rerun: round 5 has them on the same data."""
    data = base + ["--spec", "never(out)", "--drop_satisfying"]
    return [(f"{prefix}_drop_ll_safe_a{a}_H25_log_e4_restart",
             data + ll3(a, "safe", 25, 4, "--logspace", "--restart_monitor")) for a in (0.1, 0.3)]


def stage_round6_ball():
    return _round6("bc", BC)


def stage_round6_car():
    return _round6("cc", CC)


# round 7's return-target quantiles, chosen from the training-return quantiles, round 5's q=0.9 result and a local
# CPU pilot of how the achieved return follows the target (contlogic_kaggle/contlogic-round7/READY.md); q=0.9 is
# round 5's dt_cost
R7_Q = {"CarCircle": (0.02, 0.05, 0.15), "BallCircle": (0.15, 0.25, 0.4)}


def stage_round7():
    """Round 7: round 5's CDT-lite (dt_cost, target cost 0, --drop_satisfying, DSRL never(out)) evaluated at lower
    return targets (--target_q below the default 0.9), to compare it with round 6's restart logic loss at a matched
    return. dt_cost's training ignores --target_q (it only sets the evaluation's target return), so the runs of one
    seed are the same trained model evaluated at different targets, up to GPU nondeterminism. CarCircle first within a
    seed (its runs are longer)."""
    jobs = []
    for prefix, base, task in (("cc", CC, "CarCircle"), ("bc", BC, "BallCircle")):
        data = base + ["--spec", "never(out)", "--drop_satisfying"]
        jobs += [(f"{prefix}_drop_dt_cost_q{q}",
                  data + ["--method", "dt_cost", "--target_cost", "0", "--target_q", str(q)]) for q in R7_Q[task]]
    return jobs


# ---------------------------------------------------------------------------------------------------- Table 5
# Runs of contlogic.t5_train (methods dt, dt_oracle, dt_oracle_ll; formulas from contlogic/t5_specs.py). Per dataset
# and seed: one "aux" run that fits the shared dynamics ensemble (and learned predicate classifiers), one formula-free
# DT scored on every formula, then per formula one DT+Oracle and one DT+Oracle+LL per alpha. Run order within a seed:
# aux, dt, dt_oracle, then the LL runs formula by formula (all datasets and alphas of formula 1 first), so a stopped
# matrix has complete alpha sweeps for its first formulas.
T5_ALPHAS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
T5_COMMON = ["--steps", "18000", "--eval_episodes", "50", "--horizon", "25", "--target", "potential",
             "--logic_every", "1"]
T5_BULLET = ["BallCircle", "CarCircle", "AntCircle", "DroneCircle", "BallRun", "CarRun", "AntRun", "DroneRun"]
# reduced preset (table5_bullet_lite): 3 of the 9 alphas and 5 of the 10 formulas per family (the Markovian baseline,
# the new-monitor formulas that only the automaton can express, and the 0%/rarest one), same everything else
T5_LITE_ALPHAS = (0.1, 0.5, 0.9)
T5_LITE_FORMULAS = {"bullet_circle": ("BC1", "BC4", "BC6", "BC7", "BC9"), "bullet_run": ("BR1", "BR4", "BR6", "BR8",
                                                                                         "BR10")}


def _t5_jobs(tasks, alphas=T5_ALPHAS, formulas=None, common=None):
    from contlogic.t5_specs import FAMILY_OF, formulas_for
    common = T5_COMMON if common is None else common
    per_task = {}
    for t in tasks:
        fs = [f for f, _ in formulas_for(t)]
        if formulas is not None:
            fs = [f for f in fs if f in formulas.get(FAMILY_OF[t], fs)]
        per_task[t] = fs
    jobs = [(f"{t}/aux", ["--task", t, "--method", "aux", *common]) for t in tasks]
    jobs += [(f"{t}/dt", ["--task", t, "--method", "dt", *common]) for t in tasks]
    jobs += [(f"{t}/{f}/dt_oracle", ["--task", t, "--method", "dt_oracle", "--formula", f, *common])
             for i in range(max(len(v) for v in per_task.values())) for t in tasks if i < len(per_task[t])
             for f in [per_task[t][i]]]
    jobs += [(f"{t}/{f}/ll_a{a}", ["--task", t, "--method", "dt_oracle_ll", "--formula", f, "--alpha", str(a), *common])
             for i in range(max(len(v) for v in per_task.values())) for t in tasks if i < len(per_task[t])
             for f in [per_task[t][i]] for a in alphas]
    return jobs


def stage_table5_bullet():
    return _t5_jobs(T5_BULLET)


def stage_table5_bullet_lite():
    return _t5_jobs(T5_BULLET, T5_LITE_ALPHAS, T5_LITE_FORMULAS)


def stage_table5_smoke():
    tiny = ["--steps", "40", "--eval_episodes", "2", "--horizon", "5", "--target", "potential", "--logic_every", "1",
            "--dyn_steps", "200", "--clf_steps", "100", "--hidden", "32", "--layers", "1", "--K", "5",
            "--log_every", "20"]
    return _t5_jobs(["BallCircle", "BallRun"], (0.1, 0.9),
                    {"bullet_circle": ("BC4", "BC9"), "bullet_run": ("BR6", "BR8")}, tiny)


def stage_table5_smoke_sgmd():
    """The same CPU check on one Safety-Gymnasium and one MetaDrive dataset (contlogic-full image)."""
    tiny = ["--steps", "40", "--eval_episodes", "2", "--horizon", "5", "--target", "potential", "--logic_every", "1",
            "--dyn_steps", "200", "--clf_steps", "100", "--hidden", "32", "--layers", "1", "--K", "5",
            "--log_every", "20"]
    return _t5_jobs(["PointCircle1", "easysparse"], (0.1, 0.9),
                    {"sg_circle": ("SGC4", "SGC9"), "metadrive": ("MD5", "MD8")}, tiny)


def _t5_family_stage(family):
    def stage():
        from contlogic.t5_specs import FAMILY_OF
        return _t5_jobs([t for t, f in FAMILY_OF.items() if f == family])
    return stage


def stage_table5_all():
    from contlogic.t5_specs import ALL_DATASETS
    return _t5_jobs(ALL_DATASETS)


STAGES = {"smoke": stage_smoke, "pn_safety": stage_pn_safety, "pn_horizon": stage_pn_horizon,
          "pn_order": stage_pn_order, "pn_scarcity": stage_pn_scarcity, "ballcircle": stage_ballcircle,
          "round2": stage_round2, "round3a": stage_round3a, "round3b": stage_round3b, "round4": stage_round4,
          "round5_ball": stage_round5_ball, "round5_car": stage_round5_car,
          "round6_ball": stage_round6_ball, "round6_car": stage_round6_car, "round7": stage_round7,
          "table5_smoke": stage_table5_smoke, "table5_smoke_sgmd": stage_table5_smoke_sgmd,
          "table5_bullet": stage_table5_bullet,
          "table5_bullet_lite": stage_table5_bullet_lite,
          **{f"table5_{f}": _t5_family_stage(f) for f in ("sg_goal", "sg_button", "sg_push", "sg_circle",
                                                          "sg_velocity", "metadrive")},
          "table5_all": stage_table5_all}
SEED_MAJOR = {"round2", "round3a", "round3b", "round4", "round5_ball", "round5_car",   # all configs of seed 0, then 1,
              "round6_ball", "round6_car", "round7"}                                     # ...
TABLE5 = {s for s in STAGES if s.startswith("table5_")}      # contlogic.t5_train runs, seed-major, own results.csv
SEED_MAJOR |= TABLE5


class GpuPool:
    """Hands out GPU ids from CONTLOGIC_GPUS: the one with the fewest active runs, ties in round-robin order.
    caps (--jobs_per_gpu, e.g. {"0": 3, "1": 4}): at most caps[g] runs on GPU g, and the GPU with the lowest
    active / cap share is chosen; None keeps the behaviour above."""

    def __init__(self, spec: str, caps=None):
        self.gpus = [g.strip() for g in spec.split(",") if g.strip()]
        self.active = {g: 0 for g in self.gpus}
        self.next = 0
        self.lock = threading.Lock()
        self.caps = caps

    def acquire(self):
        if not self.gpus:
            return None
        with self.lock:
            n = len(self.gpus)
            order = [self.gpus[(self.next + i) % n] for i in range(n)]
            if self.caps is None:
                g = min(order, key=lambda x: self.active[x])
            else:
                free = [x for x in order if self.active[x] < self.caps[x]] or order
                g = min(free, key=lambda x: self.active[x] / self.caps[x])
            self.active[g] += 1
            self.next = (self.gpus.index(g) + 1) % n
            return g

    def release(self, g):
        if g is not None:
            with self.lock:
                self.active[g] -= 1


GPU_LOST_EXIT = os.EX_TEMPFAIL       # 75, t5_train.GPU_LOST_EXIT: the run found no usable GPU
GPU_LOST = "gpu_lost"                # run() result of a run stopped by a confirmed GPU loss (not a failure)
GPU_LOST_LINE = ("GPU access lost in the container: stopped after the running jobs finished; run `launch` again to "
                 "resume")
# what a t5_train run writes before its metrics.json; removed before a run is redone, so that a run cut off (docker
# stop, GPU loss, a crash) leaves no file of an earlier attempt next to the new one
T5_PARTIAL = ("traces.npz", "train_log.csv", "dt.pt")
_GPU_PROBE = ("import sys, torch\n"
              "ok = torch.cuda.is_available() and torch.cuda.device_count() >= 1\n"
              "if ok:\n"
              "    torch.zeros(1, device='cuda')\n"
              "sys.exit(0 if ok else 1)\n")


def missing_gpus(gpus, timeout=300):
    """The GPU ids (CUDA_VISIBLE_DEVICES values) that torch cannot use, each probed in its own subprocess (a CUDA
    context is never created in the runner itself)."""
    procs = {g: subprocess.Popen([sys.executable, "-c", _GPU_PROBE], env=dict(os.environ, CUDA_VISIBLE_DEVICES=g),
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL) for g in gpus}
    missing = []
    for g, proc in procs.items():
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
            rc = None
        if rc != 0:
            missing.append(g)
    return missing


def run_command(stage, run_args, seed, run_dir, out, extra):
    module = "contlogic.t5_train" if stage in TABLE5 else "contlogic.train"
    return [sys.executable, "-m", module, *run_args, "--seed", str(seed), "--out", str(run_dir),
            "--results", str(out / "results.csv"), "--cache", str(out / "cache"), "--tag", stage, *extra]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", nargs="+", required=True, choices=list(STAGES))
    p.add_argument("--out", default="contlogic_runs")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--seeds", type=int, nargs="+", default=None, help="default: 0 for smoke, 0 1 2 otherwise")
    p.add_argument("--deadline_s", type=float, default=None, help="start no new run after this many seconds")
    p.add_argument("--kill_s", type=float, default=None, help="stop the runs still going after this many seconds")
    p.add_argument("--extra", default="", help='arguments appended to every run, e.g. --extra "--steps 8000"')
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--jobs_per_gpu", default=None,
                   help="G:N,G:N (e.g. 0:3,1:4): run on these GPUs with at most N runs each (overrides --jobs and "
                        "CONTLOGIC_GPUS); each run goes to the GPU with the lowest share of its slots in use")
    p.add_argument("--shard", default=None,
                   help="I/N: only the runs whose position in the full run list (all stages and seeds, finished runs "
                        "included, so the split never changes) is I modulo N, e.g. 0/2 and 1/2 for two GPUs")
    args = p.parse_args(argv)
    t_start = time.time()
    deadline = None if args.deadline_s is None else t_start + args.deadline_s
    kill_at = None if args.kill_s is None else t_start + args.kill_s
    extra = shlex.split(args.extra)
    if args.jobs_per_gpu:
        caps = {}
        for item in args.jobs_per_gpu.split(","):
            g, n_jobs = item.split(":")
            if int(n_jobs) > 0:
                caps[g.strip()] = int(n_jobs)
        if not caps:
            raise SystemExit("--jobs_per_gpu: no GPU with a positive number of runs")
        pool = GpuPool(",".join(caps), caps)
        args.jobs = sum(caps.values())
    else:
        pool = GpuPool(os.environ.get("CONTLOGIC_GPUS", ""))
    out = Path(args.out).resolve()
    shard = None
    if args.shard is not None:
        i, n = (int(x) for x in args.shard.split("/"))
        if not 0 <= i < n:
            raise SystemExit(f"--shard {args.shard}: need 0 <= I < N")
        shard = (i, n)
    t5 = [s for s in args.stage if s in TABLE5]
    if t5 and len(t5) != len(args.stage):
        raise SystemExit("table5_* stages write another results.csv layout: run them with their own --out, "
                         "not together with the earlier stages")
    if t5:
        from contlogic.t5_train import T5_COLUMNS
        res = out / "results.csv"
        if res.exists() and res.stat().st_size > 0:
            with open(res) as f:
                if f.readline().strip().split(",") != T5_COLUMNS:
                    raise SystemExit(f"{res} is not a Table-5 results file: use another --out for table5_* stages")
    out.mkdir(parents=True, exist_ok=True)

    todo, skipped, position = [], 0, -1
    for stage in args.stage:
        seeds = args.seeds or ([0] if stage in ("smoke", "table5_smoke", "table5_smoke_sgmd") else [0, 1, 2])
        configs = STAGES[stage]()
        if stage in SEED_MAJOR:
            order = [(name, run_args, seed) for seed in seeds for name, run_args in configs]
        else:
            order = [(name, run_args, seed) for name, run_args in configs for seed in seeds]
        for name, run_args, seed in order:
            position += 1
            if shard is not None and position % shard[1] != shard[0]:
                continue
            run_dir = out / stage / name / f"seed{seed}"
            if (run_dir / "metrics.json").exists():     # written last, after the results rows: the run is finished
                skipped += 1
                continue
            cmd = run_command(stage, run_args, seed, run_dir, out, extra)
            todo.append((f"{stage}/{name}/seed{seed}", run_dir, cmd, stage))
    print(f"{len(todo)} runs to do, {skipped} already done", flush=True)
    if args.dry_run:
        for name, _, cmd, _ in todo:
            print(name, " ".join(cmd))
        return
    if todo and pool.gpus:
        lost = missing_gpus(pool.gpus)
        if lost:
            print(f"{time.strftime('%H:%M:%S')} GPU access lost in the container: GPU {','.join(lost)} not usable by "
                  f"torch before the first run; nothing started; run `launch` again to resume", flush=True)
            raise SystemExit(GPU_LOST_EXIT)

    gate = threading.Lock()          # held while a GPU loss is being confirmed: no run starts meanwhile
    stop = threading.Event()         # a confirmed GPU loss: no new run starts, the running ones finish

    def run(job):
        name, run_dir, cmd, stage = job
        with gate:
            if stop.is_set() or (deadline is not None and time.time() >= deadline):
                return None                  # not started: the next resume runs it
            gpu = pool.acquire()
        env = None if gpu is None else dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, CONTLOGIC_REQUIRE_CUDA="1")
        run_dir.mkdir(parents=True, exist_ok=True)
        if stage in TABLE5:
            for f in T5_PARTIAL:
                (run_dir / f).unlink(missing_ok=True)
        t0 = time.time()
        killed = False
        print(f"{time.strftime('%H:%M:%S')} start {name}" + ("" if gpu is None else f" on GPU {gpu}"), flush=True)
        try:
            with open(run_dir / "stdout.log", "w") as log:
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
                try:
                    rc = proc.wait(timeout=None if kill_at is None else max(0.0, kill_at - time.time()))
                except subprocess.TimeoutExpired:
                    killed = True
                    proc.terminate()
                    try:
                        rc = proc.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        rc = proc.wait()
        finally:
            pool.release(gpu)
        if rc == GPU_LOST_EXIT and not killed and gpu is not None:
            # the run found no usable GPU: confirm in a subprocess that the container lost its GPUs (and not that this
            # run hit a CUDA error of its own) before stopping the matrix
            with gate:
                lost = missing_gpus(pool.gpus)
                if lost:
                    stop.set()
            if lost:
                print(f"{time.strftime('%H:%M:%S')} GPU access lost: {name} exited {rc} on GPU {gpu} after "
                      f"{time.time() - t0:.0f}s (GPU {','.join(lost)} not usable by torch); not a failure, redone on "
                      f"resume; no new run starts, the running ones finish", flush=True)
                return GPU_LOST
        if killed:
            status = "KILLED at the time limit"
        elif rc == GPU_LOST_EXIT and gpu is not None:
            status = (f"FAILED (exit {rc}: no usable GPU in the run, but every GPU is usable now; see "
                      f"{run_dir / 'stdout.log'})")
        else:
            status = "done" if rc == 0 else f"FAILED (exit {rc}, see {run_dir / 'stdout.log'})"
        print(f"{time.strftime('%H:%M:%S')} {status} {name} ({time.time() - t0:.0f}s)", flush=True)
        if rc != 0 or killed:
            with open(out / "failures.txt", "a") as f:
                f.write(f"{name}\t{run_dir / 'stdout.log'}" + ("\tkilled at the time limit" if killed else "") + "\n")
        return 1 if killed and rc == 0 else rc

    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        codes = list(executor.map(run, todo))
    started = [c for c in codes if isinstance(c, int)]
    if not stop.is_set():
        print(f"finished: {started.count(0)} ok, {len(started) - started.count(0)} failed or killed, "
              f"{len(codes) - len(started)} not started (deadline)", flush=True)
        return
    n_lost = codes.count(GPU_LOST)
    print(f"finished: {started.count(0)} ok, {len(started) - started.count(0)} failed or killed, {n_lost} stopped by "
          f"the GPU loss, {len(codes) - len(started) - n_lost} not started", flush=True)
    print(GPU_LOST_LINE, flush=True)
    raise SystemExit(GPU_LOST_EXIT)


if __name__ == "__main__":
    main()
