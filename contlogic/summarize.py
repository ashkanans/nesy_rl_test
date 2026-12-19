"""Mean ± std over seeds of every configuration in <out>/results.csv, one table per stage -> <out>/summary.md."""
from __future__ import annotations

import argparse
import csv
from collections import OrderedDict
from pathlib import Path

import numpy as np

KEY = ["tag", "env", "task", "spec", "method", "alpha", "horizon", "target", "model", "model_mode", "uncert_coef",
       "imag_cond", "lagrangian", "delta", "logic_every", "mix", "target_cost", "logspace", "drop_satisfying",
       "restart_monitor", "target_q"]     # target_q: absent ("") in results.csv files written before round 7
METRICS = {
    "pointnav": ["sat_rate", "viol_rate", "return_mean", "goal_rate", "B_rate", "H_rate", "final_mse", "logic_p",
                 "logic_c", "final_lambda", "logic_p_data", "logic_p_target", "imag_disagreement", "dyn_H10_relative",
                 "logic_used_frac"],
    "dsrl": ["sat_rate", "viol_rate", "norm_return", "norm_cost", "return_mean", "cost_mean", "final_mse", "logic_p",
             "logic_c", "final_lambda", "logic_p_data", "logic_p_target", "imag_disagreement", "dyn_H10_relative",
             "pred_balanced_acc", "logic_used_frac"],
}


def fmt(values):
    v = np.array([float(x) for x in values if x not in ("", None, "None")])
    if len(v) == 0:
        return "-"
    return f"{v.mean():.3f}" if len(v) == 1 else f"{v.mean():.3f}±{v.std(ddof=1):.3f}"


def label(row):
    m = row["method"]
    if m == "dt_cost":                        # CDT-lite: the cost-to-go token only, not the full CDT recipe
        name = f"dt_cost (CDT-lite) C={row.get('target_cost') or 0}"
    elif m != "dt_ll":
        name = m
    else:
        if row.get("lagrangian") in ("1", "True"):
            name = f"dt_ll λ(δ={row['delta']}) {row['target']} H={row['horizon']}"
        else:
            name = f"dt_ll α={row['alpha']} {row['target']} H={row['horizon']}"
        if row.get("logspace") in ("1", "True"):
            name += " log"
        if row.get("imag_cond"):              # absent in results written before the option existed (= data)
            name += f" cond={row['imag_cond']}"
        if row.get("logic_every") not in (None, "", "1"):
            name += f" every={row['logic_every']}"
        if row["model"] != "learned":
            name += f" {row['model']}-model"
        if row["model_mode"] != "mean":
            name += f" {row['model_mode']}-member"
        if float(row["uncert_coef"] or 0) > 0:
            name += f" unc={row['uncert_coef']}"
        if row.get("restart_monitor") in ("1", "True"):     # per-window safety, monitor restarted at q0
            name += " restart"
    if row.get("target_q") not in (None, "", "0.9"):        # a non-default return target (round 7)
        name += f" q={row['target_q']}"
    return name


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="contlogic_runs")
    args = p.parse_args(argv)
    path = Path(args.out) / "results.csv"
    if not path.exists():
        raise SystemExit(f"no {path}")
    with open(path) as f:
        rows = list(csv.DictReader(f))
    groups = OrderedDict()
    for r in rows:
        groups.setdefault(tuple(r.get(k, "") for k in KEY), []).append(r)
    lines = [f"# contlogic results ({len(rows)} runs)", ""]
    for stage in sorted({k[0] for k in groups}):
        for env in sorted({k[1] for k in groups if k[0] == stage}):
            metrics = METRICS[env]
            lines += [f"## {stage} ({env})", "",
                      "| spec | data | method | seeds | " + " | ".join(metrics) + " |",
                      "|" + "---|" * (4 + len(metrics))]
            for key, rs in groups.items():
                if key[0] != stage or key[1] != env:
                    continue
                r0 = rs[0]
                data = r0["mix"] or r0["task"]
                if r0.get("drop_satisfying") in ("1", "True"):
                    data += f" minus {r0.get('n_dropped')} satisfying episodes"
                data += f" (sat {float(r0['data_sat_frac']):.2f})"
                lines.append(f"| {r0['spec']} | {data} | {label(r0)} | {len(rs)} | "
                             + " | ".join(fmt([r.get(m, "") for r in rs]) for m in metrics) + " |")
            lines.append("")
    text = "\n".join(lines)
    (Path(args.out) / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
