"""Table-5 tables and plots from a Table-5 results.csv (contlogic.t5_train rows), reporting EVERY alpha.

Outputs (in --out_dir, default <runs>/table5):
  table5_main.tex        one sidewaystable per family (Bullet Circle, Bullet Run, ...), the layout of the paper's
                         Table 5: rows formula x {DT, DT+Oracle, DT+Oracle+LL}, columns dataset x {Reward, Cost, SR%};
                         DT+Oracle+LL at ONE alpha given by --alpha (required: no alpha is chosen on test results).
                         Cells: mean +- std over seeds; best bold and second underlined within each formula block (Reward
                         and SR higher, Cost lower is better); LL cells coloured by alpha; a mean block per family.
  table5_alpha_full.tex  the same tables with every alpha (rows DT, DT+Oracle, LL a=0.1 .. 0.9), no best marks
  table5_alpha_full.md   the same numbers in Markdown, plus seeds per cell
  table5_cells.csv       one row per (family, dataset, formula, method, alpha): n seeds, mean and std of each metric
  plots/<family>_<formula>.png  alpha sweeps: SR, cost and reward of DT+Oracle+LL against alpha, one column per
                         dataset, DT and DT+Oracle as horizontal reference lines (mean, band +- std over seeds)
  table5_preview.tex     a standalone document that inputs the two .tex files (pdflatex check)

Reward = normalised return (dataset min/max return, as OSRL), Cost = normalised cost (episode cost / cost limit 10),
SR = share of test episodes whose label trace the formula's DFA accepts.

Usage: python -m contlogic.t5_tables --runs table5_runs --alpha 0.5
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from contlogic.t5_specs import FAMILY_OF, FAMILY_TITLE, FORMULAS

METHODS = ["dt", "dt_oracle", "dt_oracle_ll"]
LABEL = {"dt": "DT", "dt_oracle": "DT+Oracle", "dt_oracle_ll": "DT+Oracle+LL"}
METRICS = [("norm_return", "Reward", 1.0, 2, +1), ("norm_cost", "Cost", 1.0, 2, -1), ("sr", "SR (\\%)", 100.0, 1, +1)]
# alpha colours: one sequential (light -> medium) blue ramp, alpha is ordered
ALPHA_HEX = ["E6F0FC", "DCEAFB", "D1E4FA", "C7DEF9", "BCD8F8", "B2D2F7", "A7CCF6", "9DC6F5", "92C0F4"]
ALPHAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
SERIES = {"dt_oracle_ll": "#257de0", "dt": "#f47230", "dt_oracle": "#00b894"}   # validated slots 1-3 (all pairs)


def run_finished(r, runs):
    """True / False: the row's run folder has / lacks metrics.json (t5_train writes it after its results rows); None:
    no run folder found. The folder is run_dir as written, or, for results moved from the server (run_dir
    /runs/<stage>/...), the same path below --runs from the stage (the row's tag) on."""
    d = Path(r["run_dir"])
    if not d.is_dir() and r.get("tag") and r["tag"] in d.parts:
        d = Path(runs).joinpath(*d.parts[d.parts.index(r["tag"]):])
    return (d / "metrics.json").exists() if d.is_dir() else None


def load(path):
    """results.csv rows, deduplicated by (run_dir, formula): a run redone after a crash keeps its last rows. Rows of a
    run whose folder has no metrics.json are dropped: the run was cut off after its results rows (docker stop, GPU
    loss) and the next resume redoes it; its rows would otherwise count twice."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    keep = {}
    for r in rows:
        keep[(r["run_dir"], r["formula"])] = r
    runs = Path(path).parent
    finished = {d: run_finished(r, runs) for (d, _), r in keep.items()}
    dropped = sorted({d for d, ok in finished.items() if ok is False})
    if dropped:
        print(f"dropped the rows of {len(dropped)} unfinished runs (no metrics.json; a resume redoes them), e.g. "
              f"{dropped[0]}")
    return [r for (d, _), r in keep.items() if finished[d] is not False]


def akey(r):
    return round(float(r["alpha"]), 4) if r["method"] == "dt_oracle_ll" and r["alpha"] not in ("", None) else None


def aggregate(rows):
    """{(task, formula, method, alpha): {"n": seeds, metric: (mean, std), "seeds": {seed: {metric: value}}}}"""
    groups = defaultdict(dict)
    for r in rows:
        groups[(r["task"], r["formula"], r["method"], akey(r))][int(r["seed"])] = r
    cells = {}
    for k, by_seed in groups.items():
        c = {"n": len(by_seed), "seeds": {}}
        for m, *_ in METRICS:
            vals = np.array([float(r[m]) for r in by_seed.values()])
            c[m] = (float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0)
        c["seeds"] = {s: {m: float(r[m]) for m, *_ in METRICS} for s, r in by_seed.items()}
        cells[k] = c
    return cells


def family_layout(rows):
    """{family: (datasets in the order of the family, formula ids in order)} for the families present."""
    present = defaultdict(set)
    for r in rows:
        present[FAMILY_OF[r["task"]]].add(r["task"])
    out = {}
    for fam in FORMULAS:
        if fam not in present:
            continue
        order = [t for t, f in FAMILY_OF.items() if f == fam and t in present[fam]]
        fids = [fid for fid, _ in FORMULAS[fam]]
        out[fam] = (order, fids)
    return out


def mean_cell(cells, tasks_formulas, method, alpha, task):
    """The family-mean cell: per seed, the average over formulas of that seed's values; mean +- std over seeds."""
    per_seed = defaultdict(list)
    for fid in tasks_formulas:
        c = cells.get((task, fid, method, alpha))
        if c is None:
            continue
        for s, v in c["seeds"].items():
            per_seed[s].append(v)
    if not per_seed:
        return None
    out = {"n": len(per_seed)}
    for m, *_ in METRICS:
        vals = np.array([np.mean([v[m] for v in vs]) for vs in per_seed.values()])
        out[m] = (float(vals.mean()), float(vals.std(ddof=1)) if len(vals) > 1 else 0.0)
    return out


def fmt(c, m, scale, digits):
    mu, sd = c[m]
    return f"${mu * scale:.{digits}f}${{\\scriptsize$\\pm {sd * scale:.{digits}f}$}}"


def rank_marks(block, metric_specs, cols):
    """{(row index, col): "best"|"second"} within one formula block; ties share a rank."""
    marks = {}
    for col in cols:
        for j, (m, _, scale, digits, sign) in enumerate(metric_specs):
            vals = [(i, round(c[m][0] * scale, digits)) for i, cs in enumerate(block) if (c := cs.get(col)) is not None]
            if len(vals) < 2:
                continue
            uniq = sorted({v for _, v in vals}, key=lambda v: -sign * v)
            for i, v in vals:
                if v == uniq[0]:
                    marks[(i, col, j)] = "best"
                elif len(uniq) > 1 and v == uniq[1]:
                    marks[(i, col, j)] = "second"
    return marks


def latex_table(fam, tasks, fids, cells, specs, rows_spec, caption, label, mark=True):
    """rows_spec: [(row label, method, alpha)] repeated per formula block."""
    ncol = 2 + 3 * len(tasks)
    L = [r"\begin{sidewaystable}", r"\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
         r"\begin{adjustbox}{width=\textwidth, max totalheight=0.62\paperwidth}",
         r"\begin{tabular}{ll " + " ".join(["ccc"] * len(tasks)) + "}", r"\toprule",
         "& & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{{t}}}" for t in tasks) + r" \\",
         "".join(f"\\cmidrule(lr){{{3 + 3 * i}-{5 + 3 * i}}}" for i in range(len(tasks))),
         r"\textbf{Formula} & \textbf{Method} & " + " & ".join(" & ".join(lbl for _, lbl, *_ in METRICS)
                                                                 for _ in tasks) + r" \\", r"\midrule"]
    blocks = [(fid, spec) for fid, spec in fids] + [("Mean", None)]
    for bi, (fid, spec) in enumerate(blocks):
        block = []
        for _, method, alpha in rows_spec:
            row = {}
            for t in tasks:
                if fid == "Mean":
                    c = mean_cell(cells, [f for f, _ in fids], method, alpha, t)
                else:
                    c = cells.get((t, fid, method, alpha))
                if c is not None:
                    row[t] = c
            block.append(row)
        marks = rank_marks(block, METRICS, tasks) if mark else {}
        if fid == "Mean":
            L.append(r"\midrule")
            head = r"\shortstack[l]{Mean\\(formulas)}"
        else:
            head = f"\\shortstack[l]{{{fid}\\\\\\scriptsize\\texttt{{{_tex_spec(spec)}}}}}"
        for i, (lbl, method, alpha) in enumerate(rows_spec):
            first = f"\\multirow{{{len(rows_spec)}}}{{*}}{{{head}}}" if i == 0 else ""
            cellsx = []
            for t in tasks:
                c = block[i].get(t)
                for j, (m, _, scale, digits, _) in enumerate(METRICS):
                    if c is None:
                        cellsx.append("   ")
                        continue
                    txt = fmt(c, m, scale, digits)
                    if method == "dt_oracle_ll" and alpha is not None:
                        txt = f"\\cellcolor{{llalpha{int(round(alpha * 10))}}}" + txt
                    mk = marks.get((i, t, j))
                    if mk:
                        txt = f"\\{mk}{{{txt}}}"
                    cellsx.append(txt)
            L.append(f"{first} & {lbl} & " + " & ".join(cellsx) + r" \\")
        if bi < len(blocks) - 2:
            L.append(f"\\cmidrule(lr){{1-{ncol}}}")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", r"\end{sidewaystable}", ""]
    return "\n".join(L)


def _tex_spec(spec):
    return (spec.replace("\\", "").replace("_", r"\_").replace("&", r"\&").replace("!", r"!").replace("{", "")
            .replace("}", ""))


def preamble():
    out = ["% generated by contlogic/t5_tables.py; needs \\usepackage{booktabs,multirow,adjustbox,rotating}"
           " and \\usepackage[table]{xcolor}",
           r"\providecommand{\best}[1]{\textbf{#1}}", r"\providecommand{\second}[1]{\underline{#1}}"]
    out += [f"\\definecolor{{llalpha{i + 1}}}{{HTML}}{{{h}}}" for i, h in enumerate(ALPHA_HEX)]
    return "\n".join(out) + "\n"


def alpha_legend(alphas):
    return " ".join(f"\\colorbox{{llalpha{int(round(a * 10))}}}{{$\\alpha={a:g}$}}" for a in alphas)


def specs_of(rows, fam, tasks):
    """formula id -> spec string shown in the row header (the first dataset's; parameters differ per dataset)."""
    out = {}
    for r in rows:
        if FAMILY_OF[r["task"]] == fam:
            out.setdefault(r["formula"], {})[r["task"]] = r["spec"]
    res = []
    for fid, _ in FORMULAS[fam]:
        if fid in out:
            per = out[fid]
            res.append((fid, per.get(tasks[0]) or next(iter(per.values()))))
    return res


def markdown(fam, tasks, fids, cells, alphas):
    L = [f"## {FAMILY_TITLE[fam]}", "",
         "| formula | method | " + " | ".join(f"{t} {lbl.replace(chr(92), '')}" for t in tasks
                                             for _, lbl, *_ in METRICS) + " | seeds |",
         "|---|---|" + "---|" * (3 * len(tasks) + 1)]
    for fid, spec in fids:
        for method, alpha in [("dt", None), ("dt_oracle", None)] + [("dt_oracle_ll", a) for a in alphas]:
            vals, ns = [], []
            for t in tasks:
                c = cells.get((t, fid, method, alpha))
                for m, _, scale, digits, _ in METRICS:
                    vals.append("-" if c is None else f"{c[m][0] * scale:.{digits}f} ± {c[m][1] * scale:.{digits}f}")
                ns.append("-" if c is None else str(c["n"]))
            name = LABEL[method] + ("" if alpha is None else f" α={alpha:g}")
            L.append(f"| {fid} `{spec}` | {name} | " + " | ".join(vals) + f" | {'/'.join(ns)} |")
    return "\n".join(L) + "\n"


def plots(fam, tasks, fids, cells, alphas, out_dir, spec_map=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    made = []
    ink, ink2, grid = "#191919", "#666666", "#e7e7e7"
    for fid, spec in fids:
        fig, axes = plt.subplots(3, len(tasks), figsize=(max(3.2 * len(tasks), 7.5), 7.6), squeeze=False,
                                 sharex=True)
        for j, t in enumerate(tasks):
            for i, (m, lbl, scale, _, _) in enumerate(METRICS):
                ax = axes[i, j]
                for method, ls in (("dt", "--"), ("dt_oracle", ":")):
                    c = cells.get((t, fid, method, None))
                    if c is None:
                        continue
                    mu, sd = c[m][0] * scale, c[m][1] * scale
                    ax.axhline(mu, color=SERIES[method], lw=2, ls=ls, label=LABEL[method] if (i, j) == (0, 0) else None)
                    if sd > 0:
                        ax.axhspan(mu - sd, mu + sd, color=SERIES[method], alpha=0.12, lw=0)
                pts = [(a, cells[(t, fid, "dt_oracle_ll", a)]) for a in alphas if (t, fid, "dt_oracle_ll", a) in cells]
                if pts:
                    xs = [a for a, _ in pts]
                    ys = [c[m][0] * scale for _, c in pts]
                    es = [c[m][1] * scale for _, c in pts]
                    ax.errorbar(xs, ys, yerr=es, color=SERIES["dt_oracle_ll"], lw=2, marker="o", ms=6, capsize=3,
                                label=LABEL["dt_oracle_ll"] if (i, j) == (0, 0) else None)
                if m == "sr":
                    ax.set_ylim(-3, 103)
                ax.grid(True, color=grid, lw=0.6)
                ax.set_axisbelow(True)
                for s in ("top", "right"):
                    ax.spines[s].set_visible(False)
                for s in ("left", "bottom"):
                    ax.spines[s].set_color("#c2c2c2")
                ax.tick_params(colors=ink2, labelsize=8)
                if i == 0:
                    own = (spec_map or {}).get((t, fid), spec)
                    ax.set_title(t if own == spec else f"{t}\n{own}", color=ink, fontsize=10 if own == spec else 8)
                if j == 0:
                    ax.set_ylabel(lbl.replace("\\", ""), color=ink2, fontsize=9)
                if i == 2:
                    ax.set_xlabel("α (logic-loss weight)", color=ink2, fontsize=9)
                    ax.set_xticks(alphas)
                    ax.set_xticklabels([f"{a:g}" for a in alphas], fontsize=7)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=9,
                   bbox_to_anchor=(0.5, 0.955))
        fig.suptitle(f"{fid}: {spec} (first dataset; columns show their own parameters)   mean ± std over seeds"
                     if any((spec_map or {}).get((t, fid), spec) != spec for t in tasks) else
                     f"{fid}: {spec}   (mean ± std over seeds)", y=0.995, color=ink, fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        path = out_dir / f"{fam}_{fid}.png"
        fig.savefig(path, dpi=130, facecolor="white")
        plt.close(fig)
        made.append(path)
    return made


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True, help="folder with results.csv (the --out of the table5 stages)")
    p.add_argument("--alpha", type=float, required=True,
                   help="the ONE alpha of DT+Oracle+LL in the main table (no default: fix it before looking)")
    p.add_argument("--out_dir", default=None)
    p.add_argument("--no_plots", action="store_true")
    args = p.parse_args(argv)
    rows = load(Path(args.runs) / "results.csv")
    if not rows:
        raise SystemExit("results.csv has no rows")
    out = Path(args.out_dir or Path(args.runs) / "table5")
    (out / "plots").mkdir(parents=True, exist_ok=True)
    cells = aggregate(rows)
    alphas = sorted({a for (_, _, m, a) in cells if m == "dt_oracle_ll"})
    a_main = round(args.alpha, 4)
    if a_main not in alphas:
        print(f"warning: no DT+Oracle+LL row at alpha={args.alpha:g} (have {alphas}); its rows stay empty")
    seeds = sorted({int(r["seed"]) for r in rows})
    layout = family_layout(rows)
    main_tex, full_tex, md = [preamble()], [preamble()], ["# Table 5 (every alpha)", ""]
    with open(out / "table5_cells.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "task", "formula", "method", "alpha", "n_seeds"] +
                   [x for m, *_ in METRICS for x in (f"{m}_mean", f"{m}_std")])
        for (t, fid, method, alpha), c in sorted(cells.items(), key=lambda kv: (FAMILY_OF[kv[0][0]], kv[0][0],
                                                                                 kv[0][1], METHODS.index(kv[0][2]),
                                                                                 kv[0][3] or 0)):
            w.writerow([FAMILY_OF[t], t, fid, method, "" if alpha is None else alpha, c["n"]] +
                       [x for m, *_ in METRICS for x in c[m]])
    made = []
    for fam, (tasks, _) in layout.items():
        fids = specs_of(rows, fam, tasks)
        cap = (f"\\textbf{{{FAMILY_TITLE[fam]}: DT vs.\\ DT+Oracle vs.\\ DT+Oracle+LL ($\\alpha={args.alpha:g}$, "
               f"seeds {','.join(map(str, seeds))}).}} \\emph{{DT+Oracle}}: the DT also receives the ground-truth "
               "automaton state of the formula; \\emph{DT+Oracle+LL}: the same with the logic loss, "
               "$L=\\alpha L_\\varphi+(1-\\alpha)L_\\mathcal{D}$ (gradient-balanced). The DT is formula-free and "
               "scored on every formula from the same test episodes. Reward: normalised return; Cost: normalised "
               "cost (cost limit 10); SR: share of test episodes satisfying the formula. Mean $\\pm$ std over seeds; "
               "best bold, second underlined within each formula (Cost: lower is better). The formula shown is the "
               "first dataset's; counter parameters differ per dataset (docs/dsrl\\_ltlf\\_specs.md \\S4). "
               f"$\\alpha$ fixed before the results, not selected on them: {alpha_legend([args.alpha])}.")
        main_tex.append(latex_table(fam, tasks, fids, cells, None,
                                    [("DT", "dt", None), ("DT+Oracle", "dt_oracle", None),
                                     ("DT+Oracle+LL", "dt_oracle_ll", a_main)], cap, f"tab:table5_{fam}"))
        rows_full = [("DT", "dt", None), ("DT+Oracle", "dt_oracle", None)] + \
                    [(f"+LL $\\alpha={a:g}$", "dt_oracle_ll", a) for a in alphas]
        cap_full = (f"\\textbf{{{FAMILY_TITLE[fam]}: every $\\alpha$.}} As the main table, with DT+Oracle+LL at "
                    f"every $\\alpha$ run (no selection, no best marks): {alpha_legend(alphas)}.")
        full_tex.append(latex_table(fam, tasks, fids, cells, None, rows_full, cap_full, f"tab:table5_{fam}_alpha",
                                    mark=False))
        md.append(markdown(fam, tasks, fids, cells, alphas))
        if not args.no_plots:
            spec_map = {(r["task"], r["formula"]): r["spec"] for r in rows}
            made += plots(fam, tasks, fids, cells, alphas, out / "plots", spec_map)
    (out / "table5_main.tex").write_text("\n".join(main_tex))
    (out / "table5_alpha_full.tex").write_text("\n".join(full_tex))
    (out / "table5_alpha_full.md").write_text("\n".join(md))
    (out / "table5_preview.tex").write_text(
        "\\documentclass{article}\n\\usepackage[margin=1.5cm]{geometry}\n\\usepackage{booktabs,multirow,adjustbox,"
        "rotating}\n\\usepackage[table]{xcolor}\n\\begin{document}\n\\input{table5_main.tex}\n\\clearpage\n"
        "\\input{table5_alpha_full.tex}\n\\end{document}\n")
    print(f"{len(rows)} rows, {len(cells)} cells, families {list(layout)}; wrote {out}/table5_main.tex, "
          f"table5_alpha_full.tex/.md, table5_cells.csv, {len(made)} plots")


if __name__ == "__main__":
    main()
