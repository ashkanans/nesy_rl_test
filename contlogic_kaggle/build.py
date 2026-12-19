#!/usr/bin/env python3
"""Build self-contained Kaggle kernel folders: contlogic_kaggle/<name>/{run.py, kernel-metadata.json}.
run.py = kernel_main.py with CONFIG and the contlogic package (*.py) embedded as base64.

Usage: python contlogic_kaggle/build.py smoke [pilot] [round2] [round3a] [round3b] [round4] [round5_ball] [round5_car]
       [round6_ball] [round6_car] [round7]
       (from nesy_rl_test; STEPS=8000 overrides --steps of every kernel but smoke)
"""
import base64
import io
import json
import os
import sys
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OWNER = os.environ.get("KAGGLE_OWNER", "ashkanansarifard")

KERNELS = {
    "smoke": {
        # selftest + smoke stage + calibration runs for sizing the pilot. Hard cap 35 min.
        "title": "contlogic smoke", "timeout_s": 2100,
        "config": {"name": "smoke", "stages": ["smoke"], "jobs": 4, "gpus": "0,1", "selftest": True,
                   "selftest_timeout": 900, "calibrate": True, "extra": "",
                   "launch_deadline_s": {"matrix": 1200, "calib": 1620, "solo": 1680},
                   "kill_s": {"matrix": 1440, "calib": 1860}},
    },
    "pilot": {
        # pn_safety (27) + ballcircle (42), 3 seeds. Internal stop: no new run after 2 h 45 min, runs still going
        # are stopped at 3 h 05 min, then summary; Kaggle hard cap 3.5 h. --steps comes from STEPS (sized from smoke).
        "title": "contlogic pilot", "timeout_s": 12600,
        "config": {"name": "pilot", "stages": ["pn_safety", "ballcircle"], "jobs": 4, "gpus": "0,1",
                   "selftest": False, "calibrate": False, "extra": "",
                   "launch_deadline_s": {"matrix": 9900}, "kill_s": {"matrix": 11100}},
    },
    "round2": {
        # stage round2: 12 configurations x 3 seeds, seed-major. Before the matrix: selftest and a tiny run of every
        # new code path on the GPU; if either fails, the matrix is skipped (the kernel ends in minutes). Same time
        # limits as the pilot. --steps sized from the pilot's timings (see contlogic-round2/REPORT.md).
        "title": "contlogic round2", "timeout_s": 12600,
        "config": {"name": "round2", "stages": ["round2"], "jobs": 4, "gpus": "0,1", "selftest": True,
                   "selftest_timeout": 600, "preflight": True, "calibrate": False, "extra": "--steps 18000",
                   "launch_deadline_s": {"matrix": 9900}, "kill_s": {"matrix": 11100}},
    },
    "round3a": {
        # stage round3a (PointNav, 10 configurations x 3 seeds, seed-major): selftest + preflight (tiny GPU runs of
        # the log-space loss, the default path, the value target and dt_cost), then the matrix. Same limits as round2.
        "title": "contlogic round3a", "timeout_s": 12600,
        "config": {"name": "round3a", "stages": ["round3a"], "jobs": 4, "gpus": "0,1", "selftest": True,
                   "selftest_timeout": 600, "preflight": True, "calibrate": False, "extra": "--steps 18000",
                   "launch_deadline_s": {"matrix": 9900}, "kill_s": {"matrix": 11100}},
    },
    "round3b": {
        # stage round3b (DSRL BallCircle + CarCircle, 6 configurations x 3 seeds, seed-major). The preflight's first
        # run downloads the CarCircle dataset before the matrix starts 4 runs at once. Estimated ~1.3 h: no new run
        # after 1 h 40 min, runs still going stopped at 2 h, Kaggle cap 2 h 10 min.
        "title": "contlogic round3b", "timeout_s": 7800,
        "config": {"name": "round3b", "stages": ["round3b"], "jobs": 4, "gpus": "0,1", "selftest": True,
                   "selftest_timeout": 600, "preflight": True, "calibrate": False, "extra": "--steps 18000",
                   "launch_deadline_s": {"matrix": 6000}, "kill_s": {"matrix": 7200}},
    },
    "round4": {
        # stage round4 (PointNav ablation of the H=25 result, 4 configurations x 3 seeds, seed-major): selftest +
        # preflight (tiny GPU runs of H=25 without log space, H=25 log every 4, the value target on safe0), then the
        # matrix. Estimated ~1.7 h from round3a's timings: no new run after 1 h 40 min, runs still going stopped at
        # 2 h 20 min, Kaggle cap 2 h 30 min.
        "title": "contlogic round4", "timeout_s": 9000,
        "config": {"name": "round4", "stages": ["round4"], "jobs": 4, "gpus": "0,1", "selftest": True,
                   "selftest_timeout": 600, "preflight": True, "calibrate": False, "extra": "--steps 18000",
                   "launch_deadline_s": {"matrix": 6000}, "kill_s": {"matrix": 8400}},
    },
    # round 5: DSRL never(out) with no compliant demonstration (--drop_satisfying), one kernel per task, run in
    # parallel. 4 configurations x 3 seeds each, seed-major: dt, dt_cost, safe H=25 log every 4 with alpha 0.03 and
    # 0.1. Estimated from round 3b's per-run times (dt ~460 s, dt_cost ~450-500 s, H=25 log every 8 ~1,450-1,550 s;
    # every 4 = 1.65x the every-8 logic overhead, ~2,100-2,250 s): matrix ~4,950 s, kernel ~1.45 h, last launch
    # ~2,750 s. No new run after 1 h 20 min, runs still going stopped at 2 h 05 min, Kaggle cap 2 h 15 min.
    "round5_ball": {
        "title": "contlogic round5 ball", "timeout_s": 8100,
        "config": {"name": "round5_ball", "stages": ["round5_ball"], "jobs": 4, "gpus": "0,1", "selftest": True,
                   "selftest_timeout": 600, "preflight": True, "calibrate": False, "extra": "--steps 18000",
                   "launch_deadline_s": {"matrix": 4800}, "kill_s": {"matrix": 7500}},
    },
    "round5_car": {
        "title": "contlogic round5 car", "timeout_s": 8100,
        "config": {"name": "round5_car", "stages": ["round5_car"], "jobs": 4, "gpus": "0,1", "selftest": True,
                   "selftest_timeout": 600, "preflight": True, "calibrate": False, "extra": "--steps 18000",
                   "launch_deadline_s": {"matrix": 4800}, "kill_s": {"matrix": 7500}},
    },
    # round 6: round 5's loss with --restart_monitor (every window, monitor restarted at q0), alpha 0.1 and 0.3,
    # 3 seeds, seed-major: 6 logic-loss runs per kernel, one kernel per task, run in parallel. Round 5's logic runs
    # took ~2,650-2,750 s with 4 sharing the 2 GPUs and ~1,640-1,770 s with 2; here the 4 of seeds 0-1 run first, then
    # the 2 of seed 2: matrix ~4,500 s x f, f = the slowdown from using all 64 windows of a batch instead of the ~14
    # (Ball) / ~21 (Car) live ones. In round 5, Car's 1.5x live windows cost no more than Car's longer evaluation does
    # in the dt runs (~+70-80 s both), so f ~1.0-1.3: kernel ~1.3-1.7 h with setup, selftest and preflight (~3 min).
    # No seed dropped (under 2 h). Same limits as round 5.
    "round6_ball": {
        "title": "contlogic round6 ball", "timeout_s": 8100,
        "config": {"name": "round6_ball", "stages": ["round6_ball"], "jobs": 4, "gpus": "0,1", "selftest": True,
                   "selftest_timeout": 600, "preflight": True, "calibrate": False, "extra": "--steps 18000",
                   "launch_deadline_s": {"matrix": 4800}, "kill_s": {"matrix": 7500}},
    },
    "round6_car": {
        "title": "contlogic round6 car", "timeout_s": 8100,
        "config": {"name": "round6_car", "stages": ["round6_car"], "jobs": 4, "gpus": "0,1", "selftest": True,
                   "selftest_timeout": 600, "preflight": True, "calibrate": False, "extra": "--steps 18000",
                   "launch_deadline_s": {"matrix": 4800}, "kill_s": {"matrix": 7500}},
    },
    # round 7: round 5's dt_cost at 3 lower return targets per task (run_matrix.R7_Q), CarCircle and BallCircle in one
    # kernel, 3 seeds, seed-major: 18 dt_cost runs. Round 5's dt_cost runs took 425-450 s (Ball) and 500-515 s (Car)
    # with 4 sharing the 2 GPUs: matrix ~2,300-2,400 s (last launch ~1,900 s), kernel ~42 min with setup, selftest and
    # preflight (~2.5 min). No new run after 1 h, runs still going stopped at 1 h 20 min, Kaggle cap 1 h 30 min.
    "round7": {
        "title": "contlogic round7", "timeout_s": 5400,
        "config": {"name": "round7", "stages": ["round7"], "jobs": 4, "gpus": "0,1", "selftest": True,
                   "selftest_timeout": 600, "preflight": True, "calibrate": False, "extra": "--steps 18000",
                   "launch_deadline_s": {"matrix": 3600}, "kill_s": {"matrix": 4800}},
    },
}


def package_b64():
    buf = io.BytesIO()
    pkg = os.path.join(ROOT, "contlogic")
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for fn in sorted(os.listdir(pkg)):
            if fn.endswith(".py"):
                tf.add(os.path.join(pkg, fn), arcname=f"contlogic/{fn}")
    return base64.b64encode(buf.getvalue()).decode()


def build(name):
    k = KERNELS[name]
    cfg = json.loads(json.dumps(k["config"]))
    if name != "smoke" and os.environ.get("STEPS"):
        cfg["extra"] = f"--steps {int(os.environ['STEPS'])}"
    src = open(os.path.join(HERE, "kernel_main.py")).read()
    assert "CONFIG = {}  # filled by build.py" in src and 'PKG_B64 = ""  # filled by build.py' in src
    src = src.replace("CONFIG = {}  # filled by build.py", "CONFIG = " + repr(cfg))
    src = src.replace('PKG_B64 = ""  # filled by build.py', 'PKG_B64 = "' + package_b64() + '"')
    slug = k["title"].lower().replace(" ", "-")
    d = os.path.join(HERE, slug)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "run.py"), "w") as f:
        f.write(src)
    meta = {"id": f"{OWNER}/{slug}", "title": k["title"], "code_file": "run.py", "language": "python",
            "kernel_type": "script", "is_private": True, "enable_gpu": True, "enable_tpu": False,
            "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": [],
            "competition_sources": [], "kernel_sources": [], "model_sources": [], "keywords": []}
    with open(os.path.join(d, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"built {d}/run.py ({os.path.getsize(os.path.join(d, 'run.py')) // 1024} KiB), id={meta['id']}, "
          f"extra={cfg['extra']!r}; push with: kaggle kernels push -p <dir> --accelerator NvidiaTeslaT4 "
          f"-t {k['timeout_s']}")


if __name__ == "__main__":
    for n in (sys.argv[1:] or ["smoke"]):
        build(n)
