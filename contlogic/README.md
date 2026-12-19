# contlogic: the logic loss in continuous control (pilot)

Self-contained package (it imports nothing else from `nesy_rl_test`). It runs inside the OSRL image
`cert-bench-osrl`, which already has torch with CUDA, gymnasium 0.28, DSRL and Bullet-Safety-Gym, and it reads
the DSRL datasets that `osrl-baselines` downloaded. Nothing needs installing.

## What it does

A Decision Transformer with continuous actions is trained on offline data. With `--method dt_ll` it also gets a
**logic loss**. From the last step of each training window, the policy is rolled out `H` steps in a **learned
dynamics ensemble**, re-running the DT on every imagined state. Predicates of the imagined states drive a soft
DFA of the spec. The loss is:

| `--target` | loss | use it for |
|---|---|---|
| `safe` | -log P(no sink state within H steps) | the safety part of a spec (`never`, `recover`) |
| `accept` | -log P(accepting state after H steps) | short tasks only (expected to fail on long ones) |
| `value` | -log Σ_q b_H(q) V(o_H, q), where V(o, q) is a learned P(episode accepted \| o, q) | liveness and ordering beyond the horizon |

Options of the loss (round 2):

- `--imag_cond {data,target}` (default `data`, the pilot's behaviour). `data` rolls out from the window's dataset
  return-to-go. `target` uses the return-to-go the DT sees at evaluation after the same history: every rtg token
  is shifted by (G_target − G_episode)/rtg_scale, which gives rtg'_t = G_target − Σ_{i<t} r_i. The anchor action
  is recomputed by a DT pass on the shifted window. With `data`, the loss shapes behaviour in contexts that the
  test (conditioned on the 90th-percentile return) never visits.
- `--lagrangian` (with `--delta 0.02 --lambda_init 0.1 --lambda_lr 0.1 --lambda_max 10`): the loss term is
  λ·(−log p) instead of α·(−log p). After each logic step, λ ← clip(λ + lambda_lr·(c − δ), 0, lambda_max), where c is
  the batch mean of the imagined violation probability 1 − p (P(sink within H) for `safe`). `--alpha` is ignored.
  train_log.csv logs `lambda` and `logic_c`; results.csv has `final_lambda`.
- `--logic_every N`: the logic loss on every N-th step only (it costs about 10 DT steps).
- At the end of every `dt_ll` run, one fixed batch of 512 training windows is rolled out under both conditionings:
  `logic_p_data` and `logic_p_target` in results.csv (and `probe` in metrics.json).
- `--logspace` (round 3; default off, so earlier runs are reproduced exactly): the loss in log space. Without it, p is
  computed in probability space and the loss is -log(max(p, 1e-4)), after the predicate probabilities are clamped
  to [1e-6, 1 − 1e-6]. An imagined rollout that spends a few steps inside H has p far below 1e-4, so the clamp gives
  exactly the anchors that head into a violation a zero gradient. For the safe target p = 1 − P(sink) also cannot
  go below about 1e-7 in float32. With `--logspace` the predicates give logits (PointNav: (r − d)/τ; the DSRL
  classifier: its logit before the sigmoid), log P(valuation) comes from logsigmoid, and the soft DFA keeps log b:
  log b'(q') = logsumexp over (q, σ) with δ(q, σ) = q' of [log b(q) + log P(σ)]. Then log p = logsumexp of log b over
  the non-sink states (safe) or the accepting states (accept), or logsumexp over q of [log b(q) + log V(o_H, q)]
  (value; log V = logsigmoid of the value network's logit, exact, and log V = −1e30 in sink states, where V = 0). The
  loss is −mean(log p) with no clamp. "Impossible" is −1e30 rather than −inf, because a logsumexp of only −inf
  inputs has a NaN gradient. Accept only: a window from which no accepting state can be reached within H has p = 0
  exactly; it gets the default path's constant log(1e-4) and no gradient. train_log.csv has `logic_p_lt_eps`
  (the share of anchors with p < 1e-4, which the default path gives no gradient), and results.csv has `logspace`.

Baselines, all on the same data: `dt` (plain DT, conditioned on the 90th-percentile return), `dt_filter` (only
the episodes that satisfy the spec), and `dt_relabel` (rewards relabelled with a penalty for violating and a bonus
for satisfying; it needs the same labels as the logic loss).

`dt_cost` is **CDT-lite (cost-to-go token)**, a cost-conditioned DT baseline. It takes the core idea of the
Constrained Decision Transformer (Liu et al., ICML 2023), conditioning on the cost-to-go, and nothing else.
It is not the full CDT recipe: there is no separate cost token, no stochastic policy with an entropy term, and no
return relabelling or data augmentation.
- The per-step cost is the event the safety spec forbids. For DSRL it is the env cost signal (the one that defines
  `out`). For PointNav it is "inside H after the step" (`data.step_costs`).
- The cost-to-go C_t = Σ_{i≥t} c_i is divided by the largest episode cost (`cost_scale`). It enters through its own
  embedding, which is summed into the return token. With any other method the DT has no such parameter and gives the
  same output as before (`test_dt_cost_token_absent_by_default`).
- At evaluation, the DT is conditioned on the same target return as the other methods and on a cost-to-go of
  `--target_cost` (default 0). After each step the cost-to-go drops by the observed cost. It is not clipped at 0, like
  the return-to-go.
- results.csv has a `target_cost` column (empty for the other methods). It is the last column, so older files keep
  their columns. summary.md lists the method as `dt_cost (CDT-lite) C=<target_cost>`.

`--drop_satisfying` (round 5; any method, both environments; default off, so earlier runs are reproduced exactly)
removes every episode that satisfies `--spec` right after loading: "no compliant demonstration". For `never(out)`
on DSRL these are the zero-cost episodes. The windows, the auxiliary models (dynamics ensemble, predicate classifier,
value), `rtg_scale` and the target-return quantile all come from the remaining episodes, and the auxiliary models get
their own cache keys (`<data>_dropsat_<spec hash>_...`). DSRL's `norm_return` still uses the full dataset's minimum and
maximum return, so it stays comparable with runs on the original data. metrics.json `data` has `n_dropped`,
`n_episodes_full` and `data_sat_frac` (0 after dropping); results.csv has `drop_satisfying` and `n_dropped` (the last
two columns). `dt_filter` stops with an error under this flag (nothing is left to keep).

`--restart_monitor` (round 6; `dt_ll --target safe` only; default off, so earlier runs are reproduced exactly).
**This changes what the loss means.** Without it, a window whose real DFA state q_t is already a sink is skipped,
because the whole-episode formula can no longer be satisfied from there. In tasks where the first violation comes
early and violations recur (the Circle tasks: only 21% of BallCircle and 34% of CarCircle windows lie before the
episode's first violation), most windows then get no gradient. With the flag:

- every window is used, including those whose q_t is a sink;
- the soft DFA starts from the initial state q0 at the anchor, not from q_t;
- the loss is −log P(no sink state reached within the H imagined steps from the anchor).

This is a **per-window (receding-horizon) safety constraint**, "do not violate in the next H steps from here", not
satisfaction of the whole-episode formula: an episode that has already violated `never(out)` still gets a signal to
stop violating it again. The flag is refused with `--target accept` or `value` (they measure acceptance, which a
restarted monitor does not track), with any method other than `dt_ll`, and for specs whose q0 is itself a sink
(for example `never(A) & eventually(A)`). train_log.csv adds `logic_used_frac` (the share of windows the loss used,
1.0 with the flag); `logic_live_frac` stays the share of windows whose real state is not a sink. results.csv has two
new last columns: `restart_monitor` and `logic_used_frac` (the last logged value; for runs without the flag it is the
live share, the windows that had a gradient). summary.md labels the runs `restart`.

`--target_q` (default 0.9) sets the target return to that quantile of the training returns. It is the first
return-to-go of every evaluation episode; only `dt_ll --imag_cond target` also uses it in training. For every other
method, runs that differ only in `--target_q` train the same model and evaluate it at different targets
(`test_target_q_dt_cost_eval_only`). results.csv records it in a last column, `target_q` (round 7); summary.md keeps
different values apart and labels a non-default one `q=<value>`. Files written before round 7 have no such column and
group as before.

Specs are conjunctions of `never(p)`, `eventually(p)`, `seq(p1,...,pn)` and `recover(p,N)` (never more than N
consecutive steps with p).

## Environments

- **PointNav** (`--env pointnav`): a 2-D point mass with regions A (goal), B and H. The reward is only "be in A",
  so the shortest, highest-return path crosses H. The data mixes scripted behaviours: `direct` (through H,
  return about 53), `via_left` and `via_B` (safe, return about 27), and `wander`. The predicates are known, and
  `--model oracle` uses the true dynamics, which isolates the effect of model error.
- **DSRL BallCircle** (`--env dsrl --task BallCircle`): 886 episodes × 200 steps, evaluated in the real Bullet
  simulator. The predicate `out` is "the step's cost is positive". For the loss it comes from a classifier
  trained on the dataset's costs. The dataset satisfies `never(out)` in 3.8% of episodes and `recover(out,5)`
  (SDT's Circle rule) in 7.4%.
- **Other DSRL tasks**: AntCircle, AntRun, BallRun, CarCircle, CarRun, DroneCircle and DroneRun load and evaluate
  the same way (`--task CarCircle`, for example). The table of episodes, dimensions, cost fraction and dataset
  satisfaction is in `docs/dsrl_tasks.md`.

## Run on the server

```bash
# on the laptop: scp contlogic.tar.gz to the server, then on the server:
cd ~/ashkan/nesy_rl_test && tar xzf ~/contlogic.tar.gz
GPU=1 JOBS=4 ./contlogic/run_server.sh test smoke        # selftest (25 checks) + tiny runs of the pilot's methods
GPU=1 JOBS=4 nohup ./contlogic/run_server.sh pn_safety ballcircle pn_horizon pn_order pn_scarcity summary pack \
  > contlogic.log 2>&1 &
tail -f contlogic.log
```

- `DSRL_DIR` defaults to `~/ashkan/osrl-baselines/data/dsrl`. `GPU=none` runs on the CPU (slow).
- Stages are resumable: run the same command again and finished runs are skipped. Failed runs are listed in
  `contlogic_runs/failures.txt`, with their `stdout.log`.
- Partial results at any time: `./contlogic/run_server.sh summary pack`.
- Bring back `contlogic_results.tar.gz`: results.csv, summary.md, and metrics.json, train_log.csv and stdout.log
  of every run. The model weights stay on the server.

## Stages (run in this order; each answers one question)

| stage | runs | question |
|---|---|---|
| `smoke` | 10 tiny | does everything run on the GPU? |
| `pn_safety` | 27 | does the loss make a reward-only DT avoid H, and what does it cost in return? learned model vs true model; safe vs value target |
| `ballcircle` | 42 | the same in the real simulator: never(out), recover(out,5); compare with the OSRL baselines' normalized cost |
| `pn_horizon` | 18 | rollout length H ∈ {1,3,5,10,20}, ensemble-disagreement penalty, random-member rollouts |
| `pn_order` | 39 | seq(B,A), an ordering rule that no shield can enforce: value vs accept target |
| `pn_scarcity` | 57 | 10%, 3%, 1% and 0% safe demonstrations: when filtering runs out of data |
| `round2` | 36 | `ll2` = `dt_ll --target safe --horizon 10 --imag_cond target --lagrangian --logic_every 4` against `dt` and `dt_filter`: (a) 3% and 0% safe demonstrations, (b) the pilot's PointNav mix, plus `ll2` with `--imag_cond data` (isolates the conditioning fix), (c) BallCircle never(out) |
| `round3a` | 30 | PointNav, every logic loss with a fixed α, `--imag_cond data`, logic every 4 steps unless stated: `dt_cost`, safe α=0.03 H=10 (the pilot's best), the same with `--logspace`, safe α=0.03 H=25 `--logspace --logic_every 8`, value α=0.3 H=10 on the default mix; `dt_cost`, H=25 log, value on safe3; `dt_cost`, H=25 log on safe0 |
| `round3b` | 18 | DSRL never(out): BallCircle `dt_cost` and safe α=0.1 H=25 `--logspace --logic_every 8`; CarCircle `dt`, `dt_filter`, `dt_cost` and the same loss |
| `round4` | 12 | PointNav ablation of `round3a`'s H=25 result (safe α=0.03, `--logic_every 8`, `--logspace`): H=25 without `--logspace` on safe0 and the default mix, H=25 `--logspace --logic_every 4` on safe0, value α=0.3 H=10 on safe0 |
| `round5_ball`, `round5_car` | 12 + 12 | DSRL `never(out)` with no compliant demonstration (`--drop_satisfying`), BallCircle and CarCircle: `dt`, `dt_cost` (target cost 0), safe α=0.03 and α=0.1 H=25 `--logspace --logic_every 4 --imag_cond data` |
| `round6_ball`, `round6_car` | 6 + 6 | the same data and loss with `--restart_monitor` (per-window safety), α=0.1 and α=0.3; `dt` and `dt_cost` come from round 5 |
| `round7` | 18 | round 5's `dt_cost` (target cost 0, `--drop_satisfying`) on CarCircle and BallCircle at lower return targets, `--target_q` from `R7_Q` in `run_matrix.py` (3 per task): is CDT-lite's cost at round 6's restart-loss return above that loss's cost? |

All stages use 3 seeds: 183 runs after `smoke`, plus 36 in `round2`, 48 in `round3a`/`round3b`, 12 in `round4`, 24 in `round5_*`, 12 in `round6_*` and 18 in `round7`. Each line of
`summary.md` is mean ± std over seeds. `round2` to `round7` are ordered seed-major (every configuration
of seed 0, then seed 1, then seed 2), so a time limit loses seeds rather than whole configurations. On Kaggle they run
as `python contlogic_kaggle/build.py round2` (or `round3a`, `round3b`, `round4`, `round5_ball`, `round5_car`, `round6_ball`, `round6_car`, `round7`; see `contlogic_kaggle/build.py`).

## What to look at first

1. `aux` in metrics.json: `dyn_H10_relative` (the 10-step model error relative to predicting "no change"; it
   should be well below 1), `pred_balanced_acc` (BallCircle predicate classifier), and `value_brier` vs
   `value_brier_constant`.
2. `sat_rate` and `viol_rate` against `return_mean` (or `norm_return` / `norm_cost` on BallCircle), for each
   method.
3. `logic_p` in train_log.csv: the imagined satisfaction probability. If it is near 1 from the start, the loss
   has nothing to push. If it stays near 0, the target is unreachable within H (expected for `accept`).

## Table 5: LTLf formulas on the DSRL datasets (`t5_*.py`)

A separate pipeline, `python -m contlogic.t5_train`, with its own results layout (`T5_COLUMNS`). The earlier stages,
flags and files are unchanged. Formulas and propositions: `docs/dsrl_ltlf_specs.md`, implemented in `t5_specs.py`
(8 families, 38 datasets, 379 formulas).

| method | what |
|---|---|
| `dt` | plain DT, formula-free: trained once per dataset and seed; its test episodes are scored on every formula |
| `dt_oracle` | the DT also receives the ground-truth DFA state of `--formula` (one-hot through `Linear(Q, h)`, summed into the state token, as the grid DT+Oracle) in training and at test time |
| `dt_oracle_ll` | `dt_oracle` + the logic loss, L = α L_φ + (1−α) L_D, every step, gradient-balanced (`t5_logic.GradBalancer`) |
| `aux` | fits and caches the dynamics ensemble (and learned predicate classifiers) of a dataset and seed |

- **Logic loss** (`t5_logic.OracleLogicLoss`): log-space, H = 25 imagined steps through the dynamics ensemble; the DT
  gets the soft DFA belief as its automaton input in imagination; exact sparse soft-DFA step (DFAs up to 604 states);
  target `potential` by default: log Σ_q b_H(q) γ^d(q), d(q) = letters to acceptance, 0 in sinks (automaton-only;
  equals `safe` on pure safety formulas). `--target safe|value` also exist.
- **α** is the share of the update direction from the logic term: g = (1−α) ∇L_D + α (n_D/n_φ) ∇L_φ, with n the running
  gradient norms, then the usual clip at 0.25. `--balance none` gives the raw convex weighting.
- **Traces**: one letter per transition (labels of o_1 … o_T; events of step t on o_{t+1}); o_0 gives no letter (stale
  in 6 of the 8 Bullet datasets). The DT+Oracle input at step t is the DFA state after letters 1..t. The dynamics
  model is fitted without the o_0 → o_1 transitions; the loss uses no anchor at t = 0.
- **Grammar** (`automata.py`): literals `!p` and the monitors `within`, `response`, `until`, `avoid_until`, `hold`,
  `atmost`, `atleast`, `dwell` (docstring there).
- **Stages** (`run_matrix.py`, give them their own `--out`): `table5_smoke`, `table5_smoke_sgmd`, `table5_bullet`
  (2,448 runs for 3 seeds), `table5_bullet_lite`, `table5_sg_goal`, …, `table5_metadrive`, `table5_all`.
  `--shard I/N` splits a matrix stably across GPUs or machines.
- **Tables**: `python -m contlogic.t5_tables --runs table5_runs --alpha <fixed α>`: the Table-5 layout at one α (no
  default), every α in full tables, α-sweep plots with DT and DT+Oracle as reference lines.
- **Server**: `contlogic/run_table5_server.sh`, from the git checkout (steps build, fetch, verify, preflight, launch,
  status, stop, tables, pack; image `docker/Dockerfile.gpu`, torch for CUDA 12.6; data from DSRL's URLs, checked against
  `docs/dsrl_SHA256SUMS`; runs on both GPUs with `--jobs_per_gpu`).
  `python -m contlogic.t5_bench` measures s/step and prints the matrix estimate.
- **Checks**: `python -m contlogic.selftest` runs `tests.py` and `tests_t5.py`; `python -m contlogic.selftest t5` the
  Table-5 ones only.
