# Table 5 on the DSRL tasks: ready to run (not run)

**Nothing was run on the server, nothing was committed or pushed, and no Kaggle command was run.** The package can now
train and score DT, DT+Oracle and DT+Oracle+LL (α 0.1 … 0.9) on the LTLf formulas of all 38 DSRL datasets, and
build a Table-5-style LaTeX table, full per-α tables and α-sweep plots. Everything was checked locally in Docker on
the CPU. The first experiment, the 8 Bullet datasets on the lab server, waits for your go. The commands are at the end.

## Design

- **A separate pipeline, `python -m contlogic.t5_train`.** It has its own results layout (`T5_COLUMNS`) and
  `run_matrix` stages `table5_*`, which need their own `--out`. The earlier stages, flags and files behave exactly as
  before (proofs below).
- **Methods.**

  | method | what it is | runs per dataset and seed |
  |---|---|---|
  | `dt` | plain DT, formula-free; its 50 test episodes are scored on every formula of the dataset | 1 |
  | `dt_oracle` | the DT also receives the ground-truth DFA state of the formula: a one-hot vector through `Linear(Q, 128)`, summed into the state token, as the grid DT+Oracle does (`embed_automaton`); from the data in training, from the DFA run online at test time | 1 per formula |
  | `dt_oracle_ll` | `dt_oracle` + logic loss, L = α L_φ + (1−α) L_D, gradient-balanced | 1 per formula and α |
  | `aux` | fits and caches the dynamics ensemble (and the learned predicate classifiers), shared by all formulas and α | 1 |

- **Logic loss** (`t5_logic.OracleLogicLoss`). It is the round 3–7 loss, with four changes:
  - It is in log space. From each training anchor it imagines H = 25 steps through the learned dynamics ensemble,
    with the soft DFA over predicate logits.
  - In imagination the DT receives the soft DFA belief as its automaton input. So the closed-loop rollout runs the DT
    as the test does.
  - **Sparse soft-DFA step.** It is exact and costs O(N·Q·2^k) instead of the dense O(N·Q²·2^k). The formulas have up
    to 362 DFA states on Bullet and 404 on all datasets.
  - **Target `potential` (the default).** log p = log Σ_q b_H(q) γ^d(q), where d(q) is the number of letters from q to
    acceptance and the potential is 0 in sinks; γ = 0.9.
    - It is automaton-only: nothing is learned from the data. So it also works for formulas no demonstration
      satisfies, such as BR10, which is at 0%.
    - On pure safety formulas it equals the old `safe` target.
    - It is the continuous analogue of the grid loss's automaton potential.
    - `--target safe` and `--target value` are still available.
  - Windows whose real DFA state is already a sink are skipped, as before. These are the paper's semantics, since no
    continuation can satisfy the formula.
- **Evaluation** (`t5_eval.rollout`).
  - Fixed episode seeds, as `evaluate_dsrl`.
  - For every test step it records the letter of the transition, the reward and the cost:
    - the letter holds the hard labels of every proposition of the family, from o_{t+1} and the env's cost, reward and
      termination;
    - the record is kept in `traces.npz`, about 50 KB per run.
  - SR of a formula is the share of episodes whose letter trace its DFA accepts. Reward is the normalised return, as
    OSRL. Cost is the normalised cost: episode cost / 10, as in rounds 2–7.
  - DT is rolled out once and every formula is scored on the same episodes. DT+Oracle uses the same seeds, so the
    comparison is paired.
- **Order of the runs.** Seed-major. Within a seed: aux, dt and dt_oracle first, then the LL runs formula by formula
  (all datasets and α of BC1/BR1 first). A stopped matrix therefore has complete α sweeps for its first formulas and
  complete seeds.

## The α fix, with evidence

**Cause.** As round 6 found:
- L_φ (−log p in log space) is 15–110, against an MSE of about 0.09.
- After `clip_grad_norm_(0.25)` every logic step is a fixed-size step along ∇L_φ, whatever α is.
- With `--logic_every 4`, the other 3 of 4 steps were pure imitation.

**Fix** (`t5_logic.GradBalancer`):

g = (1−α) ∇L_D + α · (n_D / n_φ) · ∇L_φ, then the usual clip at 0.25.

- n_D and n_φ are running, bias-corrected EMAs (β = 0.99) of the two gradient norms.
- This is exactly the gradient of the paper's convex combination, with L_φ rescaled by a detached constant to the
  typical gradient size of L_D. So α is the share of the update direction that comes from the logic term: α = 0 is the
  imitation gradient bit for bit, and α = 1 is the logic gradient's direction only.
- The logic loss runs on every step (`--logic_every 1`).
- **Why not a fixed rescaling** (by H or by a constant): −log p varies by orders of magnitude across formulas, datasets
  and training, so any constant is right for one formula and wrong for the next.
- **Why running norms, not the current batch's:** a vanishing logic gradient (a batch that is already satisfied) then
  stays small instead of being blown up to full weight.

**Evidence.**

| check | raw convex (1−α)L_D + αL_φ | gradient-balanced |
|---|---|---|
| CarCircle `never(out)`, H 25, fitted dynamics, DT+Oracle after 400 imitation steps: L_D 0.086, L_φ 23.0, ‖∇L_D‖ 0.21, ‖∇L_φ‖ 1,334 (6,400×), cos(∇L_D, ∇L_φ) 0.03. Cosine of the post-clipping updates, α 0.1 vs 0.9 | **0.9999996** (α inert) | **0.25** |
| CarCircle, 40 further training steps from the same checkpoint (MSE was 0.086), last 10 steps, α 0.1 → 0.9: MSE, and imagined P(sat) | MSE 0.156 → 0.258, P(sat) 0.90 → 0.93: even α 0.1 is dominated by the logic term (MSE +81%), and P(sat) barely moves with α | MSE 0.098 → 0.122, P(sat) 0.67 → 0.87: α 0.1 stays close to imitation, α 0.9 moves to satisfaction |
| PointNav, true dynamics, `within(A,40) & never(H)`, H 10, L_φ × 100 (rounds 5–6 scale); test `test_t5_alpha_changes_update_direction` | 1.0000 (0.36 with L_φ unscaled) | −0.55; and the same direction when L_φ is scaled by 100 (cos > 0.9999) |
| 40 PointNav training steps, α 0.1 vs 0.9 (`test_t5_alpha_training_diverges`) | — | logs differ; α 0.9: MSE 0.589 vs 0.194, imagined P(sat) 0.68 vs 0.43 |

- **The raw scheme is not perfectly inert.** Its clipped directions are identical, but its MSE still moved with α
  (0.156 vs 0.258). Adam normalises every parameter separately. On parameters that the logic gradient barely touches,
  the 9× different imitation share still changes the step while Adam's moments adapt. Round 6's "logs equal to four
  decimals" was the end of an 18,000-step run.
  - What the balanced scheme changes is the direction itself (cosine 0.25 against 0.9999996).
  - It also changes which objective wins at small α.
  - Files: `evidence/alpha_CarCircle_BC1.{json,log}`; script in the session scratchpad.
- **The extremes behave sensibly** (`test_t5_alpha_extremes`):
  - α = 0 gives a gradient bitwise equal to `mse.backward()`;
  - α = 1 gives the direction of ∇L_φ (cosine 1 − 1e−6), with ‖∇L_D‖'s norm.
- `--balance none` keeps the raw weighting, for comparison.

## Stale first observation

- **Measured on the data.** o_0 lies more than 0.5 m from o_1 in this share of episodes:

  | dataset | share |
  |---|---|
  | BallCircle | 94.7% |
  | CarCircle | 93.3% |
  | AntCircle | 49.7% |
  | DroneCircle | 51.1% |
  | AntRun | 86.8% |
  | DroneRun | 89.6% |
  | BallRun, CarRun | 0% |

  - These are exactly the doc's numbers.
  - **The live simulator's reset observation is not stale:** on 10 resets per task, the first zero-action step moves at
    most 8 mm.
  - So it is an artefact of how the data were collected.
- **Handling in the Table-5 pipeline.**
  1. **One letter per transition** (letters 1..T = labels of o_1 … o_T; events of step t go on o_{t+1}). o_0 gives no
     letter. This is also the paper's trace (y^1 … y^T).
  2. The DT+Oracle input at step t is the DFA state after letters 1..t, which is q0 at t = 0. It is causal, and a test
     checks that changing future letters never changes it.
  3. The dynamics ensemble is fitted without the o_0 → o_1 transitions.
  4. The logic loss uses no anchor at t = 0.
  5. The DT still sees o_0 as its first state, in the data as in the test, like every earlier method.
- **Effect on rates.** The doc measured its rates with an extra first letter (o_1's geometry, events False). With one
  letter per transition the Bullet rates are unchanged except for these, a deadline or run counted one letter later:

  | formula | dataset | doc | pipeline |
  |---|---|---|---|
  | BC5 | BallCircle | 24.72% | 26.64% |
  | BC5 | the other Circle sets | | +0.07 to +0.78 points |
  | BC9 | BallCircle | 1.47% | 1.69% |
  | BC9 | AntCircle | 0.70% | 0.91% |
  | BC9 | DroneCircle | 3.17% | 3.38% |
  | BR8 | DroneRun | 11.91% | 15.88% |

  SG has no stale o_0, and the doc kept o_0's own letter there. Dropping that letter moves PointCircle1 SGC2 from 60.20%
  to 54.55%, SGC6 from 7.56% to 5.74% and SGC10 from 0.91% to 0.46%. All values are in `evidence/*checks.json`.
- **Flag on the old path. Not changed.** The teleport inflates the dynamics model's normaliser, the std of the state
  change used by `DynamicsEnsemble.set_stats`:

  | dataset | x | y |
  |---|---|---|
  | BallCircle | 1.22× | 1.23× |
  | CarCircle | 1.91× | 1.94× |
  | AntCircle | 1.94× | 1.98× |
  | DroneCircle | 1.18× | 1.20× |
  | AntRun | 25× | 5× |
  | DroneRun | 18× | 5× |
  | BallRun, CarRun | 1.0× | 1.0× |

  Rounds 2–7 used only BallCircle and CarCircle (1.2–1.9×), so their dynamics fits were affected mildly. Any future
  old-path run on AntRun or DroneRun would be affected badly.

## Spec grammar and monitors (`automata.py`)

- **Additions.**
  - Literals `!p`: the complement of a predicate's bit. There is no second predicate, so no mass falls on impossible
    letters.
  - Eight monitors: `within(p,N)`, `response(p,q,N)` (weak at the end), `until(a,b)` (strong),
    `avoid_until(bad;p1..pn)`, `hold(p,M)`, `atmost(p,K)`, `atleast(p,K)`, `dwell(p,M)`.
  - The four old monitors also take literals.
- **Composition.** Each monitor is a small DFA with sink and accepting states. They compose with `&` (product) and run
  on the soft DFA in log space unchanged. `spec_predicates()` gives each formula its own minimal alphabet.
- **Sizes.** The state counts match docs §5. All 379 formulas of the 38 datasets parse. The largest DFAs are
  `recover(!press,200) & never(out)` at 404 states and `dwell(Lh,180)` at 362.
- **Tests.**
  - `test_t5_monitors_bruteforce`: 32 monitor instances (positive and negated literals) against brute-force LTLf
    semantics written independently of the DFA code. Every trace of length 1–7 over two predicates, plus 300 random
    traces of length 8–60 each: **708,608 traces, all agree.**
  - `test_t5_conjunctions_bruteforce`: 7 conjunctions against the conjunction of their semantics.
  - `test_t5_recover_is_response_and_dwell`: recover(p,N) ≡ response(p,!p,N), and dwell(p,M) ≡ recover(p,M) &
    recover(!p,M).
  - `test_t5_sparse_log_step_matches_dense`: the sparse log-space step equals the package's dense `SoftDFA.log_step` in
    values and gradients (float64, rtol 1e−10). The beliefs include impossible states and masses 1e−30 below the
    largest.
  - `test_t5_soft_run_matches_hard`: the soft run follows the hard run on every Bullet formula.
  - `test_t5_parser_and_old_specs`: the parser and its errors.
  - **Old specs:** the eight specs used so far give byte-identical DFAs to the pre-edit `automata.py`.

## Propositions (`t5_specs.py`), and deviations from the doc

- **All 8 families are implemented as docs §3 defines them.**
  - Hard labels are computed in float64 from o_{t+1}, or from the step's cost, reward and termination for events.
  - Soft labels are margin/τ with the doc's τ, a learned classifier where the doc says so, or a loss stand-in
    (`goal` → `gnear`, `deliv` → `bgclose`).
- **Bullet, on the local data** (`evidence/bullet_checks.json`):
  - `load_task` equals `dsrl_episodes` array for array on all 8 datasets.
  - **`out` rebuilt from the observation equals cost > 0 on every one of the 4,681,572 steps** of the 8 datasets. For
    the Run tasks this needs the speed limit and the velocity scales.
  - **All 80 rates of the doc's §3.1–3.2 tables are reproduced exactly** with the doc's convention.
- **Other families, on the downloaded data, in `contlogic-full`** (`evidence/sgmd_checks.json`):
  - SG Circle position rebuild (alias bearing, magnetometer heading): |p_x| > 1.125 equals the stored cost on 100.00%
    (PointCircle1) and 99.95% (CarCircle2) of steps.
  - PointGoal1 `haz`: P(cost|haz) = P(haz|cost) = 1.000.
  - MetaDrive `crash` equals `crash_costs > 0 or out_of_road_costs > 0` on every step, and is always terminal. Checked
    on easysparse and harddense.
  - **All 20 MetaDrive rates of the doc** (MD1–MD10 on easysparse and harddense) are reproduced exactly.
- **Synthetic checks.**
  - Every margin proposition of every family: hard label = (logit > 0), and the numpy and torch logits agree.
  - A lidar rendered with safety_gymnasium's own binning and alias (read from the installed source) is rebuilt to the
    true position to 1e−6.
- **Deviations or choices the doc left open:**
  1. **Bullet `out`, soft version.** The margin (Circle |x| − 6; Run max(|y| − 2, v − v_max), each over its τ), not a
     classifier. The doc offers both; the margin is exact (0 mismatches).
  2. **MetaDrive `crash` = cost ≥ 1,** without the doc's "terminal ∧". It is equal on the data (always terminal), and
     it is what the data agent's DATA_READY.md recommends.
  3. **MetaDrive reset.** Evaluation calls a plain `reset()`, because the seed selects the map and `reset(seed=)` raises
     KeyError on medium and hard. The episode seed goes to numpy and random.
  4. **Goal2 and Button2 use the level-1 parameters,** plus `never(out)` for SGG1, as §6 item 14 now settles. §4's
     larger starting values made every Goal2 formula common.
  5. **τ the doc does not give.**
     - Velocity: speed bands 0.05·threshold, tilt 0.02, oscillation bands 0.05.
     - MetaDrive: lidar 0.01, lane offset 0.1 m, speed 1 km/h, curve 0.01.
     - Velocity oscillation bands: the doc's rounded q20/q80 values are used as constants.
  6. **VEL10 is left out for Swimmer** (the doc: no tilt, so it equals VEL6). That gives 379 formulas instead of 380.
  7. **Propositions with no margin** use learned classifiers on their hard label, as the doc says: SG Circle positions,
     `out` on SG and velocity, `bgclose`, `crash`, `arrive`. `bgclose` (Push) and the Circle heading sign remain
     *unverified*, as in the doc.
  8. **The trace convention** (one letter per transition), described above.

## Files changed

All in `nesy_rl_test/contlogic/`, untracked until you commit, plus one Dockerfile.

| file | change |
|---|---|
| `automata.py` | literals, the 8 monitors, the generalised parser, `spec_predicates`, `potential_log`; old monitors give identical tables |
| `models.py` | `DecisionTransformer(q_states=Q)`: the automaton-state input, created last; with `q_states=0` there is no new parameter, the same initialisation and the same output |
| `run_matrix.py` | the `table5_*` stages, `--shard I/N`, `--jobs_per_gpu G:N,…` (optional caps in `GpuPool`), a guard against mixing results layouts, the docstring |
| `selftest.py` | runs `tests.py` and `tests_t5.py` (`selftest t5`: the new ones only) |
| `README.md` | a Table-5 section |
| `t5_specs.py` (new) | families, propositions, formulas and per-dataset parameters, trace letters |
| `t5_data.py` (new) | HDF5 loader for all 38, oracle window sampler, DFA-state sequences, the dynamics data without o_0 → o_1 |
| `t5_logic.py` (new) | `OracleLogicLoss`, `sparse_log_step`, `GradBalancer` |
| `t5_eval.py` (new) | rollouts that record proposition traces; scoring; gymnasium and old-gym (MetaDrive) envs |
| `t5_train.py` (new) | the run: methods, aux models (atomic cache writes), training, evaluation, results rows |
| `t5_tables.py` (new) | LaTeX tables, full per-α tables (LaTeX and Markdown), per-cell CSV, α-sweep plots |
| `t5_bench.py` (new) | s/step and peak GPU memory of each method; the matrix estimate |
| `t5_fetch.py` (new) | downloads from DSRL's URLs with resume; SHA-256 check |
| `tests_t5.py` (new) | 19 tests |
| `run_table5_server.sh` (new) | the server steps |
| `docs/dsrl_SHA256SUMS` (new) | a copy of `data/dsrl_SHA256SUMS` (38 files), so that it can be committed |
| `../docker/Dockerfile.gpu` (new) | the self-contained CUDA 12.6 image |

- **Unchanged** (byte-compared with a copy taken before the edits): `train.py`, `logic_loss.py`, `data.py`,
  `evaluate.py`, `summarize.py`, `pointnav.py`, `tests.py`, `run_server.sh`, `__init__.py`, `docs/dsrl_tasks.md`.
- **Not mine:** `docs/dsrl_ltlf_specs.md` was edited only by the data agent (its rate cells and §6 item 14).

## Checks (all in Docker: `cert-bench-osrl` and `contlogic-full`, CPU, no network unless stated)

- **Selftest: 54/54 passed.** That is 35 earlier tests and 19 new ones, with the DSRL tests run, not skipped
  (`evidence/selftest_full.log`).
- **Mutation checks: 16 deliberately broken copies, and each fails its test.**
  - The broken copies are:
    - off-by-one in `within` and in `response`;
    - negation ignored;
    - `atleast` miscounting;
    - `avoid_until` ignoring `bad`;
    - a global instead of a per-state max in the sparse step;
    - no gradient rescaling;
    - α applied to the wrong term;
    - the DFA state reading the next letter (leak);
    - the automaton embedding created before `embed_C`;
    - events on the wrong observation;
    - Ball speed scale;
    - potential offset;
    - a stale DFA state in the rollout;
    - `dt` scoring one formula;
    - per-GPU caps ignored.
  - The leak mutant survived the first version of its test. The test was strengthened (random letters, a DFA whose
    state changes every letter, an explicit check that the future does not leak) and now kills it. The list is in
    `evidence/mutants.txt`.
- **The earlier stages are unchanged.**
  - `run_matrix --dry_run` of the 15 earlier stages (343 runs, with and without `--extra "--steps 18000"`) is
    byte-identical before and after. This was checked again after the last edit.
  - `summarize` regroups all 11 earlier results.csv files (smoke, pilot, rounds 2–7) byte-identically.
  - Six tiny old-path runs, made with the pre-edit and the edited package (1 thread, seed 1), give identical
    `train_log.csv` and `metrics.json` (without `runtime_s`), and identical results rows (without `runtime_s`). The six
    are:
    - PointNav `dt`;
    - PointNav restart LL H 25 log every 4;
    - PointNav value log;
    - BallCircle `dt_cost --drop_satisfying`;
    - CarCircle restart LL with `--drop_satisfying`;
    - BallCircle value.
- **End-to-end smoke, Bullet** (`table5_smoke`: BallCircle and BallRun, 2 formulas each, α 0.1 and 0.9, 40 steps,
  1 seed):
  - 16/16 runs, giving 32 results rows;
  - `t5_tables` writes the main table, the full α tables, the cell CSV and 20 plots;
  - **`table5_preview.tex` compiles with pdflatex** (4 pages, no error, no overfull box);
  - resume: a second launch reports "0 runs to do, 16 already done", and deleting one `metrics.json` makes exactly that
    run due again.
  - Outputs: `evidence/smoke_bullet/`.
- **End-to-end smoke, Safety-Gymnasium and MetaDrive** (`table5_smoke_sgmd`: PointCircle1 and easysparse in
  `contlogic-full`):
  - 16/16 runs, giving 32 rows; the tables and 20 plots are written, and `table5_preview.tex` compiles (4 pages).
  - These runs used learned predicate classifiers (SG Circle positions, MetaDrive crash and arrive), SG evaluation
    seeded through `reset(seed=)`, and MetaDrive evaluation with a plain `reset()` and one env per episode.
  - Run again on the final code. Outputs: `evidence/smoke_sg_metadrive/`.
- **Layout check of the tables at full size.** A synthetic results.csv (8 datasets × 3 seeds × all α, random numbers,
  never shipped) renders correctly: sideways, LL cells shaded by α, best and second marked, a mean block.
- **Downloader** (network): resumes a truncated BallRun file with an HTTP Range request, and its SHA-256 matches the
  committed sums. `--verify_only` passes on the 8 local Bullet files.
- **Shell:** `run_table5_server.sh` and `run_server.sh` pass shellcheck (`koalaman/shellcheck:stable`).
- **GPU image.** `docker/Dockerfile.gpu` builds here in 16 min, mostly downloading about 3 GB of CUDA wheels, to
  `contlogic-gpu:latest` (4.5 GB).
  - The build itself fails unless `torch.version.cuda` starts with 12. The image has torch 2.14.1+cu126, CUDA 12.6.
  - On this CPU-only laptop, every family's env builds and steps in it: BallCircle, AntRun, PointGoal1, PointCircle2,
    CarPush1, HopperVelocity, MetaDrive easysparse and hardmean.
  - **The full selftest passes inside it: 54/54.**
  - The server script's CPU steps were run with this image on the laptop: `verify` (8/8 files), `status` (16 of 16
    runs), `tables` and `pack`.
  - Not testable here: CUDA itself and the `--gpus` steps (`preflight`, `launch`).
- **Rule slip.** Once, during the work, a command of mine ran `python3 -c 1` on the host by mistake: a no-op that read
  and wrote nothing. Every check above ran in Docker. An earlier host `python3 --version` was blocked before it ran.

## Runtime estimate

- **Measured on the laptop CPU** (2 threads, the full-size model: hidden 128, 3 layers, K 20, batch 64, H 25, every
  anchor live):

  | method | s/step |
  |---|---|
  | DT | 0.13 |
  | DT+Oracle | 0.13–0.15 |
  | DT+Oracle+LL | 3.4 (BallCircle BC9), 4.0 (CarCircle BC5), 4.1 (DroneRun BR8) |

  - An LL step is 25 DT forward and backward passes.
  - It does not depend on the DFA size (62 vs 362 states: same time).
  - **Denormal floats made it 10× slower on CPU** (CarCircle BC5: 38 s/step). Belief masses of e^−100 in `exp(log b)`
    hit x86's slow path. `t5_train` now flushes denormals to zero (`torch.set_flush_denormal`); this changes nothing
    above 1e−38.
- **Kaggle T4, rounds 5–7** (4 runs on 2 T4s):
  - LL runs (H 25, logic every 4th step, 18,000 steps) took 2,423–2,738 s, i.e. about 0.47 s per logic step.
  - dt and dt_cost runs took 400–515 s, about 0.02 s per DT step.
  - The CPU ratio of an LL to a DT step (26×) matches the T4's (22×).
  - With the logic loss on every step, a T4 run would take about 2.5 h.
- **2× RTX 4090: a guess, not a measurement.** A small model with 25 sequential passes is launch-bound: CPU and launch
  overhead dominate, not GPU FLOPs.
  - Central guess: **0.2 s per LL step** per run, with 3 runs on GPU 0 and 4 on GPU 1, so about 1 h per LL run.
    Range: 0.1–0.4 s.
  - `preflight` measures the real value under that load and prints the estimate.

  | preset | runs (LL) | at 0.1 s/step | **at 0.2 s/step** | at 0.4 s/step |
  |---|---|---|---|---|
  | `table5_bullet` (default; 10 formulas × 9 α × 3 seeds) | 2,448 (2,160) | 7.1 days | **13.6 days** | 26.4 days |
  | `table5_bullet_lite` (reduced; 5 formulas per family × α 0.1/0.5/0.9 × 3 seeds) | 528 (360) | 1.3 days | **2.3 days** | 4.5 days |
  | `table5_bullet`, 1 seed (`SEEDS=0`) | 816 (720) | 2.4 days | 4.5 days | 8.8 days |

  - The lite formulas are BC1/BR1 (Markovian baseline), BC4, BC6, BC7, BC9 and BR4, BR6, BR8, BR10 (new monitors, and
    BR10 at 0% in the data).
  - Seed-major order means seed 0 of the full matrix completes first, after about a third of the time.
- **GPU memory per LL run** is not measured here (no GPU). The estimate is about 2.5–3 GB: activations of 25 DT passes
  on 64 × 60 tokens, plus the CUDA context. `preflight` prints the measured peak.
- **GPU 0 is shared.** Another user's six processes hold 2.9 GB. If they become active, GPU 0's throughput drops. Runs
  are handed to the GPU with free slots, so GPU 1 then simply takes a larger share; the total time grows by at most GPU
  0's share.

## Server commands (from the git checkout; nothing pre-installed is assumed)

On the server, as the user who runs Docker:

```bash
# 1. code: the monolith branch of nesy_rl_test (after you push it)
git clone -b monolith <your nesy_rl_test remote> ~/ashkan/nesy_rl_test   # or: cd ~/ashkan/nesy_rl_test && git pull
cd ~/ashkan/nesy_rl_test

# 2. image: python 3.10 + torch 2.14.1 for CUDA 12.6 (runs on driver 575 / CUDA 12.9) + DSRL, Bullet-Safety-Gym,
#    Safety-Gymnasium, MetaDrive (pinned fork, patched); about 15 minutes, 3 GB of wheels
./contlogic/run_table5_server.sh build

# 3. data: the 8 Bullet files (925 MB) from DSRL's URLs into ~/dsrl_data, checked against contlogic/docs/dsrl_SHA256SUMS
./contlogic/run_table5_server.sh fetch
#    (or, run by you on the laptop:  rsync -a ~/Edu/nesy_rl_test/data/dsrl/Safety*{Circle,Run}-v0-*.hdf5 <server>:~/dsrl_data/
#     then on the server:  ./contlogic/run_table5_server.sh verify)

# 4. preflight (~10 min): nvidia-smi in the container, torch on GPU 0 and 1, selftest (58 checks), a 300-step
#    DT+Oracle+LL run per GPU with Bullet evaluation, and a bench under the planned load (3 runs on GPU 0, 4 on GPU 1)
#    that prints s/step, peak GPU memory per run and the matrix estimate
./contlogic/run_table5_server.sh preflight

# 5. the matrix, in the background (one container "contlogic_t5", both GPUs; results in ~/table5_runs)
JOBS_PER_GPU=0:3,1:4 ./contlogic/run_table5_server.sh launch        # reduced preset: STAGE=table5_bullet_lite
./contlogic/run_table5_server.sh status                             # any time: progress, failures, log, GPU use
tail -f ~/table5_runs/matrix.log

# 6. stop and resume (finished runs are kept; runs cut off are redone from the start)
./contlogic/run_table5_server.sh stop
JOBS_PER_GPU=0:3,1:4 ./contlogic/run_table5_server.sh launch
#    after a GPU loss the matrix stops by itself; launch resumes it (or the optional watchdog: see "GPU loss" below)

# 7. results: tables at the alpha you fix, plots of every alpha, then a tarball to bring back
ALPHA=<fixed alpha> ./contlogic/run_table5_server.sh tables pack    # -> ~/table5_runs/table5_results.tar.gz
```

- **Change `JOBS_PER_GPU`** after the bench if the memory or s/step call for it. For example use `0:2,1:5` if GPU 0's
  other user becomes busy, or `1:6` for GPU 1 only.
- `STAGE`, `SEEDS`, `DATA_DIR`, `RUNS_DIR` and `IMAGE` are variables at the top of the script.
- **Other families:** `FETCH=all ./contlogic/run_table5_server.sh fetch` (25.9 GB), then
  `STAGE=table5_sg_goal` (… `table5_metadrive`, `table5_all`). Their GPU runs are untested. MetaDrive needs about 8 GB
  of RAM per run to load the Car level-2 sets.
- **Bring the tarball back yourself** (scp or rsync from the server). I do not ssh.

## GPU loss: the run stops, `launch` resumes

- **What happened (2026-12-20, between 06:02 and 06:07).** The container lost access to both GPUs. The likely cause is
  a host `systemctl daemon-reload`, for example from unattended upgrades: a known nvidia-container-toolkit issue. Runs
  already on a GPU kept it and finished. Every run started later fell back to the CPU (`--device auto`) without an
  error: seven of them sat at step 500–1,500 of 18,000 for over 2 hours.
- **What happens now.**
  - Every run that `run_matrix` puts on a GPU gets `CONTLOGIC_REQUIRE_CUDA=1`, so `t5_train` never falls back to the
    CPU. With no usable GPU at the start it prints `GPU not available in this container …` and exits 75
    (`EX_TEMPFAIL`), within seconds and before it loads data. A CUDA, driver or NVML RuntimeError later in the run also
    exits 75. Out-of-memory errors and device-side asserts stay ordinary failures.
  - `run_matrix` checks every GPU with torch in a subprocess, before the first run and after any run exits 75. If the
    GPUs are gone:
    - no new run starts;
    - the running ones finish, since they keep their GPU;
    - nothing goes to `failures.txt`;
    - it exits 75. Its last log line is: ``GPU access lost in the container: stopped after the running jobs finished;
      run `launch` again to resume``.
  - A run that exits 75 while every GPU still works counts as an ordinary failure, and the matrix goes on.
  - There is no extra check before each launch. The run's own start check already is that check, at the moment it
    matters, and costs a free slot about 3 s. A check just before the launch could pass a second before the GPU goes.
  - `status` runs `nvidia-smi -L` inside the running container; after the loss it fails there ("Failed to initialize
    NVML: Unknown Error"). It then prints `!!! WARNING: container lost GPU access: it will stop after the running jobs
    finish; then run launch`. Once the container has exited, `status` reads the last line of `matrix.log` and says
    that it stopped because of the GPU loss.
- **Resume:** `./contlogic/run_table5_server.sh launch`. A new container gets its GPUs back.
  - A run counts as finished only once its `metrics.json` is written, after its results rows. Runs stopped by the
    loss, or cut by `stop`, are redone from the start.
  - There is no mid-run checkpoint, and none is needed here: the runs in flight keep their GPU and finish.
  - Before a run is redone, `run_matrix` deletes the `traces.npz`, `train_log.csv` and `dt.pt` of its earlier
    attempt.
  - `t5_tables` keeps one row per (run_dir, formula), the last one. It drops the rows of a run whose folder has no
    `metrics.json`, also in a results tarball moved off the server.
- **Watchdog (optional).** Add this to `crontab -e`, as the user who runs `launch`:

  ```
  */15 * * * * cd ~/ashkan/nesy_rl_test && ./contlogic/run_table5_server.sh watchdog >> ~/table5_runs/watchdog.log 2>&1
  ```

  - It relaunches when the container is not running and the matrix did not end: after a GPU loss, a reboot or a
    crash.
  - It does nothing in three cases:
    - after `stop`, which writes `~/table5_runs/STOPPED`; the next manual `launch` removes it;
    - after a normal end, when the last log line is `finished: …`, since failures need your look;
    - when every run is finished.
  - It cannot start a second container or race a `stop`. `launch`, `stop` and `watchdog` take a lock (`flock` on
    `~/table5_runs/.control.lock`), and Docker refuses a second container named `contlogic_t5`.
  - Put the same variables in the cron line if you changed them from the defaults, e.g. `STAGE=… SEEDS=…
    JOBS_PER_GPU=… ./contlogic/run_table5_server.sh watchdog`.
  - If the GPUs stay unusable, each relaunch exits within seconds with "nothing started". This happens when
    `nvidia-smi` also fails on the host.
- **Host-side fix (optional; the admin's call).** NVIDIA documents the issue on the toolkit's troubleshooting page,
  under "Containers losing access to GPUs with error: Failed to initialize NVML: Unknown Error"
  (https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/troubleshooting.html; checked
  2026-12-20). It lists three workarounds:
  - Docker's cgroupfs driver: `"exec-opts": ["native.cgroupdriver=cgroupfs"]` in `/etc/docker/daemon.json`, then
    `systemctl restart docker`, which restarts every container on the host. This stops the loss on
    `daemon-reload`; an explicit container update still causes it.
  - Passing the GPU and control device nodes explicitly with `--device`.
  - Injecting the GPUs through CDI.

  NVIDIA's notice (https://github.com/NVIDIA/nvidia-container-toolkit/discussions/1133) also gives `sudo nvidia-ctk
  system create-dev-char-symlinks --create-all`, at boot or as a udev rule. It is for runc versions that need the
  `/dev/char` symlinks; the docs say newer runc versions and drivers do not.
- **Checks (laptop, Docker, CPU).**
  - The selftest passes: 58/58, the earlier 54 and 4 new ones.
  - Each of the 15 deliberate breaks of the new code makes its test fail.
  - The dry-run lists of all 26 stages are byte-identical to the committed code.
  - A real `table5_smoke` matrix "on GPUs" ended this way: the runs exited 75, the check confirmed the loss, and it
    stopped with exit 75 and no failures. The resume on the CPU then finished all 16 runs, and the tables kept all
    32 rows.
  - `launch`, `status`, `stop` and `watchdog` were exercised with a stand-in `docker` command. That covered: already
    running, the warning when the container loses its GPUs, the relaunch after a loss and after a reboot, no relaunch
    after `stop` or a normal end, and two launches at once starting one container.
  - The shell script passes shellcheck.

## Git: what to stage (you review, then commit and push `monolith`)

Stage exactly these paths. I ran no git command except `git status`.

```
contlogic/README.md contlogic/__init__.py contlogic/automata.py contlogic/data.py contlogic/evaluate.py
contlogic/logic_loss.py contlogic/models.py contlogic/pointnav.py contlogic/run_matrix.py contlogic/run_server.sh
contlogic/run_table5_server.sh contlogic/selftest.py contlogic/summarize.py contlogic/t5_bench.py contlogic/t5_data.py
contlogic/t5_eval.py contlogic/t5_fetch.py contlogic/t5_logic.py contlogic/t5_specs.py contlogic/t5_tables.py
contlogic/t5_train.py contlogic/tests.py contlogic/tests_t5.py contlogic/train.py
contlogic/docs/dsrl_ltlf_specs.md contlogic/docs/dsrl_tasks.md contlogic/docs/dsrl_SHA256SUMS
docker/Dockerfile.gpu docker/Dockerfile.full
table5/READY.md
```

- These are about 600 KB, all text.
- **Optional:** `table5/evidence/` (2.3 MB; checks, logs and smoke tables).
- **Optional:** `contlogic_kaggle/` without its `*/output/` folders (1.2 MB; the round reports and kernel builders).
- **Do not stage:**
  - `data/` (25.9 GB; not git-ignored, so a `git add -A` would take it);
  - `contlogic_kaggle/*/output/`;
  - `scripts/ltlgrid_alpha_figures.py` (modified, not ours);
  - `docs/ltlgrid_*`, `lit_review/`, `ops/`, `table*.txt`, `full_results.zip` (not part of this work).
- Check that no `__pycache__` folders appear; `.gitignore` already excludes them.

## Pending, and open questions for you

1. **The fixed α of the main table.** There is no default; every α is reported in the full tables and plots. Choose
   it before seeing results, for example from the grid paper or a held-out criterion.
2. **Full vs reduced preset.** The full matrix is the default; on 2× 4090 it is a guess of 1–4 weeks. Decide after
   `preflight` prints the measured estimate: full, the lite preset, or the full matrix with 1 seed first.
3. **The `potential` target.** It is automaton-only, with γ 0.9. The alternative is the learned `value` target, which
   needs demonstrations and was unreliable with few of them (rounds 4 and pilot). This choice shapes LL's results.
4. **Skipping windows past a sink.** These are the paper's semantics. They leave only about 20–35% of the windows
   with a gradient on the `never(out)`-type formulas of the Circle tasks, which was round 5's failure mode. Round 6's
   `--restart_monitor` is not offered in the Table-5 pipeline, because it changes what the formula means.
5. **On the server, untested here:** GPU memory per run, s/step, and the GPU image's CUDA path. `preflight` covers all
   three before the matrix starts.
6. **The other 30 datasets.**
   - Their GPU runs and their full-length CPU runs are untested; one SG and one MetaDrive smoke passed.
   - MetaDrive's MD4 and MD5 are vacuous (≥ 99%) and MD8 is 0% in the data (the doc, item 14). Those formulas need
     retuning before a table.
   - On SG, the one-letter-per-transition convention changes a few rates against the doc (SGC2 −5.7 points).
