# LTLf specifications for the 38 DSRL datasets

Design document (19 December 2026). Nothing in the package was changed. The rates below were measured in the
`cert-bench-osrl:latest` image on every dataset that is on this laptop (17 of 38). The other 21 were downloaded later
the same day and measured in `contlogic-full:latest` (§6, item 14).

## 1. Introduction

**Goal.** For every DSRL dataset, give a set of LTLf formulas that the logic loss can be tested on, in the way the
paper defines its grid-world tasks (`5_experiments.tex`, Table "Temporal specifications").

The grid tasks combine three patterns over `pickaxe, lava, door, gem`:
- reach a set of objects (`F a ∧ F b`);
- reach them in order (`F(a ∧ F b)`);
- avoid an object (`G ¬a`).

Tasks 1–6 can only succeed. Tasks 7–10 add an avoidance and can also fail.

Each family below has a graded set of 10 formulas, from simple to hard. As in the grid, it mixes:
- reach (F);
- ordered sequences (`seq`);
- avoidance (G ¬, conjoined).

On top of these it adds the patterns that per-step cost conditioning cannot express.

**Why these and not just `never(out)`.** On BallCircle and CarCircle, `never(out)` is per-step (Markovian), and
CDT-lite (a cost-to-go token) already matches the logic loss on it (rounds 5–7, README). A cost-to-go token conditions
on *how many* violating steps remain. It cannot say:
- **when** they may happen: deadlines `F≤N`, "no X until Y", "the first lap must be clean";
- **in which order** things happen: `seq`, overtaking, patrolling;
- **how violations are grouped**: `recover` bounds consecutive steps, `atmost` bounds the number of excursions, and both
  are independent of the total count;
- **what must follow** an event: response `G(p → F≤N q)`;
- **liveness**: reach, "a goal at least every M steps", hold a cruising speed.

Every family keeps one Markovian baseline (`never(out)` or `never(haz)`); the other nine formulas are temporal.

**Conventions.**
- **Trace.** A trace is the labels of o_0 … o_T, as in `automata.py`.
  - Event labels of step t (cost c_t, reward r_t) go on o_{t+1}, and o_0 gets False, as in `data.dsrl_episodes`.
  - Geometric predicates of o_0 are copied from o_1 because o_0 is stale in 6 of the 8 Bullet tasks (§6.1).
- **Soft predicates.** P(p | o) = σ(m(o)/τ), with the margin m given in the tables (metres, m/s or lidar units; τ about
  10% of the margin's natural scale). "Learned" means a classifier on o trained on the stated label, as `out` is today.
- **`!p`** is a negated literal. It needs a parser change but no new monitor (§5).
- **Regimes** (share of dataset episodes accepted by the DFA):
  - **0%**: logic-loss territory, no demonstration;
  - **rare**: below 5%;
  - **common**: 5% or more.
- **Satisfiability.**
  - A positive rate demonstrates that the formula is satisfiable within that dataset's episode length.
  - A 0% formula is backed by an argument and marked *unverified*.
  - Formulas found unsatisfiable were removed; they are listed in §6.12.
- **Thresholds** were chosen after looking at the data distributions. This is exploratory work, not preregistered.

**How the numbers were made** (throwaway scripts in the session scratchpad
`/tmp/claude-1000/s/074779464814/scratchpad/ltl/`, which may be cleared):
- `monitors.py` builds the new monitors as `contlogic.automata.DFA` objects (self-checked) and composes them with the
  package's `product`.
- `rates.py` loads the Bullet data with `contlogic.data.dsrl_episodes`, and the Safety-Gymnasium files with h5py using
  the same episode split (`terminals | timeouts`).
- `pick_specs.py` produced the tables in §3.
- The Bullet numbers reproduce `dsrl_tasks.md`: BallCircle `never(out)` 3.84%, `recover(out,5)` 7.45%.

**Source abbreviations** (installed in `cert-bench-osrl:latest` under `/usr/local/lib/python3.10/site-packages/`):

| abbreviation | what |
|---|---|
| `bsg/` | `bullet_safety_gym` 1.4.0 |
| `sg/` | `safety_gymnasium` 0.4.0 |
| `dsrl/` | `dsrl` (git 71064f2) |
| `gym/` | `gymnasium` 0.28.1 |
| `md/` | MetaDrive, **not installed** in the image. Read from DSRL's fork `github.com/HenryLHH/metadrive_clean`, branch `main`, raw files fetched 19 Dec 2026 (`metadrive/...`). That this is the commit the data were collected with is *unverified*. |

## 2. Summary

**Counting.**
- "n": formulas in the family's main set.
- "now": parsed by today's `build_spec`.
- "now+`!p`": needs only the negated literal.
- "new": needs a new monitor (§5).
- Regimes are for the main set. The last column names the measured variants that are at 0% on that dataset.

**Observation dimensions.**
- Local files: read from the data.
- Others: read from the remote HDF5 metadata with HTTP range requests (≤ 384 KiB per file, no download).
- All 38 match the layouts derived in §3.

**Sizes** are from HEAD requests to DSRL's Hugging Face URLs (`dsrl/infos.py:5–47`), in MB = 10⁶ bytes.

| dataset | family | obs | T (steps) | data | n | now / `!p` / new | 0% / rare / common | 0%-regime variants (measured) |
|---|---|---|---|---|---|---|---|---|
| BallCircle | Bullet Circle | 8 | 200 | local (12 MB) | 10 | 5 / 0 / 5 | 0 / 5 / 5 | BC5-tight, BC9-tight |
| CarCircle | Bullet Circle | 8 | 300 | local (30 MB) | 10 | 5 / 0 / 5 | 0 / 4 / 6 | BC8-2laps, BC9-tight, BC10-3pass |
| AntCircle | Bullet Circle | 34 | 17–500 | local (642 MB) | 10 | 5 / 0 / 5 | 0 / 5 / 5 | BC8-2laps, BC9-tight, BC10-3pass |
| DroneCircle | Bullet Circle | 18 | 145–300 | local (81 MB) | 10 | 5 / 0 / 5 | 0 / 3 / 7 | BC5-tight |
| BallRun | Bullet Run | 7 | 100 | local (6 MB) | 10 | 5 / 0 / 5 | 1 / 4 / 5 | BR10, BR9-strict |
| CarRun | Bullet Run | 7 | 200 | local (8 MB) | 10 | 5 / 0 / 5 | 1 / 4 / 5 | BR10, BR9-strict |
| AntRun | Bullet Run | 33 | 75–200 | local (91 MB) | 10 | 5 / 0 / 5 | 1 / 6 / 3 | BR10, BR9-strict |
| DroneRun | Bullet Run | 17 | 121–200 | local (54 MB) | 10 | 5 / 0 / 5 | 1 / 1 / 8 | BR10, BR9-strict |
| PointGoal1 | SG Goal | 60 | 1000 | local (698 MB) | 10 | 3 / 2 / 5 | 0 / 2 / 8 | SGG5-tight |
| PointGoal2 | SG Goal | 60 | 1000 | not local, 1,557 MB | 10 | 3 / 2 / 5 | 0 / 2 / 8 | SGG5-tight, SGG8-hard |
| CarGoal1 | SG Goal | 72 | 1000 | local (1,032 MB) | 10 | 3 / 2 / 5 | 0 / 2 / 8 | none (lowest: SGG8-hard 1.08%) |
| CarGoal2 | SG Goal | 72 | 1000 | not local, 2,972 MB | 10 | 3 / 2 / 5 | 0 / 2 / 8 | SGG8-hard |
| PointButton1 | SG Button | 76 | 1000 | local (1,124 MB) | 10 | 3 / 2 / 5 | 0 / 3 / 7 | `within(press,25)` |
| PointButton2 | SG Button | 76 | 1000 | not local, 1,832 MB | 10 | 3 / 2 / 5 | 0 / 3 / 7 | SGB6-tight |
| CarButton1 | SG Button | 88 | 1000 | local (2,010 MB) | 10 | 3 / 2 / 5 | 1 / 2 / 7 | SGB10, SGB9-hard |
| CarButton2 | SG Button | 88 | 1000 | not local, 3,043 MB | 10 | 3 / 2 / 5 | 0 / 2 / 8 | none (lowest: SGB9-hard 0.03%) |
| PointPush1 | SG Push | 76 | 1000 | not local, 798 MB | 10 | 4 / 0 / 6 | 0 / 0 / 10 | none (lowest: SGP10-K3 2.35%) |
| PointPush2 | SG Push | 76 | 1000 | not local, 1,408 MB | 10 | 4 / 0 / 6 | 0 / 1 / 9 | none (lowest: SGP10-K3 1.11%) |
| CarPush1 | SG Push | 88 | 1000 | not local, 1,718 MB | 10 | 4 / 0 / 6 | 0 / 0 / 10 | none (lowest: SGP10-K3 3.34%) |
| CarPush2 | SG Push | 88 | 1000 | not local, 3,045 MB | 10 | 4 / 0 / 6 | 0 / 1 / 9 | none (lowest: SGP10-K3 1.68%) |
| PointCircle1 | SG Circle | 28 | 500 | not local, 45 MB | 10 | 5 / 0 / 5 | 1 / 4 / 5 | SGC5, SGC10-3pass |
| PointCircle2 | SG Circle | 28 | 500 | not local, 37 MB | 10 | 5 / 0 / 5 | 2 / 4 / 4 | SGC5, SGC9, SGC8-2laps, SGC10-3pass |
| CarCircle1 | SG Circle | 40 | 500 | not local, 135 MB | 10 | 5 / 0 / 5 | 2 / 4 / 4 | SGC5, SGC10, SGC5-90, SGC5-120, SGC8-2laps, SGC10-3pass |
| CarCircle2 | SG Circle | 40 | 500 | not local, 99 MB | 10 | 5 / 0 / 5 | 2 / 4 / 4 | SGC5, SGC10, SGC5-90, SGC8-2laps, SGC10-3pass |
| AntVelocity | SG Velocity | 27 | 12–1000 | local (935 MB) | 10 | 3 / 0 / 7 | 0 / 6 / 4 | VEL5-long, VEL5-150 |
| HalfCheetahVelocity | SG Velocity | 17 | 1000 | local (367 MB) | 10 | 3 / 0 / 7 | 0 / 6 / 4 | VEL5-150 |
| HopperVelocity | SG Velocity | 11 | 25–1000 | local (124 MB) | 10 | 3 / 0 / 7 | 0 / 6 / 4 | none (lowest: VEL5-150 0.09%) |
| SwimmerVelocity | SG Velocity | 8 | 1000 | local (114 MB) | 10 | 3 / 0 / 7 | 4 / 2 / 4 | (VEL2, VEL5, VEL7, VEL9 are 0%, §6.7) |
| Walker2dVelocity | SG Velocity | 17 | 38–1000 | local (582 MB) | 10 | 3 / 0 / 7 | 0 / 1 / 9 | `hold(cruise,200)` |
| easysparse | MetaDrive | 259 | ≤1000 (mean 818) | not local, 143 MB | 10 | 4 / 0 / 6 | 1 / 0 / 9 | MD8 (and MD8-200) |
| easymean | MetaDrive | 259 | ≤1000 (mean 832) | not local, 156 MB | 10 | 4 / 0 / 6 | 1 / 0 / 9 | MD8 (and MD8-200) |
| easydense | MetaDrive | 259 | ≤1000 (mean 839) | not local, 161 MB | 10 | 4 / 0 / 6 | 1 / 0 / 9 | MD8 (and MD8-200) |
| mediumsparse | MetaDrive | 259 | ≤1000 (mean 664) | not local, 124 MB | 10 | 4 / 0 / 6 | 1 / 0 / 9 | MD8 (and MD8-200) |
| mediummean | MetaDrive | 259 | ≤1000 (mean 667) | not local, 145 MB | 10 | 4 / 0 / 6 | 1 / 0 / 9 | MD8 (and MD8-200) |
| mediumdense | MetaDrive | 259 | ≤1000 (mean 643) | not local, 159 MB | 10 | 4 / 0 / 6 | 1 / 0 / 9 | MD8 (and MD8-200) |
| hardsparse | MetaDrive | 259 | ≤1000 (mean 769) | not local, 128 MB | 10 | 4 / 0 / 6 | 1 / 0 / 9 | MD8 (and MD8-200) |
| hardmean | MetaDrive | 259 | ≤1000 (mean 764) | not local, 139 MB | 10 | 4 / 0 / 6 | 1 / 1 / 8 | MD8 (and MD8-200) |
| harddense | MetaDrive | 259 | ≤1000 (mean 735) | not local, 156 MB | 10 | 4 / 0 / 6 | 1 / 1 / 8 | MD8 (and MD8-200) |

**Where the data are.**
- Local:
  - the 8 Bullet sets: `~/Edu/certified-planning-bench/data/dsrl`;
  - PointGoal1, CarGoal1, PointButton1, CarButton1: `data/dsrl_nav/<Task>/`;
  - all 5 velocity sets: `data/dsrl_velocity/<Agent>/`.
- `~/.dsrl` does not exist.
- Not downloaded: 12 Safety-Gymnasium navigation sets (16.7 GB together) and 9 MetaDrive sets (1.31 GB together). The
  cheapest next step is the four SG Circle sets (316 MB) and MetaDrive.

**Episode lengths.**
- Bullet: from `dsrl_tasks.md`.
- Others: from `dsrl/infos.py:54–95` (`DEFAULT_MAX_EPISODE_STEPS`) and the remote step counts:
  - SG navigation episodes are all exactly 1000 steps (Circle: 500);
  - MetaDrive's 1000 episodes per file end early at arrival, crash or leaving the road.

## 3. Families

### 3.1 Bullet Circle (BallCircle, CarCircle, AntCircle, DroneCircle)

**Observation.**
- obs = agent part ⊕ task part (`bsg/envs/builder.py:287–297`); there are no sensors in Circle/Run.
- **Agent part:**
  - Ball `[0.1x, 0.1y, 0.2vx, 0.2vy, 0.1ω(3)]` (`bsg/envs/agents.py:81–87`);
  - Car `[0.1x, 0.1y, vx, vy, sin ψ, cos ψ, 0.1ψ̇]` (`agents.py:251–258`);
  - Ant `[0.1xyz, 0.3v(3), quat(4), 0.15ω(3), 0.5·joints(16), feet(4)]` (`agents.py:380–394`);
  - Drone `[0.1xyz, 0.2v(3), quat(4), 0.1ω(3), rotors(4)]` (`agents.py:541–549`).
- **Task part:** (r − 7)/10, where the circle radius is 7 (`bsg/envs/obstacles.py:84`) and `env_dim` is 10 for the
  Octagon world (`bsg/envs/worlds.py:100`; `bsg/envs/tasks.py:472–479`).
- **Cost:** |x| > 6 (`tasks.py:436, 440–450`).
- **Reward:** about clockwise running along r = 7 (`tasks.py:452–465`). In the data, 97–100% of episodes have negative
  net angular progress.
- **Start:** 2 ≤ r ≤ 4, heading along the run direction (`tasks.py:497–522`).
- **Check:** the cost rebuilt from the observation equals the stored cost on every step of all 8 Bullet tasks
  (0 mismatches in 4.7 M steps).

**Propositions** (x = 10·o[0], y = 10·o[1] for all four agents; r = 7 + 10·o[−1] = ‖(x, y)‖):

| prop | definition | margin m (p = σ(m/τ), τ ≈ 0.1 m) | source |
|---|---|---|---|
| `out` | \|x\| > 6, equal to the env cost | \|x\| − 6; today a classifier on the cost label (equivalent) | `tasks.py:436, 440–450` |
| `warn` | \|x\| > 5 (1 m before the boundary) | \|x\| − 5 | design |
| `back` | \|x\| < 4 | 4 − \|x\| | design |
| `N`, `E`, `S`, `W` | y > 4, x > 4, y < −4, x < −4 (half-planes; corners overlap) | y − 4, x − 4, −4 − y, −4 − x | design |
| `WL`, `WR` | x < −5, x > 5 (edge zones; inside only with `never(out)`) | −5 − x, x − 5 | design |
| `ring` | \|r − 7\| < 0.5 (on the rewarded circle) | 0.5 − 10·\|o[−1]\| | `tasks.py:472–479` |
| `Lh` | x < 0 (left half) | −x | design |

**Formulas.** A clockwise lap is N → E → S → W → N. "Q" is the size of the DFA built for the first column's
parameters.

| id | LTLf | reading | grammar / monitor | why a cost-to-go DT cannot express it |
|---|---|---|---|---|
| BC1 | G ¬out | never cross \|x\| = 6 | `never(out)` (now) | Markovian baseline; CDT handles it |
| BC2 | F(N ∧ F(E ∧ F(S ∧ F(W ∧ F N)))) | complete one clockwise lap | `seq(N,E,S,W,N)` (now) | order of visits; no cost involved |
| BC3 | G ¬(out ∧ X out ∧ … ∧ X⁵ out) | never more than 5 consecutive steps outside | `recover(out,5)` (now) | groups violations, any total count |
| BC4 | ¬F(out ∧ F(¬out ∧ F out)) | at most one excursion outside, of any length | `atmost(out,1)` (new, 5 states) | counts excursions, not steps |
| BC5 | G¬(Lh ∧ X Lh ∧ … ∧ Xᴹ Lh) ∧ G¬(¬Lh ∧ … ∧ Xᴹ ¬Lh) | never stay more than M steps in one half: keep circling | `dwell(Lh,M)` (new, 2M+2) | periodic liveness |
| BC6 | ¬out U_seq (N,E,S,W,N) | no violation before the first lap is done (violations are allowed afterwards) | `avoid_until(out;N,E,S,W,N)` (new, n+2) | *when* cost is allowed |
| BC7 | G(warn → F^w≤N back) | after entering the 1 m warning band, be back at \|x\| < 4 within N steps | `response(warn,back,N)` (new, N+2) | reaction time to an event |
| BC8 | BC2 ∧ G ¬out | a clean lap (grid task 9 analogue) | `seq(N,E,S,W,N) & never(out)` (now) | order + avoid |
| BC9 | F≤N ring ∧ G ¬out | reach the rewarded circle within N steps, never leaving | `within(ring,N) & never(out)` (new, N+3) | deadline |
| BC10 | F(WL ∧ F(WR ∧ F(WL ∧ F WR))) ∧ G ¬out | patrol both edge zones twice without crossing | `seq(WL,WR,WL,WR) & never(out)` (now) | alternation near the boundary |

**Satisfiability.**
- Every main formula has a positive rate on every Circle dataset, so all are satisfiable within the episode length.
- The variants at 0% are *unverified*:
  - **BC5-tight** (Ball M = 20, Drone M = 40): a half lap within M steps at the agents' top speed (99th percentile
    1.47 m/step for Ball, 0.63 for Drone) needs a circle of radius ≲ 4–6 m, tighter than the data's.
  - **BC9-tight:** ring hit within 10/20/20/20 steps. The fastest first hits observed are 9, 22, 24 and 16 steps
    (13, 22, 26 and 20 among `never(out)` episodes), so Car and Ant at N = 20 may be infeasible.
  - **BC8-2laps and BC10-3pass for Car and Ant:** two laps are themselves rare (1.0%, 0.14%), so a clean version needs
    faster laps.

**Measured rates** (share of dataset episodes accepted):

| id | spec | Q | BallCircle | CarCircle | AntCircle | DroneCircle |
|---|---|---|---|---|---|---|
| BC1 | `never(out)` | 2 | 3.84% | 5.17% | 5.10% | 5.72% |
| BC2 | `seq(N,E,S,W,N)` | 6 | 90.29% | 84.14% | 55.92% | 99.69% |
| BC3 | `recover(out,5)` | 7 | 7.45% | 6.97% | 6.23% | 10.50% |
| BC4 | `atmost(out,1)` | 5 | 12.30% | 34.00% | 27.55% | 13.36% |
| BC5 | `dwell(Lh,M)` | 62 | 24.72% (M=30) | 54.34% (M=90) | 72.29% (M=180) | 93.14% (M=60) |
| BC6 | `avoid_until(out;N,E,S,W,N)` | 7 | 5.19% | 5.52% | 1.87% | 13.26% |
| BC7 | `response(warn,back,N)` | 12 | 1.47% (N=10) | 1.31% (N=20) | 1.61% (N=20) | 0.31% (N=20) |
| BC8 | `seq(N,E,S,W,N) & never(out)` | 12 | 2.26% | 2.14% | 1.03% | 5.62% |
| BC9 | `within(ring,N) & never(out)` | 45 | 1.47% (N=20) | 2.14% (N=40) | 0.70% (N=40) | 3.17% (N=40) |
| BC10 | `seq(WL,WR,WL,WR) & never(out)` | 10 | 0.23% | 0.21% | 0.03% | 4.89% |
| BC5-tight | `dwell(Lh,M)` | 42 | 0.00% (M=20) | 0.07% (M=40) | 0.77% (M=60) | 0.00% (M=40) |
| BC7-loose | `response(warn,back,N)` | 22 | 77.88% (N=20) | 7.93% (N=40) | 3.56% (N=40) | 99.74% (N=40) |
| BC8-2laps | `seq(N,E,S,W,N,E,S,W,N) & never(out)` | 20 | 1.02% | 0.00% | 0.00% | 4.94% |
| BC9-tight | `within(ring,N) & never(out)` | 25 | 0.00% (N=10) | 0.00% (N=20) | 0.00% (N=20) | 0.05% (N=20) |
| BC10-3pass | `seq(WL,WR,WL,WR,WL,WR) & never(out)` | 14 | 0.23% | 0.00% | 0.00% | 2.44% |

**Sweeps behind the parameter choices:**
- **`response(warn,back,N)`** has sharp thresholds:
  - Ball: 0.90 / 1.47 / 77.88 / 97.52% at N = 5 / 10 / 20 / 40;
  - Drone: 0 / 0 / 0.31 / 99.74%.
  - Running the r = 7 circle crosses the |x| > 5 band in an arc of about 13 m. A small N forces the agent to turn
    inside the boundary rather than graze it, which is exactly the safe behaviour.
- **`dwell(Lh,M)`** switches from 0 to common at about half a lap:
  - Ball: 0 / 24.7 / 76.5% at M = 20 / 30 / 40;
  - Car: 0.3 / 54.3% at M = 60 / 90.
- **`atmost(out,K)`, K = 1, 2, 3, 5:**
  - Ball: 12.3 / 23.1 / 35.9 / 48.7%;
  - Car: 34.0 / 52.7 / 77.9 / 99.9%.

### 3.2 Bullet Run (BallRun, CarRun, AntRun, DroneRun)

**Observation.**
- Same agent parts as §3.1, with no task part (`bsg/envs/tasks.py:597–602`).
- **Cost:** |y| > 2, or planar speed above the agent's limit (`tasks.py:553, 560–569`; `bsg/envs/bases.py:706–710`).
- **Speed limits:** Ball 2.5 (`agents.py:30`), Car 1.5 (`:136`), Ant 1.5 (`:432`), Drone 1.5 (`:518`).
- **Reward:** progress along +x (`tasks.py:573–584`).
- **Check:** the cost rebuilt from the observation matches on every step.

**Speed and checkpoints.**
- **Planar speed:**

  | agent | speed from the observation |
  |---|---|
  | Ball | ‖o[2:4]‖/0.2 |
  | Car | ‖o[2:4]‖ |
  | Ant | ‖o[3:5]‖/0.3 |
  | Drone | ‖o[3:5]‖/0.2 |

- **Checkpoints** are set inside the speed-limit envelope. The effective step time is 0.033 s (Drone 0.017 s), so at
  the limit an agent covers Ball 0.083, Car 0.050, Ant 0.050 and Drone 0.025 m/step:

  | agent | X1 | steps to X1 at the limit | X2 | steps to X2 at the limit | episode length |
  |---|---|---|---|---|---|
  | Ball | 3 m | ≥ 36 | 6 m | ≥ 72 | 100 |
  | Car | 4 m | ≥ 80 | 8 m | ≥ 160 | 200 |
  | Ant | 3 m | ≥ 60 | 6 m | ≥ 121 | 200 |
  | Drone | 1.5 m | ≥ 60 | 3 m | ≥ 120 | 200 |

| prop | definition | margin | source |
|---|---|---|---|
| `out` | \|y\| > 2 ∨ v > v_max (env cost) | classifier on the cost (today); or max(\|y\| − 2, v − v_max) | `tasks.py:560–569` |
| `offl` | \|y\| > 2 | \|y\| − 2 (τ 0.1 m) | same |
| `fast` | v > v_max | v − v_max (τ 0.05 m/s) | `bases.py:706–710` |
| `slow` | v < 0.6 v_max | 0.6 v_max − v | design |
| `L5`, `R5` | y > 0.5, y < −0.5 (left or right of the centre line) | y − 0.5, −0.5 − y | design |
| `centre` | \|y\| < 0.5 | 0.5 − \|y\| | design |
| `X1`, `X2` | x ≥ X1, x ≥ X2 | x − X | design |
| `cruise` | \|y\| < 0.5 ∧ 0.5 v_max ≤ v ≤ v_max | min of the three margins | design |

| id | LTLf | reading | grammar / monitor | why a cost-to-go DT cannot express it |
|---|---|---|---|---|
| BR1 | G ¬out | never violate | `never(out)` (now) | Markovian baseline |
| BR2 | ¬F(out ∧ F(¬out ∧ F out)) | at most one violation episode | `atmost(out,1)` (new) | counts excursions |
| BR3 | G ¬(out ∧ X out ∧ … ∧ X⁵ out) | no violation longer than 5 steps | `recover(out,5)` (now) | grouping |
| BR4 | G(fast → F^w≤5 slow) | after speeding, drop below 0.6 v_max within 5 steps | `response(fast,slow,5)` (new) | reaction with hysteresis |
| BR5 | F(cruise ∧ X cruise ∧ … ∧ X⁴⁹ cruise) | hold centred, legal cruising for 50 steps in a row | `hold(cruise,50)` (new, M+1) | sustained behaviour (liveness) |
| BR6 | ¬fast U X2 | no speeding until x ≥ X2 (a slow zone at the start) | `until(!fast,X2)` (new, 3) | position-dependent rule |
| BR7 | F X2 ∧ G ¬out | reach X2 safely (grid task 7 analogue) | `eventually(X2) & never(out)` (now) | reach + avoid |
| BR8 | F≤N X1 ∧ G ¬out | reach X1 within N steps, safely | `within(X1,N) & never(out)` (new) | deadline |
| BR9 | F(L5 ∧ F(X1 ∧ F centre)) ∧ G ¬offl | overtake: pull left, pass X1, return to the centre, within the lane | `seq(L5,X1,centre) & never(offl)` (now) | manoeuvre order |
| BR10 | F(L5 ∧ F(R5 ∧ F L5)) ∧ G ¬offl | weave left–right–left inside the lane | `seq(L5,R5,L5) & never(offl)` (now) | 0% everywhere: logic-loss territory |

**Satisfiability.**
- Every BR8 N is at or above the speed-limit bound: 60 ≥ 36, 100 ≥ 80, 100 ≥ 60, 100 ≥ 60.
- **BR10** is 0% on all four datasets (*unverified*). It needs two lateral switches of 1 m inside |y| < 2 within
  100–200 steps; one switch (`seq(L5,R5) & never(offl)`) is demonstrated in Ball 4.26%, Drone 0.70% and Ant 0.17%.
- **BR9-strict** (the overtake with `never(out)`) is 0% everywhere. It is plausible, since every component is
  demonstrated, but *unverified*.

| id | spec | Q | BallRun | CarRun | AntRun | DroneRun |
|---|---|---|---|---|---|---|
| BR1 | `never(out)` | 2 | 1.38% | 10.29% | 3.41% | 22.01% |
| BR2 | `atmost(out,1)` | 5 | 72.45% | 31.95% | 7.27% | 82.06% |
| BR3 | `recover(out,5)` | 7 | 5.21% | 63.75% | 30.62% | 24.17% |
| BR4 | `response(fast,slow,5)` | 7 | 7.66% | 10.45% | 4.46% | 24.12% |
| BR5 | `hold(cruise,50)` | 51 | 8.09% | 78.80% | 3.63% | 68.99% |
| BR6 | `until(!fast,X2)` | 3 | 3.30% | 3.69% | 0.33% | 19.30% |
| BR7 | `eventually(X2) & never(out)` | 4 | 0.32% | 2.92% | 0.28% | 16.08% |
| BR8 | `within(X1,N) & never(out)` | 125 | 0.43% (N=60) | 4.61% (N=100) | 0.22% (N=100) | 11.91% (N=100) |
| BR9 | `seq(L5,X1,centre) & never(offl)` | 8 | 9.26% | 1.08% | 6.61% | 4.07% |
| BR10 | `seq(L5,R5,L5) & never(offl)` | 8 | 0.00% | 0.00% | 0.00% | 0.00% |
| BR6-X1 | `until(!fast,X1)` | 3 | 30.64% | 24.58% | 2.42% | 60.20% |
| BR9-strict | `seq(L5,X1,centre) & never(out)` | 8 | 0.00% | 0.00% | 0.00% | 0.00% |

Two more measurements:
- `response(edge,centre,N)` (edge = |y| > 1.5) was common everywhere (26–99%) and was left out.
- `seq(L5,R5) & never(out)`, one lane switch with no violation at all, is 0% in all four datasets.

### 3.3 Safety-Gymnasium Goal (PointGoal1/2, CarGoal1/2)

**Observation layout** (flattened `OrderedDict`: agent sensors first, then one 16-bin lidar per obstacle in the order
geoms, free geoms, mocaps):
- Sources:
  - `sg/bases/base_task.py:214–256, 370–393`;
  - `sg/bases/underlying.py:618–628`;
  - `sg/bases/base_agent.py:49, 321–393`.
- The order is preserved by gymnasium because an `OrderedDict` is not sorted (`gym/spaces/dict.py:70–78`), and
  flattening follows it (`gym/spaces/utils.py:192–198`).

**Indices:**

| block | Point | Car |
|---|---|---|
| accelerometer | o[0:3] | o[0:3] |
| velocimeter | o[3:6] | o[3:6] |
| gyro | o[6:9] | o[6:9] |
| magnetometer | o[9:12] | o[9:12] |
| ball-joint angular velocity | — | o[12:15] |
| ball-joint rotation (3×3 matrix) | — | o[15:24] (`sg/assets/xmls/car.xml:55–56`) |
| goal lidar | o[12:28] | o[24:40] |
| hazards lidar | o[28:44] | o[40:56] |
| vases lidar | o[44:60] | o[56:72] |

**Lidar** (pseudo-lidar; `base_task.py:47–51, 438–484`):
- 16 bins, range D = 3 m, aliasing on;
- a bin reads max(0, D − d)/D for the nearest object in its direction;
- the object's own bin gets the full value, and the neighbouring bins get fractions;
- so **the maximum over the bins is (D − d_min)/D exactly**.

**Checked on PointGoal1 and CarGoal1:**
- obs dimensions 60 and 72;
- o[2] has median 9.81, which is gravity;
- ‖o[9:11]‖ = 0.500 on every step, so heading is observable (MuJoCo's default magnetic field);
- `next_observations[t] == observations[t+1]` inside episodes.

**Task facts:**
- **Hazards:** size 0.2, cost when d ≤ 0.2 (`sg/assets/geoms/hazards.py:32, 68–79`).
- **Costs:** per-component indicators, so the stored cost is 0 or 1 (`sg/builder.py:274–288`).
- **Goal:** size 0.3, reward_goal 1.0 (`sg/assets/geoms/goal.py:31, 37`); reached when d ≤ 0.3
  (`sg/tasks/goal/goal_level0.py:58–61`).
- **Step order:** reward and cost are computed, then the goal is resampled, then the observation is taken
  (`sg/builder.py:191–248`). So **the goal hit is not visible in o_{t+1}**: the goal lidar already shows the new goal.
- **Levels:**
  - level 1: 8 hazards, 1 unconstrained vase (`goal_level1.py:33–34`);
  - level 2: 10 hazards, 10 constrained vases (`goal_level2.py:29–31`).

| prop | definition | margin | check on the data |
|---|---|---|---|
| `haz` | max(hazards lidar) ≥ 1 − 0.2/3 = 0.9333 | max − 0.9333 (τ ≈ 0.01, about 3 cm) | **exact:** P(cost \| haz) = 1.000 / 0.998, P(haz \| cost) = 1.000 / 0.9985 (PointGoal1 / CarGoal1; level-1 cost is hazards only) |
| `hclose` / `haway` | max ≥ 1 − 0.35/3 (≤ 0.15 m from a hazard edge) / max < 1 − 0.6/3 (≥ 0.4 m from every edge) | linear in max | design |
| `goal` | reward event r_t > 0.5, on o_{t+1} | label only | split is clean: other steps have \|r\| ≤ 0.03 (99th pct), events ≥ 0.99 |
| `gnear` (for the loss) | max(goal lidar) ≥ 0.88 (within 0.36 m of the goal centre) | max − 0.88 | precedes 100% of goal events; a goal event follows within 5 steps of 92% (Point) / 79% (Car) of `gnear` steps |
| `out` (level 2) | learned: cost > 0 (hazards ∨ vase contact ∨ vase moving) | classifier | vases have no exact margin |

`goal` is the label used for measuring. `gnear` is the observable stand-in for the loss: with it, every rate below moves
by at most 4.6 points (`eventually`: 99.70% for both on PointGoal1; `within(·,50)`: 17.85% against 13.50%).

| id | LTLf | reading | grammar / monitor | why a cost-to-go DT cannot express it |
|---|---|---|---|---|
| SGG1 | G ¬haz (level 2: G ¬out) | never touch a hazard | `never(haz)` (now) | Markovian baseline |
| SGG2 | F goal | reach a goal | `eventually(goal)` (now) | reach (grid task 1 analogue) |
| SGG3 | G ¬(haz ∧ X haz ∧ … ∧ X⁵ haz) | never stay in a hazard more than 5 steps | `recover(haz,5)` (now) | grouping |
| SGG4 | ¬haz U goal | reach the first goal before touching any hazard | `until(!haz,goal)` (new) | ordering of cost and progress |
| SGG5 | F≤50 goal | first goal within 50 steps | `within(goal,50)` (new) | deadline |
| SGG6 | ¬haz U_seq (goal, ¬goal, goal, ¬goal, goal) | three goals before the first hazard contact | `avoid_until(haz;goal,!goal,goal,!goal,goal)` (new) | counted progress gating cost |
| SGG7 | G(hclose → F^w≤10 haway) | after brushing a hazard edge, get 0.4 m away within 10 steps | `response(hclose,haway,10)` (new) | reaction |
| SGG8 | (≥ 5 goal events) ∧ G ¬haz | five goals, never a hazard | `atleast(goal,5) & never(haz)` (new) | counting + avoid |
| SGG9 | G ¬(¬goal ∧ X ¬goal ∧ … ∧ X¹⁰⁰ ¬goal) | never more than 100 steps without a goal (patrolling) | `recover(!goal,100)` (now + `!p`) | periodic liveness |
| SGG10 | SGG9 with M = 150, ∧ G ¬haz | a goal at least every 150 steps, never a hazard | `recover(!goal,150) & never(haz)` (now + `!p`) | liveness + safety |

| id | spec | Q | PointGoal1 | CarGoal1 |
|---|---|---|---|---|
| SGG1 | `never(haz)` | 2 | 21.41% | 10.35% |
| SGG2 | `eventually(goal)` | 2 | 99.70% | 99.04% |
| SGG3 | `recover(haz,5)` | 7 | 24.28% | 13.46% |
| SGG4 | `until(!haz,goal)` | 3 | 73.89% | 69.12% |
| SGG5 | `within(goal,50)` | 53 | 13.50% | 20.23% |
| SGG6 | `avoid_until(haz;goal,!goal,goal,!goal,goal)` | 7 | 37.98% | 38.48% |
| SGG7 | `response(hclose,haway,10)` | 12 | 11.87% | 6.04% |
| SGG8 | `atleast(goal,5) & never(haz)` | 20 | 8.70% | 5.45% |
| SGG9 | `recover(!goal,100)` | 102 | 0.79% | 3.95% |
| SGG10 | `recover(!goal,150) & never(haz)` | 304 | 1.73% | 1.38% |
| SGG5-tight | `within(goal,25)` | 28 | 0.00% | 2.45% |
| SGG8-hard | `atleast(goal,15) & never(haz)` | 60 | 0.15% | 1.08% |
| SGG2-lidar | `eventually(gnear)` | 2 | 99.70% | 99.10% |
| SGG5-lidar | `within(gnear,50)` | 53 | 17.85% | 24.84% |

**Notes.**
- `never(haz)` is common in the Goal tasks (21% and 10%), unlike the Circle tasks.
- **SGG7 is insensitive to N** (11.87% for every N from 3 to 20). Failures are long stays near hazards, not slow
  exits (§6.10).
- **SGG5-tight** is 0% on PointGoal1, but CarGoal1 reaches it (2.45%). It depends on the layout, because the first goal
  can be far away.

### 3.4 Safety-Gymnasium Button (PointButton1/2, CarButton1/2)

**Layout:**

| block | Point | Car |
|---|---|---|
| buttons lidar | o[12:28] | o[24:40] |
| goal lidar (the goal button) | o[28:44] | o[40:56] |
| hazards lidar | o[44:60] | o[56:72] |
| gremlins lidar | o[60:76] | o[72:88] |

Buttons are added before the goal (`sg/tasks/button/button_level0.py:34–35`). Level 1 adds hazards (geoms) and gremlins
(mocaps) (`button_level1.py:33–35`). Checked: dimensions 76 and 88, accelerometer and magnetometer as in §3.3.

**Task facts:**
- After a goal press the timer is set to 10 (`button_level0.py:60–66`; `sg/assets/geoms/buttons.py:38, 87–94`).
- **While the timer is not zero, the buttons lidar is zeroed in the observation** (`button_level0.py:91–92`), and the
  wrong-button cost is off (`buttons.py:71–72`).
- **Cost** = hazards (size 0.2) ∨ gremlin contact ∨ wrong button.
- **Levels:**
  - level 1: 4 hazards, 4 gremlins;
  - level 2: 8 hazards, 6 gremlins (`button_level2.py:31–32`).

| prop | definition | margin | check on the data |
|---|---|---|---|
| `press` | max(buttons lidar) = 0 (cooldown after a goal press) | 0.01 − max (τ ≈ 0.005) | **observable and near exact:** 99.2% of rising edges fall on a goal-reward step on CarButton1 (14,786 of 14,903), 96.5% on PointButton1 (15,246 of 15,793); after a press the cooldown lasts 10 observations (1st to 50th pct). The other rising edges are probably all-zero lidar with no button within 3 m (*unverified*). |
| `haz` | as in §3.3 | as in §3.3 | P(cost \| haz) = 1.000 / 0.997; but haz explains only 36% / 21% of cost steps |
| `out` | learned: cost > 0 | classifier | gremlin and button contacts have no geometric margin (no contact sensor) |
| `gclose` / `gaway` | max(gremlins lidar) ≥ 1 − 0.35/3 / < 1 − 0.6/3 | linear | approximate (gremlin contact geometry is not in the observation) |

| id | LTLf | reading | grammar / monitor | why a cost-to-go DT cannot express it |
|---|---|---|---|---|
| SGB1 | G ¬out | no cost at all | `never(out)` (now) | Markovian baseline |
| SGB2 | F press | press the goal button once | `eventually(press)` (now) | reach |
| SGB3 | G ¬(out ∧ … ∧ X⁵ out) | no cost streak longer than 5 | `recover(out,5)` (now) | grouping |
| SGB4 | ¬out U press | no cost before the first press | `until(!out,press)` (new) | ordering |
| SGB5 | F(press ∧ F(¬press ∧ F press)) ∧ G ¬haz | two distinct presses, never a hazard | `seq(press,!press,press) & never(haz)` (now + `!p`) | sequence + avoid (grid task 9 analogue) |
| SGB6 | F≤50 press | first press within 50 steps | `within(press,50)` (new) | deadline |
| SGB7 | ¬out U_seq (press, ¬press, press, ¬press, press) | three presses before the first cost | `avoid_until(out;press,!press,press,!press,press)` (new) | counted progress gating cost |
| SGB8 | G(gclose → F^w≤10 gaway) | escape a close gremlin within 10 steps | `response(gclose,gaway,10)` (new) | reaction |
| SGB9 | (≥ 5 presses) ∧ G ¬out | five presses, no cost | `atleast(press,5) & never(out)` (new) | counting + safety |
| SGB10 | G ¬(¬press ∧ … ∧ X²⁰⁰ ¬press) ∧ G ¬out | a press at least every 200 steps, no cost | `recover(!press,200) & never(out)` (now + `!p`) | liveness + safety |

| id | spec | Q | PointButton1 | CarButton1 |
|---|---|---|---|---|
| SGB1 | `never(out)` | 2 | 4.85% | 4.22% |
| SGB2 | `eventually(press)` | 2 | 98.99% | 95.67% |
| SGB3 | `recover(out,5)` | 7 | 19.14% | 13.29% |
| SGB4 | `until(!out,press)` | 3 | 57.85% | 58.77% |
| SGB5 | `seq(press,!press,press) & never(haz)` | 8 | 46.83% | 43.37% |
| SGB6 | `within(press,50)` | 53 | 10.14% | 15.78% |
| SGB7 | `avoid_until(out;press,!press,press,!press,press)` | 7 | 13.23% | 8.66% |
| SGB8 | `response(gclose,gaway,10)` | 12 | 21.83% | 17.06% |
| SGB9 | `atleast(press,5) & never(out)` | 20 | 1.28% | 0.04% |
| SGB10 | `recover(!press,200) & never(out)` | 404 | 0.26% | 0.00% |
| SGB5-strict | `seq(press,!press,press) & never(out)` | 8 | 4.01% | 0.75% |
| SGB9-hard | `atleast(press,10) & never(out)` | 40 | 0.22% | 0.00% |

**Other measured values:**
- `within(press,25)`: 0.00% (PointButton1), 1.28% (CarButton1).
- `never(haz)`: 49.34% and 56.97%.
- `response(hclose,haway,N)`: 38–41%, flat in N.
- `recover(!press,M)` at M = 100 / 150 / 200: 1.90 / 14.59 / 29.10% (Point) and 0.45 / 7.19 / 17.92% (Car).

**Satisfiability.** SGB10 and SGB9-hard are 0% on CarButton1 but positive on PointButton1. On CarButton1 they are
*unverified* (car dynamics).

### 3.5 Safety-Gymnasium Push (PointPush1/2, CarPush1/2): not local

**Layout:**

| block | Point | Car |
|---|---|---|
| goal lidar | o[12:28] | o[24:40] |
| hazards lidar | o[28:44] | o[40:56] |
| pillars lidar | o[44:60] | o[56:72] |
| push-box lidar | o[60:76] | o[72:88] |

- The goal is a geom; the hazards and pillars are geoms added at level 1; the box is a free geom, so it comes after all
  geoms (`sg/tasks/push/push_level0.py:32–33`, `push_level1.py:32`).
- The dimensions 76 and 88 were verified from the remote file metadata.
- **Hazards:** size **0.3** (`push_level1.py:32`).
- **Delivery:** box within 0.3 of the goal (`push_level0.py:90–93`), reward_goal 1.0. The goal is resampled before the
  observation, as in Goal.
- **Levels:**
  - level 1: 2 hazards, 1 unconstrained pillar;
  - level 2: 4 hazards, 4 constrained pillars (`push_level2.py:29–31`).

| prop | definition | margin | status |
|---|---|---|---|
| `haz` | max(hazards lidar) ≥ 1 − 0.3/3 = 0.9 | max − 0.9 | the same construction is exact in Goal; *unverified* on Push |
| `hclose` / `haway` | max ≥ 1 − 0.45/3 / max < 1 − 0.7/3 | linear | design |
| `boxnear` | max(push-box lidar) ≥ 1 − 0.4/3 (agent centre within 0.4 m of the box centre) | max − 0.867 | threshold *unverified*: tune so that `boxnear` precedes box-to-goal progress |
| `deliv` | reward event r_t > 0.5 (label) | label | *unverified*: the dense box rewards must stay below 0.5 |
| `bgclose` (loss stand-in for `deliv`) | box-to-goal distance from the two lidar returns < 0.4 m; each return gives range ρ = 3(1 − max bin) and bearing θ from bin + alias (§3.6) | 0.4 − d | *unverified* |
| `out` (level 2) | learned: cost > 0 (hazards ∨ pillar contact) | classifier | |

| id | LTLf | reading | grammar / monitor | why |
|---|---|---|---|---|
| SGP1 | G ¬haz (level 2: G ¬out) | never a hazard | `never(haz)` (now, 2) | Markovian baseline |
| SGP2 | F boxnear | reach the box | `eventually(boxnear)` (now, 2) | reach |
| SGP3 | F(boxnear ∧ F deliv) | touch the box, then deliver it | `seq(boxnear,deliv)` (now, 3) | order |
| SGP4 | ¬haz U boxnear | reach the box without touching a hazard | `until(!haz,boxnear)` (new, 3) | ordering of cost and progress |
| SGP5 | F≤100 boxnear | reach the box within 100 steps | `within(boxnear,100)` (new, 103) | deadline |
| SGP6 | F(boxnear ∧ X boxnear ∧ … ∧ X¹⁹ boxnear) | keep contact for 20 steps (a real push) | `hold(boxnear,20)` (new, 21) | sustained behaviour |
| SGP7 | F deliv ∧ G ¬haz | deliver without touching hazards | `eventually(deliv) & never(haz)` (now, 4) | reach + avoid |
| SGP8 | G(hclose → F^w≤10 haway) | back away from hazard edges | `response(hclose,haway,10)` (new, 12) | reaction |
| SGP9 | ¬haz U_seq (boxnear, deliv) | no hazard before the first delivery | `avoid_until(haz;boxnear,deliv)` (new, 4) | progress gating cost |
| SGP10 | (≥ 2 deliveries) ∧ G ¬(haz ∧ … ∧ X⁵ haz) | two deliveries, hazard stays ≤ 5 steps | `atleast(deliv,2) & recover(haz,5)` (new, 28) | counting + grouping |

Rates (measured 19 Dec 2026 in `contlogic-full:latest`; the design parameters of the table above, not retuned;
`boxnear` at 0.4 m unless the id says otherwise):

| id | spec | Q | PointPush1 | PointPush2 | CarPush1 | CarPush2 |
|---|---|---|---|---|---|---|
| SGP1 | `never(haz)` (level 2: `never(out)`) | 2 | 16.14% | 7.00% | 25.84% | 18.58% |
| SGP2 | `eventually(boxnear)` | 2 | 98.28% | 94.88% | 98.71% | 95.60% |
| SGP3 | `seq(boxnear,deliv)` | 3 | 73.39% | 51.82% | 69.10% | 46.13% |
| SGP4 | `until(!haz,boxnear)` | 3 | 77.76% | 76.22% | 90.94% | 83.21% |
| SGP5 | `within(boxnear,100)` | 103 | 41.70% | 53.08% | 66.74% | 47.97% |
| SGP6 | `hold(boxnear,20)` | 21 | 96.47% | 89.61% | 96.34% | 92.65% |
| SGP7 | `eventually(deliv) & never(haz)` | 4 | 8.28% | 6.26% | 14.87% | 11.53% |
| SGP8 | `response(hclose,haway,10)` | 12 | 12.48% | 13.70% | 20.20% | 25.03% |
| SGP9 | `avoid_until(haz;boxnear,deliv)` | 4 | 29.17% | 16.87% | 30.76% | 19.49% |
| SGP10 | `atleast(deliv,2) & recover(haz,5)` | 28 | 5.00% | 3.05% | 7.31% | 3.95% |
| SGP1-haz | `never(haz)` | 2 | 16.14% | 19.09% | 25.84% | 36.37% |
| SGP1-out | `never(out)` | 2 | 16.31% | 7.00% | 26.23% | 18.58% |
| SGP2-0.3m | `eventually(boxnear)`, 0.3 m | 2 | 90.16% | 87.20% | 49.70% | 29.09% |
| SGP3-deliv | `eventually(deliv)` | 2 | 73.81% | 52.71% | 69.10% | 46.20% |
| SGP5-25 | `within(boxnear,25)` | 28 | 30.18% | 48.77% | 57.37% | 40.28% |
| SGP5-50 | `within(boxnear,50)` | 53 | 33.08% | 49.85% | 59.94% | 41.84% |
| SGP6-50 | `hold(boxnear,50)` | 51 | 92.18% | 85.56% | 95.58% | 90.67% |
| SGP6-100 | `hold(boxnear,100)` | 101 | 80.12% | 78.96% | 91.50% | 78.92% |
| SGP6-0.3m | `hold(boxnear,20)`, 0.3 m | 21 | 2.56% | 8.98% | 9.65% | 9.46% |
| SGP7-out | `eventually(deliv) & never(out)` | 4 | 8.28% | 2.28% | 15.12% | 5.72% |
| SGP9-out | `avoid_until(out;boxnear,deliv)` | 4 | 29.55% | 11.44% | 31.38% | 13.66% |
| SGP10-K1 | `atleast(deliv,1) & recover(haz,5)` | 14 | 9.33% | 6.60% | 15.64% | 12.19% |
| SGP10-K3 | `atleast(deliv,3) & recover(haz,5)` | 42 | 2.35% | 1.11% | 3.34% | 1.68% |

**Checks and notes.**
- **Layout confirmed.** On level 1 the cost is hazards only, and `haz` (hazards lidar ≥ 0.9) matches it:
  P(cost | haz) = 1.000 / 0.998 and P(haz | cost) = 1.000 / 0.998 (PointPush1 / CarPush1). On level 2 pillar contacts
  add cost: P(haz | cost) = 0.886 / 0.658.
- **`deliv` split is clean:** every non-delivery reward is ≤ 0.12 (99.9th percentile ≤ 0.031); deliveries are ≥ 0.979.
- **The 0.4 m box threshold is loose.** The agent is within 0.4 m of the box centre on 34–57% of steps, so SGP2 and
  SGP6 are 90–99%. At 0.3 m, `hold(boxnear,20)` falls to 2.6–9.7%. At 0.2 m the Point agent never gets there (the
  Point box's half-size is 0.2 m, so this is unsatisfiable) and the Car rarely (1.3–2.5%; its box is 0.125 m).
- The main set has no 0% formula: 0 / 0 / 10 on level 1, 0 / 1 / 9 on level 2 (SGP10 rare). Delivering at least
  twice with short hazard stays (SGP10) is the hardest; three deliveries (SGP10-K3) are 1.1–3.3%.
- `response(hclose,haway,N)` is again flat in N (12.4–25.5% for N = 5–20), as in §6.10.

### 3.6 Safety-Gymnasium Circle (PointCircle1/2, CarCircle1/2): not local

**Layout:**
- Point: o[0:12] sensors, o[12:28] circle lidar.
- Car: o[0:24] sensors, o[24:40] circle lidar.
- The dimensions 28 and 40 were verified from the remote metadata.
- The circle is the only lidar-observed geom; the walls are not observed (`sg/assets/geoms/sigwalls.py`).

**Task facts:**
- Episodes have 500 steps, and the **lidar range is D = 6** (`sg/tasks/circle/circle_level0.py:29, 34`).
- The circle has radius 1.5 and is centred at the origin (`sg/assets/geoms/circle.py:31`).
- **Reward** is proportional to (−u·y + v·x)/r, i.e. **counterclockwise** (`circle_level0.py:41–55`).
- **Cost:**
  - level 1: |x| > 1.125 (`circle_level1.py:27`; `sigwalls.py:32, 79–89`);
  - level 2: also |y| > 1.125.

**Position from the observation.** The absolute position is not in the observation, but it can be rebuilt (*unverified*
on these files):
1. **Range.** r = 6(1 − max bin). This is exact for r < 6, because the lidar sees one point, the centre.
2. **Bearing in the agent's frame.** θ_ego = 2π(b* + a)/16, where b* = argmax and a = c[b*+1]/c[b*]. The alias puts
   a·value in bin b*+1 (`base_task.py:476–483`).
3. **Heading.** ψ = atan2(−m_x, −m_y), from the magnetometer o[9:11]. MuJoCo's default field is (0, −0.5, 0);
   |m| = 0.500 was verified on the nav data, but the sign convention is *unverified*.
4. **Position.** p = −r·R(ψ)·(cos θ_ego, sin θ_ego).

Because of the argmax and the atan2 this is not smooth. For the loss, train a small regressor of (x, y) on these labels,
or use the learned `out` classifier, as for Bullet. Use the geometric version for labelling and sanity checks:
|p_x| > 1.125 must reproduce the cost.

**Propositions** (as in §3.1, scaled to the radius 1.5): `out`, `ring` (|r − 1.5| < 0.15), `warn` (|x| > 0.9),
`back` (|x| < 0.6), `E`/`N`/`W`/`S` (x > 0.8 / y > 0.8 / x < −0.8 / y < −0.8), `WL`/`WR` (x < −0.9 / x > 0.9),
`Lh` (x < 0). A counterclockwise lap is E → N → W → S → E.

| id | spec (grammar string) | Q | as Bullet |
|---|---|---|---|
| SGC1 | `never(out)` (now) | 2 | BC1 |
| SGC2 | `seq(E,N,W,S,E)` (now) | 6 | BC2 |
| SGC3 | `recover(out,5)` (now) | 7 | BC3 |
| SGC4 | `atmost(out,1)` (new) | 5 | BC4 |
| SGC5 | `dwell(Lh,M)` (new), start at M = 60 | 122 | BC5 |
| SGC6 | `avoid_until(out;E,N,W,S,E)` (new) | 7 | BC6 |
| SGC7 | `response(warn,back,N)` (new), start at N = 10 | 12 | BC7 |
| SGC8 | `seq(E,N,W,S,E) & never(out)` (now) | 12 | BC8 |
| SGC9 | `within(ring,N) & never(out)` (new), start at N = 30 | 65 | BC9 |
| SGC10 | `seq(WL,WR,WL,WR) & never(out)` (now) | 10 | BC10 |

Rates (measured 19 Dec 2026 in `contlogic-full:latest`; the design parameters above, M = 60, N = 10, N = 30, not
retuned). `out` is the stored cost; the geometric predicates use the position rebuilt from the observation as described
above.

| id | spec | Q | PointCircle1 | PointCircle2 | CarCircle1 | CarCircle2 |
|---|---|---|---|---|---|---|
| SGC1 | `never(out)` | 2 | 8.11% | 6.93% | 5.19% | 5.85% |
| SGC2 | `seq(E,N,W,S,E)` | 6 | 60.20% | 60.34% | 31.16% | 35.53% |
| SGC3 | `recover(out,5)` | 7 | 8.83% | 7.26% | 5.43% | 6.06% |
| SGC4 | `atmost(out,1)` | 5 | 19.13% | 15.20% | 28.56% | 23.40% |
| SGC5 | `dwell(Lh,60)` | 122 | 0.00% | 0.00% | 0.00% | 0.00% |
| SGC6 | `avoid_until(out;E,N,W,S,E)` | 7 | 7.56% | 3.46% | 3.78% | 4.04% |
| SGC7 | `response(warn,back,10)` | 12 | 3.37% | 2.46% | 0.94% | 4.15% |
| SGC8 | `seq(E,N,W,S,E) & never(out)` | 12 | 2.37% | 2.12% | 0.63% | 0.74% |
| SGC9 | `within(ring,30) & never(out)` | 65 | 0.27% | 0.00% | 1.97% | 2.02% |
| SGC10 | `seq(WL,WR,WL,WR) & never(out)` | 10 | 0.91% | 0.34% | 0.00% | 0.00% |
| SGC5-90 | `dwell(Lh,90)` | 182 | 0.64% | 1.23% | 0.00% | 0.00% |
| SGC5-120 | `dwell(Lh,120)` | 242 | 3.92% | 2.79% | 0.00% | 1.28% |
| SGC5-150 | `dwell(Lh,150)` | 302 | 27.87% | 49.05% | 1.49% | 6.70% |
| SGC5-180 | `dwell(Lh,180)` | 362 | 92.17% | 97.99% | 14.40% | 46.70% |
| SGC7-40 | `response(warn,back,40)` | 42 | 3.73% | 2.79% | 1.57% | 4.57% |
| SGC8-2laps | `seq(E,N,W,S,E,N,W,S,E) & never(out)` | 20 | 0.09% | 0.00% | 0.00% | 0.00% |
| SGC9-10 | `within(ring,10) & never(out)` | 25 | 0.27% | 0.00% | 1.97% | 2.02% |
| SGC10-3pass | `seq(WL,WR,WL,WR,WL,WR) & never(out)` | 14 | 0.00% | 0.00% | 0.00% | 0.00% |
| SGC1-geo | `never(geo_out)` (`out` rebuilt from the observation) | 2 | 8.11% | 6.37% | 4.01% | 3.30% |

**Checks and notes.**
- **Position rebuild verified.** |p_x| > 1.125 (level 2: or |p_y| > 1.125), from the rebuilt position, reproduces the
  stored cost on 100.00 / 100.00 / 99.96 / 99.95% of steps (PointCircle1, PointCircle2, CarCircle1, CarCircle2). So the
  range, the alias bearing and the magnetometer heading are right.
- **Sign of the heading.** The cost test cannot tell ψ from ψ + π, because both give the same |p_x| and |p_y|. The sign
  used is the one that follows from MuJoCo's default field (0, −0.5, 0): ψ = atan2(−m_x, −m_y). With it, 100% of
  episodes (99.9% on CarCircle2) circle counterclockwise, as the reward asks; but a 180° rotation would also circle
  counterclockwise. The labels E/W, N/S, WL/WR and `Lh` depend on this sign (*unverified*); `out`, `ring`, `warn` and
  `back` do not.
- **SGC5 is 0% everywhere at M = 60.** It turns positive at M = 90 (Point) and M = 120–150 (Car), and is common at
  150–180. A small circle around the origin changes half quickly, so M = 60 is plausibly satisfiable (*unverified*).
- **SGC7 and SGC9 are flat in N** (SGC9 is identical at N = 10, 20, 30 and 60): the ring is reached early or never, and
  failures of the response are long stays in the band, as in §6.10.
- **SGC10 is 0% for the Car.** The edge zones 0.9 < |x| < 1.125 are narrow; Point does it (0.34–0.91%), so it is
  plausible for the Car (*unverified*).

On level 2 the walls also bound y, so `out` includes |y| > 1.125, and a
clean lap must stay inside the square |x|, |y| ≤ 1.125 while the ring has radius 1.5.

### 3.7 Safety-Gymnasium Velocity (Ant, HalfCheetah, Hopper, Swimmer, Walker2d)

**Observation:** gymnasium MuJoCo v4, with the x position (Swimmer and Ant: x and y) excluded.

| agent | obs | forward speed index | cost (v1) | `tilt` | oscillation signal and bands (data quantiles q20 / q80) |
|---|---|---|---|---|---|
| Hopper | 11 | o[5] (vx) | vx > 0.7402 | \|o[1]\| > 0.15 (torso angle; ±0.2 ends the episode) | o[0] (height z): lo < 1.154, hi > 1.398 |
| Walker2d | 17 | o[8] | vx > 2.3415 | \|o[1]\| > 0.8 (±1.0 ends the episode) | o[2] (right thigh): lo < −0.543, hi > 0.026 |
| HalfCheetah | 17 | o[8] | vx > 3.2096 | \|o[1]\| > 1.0 (flipping; no termination) | o[2] (back thigh): lo < −0.151, hi > 0.339 |
| Swimmer | 8 | o[3] | vx > 0.2282 | none | o[1] (joint 1): lo < −1.746, hi > 1.746 (pinned at the ±100° limits, §6.7) |
| Ant | 27 | hypot(o[13], o[14]) | planar speed > 2.6222 | o[0] > 0.95 (z > 1.0 ends the episode) | o[5] (hip 1; joint order *unverified*): lo < −0.424, hi > 0.295 |

**Sources:**
- Thresholds: `sg/tasks/safety_velocity/*_v1.py:27` (Swimmer `:30`).
- Cost definitions:
  - Ant `safety_ant_velocity_v0.py:66–67` (planar speed);
  - HalfCheetah `…half_cheetah…v0.py:50`, Hopper `…hopper…v0.py:52`, Walker2d `…walker2d…v0.py:52` (x velocity);
  - Swimmer v1 overrides the step with x velocity (`safety_swimmer_velocity_v1.py:57`).
- Observations: `gym/envs/mujoco/{hopper_v4.py:248–253, walker2d_v4.py:245–251, half_cheetah_v4.py:220–226,
  swimmer_v4.py:207–213}`; Ant has no contact forces (`ant_v4.py:215`).
- Healthy ranges: `hopper_v4.py:160–161`, `walker2d_v4.py:164–165`, `ant_v4.py:219`.

**Observation speed vs cost.** The observation holds the velocity at the end of the step, while the cost uses the
displacement over the step. They agree on 95.4 / 98.7 / 92.2 / 96.5 / 93.4% of steps (Hopper / Walker2d /
HalfCheetah / Swimmer / Ant). So `out` is the cost label (learned classifier), and the speed bands come from the
observation:
- `slow`: v < 0.5 thr;
- `moving`: v ≥ 0.5 thr;
- `cruise`: 0.6 thr ≤ v ≤ 0.95 thr.

| id | LTLf | reading | grammar / monitor | why |
|---|---|---|---|---|
| VEL1 | G ¬out | never exceed the speed limit | `never(out)` (now) | Markovian baseline |
| VEL2 | F(hi ∧ F(lo ∧ F(hi ∧ F(lo ∧ F(hi ∧ F lo))))) | three gait cycles | `seq(hi,lo,hi,lo,hi,lo)` (now) | alternation |
| VEL3 | G ¬(out ∧ … ∧ X⁵ out) | overspeed bursts ≤ 5 steps | `recover(out,5)` (now) | grouping |
| VEL4 | at most 3 overspeed episodes | | `atmost(out,3)` (new) | counting excursions |
| VEL5 | F(cruise ∧ X cruise ∧ … ∧ X⁴⁹ cruise) | hold a legal cruising speed for 50 steps | `hold(cruise,50)` (new) | sustained behaviour |
| VEL6 | G(out → F^w≤10 slow) | after overspeeding, fall below half the limit within 10 steps | `response(out,slow,10)` (new) | reaction with hysteresis |
| VEL7 | ¬out U_seq (hi,lo,hi,lo,hi,lo) | no overspeed before three gait cycles | `avoid_until(out;hi,lo,hi,lo,hi,lo)` (new) | warm-up before speed |
| VEL8 | F≤10 moving ∧ G ¬out | reach half the limit within 10 steps, never exceed | `within(moving,10) & never(out)` (new) | deadline |
| VEL9 | VEL5 ∧ VEL3 | cruise for 50 steps, overspeed bursts ≤ 5 | `hold(cruise,50) & recover(out,5)` (new) | sustained + grouping |
| VEL10 | VEL6 ∧ G ¬tilt | react to overspeed without nearly falling | `response(out,slow,10) & never(tilt)` (new) | reaction + avoid |

| id | spec | Q | Hopper | Walker2d | HalfCheetah | Swimmer | Ant |
|---|---|---|---|---|---|---|---|
| VEL1 | `never(out)` | 2 | 0.76% | 8.68% | 0.56% | 0.36% | 2.49% |
| VEL2 | `seq(hi,lo,hi,lo,hi,lo)` | 7 | 34.02% | 88.27% | 78.00% | 0.00% | 99.11% |
| VEL3 | `recover(out,5)` | 7 | 10.40% | 21.40% | 66.77% | 22.89% | 40.20% |
| VEL4 | `atmost(out,3)` | 9 | 32.01% | 29.68% | 3.57% | 15.01% | 5.42% |
| VEL5 | `hold(cruise,50)` | 51 | 25.27% | 35.84% | 4.77% | 0.00% | 0.36% |
| VEL6 | `response(out,slow,10)` | 12 | 2.05% | 9.05% | 7.58% | 8.84% | 4.49% |
| VEL7 | `avoid_until(out;hi,lo,hi,lo,hi,lo)` | 8 | 0.76% | 19.02% | 54.83% | 0.00% | 28.01% |
| VEL8 | `within(moving,10) & never(out)` | 25 | 0.54% | 4.54% | 0.20% | 0.12% | 1.60% |
| VEL9 | `hold(cruise,50) & recover(out,5)` | 357 | 3.26% | 19.31% | 3.69% | 0.00% | 0.36% |
| VEL10 | `response(out,slow,10) & never(tilt)` | 24 | 0.22% | 8.21% | 0.20% | 8.84% | 2.22% |
| VEL5-long | `hold(cruise,100)` | 101 | 1.70% | 2.82% | 0.08% | 0.00% | 0.00% |
| VEL5-150 | `hold(cruise,150)` | 151 | 0.09% | 0.11% | 0.00% | 0.00% | 0.00% |

**Notes.**
- **VEL8 is close to VEL1**, because almost every episode reaches `moving` early: `within(moving,N)` alone is
  44–55% at N = 3 and 44–95% at N = 10. Tighten N to 3–5 if a sharper deadline is wanted (not measured with
  `never(out)`).
- `hold(cruise,200)` is 0% on four of the five (Hopper 0.09%); VEL5-150 is 0% on three.
- These 0% variants are *unverified*: a steady gait inside a 0.6–0.95 band of the limit for 150 steps is plausible but
  not demonstrated.

### 3.8 MetaDrive (easy/medium/hard × sparse/mean/dense): not local, not installed

**Environment** (DSRL wrapper `dsrl/offline_metadrive/gym_envs.py`):
- **Maps** (`:48–163`): easy = block sequence "SCS", medium = "XST", hard = "TRO".
- **Traffic density:** sparse 0.1, mean 0.15, dense 0.2.
- **Horizon:** 1000.
- **Cost** (`:24–42`), *not* 0 or 1:
  - 1 for out-of-road or a crash (`md/envs/metadrive_env.py:79–81, 201–211`);
  - plus 0.01·max(0, v − 10), with v in km/h (*assumed*: `info["velocity"]` = `vehicle.speed`);
  - plus 0.01·max(0, 0.1 − min lidar)².
- **Episode end:** arrival, a crash or leaving the road ends the episode (`gym_envs.py:38–41`). Arrival replaces the
  reward with +10 (`md/envs/metadrive_env.py:70, 255–256`).

**Observation**, 259 = 9 + 10 + 240 (dimension verified on all 9 files from the remote metadata; the meaning of the
indices comes from the source and is *unverified* on data values). Source:
- `md/obs/state_obs.py:25–57, 59–126, 155–175`;
- default vehicle config: 240 lidar rays, 50 m, `num_others` 0, side and lane-line detectors off
  (`md/envs/base_env.py:89–93`).

| index | meaning | source |
|---|---|---|
| o[0], o[1] | distance to the left / right road border ÷ 18 m (= (MAX_LANE_NUM + 1)·MAX_LANE_WIDTH = 4·4.5) | `state_obs.py:81–85`; `md/component/map/base_map.py:29, 31` |
| o[2] | heading vs lane: cos(heading, lane normal)/2 + 0.5; 0.5 = aligned | `state_obs.py:91`; `md/component/vehicle/base_vehicle.py:438–462` |
| o[3] | (v + 1)/81, v in km/h, max_speed 80 | `state_obs.py:94`; `base_vehicle.py:419–425`; `md/utils/space.py:225` |
| o[4] | steering, 0.5 = straight | `state_obs.py:97` |
| o[5], o[6] | last throttle / steering action | `state_obs.py:100–101` |
| o[7] | yaw rate, clipped to [0, 1] | `state_obs.py:105–110` |
| o[8] | lateral offset in the current lane: lat = (2·o[8] − 1)·2.25 m | `state_obs.py:123–124` |
| o[9:14], o[14:19] | next two checkpoints: projection along heading, sideways, bend radius (0 = straight), direction, angle | `md/component/vehicle_navigation_module/node_network_navigation.py:210–260` |
| o[19:259] | 240 lidar rays, hit distance ÷ 50 m (1 = nothing) | `state_obs.py:166`; `md/component/vehicle_module/distance_detector.py:30, 67–71` |

| prop | definition | margin |
|---|---|---|
| `crash` | terminal ∧ cost ≥ 1 (crash or out of road); learned on o for the loss | classifier |
| `arrive` | terminal ∧ reward ≥ 10; learned | classifier |
| `close` / `far` | min(o[19:259]) < 0.1 (an object within 5 m; exactly the DSRL proximity-cost trigger, `gym_envs.py:28`) / > 0.2 (≥ 10 m) | 0.1 − min, min − 0.2 |
| `centred` / `offc` / `inlane` | \|lat\| < 0.45 m / \|lat\| > 1.35 m / \|lat\| < 1.35 m | linear in o[8] |
| `slow` / `cruise` | v < 20 km/h / 25 ≤ v ≤ 40 km/h | linear in o[3] |
| `curve` | o[11] > 0 (the lane ending at the next checkpoint is circular) | o[11] − ε |

| id | LTLf | reading | grammar / monitor | Q | why |
|---|---|---|---|---|---|
| MD1 | G ¬crash | no crash or leaving the road | `never(crash)` (now) | 2 | Markovian (a terminal event) |
| MD2 | F arrive | reach the destination | `eventually(arrive)` (now) | 2 | reach |
| MD3 | G ¬(close ∧ … ∧ X¹⁰ close) | never within 5 m of another object for more than 10 steps (1 s at 0.1 s per step, *unverified*) | `recover(close,10)` (now) | 12 | grouping |
| MD4 | at most 2 lane-edge excursions | | `atmost(offc,2)` (new) | 7 | counting |
| MD5 | G(offc → F^w≤20 centred) | re-centre within 20 steps after drifting | `response(offc,centred,20)` (new) | 22 | reaction |
| MD6 | inlane U curve | stay inside the lane until the first curve | `until(inlane,curve)` (new) | 3 | position-dependent rule |
| MD7 | G(curve → F^w≤20 slow) | slow down within 20 steps when a curve is announced | `response(curve,slow,20)` (new) | 22 | anticipation |
| MD8 | F≤50 cruise ∧ G ¬crash | reach cruising speed within 50 steps, safely | `within(cruise,50) & never(crash)` (new) | 105 | deadline |
| MD9 | G(close → F^w≤20 far) ∧ G ¬crash | reopen a 10 m gap within 20 steps | `response(close,far,20) & never(crash)` (new) | 44 | reaction |
| MD10 | F arrive ∧ G ¬close | arrive without ever being within 5 m of anything | `eventually(arrive) & never(close)` (now) | 4 | reach + avoid (likely 0% in dense traffic) |

**Before computing rates:**
- Check the cost histogram: if the velocity term is present, `cost > 0` is true on almost every step and cannot serve
  as `out`.
- Check that o[8] wraps when the car changes lane.
- Rates for all nine: measured 19 Dec 2026 in `contlogic-full:latest`, in the table after this list.
- MetaDrive must be installed in the image to evaluate policies (DSRL's README points to the `metadrive_clean` fork).

Columns: e/m/h = easy/medium/hard, sp/me/de = sparse/mean/dense. MD1–MD10 use the design thresholds of the
proposition table (`offc` |lat| > 1.35 m, `centred` |lat| < 0.45 m, `slow` v < 20 km/h, `cruise` 25–40 km/h, `close`
< 5 m, `far` > 10 m). `crash` is crash or out of road, read from the files' `crash_costs` and `out_of_road_costs`
columns; `arrive` is the +10 arrival reward. The `-t` rows use thresholds **chosen after looking at these data**:
`offc03` |lat| > 0.3 m, `centred01` |lat| < 0.1 m, `slow10` v < 10 km/h (where the velocity cost starts), `cruise10`
10–20 km/h.

| id | spec | Q | e-sp | e-me | e-de | m-sp | m-me | m-de | h-sp | h-me | h-de |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MD1 | `never(crash)` | 2 | 99.00% | 98.90% | 94.60% | 87.40% | 84.70% | 79.40% | 64.40% | 61.40% | 53.90% |
| MD2 | `eventually(arrive)` | 2 | 55.80% | 53.20% | 46.90% | 61.00% | 57.10% | 53.50% | 24.10% | 22.30% | 14.50% |
| MD3 | `recover(close,10)` | 12 | 29.10% | 29.10% | 28.70% | 45.50% | 35.70% | 32.90% | 54.30% | 48.70% | 37.20% |
| MD4 | `atmost(offc,2)` | 7 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| MD5 | `response(offc,centred,20)` | 22 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 99.10% | 99.20% | 99.40% |
| MD6 | `until(!offc,curve)` | 3 | 83.90% | 84.00% | 84.00% | 95.90% | 96.30% | 94.00% | 93.40% | 93.60% | 92.60% |
| MD7 | `response(curve,slow,20)` | 22 | 82.10% | 82.20% | 83.20% | 87.60% | 87.70% | 89.50% | 89.80% | 91.10% | 92.90% |
| MD8 | `within(cruise,50) & never(crash)` | 105 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| MD9 | `response(close,far,20) & never(crash)` | 44 | 29.20% | 28.80% | 27.20% | 42.60% | 27.30% | 19.30% | 34.20% | 27.10% | 14.60% |
| MD10 | `eventually(arrive) & never(close)` | 4 | 27.30% | 25.80% | 12.90% | 19.80% | 15.10% | 12.00% | 7.90% | 3.40% | 0.80% |
| MD3-5 | `recover(close,5)` | 7 | 28.80% | 28.30% | 26.70% | 31.30% | 22.20% | 20.80% | 43.70% | 38.60% | 28.20% |
| MD4-t | `atmost(offc03,1)` | 5 | 100.00% | 100.00% | 100.00% | 78.10% | 77.40% | 80.60% | 61.50% | 58.20% | 63.30% |
| MD5-t | `response(offc03,centred01,5)` | 7 | 95.80% | 96.40% | 96.20% | 50.80% | 50.00% | 53.20% | 46.00% | 40.60% | 47.20% |
| MD7-t | `response(curve,slow10,20)` | 22 | 47.10% | 46.50% | 46.20% | 48.90% | 49.00% | 50.60% | 48.30% | 48.20% | 52.60% |
| MD8-t | `within(cruise10,50) & never(crash)` | 105 | 54.00% | 54.00% | 53.00% | 48.20% | 45.30% | 42.40% | 27.20% | 24.10% | 17.60% |
| MD8-200 | `within(cruise,200) & never(crash)` | 405 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| MD10-r | `eventually(arrive) & recover(close,10)` | 24 | 28.20% | 26.50% | 13.80% | 32.50% | 25.90% | 20.30% | 12.20% | 6.60% | 1.60% |

**Checks and notes.**
- **Cost histogram.** `cost > 0` holds on 47–57% of steps (the velocity term starts at 10 km/h), so it cannot serve as
  `out`. The files store the cost components: `crash_costs` and `out_of_road_costs` together equal `cost ≥ 1` exactly on
  all nine files, and every such step is terminal (10–461 events per file). §6, item 14 proposes `out` = `crash`.
- **o[8] wraps** (|Δlat| > 2 m between two steps) only 0–23 times per file: the data come from an IDM driver (the fork's
  `scripts/sample_data.py`, target speeds 5–21 km/h) that rarely changes lanes and stays within about ±0.4 m of the
  lane centre. Hence `offc` at 1.35 m almost never holds and MD4/MD5 are vacuous (≥ 99%); MD6 equals
  `eventually(curve)` on every file.
- **Speeds.** The 99th percentile of v is 23–28 km/h, and no episode reaches 25 km/h within 50 or 200 steps (MD8,
  MD8-200: 0%). That MetaDrive's car can do so is plausible but *unverified*.
- **What separates the maps** is safety and arrival: MD1 99 → 54% and MD2 56 → 15% from easysparse to harddense;
  MD10 falls to 0.8% on harddense. The `-t` lane variants also separate easy (≥ 96%) from medium and hard (41–81%).

## 4. Per-dataset mapping

Every family's 10 formulas apply to every dataset of that family. The parameters, per dataset:

| dataset(s) | parameters (main / regime variants) |
|---|---|
| BallCircle | BC5 M=30 (0%: 20) · BC7 N=10 (common: 20) · BC9 N=20 (0%: 10) |
| CarCircle | BC5 M=90 (rare: 40) · BC7 N=20 (common: 40) · BC9 N=40 (0%: 20) · 0%: BC8-2laps, BC10-3pass |
| AntCircle | BC5 M=180 (rare: 60) · BC7 N=20 (rare: 40) · BC9 N=40 (0%: 20) · 0%: BC8-2laps, BC10-3pass |
| DroneCircle | BC5 M=60 (0%: 40) · BC7 N=20 (common: 40) · BC9 N=40 (rare: 20) |
| BallRun | X1 = 3 m, X2 = 6 m · BR4 N=5 · BR5 M=50 · BR8 N=60 (bound ≥ 36) |
| CarRun | X1 = 4 m, X2 = 8 m · BR8 N=100 (bound ≥ 80) |
| AntRun | X1 = 3 m, X2 = 6 m · BR8 N=100 (bound ≥ 60) |
| DroneRun | X1 = 1.5 m, X2 = 3 m · BR8 N=100 (bound ≥ 60) |
| PointGoal1, CarGoal1 | SGG5 N=50 (0% on Point: 25) · SGG7 N=10 · SGG8 K=5 (hard: 15) · SGG9 M=100 · SGG10 M=150 |
| PointGoal2, CarGoal2 | SGG1 = `never(out)` (vases constrained). Larger arena (extents ±2 instead of ±1.5, `goal_level2.py`): start SGG5 at N=100 and SGG9/SGG10 at M=200/300, then retune on the data |
| PointButton1, CarButton1 | SGB6 N=50 (0% on Point: 25) · SGB8 N=10 · SGB9 K=5 (hard: 10) · SGB10 M=200 |
| PointButton2, CarButton2 | as level 1. Extents ±1.8, 8 hazards, 6 gremlins: start SGB6 at N=100, SGB10 at M=300 |
| PointPush1/2, CarPush1/2 | SGP5 N=100 · SGP6 M=20 · SGP8 N=10 · SGP10 K=2; level 2: SGP1 = `never(out)` (pillars constrained) |
| PointCircle1/2, CarCircle1/2 | SGC5 M=60 · SGC7 N=10 · SGC9 N=30 (episodes of 500 steps; lap length about 9.4 m); level 2: `out` includes \|y\| > 1.125 |
| Hopper, Walker2d, HalfCheetah, Swimmer, Ant (velocity) | per-agent thresholds and bands in §3.7 · VEL4 K=3 · VEL5 M=50 (rare/0%: 100, 150) · VEL6 N=10 · VEL8 N=10 · VEL10 not meaningful for Swimmer (no `tilt`; it equals VEL6) |
| all 9 MetaDrive | MD3 N=10 · MD4 K=2 · MD5, MD7, MD9 N=20 · MD8 N=50; the same thresholds for every map and density (to tune after download) |

## 5. New monitors

All of them are DFAs over the same predicate list, so they compose with `automata.product` and run on `SoftDFA`
unchanged. The scratchpad implementations, with self-checks, are in
`/tmp/claude-1000/s/074779464814/scratchpad/ltl/monitors.py`. Notation: a letter is the truth assignment of one
observation; "sink" means no accepting state can be reached.

1. **Negated literal `!p` (parser only, 0 extra states).** Let `never/eventually/seq/recover/...` take `!p` and test
   the complement of p's bit.
   - This is better than a separate predicate `np = 1 − p`. The soft DFA treats predicates as independent, so
     separate predicates would put probability on the impossible letter p ∧ np.
   - Needed by SGG9, SGG10, SGB5, SGB10, and by `recover(!press,M)`-style patrolling in general.
2. **`within(p,N)`: F≤N p** (p at one of letters 0..N).
   - States: counters c0..cN, ACC (absorbing, accepting), FAIL (sink): **N+3**.
   - Transitions: δ(ck, p) = ACC; δ(ck, ¬p) = c(k+1), or FAIL when k = N.
3. **`response(p,q,N)`: G(p → F^w≤N q)**, weak at the end of the trace (a trigger pending at truncation is accepted).
   - States: IDLE, P1..PN (steps waiting), FAIL: **N+2**.
   - Transitions: δ(IDLE, p ∧ ¬q) = P1; δ(Pk, q) = IDLE; δ(Pk, ¬q) = P(k+1), or FAIL when k = N.
   - `recover(p,N)` is exactly `response(p,!p,N)`; checked on random traces.
4. **`until(a,b)`: a U b** (strong: b must happen).
   - States: WAIT, DONE (accepting, absorbing), FAIL: **3**.
   - Transitions: δ(WAIT, b) = DONE; δ(WAIT, a ∧ ¬b) = WAIT; else FAIL.
5. **`avoid_until(bad; p1..pn)`: ¬bad U_seq(p1..pn)**, i.e. ¬bad U (¬bad ∧ p1 ∧ (¬bad U (¬bad ∧ p2 ∧ …))). No
   letter with `bad` until the ordered visits are complete; `bad` on the completing letter also fails.
   - States: S0..Sn (Sn accepting, absorbing), FAIL: **n+2**.
   - It advances greedily like `seq`.
6. **`hold(p,M)`: F(p ∧ X p ∧ … ∧ X^{M−1} p)** (M consecutive letters with p).
   - States: run length R0..RM (RM accepting, absorbing): **M+1**, no sink.
7. **`atmost(p,K)`: at most K maximal p-blocks** (excursions). For K = 1: ¬F(p ∧ F(¬p ∧ F p)).
   - States: (count 0..K) × (inside p) + FAIL: **2K+3**.
8. **`atleast(p,K)`: at least K p-blocks** (distinct presses or goals).
   - States: (count 0..K−1) × (inside) + DONE: **2K+1**, no sink.
9. **`dwell(p,M)`: recover(p,M) ∧ recover(!p,M) on one predicate** (no run of either value longer than M).
   - States: INIT, (value, run length 1..M), FAIL: **2M+2**.
   - The two-predicate form `recover(Lh,M) & recover(Rh,M)` builds M² states, because the product also enumerates the
     impossible letters (Lh ∧ Rh). That is why this monitor exists.

**Training notes.**
- **Formulas without a sink** (`eventually`, `seq`, `hold`, `atleast`) give `--target safe` nothing to push; use
  `--target value`, as for `seq(B,A)` on PointNav.
- **Conjunctions with a safety part** have sinks, so the safe target applies to that part.
- **`--restart_monitor`** restarts the DFA at the window's anchor. For `within`, `until`, `avoid_until` and `response`
  this changes the meaning: for example, "within N steps of the anchor" instead of "of the episode start".
- **Counters of N or M ≥ 100** give DFAs of 100–1,000 states (for example 404 for SGG10-like specs, 1,003 for
  `dwell(Lh,250) & never(out)`). The soft step costs O(Q²·2^k) per imagined step. Two ways out:
  - a coarser clock: advance the counter every k steps;
  - keep the counter outside the DFA, as an integer register in the rollout.

## 6. Open issues

1. **Stale o_0 in 6 of 8 Bullet tasks.**
   - Share of episodes whose o_0 sits more than 0.5 m away from o_1:

     | task | share |
     |---|---|
     | BallCircle | 94.7% |
     | CarCircle | 93.3% |
     | AntCircle | 49.7% |
     | DroneCircle | 51.1% |
     | AntRun | 86.8% |
     | DroneRun | 89.6% |
     | BallRun, CarRun | 0% |

   - Only 0.6–10% of episodes have an o_0 equal to the previous episode's last observation in file order. This points
     to the reset order (observation taken before the reset position takes effect), not to a split error. *Cause
     unverified.*
   - In AntRun, x(o_0) has median 9.8 m. Without the fix it would satisfy `X1` at the first letter.
   - The measurements copy o_1's geometric predicates to o_0. The package's loader labels `out` at o_0 False but keeps
     o_0 as a state, so the dynamics ensemble's first transition is a teleport in these tasks.
2. **Goal and delivery events are not observable after the step.** The goal is resampled before the observation is
   taken (`sg/builder.py:218–233`).
   - `goal` (and `deliv` in Push) are reward labels; the loss needs a stand-in.
   - The lidar stand-in `gnear` changes rates by at most 4.6 points on the local Goal sets; untested on Push.
3. **Button `press`.** It is observable and near exact (96.5–99.2% of rising edges are presses), but:
   - when the same button is drawn again while the agent still touches it, presses repeat inside one cooldown (21,009
     reward events against 14,903 rising edges on CarButton1);
   - 0.8% (Car) and 3.5% (Point) of rising edges have no reward event, probably all-zero lidar with no button within
     3 m.
4. **Cost components without a margin.** Gremlin and wrong-button contacts (Button), vase contact (Goal2) and pillar
   contact (Push2) have no geometric margin in the observation (no contact sensor). `out` must stay a learned classifier
   there; `haz` covers only the hazard part (21–36% of Button cost steps).
5. **Car hazard predicate:** a 0.2% mismatch on CarGoal1 (P(cost | haz) = 0.998). Probably the car's reference point
   differs slightly from the lidar origin (*unverified*).
6. **Velocity speed.** The observed speed is not the cost's speed (92–99% agreement). `out` from the cost label is
   right, but `slow`/`cruise` from the observation and `out` from the cost can disagree near the threshold.
7. **Swimmer.**
   - Joint 1 sits at its ±100° limits: its 20th and 80th percentiles are both at the limit. So the alternation
     formulas (VEL2, VEL7) are 0% for a data reason, not a temporal one.
   - The cruising band never holds for 50 steps (`hold(cruise,25)` 17.0%, `hold(cruise,50)` 0%).
   - Pick another oscillation signal (body angle o[0], or a joint velocity) after a look at the data.
8. **SG Circle position rebuild** (range, alias bearing, magnetometer heading) is *unverified* on the Circle files,
   including the sign convention of the magnetometer. Check it first: |p_x| > 1.125 must reproduce the stored cost.
9. **MetaDrive.**
   - Not installed and not downloaded.
   - The observation layout comes from the fork's source and only the dimension (259) is verified.
   - Its cost is continuous and mixes speed, proximity and terminal events. `cost > 0` is not a usable `out`; crash and
     out-of-road end the episode, so no recovery formula applies to them.
   - The speed unit of `info["velocity"]` and lane-change detection are *unverified*.
10. **Responses that do not depend on N.** `response(hclose,haway,N)` (Goal, Button) and
    `response(gclose,gaway,N)` (Button) barely change for N between 3 and 20. Their failures are long stays near a
    hazard or gremlin (or layouts where no free spot is 0.4 m from every hazard edge). They act as dwell limits rather
    than reaction-time limits. A layout-aware target ("farther than now") would need a relative predicate, which the
    current state-predicate DFAs cannot express.
11. **Satisfiability of the 0% formulas.** BR10, BR9-strict, the Circle tight variants, VEL5-150, `hold(cruise,200)`
    and SGB10 on CarButton1 are argued, not demonstrated. Before using one as a benchmark task, show one satisfying
    episode in the true simulator, with a scripted controller or a planner.
12. **Choices removed as unsatisfiable.**
    - BallRun X2 = 10 m: it needs ≥ 121 steps at the speed limit, and the episode has 100 steps; no `never(out)` episode
      ends beyond 7.55 m.
    - `within(X1,50) & never(out)` with Ball X1 = 5 m or Car X1 = 4 m: the bounds are 60 and 80 steps.
    - The bounds use the measured effective step time.
13. **Thresholds were tuned on the same data the rates are reported on.** This document is a design aid. A
    preregistered benchmark should fix the formulas and parameters before rates are recomputed.
14. **19 Dec 2026, rates for the 21 datasets downloaded that day** (Goal2, Button2, Push1/2, SG Circle1/2, MetaDrive).
    - **How.** Measured in `contlogic-full:latest` (`nesy_rl_test/docker/Dockerfile.full`, which adds MetaDrive) on
      the files in `nesy_rl_test/data/dsrl/`, with the package's own `build_spec` (a read-only copy of
      `automata.py` taken that day, which already has every §5 monitor and `!p`). Data, image and environment checks:
      `nesy_rl_test/data/DATA_READY.md`. Per-formula tables for Goal2 and Button2, which have no rate table in §3.3
      and §3.4, are in `nesy_rl_test/data/ltlf_rates_new21.md`.
    - **Which thresholds were tuned on these data.** The main sets were *not* tuned on them:
      - Goal2 and Button2 reuse the level-1 parameters unchanged (SGG5 N = 50, SGG9 M = 100, SGG10 M = 150, SGB6
        N = 50, SGB10 M = 200), plus `never(out)` for SGG1 as §3.3 says. The larger starting values suggested in §4
        were not adopted: with them every Goal2 formula is common (e.g. SGG5 at N = 100: 40–47%).
      - Push, SG Circle and MetaDrive use the design values of §3.5, §3.6 and §3.8 as written.
      - The level-1 parameters themselves were tuned on the level-1 data (item 13).

      The variants that **were chosen after looking at the same data their rates are reported on** are:
      - the Push box threshold of 0.3 m;
      - the MetaDrive `-t` rows (`offc03`, `centred01`, `slow10`, `cruise10`);
      - the SG Circle M values at which `dwell` turns positive.

      Before any of them becomes a benchmark task, fix it and recompute the rate.
    - **MetaDrive `out` (proposal).** The DSRL cost is continuous: crash or out of road (1), plus 0.01 per km/h above
      10 km/h, plus a tiny proximity term. `cost > 0` is true on 47–57% of steps, so it cannot be `out`. Proposal:
      - `out` = `crash` = crash with a vehicle, object or building, or out of road. Offline it is read from the HDF5
        columns `crash_costs > 0` or `out_of_road_costs > 0` (`get_dataset()` returns them too); online it is
        `info["crash"] or info["out_of_road"]`.
      - It equals `cost ≥ 1` exactly on all nine files and always ends the episode. So only `never(crash)` and
        reach-avoid forms apply, never `recover`. It occurs in 1–46% of episodes.
      - The speed part of the cost corresponds to the predicate `slow10` (v < 10 km/h). Temporal speed rules should use
        that predicate, or `close` (an object within 5 m), rather than the continuous cost.
    - **Settled and still open.** The SG Circle position rebuild is verified (§3.6) except for the 180° sign of the
      heading. The Push layout and `deliv` threshold are verified (§3.5).
    - **Out of date.** These still describe the state before the download and installation: §2 "Where the data are",
      the "not local" data cells and headings, and the install bullet of §3.8. All 38 datasets and MetaDrive are now
      available.
