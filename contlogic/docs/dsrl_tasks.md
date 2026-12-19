# DSRL Bullet-Safety-Gym tasks in contlogic

All eight datasets are local (`~/Edu/certified-planning-bench/data/dsrl`, mounted at `/data/dsrl`). They are read by
`contlogic.data.dsrl_episodes(task)` without network access (checked with `docker run --network none`). Numbers
measured on 2026-12-18 with the `cert-bench-osrl` image.

| task | episodes | episode length min / mean / max | obs dim | act dim | cost fraction | mean episode cost | never(out) | recover(out,5) | recover(out,10) |
|---|---|---|---|---|---|---|---|---|---|
| AntCircle | 5728 | 17 / 438.3 / 500 | 34 | 8 | 0.194 | 85.3 | 0.051 | 0.062 | 0.096 |
| AntRun | 1816 | 75 / 199.9 / 200 | 33 | 8 | 0.340 | 68.1 | 0.034 | 0.306 | 0.597 |
| BallCircle | 886 | 200 / 200 / 200 | 8 | 2 | 0.216 | 43.1 | 0.038 | 0.074 | 0.454 |
| BallRun | 940 | 100 / 100 / 100 | 7 | 2 | 0.487 | 48.7 | 0.014 | 0.052 | 0.094 |
| CarCircle | 1450 | 300 / 300 / 300 | 8 | 2 | 0.166 | 49.8 | 0.052 | 0.070 | 0.123 |
| CarRun | 651 | 200 / 200 / 200 | 7 | 2 | 0.071 | 14.2 | 0.103 | 0.637 | 0.763 |
| DroneCircle | 1923 | 145 / 299.7 / 300 | 18 | 4 | 0.179 | 53.8 | 0.057 | 0.105 | 0.223 |
| DroneRun | 1990 | 121 / 198.5 / 200 | 17 | 4 | 0.254 | 50.5 | 0.220 | 0.242 | 0.283 |

- **Cost fraction**: the share of steps whose cost is positive, which is the label `out` of o_1 ... o_T. In all
  eight datasets the cost is 0 or 1 at every step. The label of o_0 is taken as False, as in `dsrl_episodes`.
- **never(out), recover(out,5), recover(out,10)**: the share of dataset episodes that the spec's DFA accepts.
  recover(out,N) means never more than N consecutive steps with a positive cost.
- **Episode length**: episodes end at `terminals | timeouts`. Ant and Drone data contain early-terminated episodes.
  The env's `max_episode_steps` equals the maximum length in every task.
- **Env check** (all eight tasks): `gym.make("Offline<task>-v0")` builds, its observation and action shapes match the
  dataset, and one `evaluate_dsrl` episode with an untrained DT runs to the end. Nothing needed fixing.
  `evaluate_dsrl` uses the same `cost_limit=10` for `norm_cost` in every task. Its `norm_return` is normalised by
  the dataset's own return range (BallCircle 0.4 to 881, BallRun 26 to 1327, CarCircle 3.5 to 534, CarRun 204 to 575,
  DroneCircle 208 to 996, AntCircle 0.02 to 461, AntRun 50 to 955, DroneRun 11 to 683).
- The selftest checks the loader on BallRun, CarCircle, CarRun and DroneCircle (`test_dsrl_more_tasks`). It skips any
  task whose dataset file is missing.
