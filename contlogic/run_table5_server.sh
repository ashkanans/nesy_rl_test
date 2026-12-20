#!/usr/bin/env bash
# Table 5 on the lab server (2x RTX 4090, driver 575, CUDA <= 12.9): DT, DT+Oracle and DT+Oracle+LL (alpha 0.1..0.9)
# on the LTLf formulas of the DSRL datasets (contlogic/t5_specs.py). Everything runs in Docker, in an image built here
# from docker/Dockerfile.gpu (torch 2.14.1 for CUDA 12.6 + the DSRL simulators). Nothing else is assumed on the server:
# not the data, not an image. The code is the git checkout (mounted read-only), the datasets a host folder (read-only
# for the runs), the results another host folder (it survives container restarts; resume skips finished runs).
#
# From the root of the nesy_rl_test checkout (branch monolith):
#   ./contlogic/run_table5_server.sh build            # docker build -f docker/Dockerfile.gpu -t contlogic-gpu (~15 min)
#   ./contlogic/run_table5_server.sh fetch            # the 8 Bullet datasets (925 MB) from DSRL's URLs, checksummed
#   ./contlogic/run_table5_server.sh preflight        # nvidia-smi, torch on each GPU, selftest, a tiny run per GPU,
#                                                     #   and a bench of the matrix's per-GPU load (about 10 minutes)
#   ./contlogic/run_table5_server.sh launch           # the matrix, both GPUs, in the background (container contlogic_t5)
#   ./contlogic/run_table5_server.sh status           # progress, failures, last log lines, GPU use, and whether the
#                                                     #   container still sees its GPUs (any time)
#   ./contlogic/run_table5_server.sh stop             # stops the container; finished runs are kept; the watchdog
#                                                     #   does not relaunch until the next launch
#   ./contlogic/run_table5_server.sh launch           # resume: finished runs are skipped, killed ones are redone
#   ./contlogic/run_table5_server.sh watchdog         # launch again if the container is gone and the matrix did not
#                                                     #   end (GPU loss, reboot), unless stopped by hand; for cron:
#   */15 * * * * cd ~/ashkan/nesy_rl_test && ./contlogic/run_table5_server.sh watchdog >> ~/table5_runs/watchdog.log 2>&1
#   ALPHA=<fixed alpha> ./contlogic/run_table5_server.sh tables pack   # tables + plots, then a results tarball
#
# GPU loss: a container can lose its GPUs while it runs (nvidia-container-toolkit, after a host `systemctl
# daemon-reload`). Runs then exit 75 instead of training on the CPU; run_matrix starts no new run, lets the running ones
# finish (they keep their GPU) and exits 75 ("GPU access lost in the container" in matrix.log). `launch` (or the
# watchdog) starts a new container, which sees the GPUs again, and resumes.
#
# Variables (defaults in brackets):
#   JOBS_PER_GPU ["0:3,1:4"]   concurrent runs per GPU; GPU 0 is shared with another user (2.9 GB in use), so it gets
#                              fewer; a run is given to the GPU with the lowest share of its slots in use
#   STAGE [table5_bullet]      or table5_bullet_lite (the reduced preset); table5_sg_goal ... table5_all need FETCH=all
#   SEEDS ["0 1 2"]            seeds (the paper's grid table used 10)
#   IMAGE [contlogic-gpu]      built by the build step
#   DATA_DIR [~/dsrl_data]     host folder of the DSRL files (flat, DSRL's file names)
#   RUNS_DIR [~/table5_runs]   host folder of results.csv, the run folders, the model cache and the logs
#   FETCH [bullet]             fetch step: bullet (8 files) or all (38 files, 25.9 GB)
#   THREADS [2]                CPU threads per run (CONTLOGIC_THREADS)
#   ALPHA                      tables step: the ONE alpha of the main table (no default; every alpha is in the full
#                              tables and the plots)
# Alternative to fetch (from the laptop, run by you): rsync -a ~/Edu/nesy_rl_test/data/dsrl/ <server>:<DATA_DIR>/
# then `./contlogic/run_table5_server.sh verify` on the server.
set -euo pipefail
cd "$(dirname "$0")/.."
IMAGE=${IMAGE:-contlogic-gpu}
DATA_DIR=${DATA_DIR:-$HOME/dsrl_data}
RUNS_DIR=${RUNS_DIR:-$HOME/table5_runs}
STAGE=${STAGE:-table5_bullet}
SEEDS=${SEEDS:-"0 1 2"}
JOBS_PER_GPU=${JOBS_PER_GPU:-"0:3,1:4"}
FETCH=${FETCH:-bullet}
THREADS=${THREADS:-2}
NAME=contlogic_t5
read -r -a seed_list <<< "$SEEDS"
gpu_list=()
IFS=',' read -r -a jpg_items <<< "$JOBS_PER_GPU"
container_jpg=""     # the same slots, numbered as the container sees the GPUs (0, 1, ... in the order listed)
for item in "${jpg_items[@]}"; do
  container_jpg+="${container_jpg:+,}${#gpu_list[@]}:${item##*:}"
  gpu_list+=("${item%%:*}")
done

filter() {
  grep --line-buffered -v -E 'pybullet build|Gym has been|Please upgrade|Users of this|See the migration|load datafile|Loading dataset|inotify|pipe types' || true
}

# run <gpus|none> <data mode ro|rw> cmd...: one container; the checkout at /w (read-only), data at /data/dsrl, results
# at /runs
run() {
  local gpus=$1 mode=$2
  shift 2
  local gpu_args=()
  if [ "$gpus" != none ]; then gpu_args=(--gpus "\"device=$gpus\""); fi
  mkdir -p "$DATA_DIR" "$RUNS_DIR"
  docker run --rm --init "${gpu_args[@]}" --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH=/w \
    -e PYTHONDONTWRITEBYTECODE=1 -e DSRL_DATASET_DIR=/data/dsrl -e CONTLOGIC_THREADS="$THREADS" \
    -v "$PWD":/w:ro -v "$DATA_DIR":/data/dsrl:"$mode" -v "$RUNS_DIR":/runs -w /w "$IMAGE" "$@" 2>&1 | filter
}

fetch_set() { if [ "$FETCH" = all ]; then echo all; else echo bullet; fi; }

STOP_MARK="$RUNS_DIR/STOPPED"   # written by stop, removed by launch: the watchdog does not relaunch while it exists
GPU_LOST_TEXT="GPU access lost in the container"   # run_matrix's last log line after a GPU loss

running() { docker ps --format '{{.Names}}' | grep -qx "$NAME"; }

last_log_line() { if [ -f "$RUNS_DIR/matrix.log" ]; then tail -n 1 "$RUNS_DIR/matrix.log"; fi; }

# launch, stop and watchdog take this lock (held until the script exits): a cron watchdog cannot race a manual stop or
# launch. docker refuses a second container named $NAME in any case.
lock_control() {
  mkdir -p "$RUNS_DIR"
  command -v flock > /dev/null || { echo "flock (util-linux) is needed for launch, stop and watchdog" >&2; exit 1; }
  exec 9> "$RUNS_DIR/.control.lock"
  flock -w 600 9 || { echo "another launch, stop or watchdog holds $RUNS_DIR/.control.lock" >&2; exit 1; }
}

start_matrix() {
  if running; then echo "$NAME is already running"; return 0; fi
  local all_gpus
  all_gpus=$(IFS=,; echo "${gpu_list[*]}")
  echo "=== launch $(date '+%F %H:%M:%S')" >> "$RUNS_DIR/matrix.log"
  # one container sees both GPUs; run_matrix gives every run CUDA_VISIBLE_DEVICES of the GPU with free slots.
  # --init and exec: docker stop's SIGTERM reaches run_matrix; the runs die with the container and are redone on
  # resume (a run counts as finished only once its metrics.json is written, after its results rows).
  docker run -d --rm --init --name "$NAME" --gpus "\"device=$all_gpus\"" --user "$(id -u):$(id -g)" -e HOME=/tmp \
    -e PYTHONPATH=/w -e PYTHONDONTWRITEBYTECODE=1 -e DSRL_DATASET_DIR=/data/dsrl -e CONTLOGIC_THREADS="$THREADS" \
    -v "$PWD":/w:ro -v "$DATA_DIR":/data/dsrl:ro -v "$RUNS_DIR":/runs -w /w "$IMAGE" \
    sh -c "exec python -m contlogic.run_matrix --stage $STAGE --out /runs --jobs_per_gpu $container_jpg --seeds ${seed_list[*]} >> /runs/matrix.log 2>&1"
  echo "started $NAME ($STAGE, seeds ${seed_list[*]}, runs per GPU $JOBS_PER_GPU); log $RUNS_DIR/matrix.log"
}

steps=("$@")
if [ ${#steps[@]} -eq 0 ]; then steps=(status); fi
for step in "${steps[@]}"; do
  echo "=== $step $(date '+%F %H:%M:%S')"
  case "$step" in
    build)
      docker build -f docker/Dockerfile.gpu -t "$IMAGE" docker ;;
    fetch)
      run none rw python -m contlogic.t5_fetch --dir /data/dsrl --set "$(fetch_set)" ;;
    verify)
      run none ro python -m contlogic.t5_fetch --dir /data/dsrl --set "$(fetch_set)" --verify_only ;;
    preflight)
      all_gpus=$(IFS=,; echo "${gpu_list[*]}")
      echo "--- nvidia-smi in the container"
      run "$all_gpus" ro nvidia-smi
      echo "--- torch on each GPU"
      for g in "${gpu_list[@]}"; do
        run "$g" ro python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; f, t = torch.cuda.mem_get_info(); print('GPU $g:', torch.cuda.get_device_name(0), 'torch', torch.__version__, 'CUDA', torch.version.cuda, f'free {f / 2**30:.1f} of {t / 2**30:.1f} GiB')"
      done
      echo "--- selftest (old and Table-5 checks; a few minutes)"
      run "${gpu_list[-1]}" ro python -m contlogic.selftest | tail -n 3
      echo "--- a tiny DT+Oracle+LL run per GPU (train, imagined rollouts, Bullet evaluation)"
      for g in "${gpu_list[@]}"; do
        run "$g" ro python -m contlogic.t5_train --task BallCircle --method dt_oracle_ll --formula BC9 --alpha 0.5 \
          --steps 300 --dyn_steps 500 --eval_episodes 2 --log_every 100 --out "/runs/preflight/gpu$g" \
          --results "/runs/preflight/results.csv" --cache "/runs/preflight/cache" --tag preflight > "$RUNS_DIR/preflight_gpu$g.log" &
      done
      wait
      for g in "${gpu_list[@]}"; do
        if [ -f "$RUNS_DIR/preflight/gpu$g/metrics.json" ]; then echo "GPU $g tiny run: ok ($(grep -o '"runtime_s": [0-9.]*' "$RUNS_DIR/preflight/gpu$g/metrics.json" | tail -n 1))"
        else echo "GPU $g tiny run FAILED: see $RUNS_DIR/preflight_gpu$g.log" >&2; exit 1; fi
      done
      echo "--- bench: per-step seconds and peak memory with the planned number of runs on each GPU at once"
      mkdir -p "$RUNS_DIR/bench"
      for item in "${jpg_items[@]}"; do
        g=${item%%:*}
        n=${item##*:}
        for i in $(seq 1 "$n"); do
          run "$g" ro python -m contlogic.t5_bench --task BallCircle --formula BC9 --all_anchors --steps 30 \
            --gpus "${#gpu_list[@]}" --per_gpu "$n" > "$RUNS_DIR/bench/gpu${g}_copy$i.txt" &
        done
      done
      wait
      for item in "${jpg_items[@]}"; do
        g=${item%%:*}
        echo "GPU $g (${item##*:} runs at once):"
        cat "$RUNS_DIR/bench/gpu${g}_copy1.txt"
      done ;;
    launch)
      lock_control
      rm -f "$STOP_MARK"
      start_matrix ;;
    watchdog)
      # cron: relaunch after a GPU loss or a reboot; not after stop (until the next launch) or a normal end
      lock_control
      last=$(last_log_line)
      if [ -f "$STOP_MARK" ]; then
        echo "stopped by hand ($(cat "$STOP_MARK")): not relaunching until the next launch"
      elif running; then
        echo "$NAME is running"
      elif [[ $last == finished:* ]]; then
        echo "the matrix ended (\"$last\"): not relaunching; see status and failures.txt"
      else
        todo_n=$(run none ro python -m contlogic.run_matrix --stage "$STAGE" --out /runs --seeds "${seed_list[@]}" \
          --dry_run | awk 'NR == 1 {print $1}')
        if [ "$todo_n" = 0 ]; then
          echo "every run is finished: not relaunching"
        else
          echo "$NAME is not running and $todo_n runs are left (last log line: \"$last\"): relaunching"
          start_matrix
        fi
      fi ;;
    status)
      total=$(run none ro python -m contlogic.run_matrix --stage "$STAGE" --out /tmp/none --seeds "${seed_list[@]}" \
        --dry_run | awk 'NR == 1 {print $1}')
      done_n=$(find "$RUNS_DIR/$STAGE" -name metrics.json 2> /dev/null | wc -l || true)   # no stage folder yet: 0
      echo "$done_n of $total runs finished ($STAGE, seeds ${seed_list[*]})"
      if [ -f "$RUNS_DIR/failures.txt" ]; then echo "failures logged: $(wc -l < "$RUNS_DIR/failures.txt") (see $RUNS_DIR/failures.txt)"; fi
      if [ -f "$STOP_MARK" ]; then echo "stopped by hand ($(cat "$STOP_MARK")): the watchdog waits for the next launch"; fi
      last=$(last_log_line)
      if running; then
        docker ps --filter "name=$NAME" --format '{{.Names}}: {{.Status}}'
        # the container's own view: after the nvidia-container-toolkit loss, nvidia-smi in it fails ("Failed to
        # initialize NVML: Unknown Error") while the host still sees the GPUs
        if gpu_view=$(docker exec "$NAME" nvidia-smi -L 2>&1) && \
           [ "$(grep -c '^GPU ' <<< "$gpu_view")" -ge "${#gpu_list[@]}" ]; then
          echo "the container sees its ${#gpu_list[@]} GPUs"
        else
          echo "!!! WARNING: container lost GPU access: it will stop after the running jobs finish; then run launch"
          echo "!!! (docker exec $NAME nvidia-smi -L: $(head -n 2 <<< "$gpu_view"))"
        fi
      elif [[ $last == *"$GPU_LOST_TEXT"* ]]; then
        echo "!!! $NAME stopped because the container lost GPU access; run launch to resume (finished runs are kept)"
      else
        echo "$NAME is not running"
      fi
      if [ -f "$RUNS_DIR/matrix.log" ]; then tail -n 5 "$RUNS_DIR/matrix.log"; fi
      nvidia-smi --query-gpu=index,utilization.gpu,memory.used,memory.total --format=csv 2> /dev/null || true ;;
    stop)
      lock_control
      echo "$(date '+%F %H:%M:%S') by $(id -un)" > "$STOP_MARK"
      if docker stop "$NAME" > /dev/null 2>&1; then echo "stopped $NAME"; else echo "$NAME was not running"; fi
      echo "the watchdog will not relaunch it until the next launch" ;;
    tables)
      if [ -z "${ALPHA:-}" ]; then echo "set ALPHA (the fixed alpha of the main table)" >&2; exit 2; fi
      run none ro python -m contlogic.t5_tables --runs /runs --alpha "$ALPHA" ;;
    pack)
      (cd "$RUNS_DIR" && {
        ls results.csv failures.txt matrix.log 2> /dev/null || true
        find table5 -type f 2> /dev/null || true
        find "$STAGE" \( -name metrics.json -o -name train_log.csv \) -o \( -name stdout.log -size -2M \) 2> /dev/null || true
        if [ "${PACK_TRACES:-0}" = 1 ]; then find "$STAGE" -name traces.npz 2> /dev/null || true; fi; } |
        sort -u | tar czf table5_results.tar.gz -T -)
      ls -lh "$RUNS_DIR/table5_results.tar.gz" ;;
    *) echo "unknown step $step" >&2; exit 2 ;;
  esac
done
echo "=== finished $(date '+%F %H:%M:%S')"
