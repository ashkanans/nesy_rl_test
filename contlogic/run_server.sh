#!/usr/bin/env bash
# Logic-loss pilot on the GPU server, in the OSRL image (cert-bench-osrl: torch with CUDA, gymnasium, DSRL,
# Bullet-Safety-Gym) and with the DSRL datasets that osrl-baselines already downloaded. Nothing is installed.
#
# Usage, from nesy_rl_test:
#   GPU=1 JOBS=4 ./contlogic/run_server.sh test smoke              # checks (about 10 minutes)
#   GPU=1 JOBS=4 nohup ./contlogic/run_server.sh pn_safety ballcircle pack > contlogic.log 2>&1 &
# Steps: test | smoke | pn_safety | pn_horizon | pn_order | pn_scarcity | ballcircle | round2 | round3a | round3b | round4 |
#        round5_ball | round5_car | round6_ball | round6_car | round7 |
#        summary | pack
# Every stage is resumable (finished runs are skipped) and is followed by a summary (contlogic_runs/summary.md).
set -euo pipefail
cd "$(dirname "$0")/.."
GPU=${GPU:-1}
JOBS=${JOBS:-4}
IMAGE=${IMAGE:-cert-bench-osrl}
DSRL_DIR=${DSRL_DIR:-$HOME/ashkan/osrl-baselines/data/dsrl}
OUT=${OUT:-contlogic_runs}
if [ ! -d "$DSRL_DIR" ]; then
  echo "DSRL datasets not found in $DSRL_DIR (set DSRL_DIR)" >&2
  exit 1
fi
mkdir -p "$OUT"
gpu_args=()
if [ "$GPU" != none ]; then gpu_args=(--gpus "device=$GPU"); fi

run() {
  docker run --rm "${gpu_args[@]}" --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONPATH=/w \
    -e PYTHONDONTWRITEBYTECODE=1 -v "$PWD":/w -v "$DSRL_DIR":/data/dsrl:ro -w /w "$IMAGE" "$@" 2>&1 |
    { grep --line-buffered -v -E 'pybullet build|Gym has been|Please upgrade|Users of this|See the migration|load datafile|Loading dataset' || true; }
}

steps=("$@")
if [ ${#steps[@]} -eq 0 ]; then steps=(test smoke); fi
for step in "${steps[@]}"; do
  echo "=== $step $(date '+%F %H:%M:%S')"
  case "$step" in
    test)
      run python -c "import torch; print('torch', torch.__version__, 'CUDA available:', torch.cuda.is_available())"
      run python -m contlogic.selftest ;;
    summary) run python -m contlogic.summarize --out "$OUT" ;;
    pack)
      { ls "$OUT/results.csv" "$OUT/summary.md" "$OUT/failures.txt" 2>/dev/null || true
        find "$OUT" \( -name metrics.json -o -name train_log.csv \) -o \( -name stdout.log -size -2M \); } |
        sort -u | tar czf contlogic_results.tar.gz -T -
      ls -lh contlogic_results.tar.gz ;;
    smoke|pn_safety|pn_horizon|pn_order|pn_scarcity|ballcircle|round2|round3a|round3b|round4|round5_ball|round5_car|round6_ball|round6_car|round7)
      run python -m contlogic.run_matrix --stage "$step" --jobs "$JOBS" --out "$OUT"
      run python -m contlogic.summarize --out "$OUT" > /dev/null ;;
    *) echo "unknown step $step" >&2; exit 2 ;;
  esac
done
echo "=== finished $(date '+%F %H:%M:%S')"
