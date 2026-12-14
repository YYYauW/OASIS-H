#!/usr/bin/env bash
# 12 h full-scale completion experiment (zero-shot, 1 episode per test).
#   all requests released at step 0, no deadline before the end of the horizon
#   homogeneous hyperspectral constellation: swath 30 km, nadir GSD 10 m
#   4 GB raw per request, 1/4 compression, 2 TB storage, 1.8 Gb/s per station
# Usage: bash scripts/run_horizon12h.sh [PARALLEL]      (re-run skips finished tests)
# Progress: python scripts/show_eval_progress.py runs/horizon12h/evaluation
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/yw/miniconda3/envs/satmarl/bin/python
NEW=runs/visibility_window_v1/training/full
OLD=/home/yw/SatMARL/runs/thousand_paper_suite/training/full
OUT=${OUT:-runs/horizon12h/evaluation}
SCEN=runs/horizon12h/scenario
CAT=runs/horizon12h/catalogs/hyperspectral_12h_requests.csv
mkdir -p "$OUT/logs"

one() {  # label checkpoint eval_seed gpu n tasks planes
  local label=$1 ckpt=$2 seed=$3 gpu=$4 n=$5 tasks=$6 planes=$7
  local out="$OUT/$label/n$n.json"
  [ -s "$out" ] && grep -q '"status": "complete"' "$out" && return 0
  mkdir -p "$OUT/$label"
  echo "$(date '+%F %T') start $label n$n"
  CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=${THREADS:-4} /usr/bin/time -v "$PY" -u scripts/evaluate_marl.py \
    --checkpoint "$ckpt" --output "$out" \
    --satellites "$n" --tasks "$tasks" --planes "$planes" --max-steps 1440 \
    --candidate-k 24 --neighbor-k 6 \
    --ephemeris-cache "$SCEN/kepler_n$n.npz" --task-catalog "$CAT" --eval-task-layout catalog \
    --seed "$seed" --eval-episodes 1 --no-capture-frames --device cuda \
    --no-payload-warmup-cooldown --payload-min-switch-seconds 60 \
    --downlink-total-gbps 1.8 --compression-ratio 0.25 \
    --max-storage-mb 2000000 --solar-charge-per-step 2 \
    --max-angular-rate-deg-s 1.0 --max-angular-accel-deg-s2 0.2 --stabilization-seconds 10 \
    --min-sun-elevation-deg 10 \
    --uniform-payload-mode optical --uniform-payload-resolution-m 10 --uniform-payload-swath-km 30 \
    > "$OUT/logs/${label}_n$n.log" 2>&1
  echo "$(date '+%F %T') done  $label n$n exit=$?"
}
export -f one; export PY OUT SCEN CAT

if [ "${1:-}" = "--one" ]; then shift; one "$@"; exit; fi
{
for spec in "1024 40000 32" "512 20000 16" "256 10000 8" "128 5000 8"; do
  for s in 701 702; do
    gpu=$(( s % 2 == 0 ))
    echo "window_full_seed$s $NEW/seed_$s/checkpoints/latest.pt $(( (s-700)*1000+701 )) $gpu $spec"
    echo "old_full_seed$s $OLD/seed_$s/checkpoints/latest.pt $(( (s-700)*1000+701 )) $gpu $spec"
  done
done
} | xargs -P "${1:-16}" -L 1 bash -c 'one "$@"' _
