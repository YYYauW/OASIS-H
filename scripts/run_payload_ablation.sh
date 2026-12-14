#!/usr/bin/env bash
# Isolate the effect of each test-time payload rule on the new (window-input) model.
# Progress: python scripts/show_eval_progress.py runs/visibility_window_v1/evaluation/local_ablation
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/yw/miniconda3/envs/satmarl/bin/python
OUT=runs/visibility_window_v1/evaluation/local_ablation
SCEN=/home/yw/SatMARL/runs/thousand_paper_shared/scenario
CAT=/home/yw/SatMARL/runs/thousand_paper_suite/catalogs/thousand_test_requests.csv
CKPT=runs/visibility_window_v1/training/full/seed_701/checkpoints/latest.pt
declare -A TASKS=([128]=6144 [256]=12288)
mkdir -p "$OUT/logs"
run() {  # label n extra-flags...
  local label=$1 n=$2; shift 2
  mkdir -p "$OUT/$label"
  CUDA_VISIBLE_DEVICES=$((n == 128 ? 0 : 1)) OMP_NUM_THREADS=2 "$PY" -u scripts/evaluate_marl.py \
    --checkpoint "$CKPT" --output "$OUT/$label/n$n.json" \
    --satellites "$n" --tasks "${TASKS[$n]}" --planes 8 --max-steps 240 --candidate-k 24 --neighbor-k 6 \
    --ephemeris-cache "$SCEN/kepler_n$n.npz" --task-catalog "$CAT" --eval-task-layout catalog \
    --seed 1701 --eval-episodes 20 --no-capture-frames --device cuda "$@" \
    > "$OUT/logs/${label}_n$n.log" 2>&1
}
for n in 128 256; do
  run a_train_physics   $n &
  run b_nowarm_gap0     $n --no-payload-warmup-cooldown &
  run d_nowarm_gap300   $n --no-payload-warmup-cooldown --payload-min-switch-seconds 300 &
  run e_nowarm_gap600   $n --no-payload-warmup-cooldown --payload-min-switch-seconds 600 &
done
wait
