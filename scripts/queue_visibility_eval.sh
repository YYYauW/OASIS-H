#!/usr/bin/env bash
# Test-set evaluation queue for the visibility-window retrain.
#
# Test-time payload physics (training is unchanged):
#   * no payload warm-up (time and energy) and no cool-down
#   * minimum interval between two payload power switches = SWITCH_GAP seconds
#
#   new models: wait for seed 701/702 training to finish, then evaluate on
#               128/256/512/1024 satellites in parallel (test catalog, 20 episodes).
#   old models: re-evaluate the OLD full models now under the same test physics.
#
# Usage: SWITCH_GAP=60 [TAG=name] [MODELS=new] bash scripts/queue_visibility_eval.sh
# Progress: python scripts/show_eval_progress.py runs/visibility_window_v1/evaluation/<TAG>
# Re-running skips outputs that are already complete.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/yw/miniconda3/envs/satmarl/bin/python
SWITCH_GAP=${SWITCH_GAP:-60}
TAG=${TAG:-"testphys_gap${SWITCH_GAP%.*}s"}
MODELS=${MODELS:-all}   # all | new
NEW=runs/visibility_window_v1/training/full
OLD=/home/yw/SatMARL/runs/thousand_paper_suite/training/full
OUT=runs/visibility_window_v1/evaluation/$TAG
SCEN=/home/yw/SatMARL/runs/thousand_paper_shared/scenario
CAT=/home/yw/SatMARL/runs/thousand_paper_suite/catalogs/thousand_test_requests.csv
mkdir -p "$OUT/logs"
declare -A TASKS=([128]=6144 [256]=12288 [512]=24576 [1024]=49152)
declare -A PLANES=([128]=8 [256]=8 [512]=16 [1024]=32)
SCALES="1024 512 256 128"

evaluate() {  # label checkpoint eval_seed gpu n
  local label=$1 ckpt=$2 seed=$3 gpu=$4 n=$5
  local out="$OUT/$label/n$n.json"
  [ -s "$out" ] && grep -q '"status": "complete"' "$out" && return 0
  mkdir -p "$OUT/$label"
  echo "$(date '+%F %T') start $label n$n"
  CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=2 "$PY" -u scripts/evaluate_marl.py \
    --checkpoint "$ckpt" --output "$out" \
    --satellites "$n" --tasks "${TASKS[$n]}" --planes "${PLANES[$n]}" --max-steps 240 \
    --candidate-k 24 --neighbor-k 6 \
    --ephemeris-cache "$SCEN/kepler_n$n.npz" --task-catalog "$CAT" --eval-task-layout catalog \
    --seed "$seed" --eval-episodes 20 --no-capture-frames --device cuda \
    --no-payload-warmup-cooldown --payload-min-switch-seconds "$SWITCH_GAP" \
    > "$OUT/logs/${label}_n$n.log" 2>&1
  echo "$(date '+%F %T') done  $label n$n exit=$?"
}

all_scales() {  # label checkpoint eval_seed gpu  -> all scales in parallel
  for n in $SCALES; do evaluate "$@" "$n" & done
  wait
}

wait_training() {  # seed
  local m="$NEW/seed_$1/metrics.json"
  until [ -f "$m" ] && grep -q '"status": "complete"' "$m"; do
    pgrep -f "train_oasis.py.*--seed $1 " >/dev/null || {
      echo "$(date '+%F %T') training seed $1 not running and not complete; abort chain"; return 1; }
    sleep 120
  done
}

chain_new() {  # seed eval_seed gpu
  wait_training "$1" || return
  all_scales "window_full_seed$1" "$NEW/seed_$1/checkpoints/latest.pt" "$2" "$3"
}

echo "test physics: no warm-up/cool-down, min switch interval ${SWITCH_GAP}s -> $OUT"
chain_new 701 1701 0 > "$OUT/logs/queue_seed701.log" 2>&1 &
chain_new 702 2701 1 > "$OUT/logs/queue_seed702.log" 2>&1 &
if [ "$MODELS" = all ]; then
  all_scales old_full_seed701 "$OLD/seed_701/checkpoints/latest.pt" 1701 0 > "$OUT/logs/queue_old701.log" 2>&1 &
  all_scales old_full_seed702 "$OLD/seed_702/checkpoints/latest.pt" 2701 1 > "$OUT/logs/queue_old702.log" 2>&1 &
fi
wait
