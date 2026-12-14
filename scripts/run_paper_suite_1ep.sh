#!/usr/bin/env bash
# Paper-design test suite (thousand_paper_suite), 1 episode per test, timed.
#   base:   128 / 256 / 512 / 1024 satellites on the test catalog
#   stress: geography x3, cooperation x4, task density x3 at 1024 satellites
# Test-time physics: no payload warm-up/cool-down, min power-switch interval 60 s,
# ground-station downlink 1.8 Gb/s total over 2 channels (225 MB/s), compression 1/4.
# Progress: python scripts/show_eval_progress.py runs/visibility_window_v1/evaluation/paper_suite_1ep
# Table:    python scripts/summarize_paper_suite_1ep.py
set -uo pipefail
cd "$(dirname "$0")/.."
PY=/home/yw/miniconda3/envs/satmarl/bin/python
OUT=runs/visibility_window_v1/evaluation/${TAG:-paper_suite_1ep}
SCEN=/home/yw/SatMARL/runs/thousand_paper_shared/scenario
CATS=/home/yw/SatMARL/runs/thousand_paper_suite/catalogs
NEW=runs/visibility_window_v1/training/full
OLD=/home/yw/SatMARL/runs/thousand_paper_suite/training/full
PARALLEL=${PARALLEL:-28}
mkdir -p "$OUT/logs"
declare -A PLANES=([128]=8 [256]=8 [512]=16 [1024]=32)

one() {  # model train_seed test n tasks catalog eval_seed
  local model=$1 tseed=$2 test=$3 n=$4 tasks=$5 cat=$6 seed=$7
  local ckpt; [ "$model" = window_full ] && ckpt="$NEW/seed_$tseed/checkpoints/latest.pt" || ckpt="$OLD/seed_$tseed/checkpoints/latest.pt"
  local dir="$OUT/${model}_seed${tseed}__$test" out
  out="$dir/n$n.json"
  [ -s "$out" ] && head -c 400 "$out" | grep -q '"status": "complete"' && return 0
  mkdir -p "$dir"
  CUDA_VISIBLE_DEVICES=$((tseed % 2 == 1 ? 0 : 1)) OMP_NUM_THREADS=2 "$PY" -u scripts/evaluate_marl.py \
    --checkpoint "$ckpt" --output "$out" \
    --satellites "$n" --tasks "$tasks" --planes "${PLANES[$n]}" --max-steps 240 \
    --candidate-k 24 --neighbor-k 6 \
    --ephemeris-cache "$SCEN/kepler_n$n.npz" --task-catalog "$CATS/$cat" --eval-task-layout catalog \
    --seed "$seed" --eval-episodes 1 --no-capture-frames --device cuda \
    --no-payload-warmup-cooldown --payload-min-switch-seconds 60 \
    --downlink-total-gbps 1.8 --compression-ratio 0.25 \
    > "$OUT/logs/${model}_seed${tseed}__${test}_n$n.log" 2>&1
}
export -f one; export PY OUT SCEN CATS NEW OLD; declare -p PLANES > "$OUT/.planes"

jobs_list() {
  for model in window_full old_full; do
    for tseed in 701 702; do
      local base=$((tseed == 701 ? 1701 : 2701)) stress=$((tseed == 701 ? 6701 : 7701))
      echo "$model $tseed base 1024 49152 thousand_test_requests.csv $base"
      for t in global_uniform region_clustered event_burst coop_00 coop_10 coop_30 coop_50 density_100; do
        echo "$model $tseed $t 1024 49152 stress_${t}_test_requests.csv $stress"
      done
      echo "$model $tseed density_050 1024 24576 stress_density_050_test_requests.csv $stress"
      echo "$model $tseed density_025 1024 12288 stress_density_025_test_requests.csv $stress"
      echo "$model $tseed base 512 24576 thousand_test_requests.csv $base"
      echo "$model $tseed base 256 12288 thousand_test_requests.csv $base"
      echo "$model $tseed base 128 6144 thousand_test_requests.csv $base"
    done
  done
}
jobs_list | xargs -P "$PARALLEL" -L 1 bash -c 'source "$OUT/.planes"; one "$@"' _
echo "$(date '+%F %T') all done"
