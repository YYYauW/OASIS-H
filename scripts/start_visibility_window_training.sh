#!/usr/bin/env bash
# Retrain `full` with access-window input; hyper-parameters copied from
# runs/thousand_paper_suite/training/full/seed_701/metrics.json (only --visibility-window-input added).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=/home/yw/miniconda3/envs/satmarl/bin/python
ROOT=runs/visibility_window_v1/training/full
launch() {
  local seed=$1 gpu=$2
  mkdir -p "$ROOT/seed_$seed"
  CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 nohup setsid "$PY" -u scripts/train_oasis.py \
    --satellites 512 \
    --tasks 24576 \
    --planes 16 \
    --max-steps 240 \
    --candidate-k 24 \
    --neighbor-k 6 \
    --task-layout catalog \
    --ephemeris-cache /home/yw/SatMARL/runs/thousand_paper_shared/scenario/kepler_n512.npz \
    --task-catalog /home/yw/SatMARL/runs/thousand_paper_suite/catalogs/thousand_train_requests.csv \
    --curriculum-visible-fraction 0.85 \
    --curriculum-ground-track-jitter-deg 5.0 \
    --curriculum-time-jitter-steps 3 \
    --curriculum-payload-match-probability 0.8 \
    --min-observation-elevation-deg 3.0 \
    --step-duration-seconds 30.0 \
    --point-observation-seconds 5.0 \
    --area-task-fraction 0.0 \
    --area-observation-seconds 20.0 \
    --area-coverage-threshold 0.95 \
    --area-coverage-samples 512 \
    --area-min-marginal-coverage 0.01 \
    --area-min-cooperative-satellites 2 \
    --area-max-required-strips 8 \
    --area-outside-penalty-weight 1.0 \
    --area-redundancy-penalty-weight 0.6 \
    --fov-deg 45.0 \
    --max-off-nadir-deg 45.0 \
    --optical-min-sun-elevation-deg 8.0 \
    --min-task-window 8 \
    --max-task-window 32 \
    --planning-lookahead-steps 30 \
    --coalition-reservations \
    --reservation-ttl-steps 2 \
    --reservation-failure-penalty -0.05 \
    --cooperative-observers-min 2 \
    --cooperative-observers-max 5 \
    --weak-mean-field \
    --factorized-critic \
    --scenario-seed-cycle 0 \
    --episodes 300 \
    --hidden-dim 128 \
    --architecture hierarchical_coalition_graph \
    --graph-factor-messages \
    --learned-resource-bids \
    --slow-interval 8 \
    --slow-intent-dim 64 \
    --hidden-layers 2 \
    --activation relu \
    --layer-norm \
    --lr 0.0003 \
    --weight-decay 0.01 \
    --gamma 0.97 \
    --gae-lambda 0.95 \
    --opportunity-gae \
    --opportunity-balancing \
    --semantic-opportunity-balancing \
    --no-adaptive-curriculum \
    --curriculum-end-fraction 0.15 \
    --target-opportunity-rate 0.12 \
    --curriculum-feedback-gain 1.5 \
    --clip-coef 0.2 \
    --value-clip-coef 0.2 \
    --entropy-coef 0.01 \
    --value-coef 0.5 \
    --update-epochs 4 \
    --minibatch-size 2048 \
    --min-decision-samples 4096 \
    --max-buffered-episodes 2 \
    --normalize-advantages \
    --reward-scale 1.0 \
    --reward-clip 10.0 \
    --grad-clip 10.0 \
    --metrics-every 1 \
    --progress-every-steps 10 \
    --checkpoint-every 10 \
    --tensorboard \
    --visibility-window-input \
    --seed "$seed" \
    --run-dir "$ROOT/seed_$seed" \
    --resume \
    --device cuda > "$ROOT/seed_$seed/train.log" 2>&1 < /dev/null &
  echo "seed $seed -> GPU $gpu pid $!"
}
launch 701 0
launch 702 1
