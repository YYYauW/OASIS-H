#!/usr/bin/env bash
set -euo pipefail

# Run from ~/SatMARL after activating the existing satmarl Conda environment.
PRESET="${1:-smoke}"
case "$PRESET" in
  smoke|grid|mechanisms) ;;
  *) echo "Usage: bash scripts/run_joint_probe_server.sh {smoke|grid|mechanisms}" >&2; exit 2 ;;
esac
if [ ! -f scripts/run_joint_probe.py ] || [ ! -d src/sat_marl_env ]; then
  echo "First cd to the SatMARL repository root." >&2
  exit 2
fi
DEVICE="${TEST_DEVICE:-cuda}"
OUT="runs/joint_probe_v1_${PRESET}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
ARGS=(--preset "$PRESET" --output-root "$OUT" --device "$DEVICE" --trust-checkpoints)

python -m unittest discover -s tests -p test_joint_probe.py -v
python -u scripts/run_joint_probe.py preflight "${ARGS[@]}"
if [ ! -f "$OUT/bridge.json" ]; then
  python -u scripts/run_joint_probe.py bridge "${ARGS[@]}"
fi
python -u scripts/run_joint_probe.py run "${ARGS[@]}"
python scripts/summarize_joint_probe.py --output-root "$OUT" --require-complete
