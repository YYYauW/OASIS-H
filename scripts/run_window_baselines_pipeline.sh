#!/usr/bin/env bash
# 窗口版基线：补窗口输入开关 -> 冒烟训练 -> 评测兼容性探针 -> 少回合训练（两卡并行）-> 12 h 测试（窗口版设定）-> 汇总
# 用法（在仓库根目录）：  EPISODES=100 bash scripts/run_window_baselines_pipeline.sh
set -euo pipefail
cd "$(dirname "$0")/.."

EPISODES=${EPISODES:-100}                 # 训练回合数（OASIS-H 为 300）
SEEDS=${SEEDS:-701,702}                   # 与 window_full_seed701/702 对应
GPUS=${GPUS:-0,1}
TRAIN_JOBS_PER_GPU=${TRAIN_JOBS_PER_GPU:-5}   # 5 个方法 x 2 个种子 = 10 个训练任务，一次全部开跑
EVAL_JOBS_PER_GPU=${EVAL_JOBS_PER_GPU:-5}     # 12 h 测试每张卡同时跑的任务数
EVAL_ROOT=${EVAL_ROOT:-runs/twelve_hour_window_baselines_ep${EPISODES}}
SKIP_SMOKE=${SKIP_SMOKE:-0}                   # 重跑时设为 1，跳过第 2、3 步
PY=${PYTHON:-python}
REF_DIRS=""
for s in ${SEEDS//,/ }; do REF_DIRS="$REF_DIRS runs/horizon12h/evaluation/window_full_seed$s"; done

echo "== [1/5] 给 train_ppo/qmix/dqn 补上 --visibility-window-input"
$PY scripts/patch_window_input_trainers.py --apply

if [ "$SKIP_SMOKE" != "1" ]; then
    echo "== [2/5] 冒烟训练：每个任务 1 回合（runs/visibility_window_v1_smoke）"
    $PY scripts/train_window_baselines.py --smoke --seeds "$SEEDS" --gpus "$GPUS" --jobs-per-gpu "$TRAIN_JOBS_PER_GPU"

    echo "== [3/5] 评测兼容性探针：冒烟检查点 + 窗口版 12 h 设定（128 星，只走 1 步）"
    $PY scripts/run_twelve_hour_baselines.py --reference $REF_DIRS --training-seeds "$SEEDS" \
        --model-root runs/visibility_window_v1_smoke/training --satellites 128 \
        --run-root runs/window_baselines_smoke_eval --probe-only --gpus "$GPUS" --probe-jobs-per-gpu "$TRAIN_JOBS_PER_GPU"
else
    echo "== [2-3/5] 跳过冒烟检查"
fi

echo "== [4/5] 训练：$EPISODES 回合（runs/visibility_window_v1/training/<方法>/seed_<s>）"
if ! $PY scripts/train_window_baselines.py --episodes "$EPISODES" --seeds "$SEEDS" --gpus "$GPUS" \
        --jobs-per-gpu "$TRAIN_JOBS_PER_GPU" --resume; then
    echo "!! 有训练任务失败，只测试训练成功的方法（见 runs/visibility_window_v1/window_baselines_train_report.csv）"
fi
METHODS=$(tr -d '[:space:]' < runs/visibility_window_v1/window_baselines_train_ok.txt)
if [ -z "$METHODS" ]; then echo "!! 没有训练成功的方法，停止"; exit 1; fi

echo "== [5/5] 12 h 测试（窗口版设定）：$METHODS"
$PY scripts/run_twelve_hour_baselines.py --reference $REF_DIRS --training-seeds "$SEEDS" --methods "$METHODS" \
    --gpus "$GPUS" --jobs-per-gpu "$EVAL_JOBS_PER_GPU" --probe-jobs-per-gpu "$EVAL_JOBS_PER_GPU" \
    --run-root "$EVAL_ROOT" --resume

echo "== 完成：$EVAL_ROOT/twelve_hour_comparison.md"
cat "$EVAL_ROOT/twelve_hour_comparison.md"
