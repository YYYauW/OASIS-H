# 窗口版基线：训练 + 12 小时测试（一条命令）

把 MLP-Opportunity、IPPO、MAPPO、QMIX、PS-DQN 按新版（可见窗口输入）OASIS-H 的方式训练，训练完自动按之前窗口版的 12 h 设定测试，两张卡同时跑。

## 一、运行

```bash
cd /home/yw/SatMARL_viswin
unzip -o ~/twelve_hour_baselines.zip -d ~/
cp ~/twelve_hour_baselines/scripts/* scripts/
nproc; free -g          # 看一下 CPU 核数和内存

EPISODES=100 nohup bash scripts/run_window_baselines_pipeline.sh > runs/window_baselines_pipeline.log 2>&1 &
tail -f runs/window_baselines_pipeline.log     # Ctrl+C 只是退出查看，不会停止运行
```

跑完后结果在 `runs/twelve_hour_window_baselines_ep100/twelve_hour_comparison.md`，日志最后也会打印这张表。

## 二、流程做了什么

| 步骤 | 内容 |
|---|---|
| 1. 补开关 | 给 `train_ppo.py`、`train_qmix.py`、`train_dqn.py` 加上 `--visibility-window-input`。参数定义原样复制自 `train_oasis.py`，并在 `make_config` 里传给 `EnvConfig`，其他代码不动。原文件备份为 `*.bak_window_input`。已经加过的文件不会重复修改。 |
| 2. 冒烟训练 | 10 个任务（5 个方法 × 种子 701、702）各训练 1 回合，放在 `runs/visibility_window_v1_smoke/`，几分钟内确认训练能跑通。 |
| 3. 评测探针 | 用冒烟检查点和窗口版 12 h 设定（128 星）各走 1 步，确认测试脚本能读取新检查点、网络输入维度一致。 |
| 4. 训练 | 10 个任务同时开跑，每张卡 5 个，回合数为 `EPISODES`。 |
| 5. 12 h 测试 | 参考结果为 `runs/horizon12h/evaluation/window_full_seed701/702` 中 128–1024 星的结果。环境配置、评测种子、星历、任务目录、步数都取自参考结果，跑前探针、跑后核对，规则与之前的 12 h 测试脚本相同。每张卡同时跑 5 个，从最大的规模开始。 |

**训练设置怎样与新版 OASIS-H 保持一致：**
- **环境参数**：各训练脚本 `make_config` 里用到的所有环境参数，都显式设为新版 OASIS-H 检查点里记录的值，包括 `--visibility-window-input`、星历、训练任务目录、512 星、240 步、课程参数等。各脚本的命令行默认值不同，例如 `curriculum_visible_fraction`，PPO/QMIX/DQN 默认 0.0，OASIS 默认 0.85，所以不能依赖默认值。
- **算法参数**：与原论文实验脚本 `run_thousand_paper_suite.py` 对各方法的设置相同。
- **命令检查**：每条命令启动前都会用对应训练脚本自己的参数定义解析一遍，参数名或取值不对会立即报错。
- **训练后核对**：检查每个检查点的回合数、`visibility_window_input=True`，以及训练环境是否与 OASIS-H 一致。
- **回合减少时**：QMIX 和 PS-DQN 的探索率衰减步数按回合比例缩短（100 回合时由 50000 步缩为约 16667 步），保证训练结束时探索率降到与 300 回合相同的水平。
- **CPU 线程**：每个任务的线程数设为 CPU 核数 ÷ 并行任务数，避免 10 个任务互相抢 CPU。

## 三、可调参数（写在命令前面）

| 变量 | 默认 | 说明 |
|---|---|---|
| `EPISODES` | 100 | 训练回合数（OASIS-H 为 300） |
| `SEEDS` | 701,702 | 训练种子，与 `window_full_seed701/702` 对应；只跑一个种子可设为 `702` |
| `GPUS` | 0,1 | 使用的卡 |
| `TRAIN_JOBS_PER_GPU` | 5 | 每张卡同时训练的任务数 |
| `EVAL_JOBS_PER_GPU` | 5 | 每张卡同时测试的任务数 |
| `SKIP_SMOKE` | 0 | 重跑时设为 1，跳过第 2、3 步 |

例如只跑种子 702、训练 50 回合：`SEEDS=702 EPISODES=50 nohup bash scripts/run_window_baselines_pipeline.sh > runs/window_baselines_pipeline.log 2>&1 &`

## 四、中断与失败

- **中断后**：用同一条命令加 `SKIP_SMOKE=1` 重跑。已完成并通过检查的训练和测试会跳过，只补跑缺的部分。
- **某个方法训练失败**：其余方法照常进入测试，日志里会提示。失败原因看 `runs/visibility_window_v1/logs/train_<方法>_seed<s>.log`，修好后同样加 `SKIP_SMOKE=1` 重跑即可。
- **训练汇总**：`runs/visibility_window_v1/window_baselines_train_report.csv`。

## 五、输出

| 位置 | 内容 |
|---|---|
| `runs/visibility_window_v1/training/<方法>/seed_<s>/` | 检查点、训练日志、`launcher_command.txt`（实际训练命令） |
| `runs/visibility_window_v1/window_baselines_train_plan.json` | 全部训练命令 |
| `runs/twelve_hour_window_baselines_ep<E>/twelve_hour_comparison.md` | 按规模分表：完成数、完成数 / 可服务数、总收益、平均优先级、下传量、ρ、冲突、单个 episode 耗时、OASIS-H 相对提升；“Train ep.” 列标明训练回合数 |
| `…/twelve_hour_comparison.csv`、`…_by_method.csv`、`…_all_metrics.csv` | 明细、按种子平均、全部指标 |
| `…/<方法>/seed_<s>/n<N>/` | 每个测试的完整结果、`schedule.csv`（执行方案）、核对结果 |

## 六、耗时（粗估）

新版 OASIS-H 训练 300 回合约 11 h（两个任务并行），约每回合 2.2 min。10 个任务同时训练时，单个任务的速度主要取决于 CPU 核数，核数足够的话，100 回合约 4–6 h。12 h 测试共 40 个任务（5 方法 × 2 种子 × 4 规模），1024 星单个约 3 h，两卡各 5 个并行，约 5–8 h。总计大约半天。

## 七、注意

1. **回合数不同。** 基线只训练 `EPISODES` 回合，OASIS-H 是 300 回合，对比偏向 OASIS-H，适合先看趋势。论文最终结果建议基线也训练 300 回合：先把 `runs/visibility_window_v1/training/` 下五个基线目录改名备份，再用 `EPISODES=300 SKIP_SMOKE=1` 重跑。
2. **计时。** 满负荷并行时单个 episode 的耗时会变长，不能和 OASIS-H 的耗时直接比较。完成数、收益等指标不受影响。
3. **内存。** 12 h 测试开始时会同时跑 10 个 1024 星任务。如果 `free -g` 显示内存紧张，把 `EVAL_JOBS_PER_GPU` 改成 2 或 3。

## 八、单独使用其中的脚本

- **只补开关**：`python scripts/patch_window_input_trainers.py`（只显示改动），加 `--apply` 写入。
- **只训练**：`python scripts/train_window_baselines.py --episodes 100 --gpus 0,1 --jobs-per-gpu 5 --resume`，加 `--dry-run` 只列命令。
- **只做 12 h 测试**：
  ```bash
  python scripts/run_twelve_hour_baselines.py \
    --reference runs/horizon12h/evaluation/window_full_seed701 runs/horizon12h/evaluation/window_full_seed702 \
    --gpus 0,1 --jobs-per-gpu 5 --run-root runs/twelve_hour_window_baselines --resume
  ```
  加 `--dry-run` 预演，加 `--probe-only` 只做兼容性探针，加 `--summary-only` 只重新汇总。

## 九、本地验证情况

本地没有 torch 和服务器代码，验证方式如下：

- **补丁**：在仓库 v3 分支真实的 `train_ppo.py`、`train_qmix.py`、`train_dqn.py` 上测试过，修改后能编译，备份与原文件一致，重复执行不会再改。
- **训练命令**：用这三个训练脚本加上 `train_oasis.py` 的真实参数定义检验，全部通过，各环境参数解析后与你贴出的 OASIS-H 训练参数逐项相同。
- **全流程**：用同接口的替身训练脚本和评测环境，从补丁一直跑到出表全部通过。故意让 QMIX seed702 训练失败时，其余方法照常完成测试；修好后重跑，只补训 QMIX seed702，也只补测了 QMIX。

真实训练和测试需要在服务器上运行。
