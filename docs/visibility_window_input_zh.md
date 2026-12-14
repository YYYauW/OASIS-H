# 可见窗口作为策略输入（visibility_window_input）与太阳高度角排查

工作目录：`/home/yw/SatMARL_viswin`（git worktree，分支 `agent/visibility-window-input`）。
原目录 `/home/yw/SatMARL` 未改动：正在运行的 `full_day_seed701_5scenes_contactfix` 评估会校验
`env.py / event_transmission.py / orbital.py / marl_common.py` 等源码哈希，原地修改会让其排队作业失败。

## 1. 排查到的问题

| # | 问题 | 影响 | 处理 |
|---|---|---|---|
| 1 | `sun_unit_ecef` 用单正弦赤纬、无时差方程 | 太阳方向误差全年最大 4.2°，2026-08-01 为 1.6°；与 8° 光学阈值相比不可忽略 | 改为 NOAA 低精度太阳模型（赤纬约 0.02°，经度约 0.1°） |
| 2 | 事件环境（24 h）候选短名单只检查仰角/侧摆，**不检查太阳高度角**、载荷、分辨率/幅宽、滚动/俯仰 | 128 星前 40 个事件：1305 个候选槽位中仅 474 个可行，188 个仅因光照不足被拒；暗区目标挤占可行目标 | 候选由可见窗口生成：506 个槽位中 488 个可行，光照拒绝为 0，可行选项反而更多，速度约 2 倍 |
| 3 | 请求时间窗与光照/过顶无关地随机放置 | 训练目录 24576 个请求中仅 **7127（29%）** 物理上可服务；14745 个光学请求里 **8261（56%）** 在整个请求窗内目标太阳高度角 < 8°。24 h 事件场景（N=128, M=2000）仅 18.5% 可服务、56.5% 光学请求全程处于暗区 | 不改需求目录（保持可比），新增 `servable_point_tasks`、`completed_over_servable` 指标 |
| 4 | 面目标在 offset=0 时使用请求中心缓存的太阳高度角，而实际指向点已移到未覆盖质心 | 面目标光照判断偏差（当前训练 area_task_fraction=0，未触发） | offset=0 的面目标改为按实际指向点计算 |
| 5 | 合成布局 `_sample_curriculum_task`：锚定卫星非光学时直接返回、之后有 12% 概率重抽为光学，未做光照检查 | 仅影响合成课程布局；目录训练不受影响 | 记录，未改 |

## 2. 可见窗口

`src/sat_marl_env/visibility.py` 在每回合 reset 时从星历一次性计算：

- **成像窗口**：(卫星, 目标) 上所有静态约束同时满足的最大连续采样段——请求时间窗、仰角 ≥ 3°、侧摆 ≤ 45°、滚动/俯仰包络、等效分辨率与幅宽、载荷类型、光学目标太阳高度角 ≥ 阈值。
- **星地接触窗口**：仰角在 [min, max] 内的连续段。

动态约束（机动时间、能量、存储、载荷预热）仍由 `_plan_task` 判定。步进环境的采样间隔等于决策步（30 s），与 `_plan_task` 完全一致：1500 对抽样中限制/不限制窗口的可行性判断 0 处不一致。事件环境按 30 s 轨道缓存采样，候选判断前后各放宽一个采样间隔；短于 30 s 的擦边窗口可能漏掉。

## 3. 新增输入（仅 `--visibility-window-input` 打开时）

自身特征 +5（24→29）：当前开放窗口数、距下一窗口开启时间、前瞻内窗口数、距下次星地接触时间、当前接触剩余时间。

候选任务特征 +8（24→32）：距窗口开启、窗口剩余、窗口长度、本星后续窗口数、剩余可观测卫星数（对数归一）、稀缺度（仍需观测星数/剩余可观测星数）、窗口内最小太阳高度角余量、窗口峰值仰角。

候选短名单由窗口生成（替代逐步传播扫描）。新特征追加在末尾，原有按下标读取的图消息与弱平均场特征不受影响；模型宽度由环境的 `self_dim/task_dim` 传入，评估时从观测推断。旧检查点（24/24）在默认关闭时照常加载。

## 4. 重新训练

```bash
cd /home/yw/SatMARL_viswin
bash scripts/start_visibility_window_training.sh
```

超参数逐项复制自 `runs/thousand_paper_suite/training/full/seed_701/metrics.json`，仅增加 `--visibility-window-input`；太阳模型同时更新。seed 701→GPU0，702→GPU1，输出 `runs/visibility_window_v1/training/full/seed_70x/`，支持 `--resume`。每步约 0.6 s（原约 1.8 s）。

评估（步进环境）：

```bash
python scripts/evaluate_marl.py \
  --checkpoint runs/visibility_window_v1/training/full/seed_701/checkpoints/latest.pt \
  --output runs/visibility_window_v1/evaluation/full_seed701_n512 \
  --ephemeris-cache /home/yw/SatMARL/runs/thousand_paper_shared/scenario/kepler_n512.npz \
  --task-catalog /home/yw/SatMARL/runs/thousand_paper_suite/catalogs/thousand_test_requests.csv \
  --satellites 512 --planes 16 --tasks 24576 --eval-episodes 20 --seed 1701 --no-capture-frames
```

注意：新太阳模型改变了物理环境，旧模型结果与新模型比较时应在同一（新）环境下重新评估旧模型，而非直接引用历史数字。

## 5. 未完成

- 仅重训 `full`（seed 701/702）；消融与基线、seed 703 未重训。
- `fast_slow_graph` 的 `slow_strategy_features` 仍按 24/24 宽度切片，启用窗口输入时不可用于该架构。
- 事件环境评估入口（`run_transmission_accelerated.py`）尚未接入新检查点。

## 6. 测试阶段载荷物理（训练不变）

训练仍使用默认载荷模型（预热 35 s、冷却 30 s，无开关机间隔）。测试时由 `evaluate_marl.py` 覆盖：

- `--no-payload-warmup-cooldown`：预热时间、预热能耗、冷却时间均置 0；
- `--payload-min-switch-seconds S`：两次载荷开关机（开→关或关→开）之间至少间隔 S 秒（新配置项
  `payload_min_switch_interval_seconds`，默认 0 不启用）。载荷关闭后需等满间隔才能再次开机，规划时据此推迟最早观测时刻；
  空闲关机也需距上次开机满间隔。

评估队列：`SWITCH_GAP=60 bash scripts/queue_visibility_eval.sh`，结果在
`runs/visibility_window_v1/evaluation/testphys_gap60s/`，各规模并行运行。改用其他间隔值时会写入新的目录，互不覆盖。
旧的、仍含预热/冷却的旧模型 n512 结果保留在 `evaluation/old_full_seed70x_newsun_stdpayload/`。
