# 原模型联合观测需求与卫星资格交叉测试

本工具只新增评估脚本与结果目录，不改原环境源码、训练流程、权重、原任务目录或原论文结果。任务需求/卫星资格是评估条件；原联合执行、预约、资源和时间判断规则继续调用原环境。实际运行仍必须通过服务器上的原权重桥接检查。

## 1. 两个比例不能混淆

- q：全部请求中，需要多颗不同卫星贡献才能完成的点目标请求比例，判据为 required_observers > 1。包含顺序联合与同时联合，比例固定为 2:1，所需观测卫星数 2、3、4、5 均衡。
- c：全部卫星中，允许参与上述联合请求的卫星比例。其余卫星仍可执行单星任务、下传，并使用原有信息和资源协调功能。c 不是通信开启比例。
- 轨道、可见性、载荷、资源、姿态、时间窗仍由原环境检查。c=100% 不意味着所有任务物理上联合可行。跨时刻曾有足够多候选星，也不证明同步/顺序时序与资源联合可行。

| 星座规模 N | 轨道面 | 任务数（48N） |
| --- | --- | --- |
| 128 | 8 | 6144 |
| 256 | 8 | 12288 |
| 512 | 16 | 24576 |
| 1024 | 32 | 49152 |

保持同一 N 下的基础任务位置、优先级、时间窗、载荷需求、数据量、能耗不变。在原目录完成初始化以后，仅改变任务类型和所需观测卫星数，避免重新生成目录引入场景及随机数变化。q 越高，激活的联合任务集合嵌套。c 越高，资格卫星集合嵌套，并按轨道面/载荷近似分层均衡。每回合的任务分配/资格分配使用独立哈希种子，在训练种子和探针之间共享。

默认四分位网格的数量准确。手动使用其他小数比例时，任务按嵌套目录分块四舍五入，可能比全局四舍五入差少量任务；查看 realized_demand_ratio。资格数为 round(N*c)，查看 realized_support_ratio。能力集合不是跨星座同一物理卫星编号的追踪实验。

## 2. 文件传到服务器

在本机把 satmarl_joint_probe_v1.zip 通过 ToDesk 文件传输放到服务器 /home/yw/SatMARL/。不能通过 SSH 不影响下面命令。

在服务器终端：

```bash
cd /home/yw/SatMARL
conda activate satmarl
unzip -n satmarl_joint_probe_v1.zip
```

`-n` 不覆盖已有同名文件。若以前已经安装其他版本，不要混用旧文件；先核对版本与文件哈希。此包只含下列新文件：

```text
scripts/run_joint_probe.py
scripts/joint_probe_env.py
scripts/summarize_joint_probe.py
scripts/run_joint_probe_server.sh
tests/test_joint_probe.py
docs/joint_probe_server_zh.md
```

若没有 unzip，可用 Python 标准库（仅第一次安装，先确认这些新文件不存在）：

```bash
python -m zipfile -l satmarl_joint_probe_v1.zip
python -m zipfile -e satmarl_joint_probe_v1.zip .
```

脚本默认读取以下原文件，缺失会在长跑前报出具体路径：

```text
runs/thousand_paper_suite/training/full/seed_701/checkpoints/latest.pt
runs/thousand_paper_suite/training/full/seed_702/checkpoints/latest.pt
runs/thousand_paper_suite/catalogs/thousand_test_requests.csv
runs/thousand_paper_shared/scenario/kepler_n128.npz
runs/thousand_paper_shared/scenario/kepler_n256.npz
runs/thousand_paper_shared/scenario/kepler_n512.npz
runs/thousand_paper_shared/scenario/kepler_n1024.npz
```

使用的是自己的可信原 checkpoint。PyTorch checkpoint 反序列化可能执行 pickle 内容，不要用这个工具加载来源不明的模型。启动脚本中的 --trust-checkpoints 表示确认这一点。

## 3. 先试跑，再后台跑完整矩阵

先执行：

```bash
bash scripts/run_joint_probe_server.sh smoke
```

依次运行本地回归测试、文件与哈希预检、原目录桥接、端点测试、汇总审计。

- 桥接：该预设第一个规模/第一个训练种子，在完全原目录和 c=100% 下，比较原环境+原 build_policy 与无操作封装。逐步核对观测、动作、奖励、终止条件及最终任务状态。出现 `BRIDGE PASSED` 才继续。它证明当前服务器源码上的封装一致性，不证明服务器源码等同历史归档源码。
- smoke：N=128，q∈{0,1}，c∈{0,1}，两个训练种子各 1 回合，共 8 个测试回合。每回合仍为原 240 步，另有桥接运行开销，不是瞬间完成的 --help 检查。
- 完成时必须看到 `status: complete`；如果是 incomplete/needs_review，先看 summary.json 或报错，不进入长跑。

完成 smoke 后：

```bash
mkdir -p runs/joint_probe_logs
LOG="runs/joint_probe_logs/grid_$(date +%Y%m%d_%H%M%S).log"
nohup bash scripts/run_joint_probe_server.sh grid > "$LOG" 2>&1 < /dev/null &
echo "PID=$!"
echo "LOG=$LOG"
tail -n 60 -f "$LOG"
```

`Ctrl+C` 只退出当前 tail 查看，不会终止 nohup 后台测试。请不要对后台 Python PID 使用 kill，除非确实要停止测试。

grid：4 种规模 × 5 个 q × 5 个 c × 2 份训练种子模型 × 10 个评估回合 = **2000 回合**。q/c 均为 0、0.25、0.5、0.75、1。只跑原 Full，不重训。默认串行，先保守使用一张可见 GPU；可在命令前设 `CUDA_VISIBLE_DEVICES=1` 选另一张卡，不要无意启动两个相同输出根目录的进程。默认不承诺耗时。

仅 CPU 可在启动前执行 `export TEST_DEVICE=cpu`；GPU默认 cuda。改变设备后应使用新的输出目录，不能混合已冻结的协议。

## 4. 原模型机制测试

建议主矩阵结束后再跑：

```bash
LOG="runs/joint_probe_logs/mechanisms_$(date +%Y%m%d_%H%M%S).log"
nohup bash scripts/run_joint_probe_server.sh mechanisms > "$LOG" 2>&1 < /dev/null &
echo "PID=$!"
echo "LOG=$LOG"
tail -n 60 -f "$LOG"
```

机制预设：N∈{512,1024}，q∈{0,0.5,1}，c∈{0.25,0.5,1}，2 个训练种子，10 回合，6 个推理变体，共 **2160 回合**。c=0 的结构不可能边界已经在 grid 中覆盖，机制预设不再重复全部零资格格子。

| 推理变体 | 同一原权重上的评估干预 |
| --- | --- |
| full | 完整原推理流程 |
| neighbors_off | 只置零显式邻星状态与邻星平均动作输入；保持6槽维度，任务因子/弱均值场仍保留 |
| factor_off | 置零任务因子消息输入 |
| weak_off | 置零弱均值场输入 |
| bids_off | 不提交策略 logit bid，使用原环境默认仲裁路径；不是把所有bid设为0 |
| reservations_off | 评估配置关闭原预约开关，不改变其他执行规则 |

后五者是单独的测试时干预。没有训练新的模型，没有替换成另行训练的 no_* 模型。critic分解、训练期时间折扣和机会平衡不作为运行时关闭探针，因为训练影响已在权重中，不可用这种方式回溯消除。

默认只是机制重点切片，不是全部100条件的机制矩阵。如果需要完整机制交叉，可自定义以下共同参数，并依次 preflight、bridge、run：

```bash
ARGS=(--preset grid --probes full,neighbors_off,factor_off,weak_off,bids_off,reservations_off --output-root runs/joint_probe_v1_all_probes --device cuda --trust-checkpoints)
python scripts/run_joint_probe.py preflight "${ARGS[@]}"
python scripts/run_joint_probe.py bridge "${ARGS[@]}"
python scripts/run_joint_probe.py run "${ARGS[@]}"
```

这会是 **12000 回合**，默认并未启动。命令可自行包入 nohup 脚本。不要只为“全”而忽略计算成本。

## 5. 查看、恢复、打包

主矩阵状态与统计：

```bash
python -m json.tool runs/joint_probe_v1_grid/progress.json
python scripts/summarize_joint_probe.py --output-root runs/joint_probe_v1_grid
```

输出：

- manifest.json：条件列表、checkpoint/轨道缓存/目录/源码SHA-256、种子和协议。
- bridge.json：当前源码的无操作封装一致性结果。
- jobs/条件名/episode_000.json：每回合独立原始指标、元数据、初始场景指纹和动作序列哈希。
- episodes.csv：逐回合明细。
- grouped.csv：每个训练种子的回合统计，以及完整训练种子均值的等权描述统计。
- paired_deltas.csv：相同场景/标签/资格集合下 full−probe 差值。grid只有full，所以此表可能无差值记录。
- summary.json：缺失、无效记录、配对与资格审计。

外部中断后重复完全相同启动命令，已完成的回合会跳过。源码、协议、原模型或输入文件改变时，会拒绝混用原输出目录，应另选目录。若系统强制终止留下 runner.lock，先查看其中PID并确认该进程已退出，再把这一个锁文件重命名保存；不能直接删除仍在运行进程的锁。

```bash
cat runs/joint_probe_v1_grid/runner.lock
ps -p 上面显示的PID -o pid,etime,args
# 仅确认该进程已退出后执行，保留旧锁以便追溯：
mv -n runs/joint_probe_v1_grid/runner.lock runs/joint_probe_v1_grid/runner.lock.stale
bash scripts/run_joint_probe_server.sh grid
```

两轮都汇总完成后打包新结果（不重复打包原模型）：

```bash
tar -czf "satmarl_joint_probe_results_$(date +%Y%m%d_%H%M%S).tar.gz" \
  runs/joint_probe_v1_smoke \
  runs/joint_probe_v1_grid \
  runs/joint_probe_v1_mechanisms \
  runs/joint_probe_logs
```

再通过 ToDesk 传回本机。若只完成部分轮次，打包实际存在的目录并明确是部分结果。

## 6. 结果怎样解释

首先看完成任务优先级总和、单星/联合任务完成数及各自请求分母的完成率、每星收益、下传数据、冲突和无效动作。q=0时联合完成率为NA，不记0；q=1时单星完成率同理。

过程指标：合法候选边数量、联合请求动作数量、累计观测承诺贡献、部分进度丢失、任务开始但未完成、预约创建/提交/过期。原环境在 commit 阶段记账，这些不单独证明物理时间已经执行完毕。不同回合、任务类别、所需2/3/4/5星分层记录，避免仅看一个总量。

`joint_tasks_with_enough_distinct_valid_candidates` 只是策略轨迹上“跨时刻曾出现足够多不同合法候选星”的覆盖指标，受原候选Top-K与当前资源状态影响；不是独立的全轨道联合可行性分母，也没有验证这些候选能在共同时间窗内组合。未实现全局物理联合可行性枚举。

同一个 N/q/c/训练种子/回合/资格集合，比较 Full−各探针的收益和联合完成率差值。正收益差表示Full更高，但冲突等代价指标差值为正不表示更好。置零输入会产生分布偏移，只支持冻结策略的依赖/敏感性结论，不能替代重训消融，更不能保证后续修改收益不降。

两个训练种子是两次训练重复，不能把2×10评估回合声称为20个独立训练种子。评估使用新的917001起始种子而非历史结果种子；不把新q=0.30标签场景误称为原30%目录复现。原目录桥接应使用 q=original，不重新分配标签。

q=0 时各c在同一探针下应等价；c=0且q>0时联合完成应为0。q=1、c=0是全部观测请求无资格执行的边界。q上升导致单任务所需资源上升、c下降导致可用参与星减少，都不自动等于协同机制失败。两种比例分母不同，不能用c<q直接判断不可行。

实际wall_seconds包含初始化、模型构造、诊断、仿真和决策，不是纯神经网络推理时延，不能直接与旧日志作算法加速比较。源代码邻域选择没有真实星间链路时延/丢包模型，本测试也没有新增通信物理模型。

## 7. 本机验证边界

交付前已完成真实环境上的无权重回归测试与脚本检查；未在本机反序列化用户原checkpoint，也未在服务器运行正式矩阵。原权重与GPU环境的实际兼容性由服务器的桥接+smoke确认，不能把本地检查称为已完成实验。
