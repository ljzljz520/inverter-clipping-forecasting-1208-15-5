# 逆变器截顶标注预测工作台

纯标准库（无第三方依赖）的逆变器截顶（clipping）打标签与训练工作台。数据确定性可复现，
支持「集中训练」与「两个席位拆分训练」两种跑法，并保持两者数值等价。

## 快速开始

```bash
python3 -m inverter_workbench.cli          # 打印人类可读报告（含限发核查台）
python3 -m inverter_workbench.cli --json   # 机器可读 JSON
python3 -m inverter_workbench.cli --bench  # 附带 2 核吞吐基准
python3 -m inverter_workbench.cli --acceptance   # 限发核查全量验收闸门（含 80 万时段性能）
python3 -m inverter_workbench.cli --case SEAL-001  # 钻取单起封样事件：同屏证据 + 功率曲线
python3 -m unittest discover -s tests -v   # 测试（51 项）
```

## 数据集（`inverter_workbench/data.py`）

- **40 段限发样本**（`curtailment`）：高辐照 + 调度上限，输出被压在 cap 上，`cap_adjustment`。
- **40 段自然平顶样本**（`natural_plateau`）：云影过境把辐照拉低并保持平坦，无 cap，`cloud_shadow`。
- **1 段截顶阈值随温度变化的样本**（`cap_temperature`, 50 个读数）：上限随温度变化，
  且**变更发生在一批读数过半之后**（`change_index = 26 > 50/2`）。变更前是高上限（输出不受限），
  变更后是低下限（输出被压住），因此读数落在上限边缘两侧。
- **未截顶留出集**（`holdout`）：从不参与训练，仅用于参考比对。

所有数据由固定 LCG 种子生成，跨机、跨 Python 版本逐位可复现。

## 训练（`inverter_workbench/trainer.py`）

- 集中训练：单席位对每批有效样本求梯度、求均值、更新一次 → 一个「步」。
- 两席位训练：同一份初始权重，样本按奇偶拆到两个席位（两种原因都各自出现），
  每席位算**部分梯度求和**再聚合更新。因此等价于集中训练（仅浮点求和顺序差异）。
- **空批次守卫**：每批先做有效性过滤；若过滤后为空，**步号绝不前进**（只计入
  `empty_batches_skipped`）。末尾追加的整批无效样本会走到这条分支。批次大小自适应，
  使得恰好 3 个真实批次用完 3 步预算，之后才遇到末尾空批次。
- 从 `INIT_WEIGHTS` 出发，**连续 3 步**更新。

## 校验与指标（`inverter_workbench/metrics.py`）

- **留出误差**：两席位 vs 集中训练（同一初始权重、3 步）在**未截顶留出点**上的最大绝对误差，
  目标 `< 0.025 kW`。实测 ~0（参数差 5.5e-17）。
- **上限边缘两侧推断计数**：每个读数按「预测未截顶出力是否超过该读数的上限」分到
  上限之上 / 之下；同批分别统计两侧的推断次数。
- **实际发布可用电量**：证据感知策略（`cap_adjustment` 发布可回收的未截顶余量，其余发布实测出力）
  对比朴素策略（一律发布实测出力），并给出回收的余量。

## 标注（`inverter_workbench/labeler.py`）

同一个平顶可能来自**上限调值**或**真实云影**。标注在每条记录上**同时保留两类证据**：
未截顶预测、实测出力、残差、局部平坦度、辐照及其相对局地参考的落差、cap 与
`observed_minus_cap`、温度、以及判定原因 `cause_reason`，从而让下游能区分两者。

标注使用收敛的最小二乘拟合（`fit_least_squares`）作为未截顶出力面参考；
3 步 SGD 运行刻意很小，仅用于证明集中 / 两席位等价性。

## 吞吐（`inverter_workbench/benchmark.py`)

2 核基准：每个「有效时间点」都确实通过过滤并参与一次梯度计算与更新。
目标 ≥ 9000 有效点/秒；本机实测约 ~2.4M 点/秒。

## 限发事件核查台（`inverter_workbench/dispatch.py` + `sealed.py`）

值班员沿功率曲线上的异常平顶下钻，在同一屏上对照三类证据：
**调度通知**（通知编号、限发值、时间窗覆盖）、**设备额定上限**
（`rated_capacity_kw`）、**实际发电量**（平顶电平、平坦度、逐时段实测），
并由收敛最小二乘拟合的**未限发功率模型**给出反事实出力。

判定规则（`adjudicate`，证据不闭合一律降级）：

- `dispatch_curtailment`（调度限发，进入补偿申领通道）：存在覆盖整窗
  （覆盖 ≥ 80%）且电站一致的调度通知；实测平顶与通知限发值吻合
  （≤ 0.05 kW）；通知限发值才是低于设备额定的绑定上限；模型平均差额
  ≥ 0.03 kW 且预测高于通知值。
- `pending_review`（先标待查）：有通知但证据冲突——窗口覆盖不足、平顶不
  跟踪通知值、通知上限高于设备额定、平顶其实贴设备额定、或模型看不出
  实质性限发差额。`claimable_energy_kwh` 记 0，公式参考电量留档。
- `natural_saturation` / `natural_plateau`（坚决拦截）：**根本没有下发
  通知**的自然平顶——贴设备额定的逆变器自身饱和，或云影拉低辐照的自然
  平顶——永不进入限发补偿通道。

补偿电量使用统一差额公式（kWh）：

```
E_claim = dt_hours * Σ_t max(0, P_unclipped(t) − P_observed(t))
```

### 48 次封样校验包（`tests/fixtures/sealed_package_48.json`）

固定种子 `20261211` 生成、与代码构建结果逐字节一致的 48 件封样
（`build_sealed_package`）：20 件证据闭合的调度限发、12 件无通知的设备
额定自然饱和、10 件无通知的云影自然平顶、6 件有通知但证据不闭合的待查
（覆盖/限值错配/无模型差额/电站错配各有分支）。封样清单内含标准答案
`manifest.expected`，测试逐件核对判定与资格。

### 批次混合与顺序不变性

`verify_cases` 把带通知窗口与自然饱和窗口拍平成**同一个无状态推理批次**
（模型逐时段独立打分），再按件号、按窗口时间序归组差额台账。因此：

- 混合批次每件事件的估算电量与 `review_case` 单站推理**逐位相同**
  （验收红线 ≤ 0.03 kWh，实测差为 0）；
- 用固定种子打乱电站/件号排列（含整站块重排）后，每件电量差仍为 0，
  够格件号集合完全一致；
- `reverse_recompute` 仅用差额台账、按差额公式反推合格件号列表，与批次
  上报的 `eligible_case_ids` **同序、逐件严丝合缝**（能量最大差 0）。

### 批量性能线

`run_verification_benchmark` 用 4 个 fork worker 对 800,000 个时段做完整
模型打分 + 逐件差额归约（负载构建与模型拟合在计时外，与
`benchmark.py` 同惯例）。验收线：4 核 ≤ 1.4 s；本机实测约 0.27–0.44 s
（~2.2–3.0M 时段/s）。

一键验收：

```bash
python3 -m inverter_workbench.cli --acceptance     # 8 项闸门，全过退出码 0
python3 -m inverter_workbench.cli --verify-bench   # 只跑 80 万时段性能
python3 -m inverter_workbench.cli --case SEAL-009  # 钻取单件：同屏证据 + ASCII 曲线
```

对应测试见 `tests/test_dispatch_review.py`（30 项），随
`python3 -m unittest discover -s tests` 一起运行（共 51 项）。
