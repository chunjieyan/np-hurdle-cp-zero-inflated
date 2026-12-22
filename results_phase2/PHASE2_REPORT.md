# 第五篇 Phase 2 完整实验报告（五领域 × 四异构骨干 × 多种子 × 多视界 × 消融）

> **结论：STRONG PASS（理论、跨领域实证、模型无关性、多视界相变与机制消融全线闭环）**
> 本阶段在本地 `RTX 3050 Ti 4 GB CUDA` + CPU 环境下，完成 **5 个跨领域真实原生零膨胀基准**（3 个离散计数 + 2 个连续非负、月/日/小时 3 频率、共 `4,629` 条序列）× **4 类异构骨干**（经典 `TSB`、`GBDT`、PyTorch CUDA **`DLinear-Hurdle`**、PyTorch CUDA **`PatchTST-tiny-Hurdle`**）× **3 随机种子（`42, 123, 2026`）** + **1,000 次序列级 Cluster Bootstrap 95% CI** + **多视界实证相变** + **事件时钟 vs 日历时钟消融** + **受控 `ROC-AUC × π₀` 相变热力图**。
> 完整数学证明见 [PHASE2_THEORY.md](../PHASE2_THEORY.md)；全部测试已通过 [test_phase2_leakage.py](../src/test_phase2_leakage.py)（零泄露 + 连续超水平集相对误差 `3.82e-15` + Theorem 3 望远镜界）。

## 1. 五大真实原生零膨胀基准（覆盖 `AUC 0.74 → 0.999` 全谱系）

| 数据集 | 领域 | 数值类型 | 频率 | `N × T` | 测试零率 | 非零测试事件 | `GBDT ROC-AUC` | `PR-AUC` |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `CarParts` | 汽车备件 | 离散计数 | 月 | `2,674 × 51` | `0.789` | `7,334` | `0.736` | `0.406` |
| `M5` | 商超零售（Walmart US） | 离散计数 | 日 | `1,500 × 730` | `0.591` | `112,394` | `0.854` | `0.813` |
| `USGSQuakes` | 地震余震（Hawkes 聚集） | 离散计数 | 日 | `168 × 2,922` | `0.859` | `17,311` | `0.862` | `0.592` |
| `RainDaily` | 全球降水（ERA5 连续） | **连续 mm/d** | 日 | `150 × 2,557` | `0.618` | `36,680` | `0.879` | `0.819` |
| `SolarHourly` | 光伏出力（NREL 连续） | **连续 MW** | 时 | `137 × 4,392` | `0.591`（日间 `0.302`） | `61,496` | `0.999`（日间 `0.996`） | `0.998` |

> 数据来源说明：全部为官方公开零认证真实数据集；`OnlineRetail2`（UCI 直连限速 27 KB/s）替换为官方 `USGS Earthquakes`（2015–2022 全球 `118,789` 次 `M≥4.0` 地震）与 `Open-Meteo ERA5`（全球 150 站点每日降水），领域正交性更强（汽车、零售、地震、气象、能源）。

## 2. 核心发现 1：Corollary 1b 零原子堆积导致加法 CQR 全面锁死

诊断文件：[cqr_degeneracy.csv](cqr_degeneracy.csv)。在全部 5 个真实数据集（含连续 `RainDaily` 与 `SolarHourly`！）上，加法 CQR 的校准分数 `V = max(q_lo − y, y − q_hi)` 在零值点发生巨大质量堆积，导致 `α ∈ {0.02, 0.05, 0.10, 0.15}` 时 **`Global-CQR` 与 `MondrianPi0-CQR` 分位数全部锁死在 `0.0000`**（零共形修正，二者数值完全重合）：

| 数据集 | `P(V_cal = 0)`（`α=0.10`） | `P(V_cal ≤ 0)`（`α=0.10`） | `q_global = q_bin_min = q_bin_max`（`α=0.05/0.10/0.15`） |
| :--- | :---: | :---: | :---: |
| `CarParts` | `75.9%` | `95.1%` | **`0.0000`**（全部 `all_bins_equal_global = True`） |
| `M5` | `59.8%` | `95.2%` | **`0.0000`** |
| `USGSQuakes` | `88.3%` | `96.3%` | **`0.0000`** |
| `RainDaily` | `62.9%` | `95.5%` | **`0.0000`** |
| `SolarHourly` | `55.5%` | `96.9%` | **`0.0000`** |

## 3. 核心发现 2：高零率层事件条件塌缩与跨 4 骨干精准拉平（`α = 0.10`，目标 `0.900`）

可视化见 [fig1_phase2_collapse_and_fix.png](fig1_phase2_collapse_and_fix.png)（矢量 PDF 同步生成）。

在极端零率层 **`[0.9, 1.0]`** 上（4 类骨干区间）：

| 数据集 | `PerSeries-SplitCP-1S` | `AgACI`（日历时钟） | `MondrianPi0-CQR/LogCQR` | **`NP-HurdlePi0-ACI-Set`（Ours）** | 恢复幅度 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `CarParts` | `0.495–0.552` | `0.472` | `0.653–0.685` | **`0.913–0.926`**（全 5 层 `0.885–0.926`） | **+37 ~ +42 pp** |
| `M5` | `0.242–0.262` | `0.403–0.405` | `0.593–0.702` | **`0.898–0.901`**（全 5 层 `0.898–0.905`） | **+64 ~ +66 pp** |
| `USGSQuakes` | **`0.011–0.030`** | `0.053–0.059` | `0.081–0.253` | **`0.900–0.902`**（全 5 层 `0.899–0.907`） | **+87 ~ +89 pp** |
| `RainDaily`（连续） | **`0.105–0.207`** | `0.192–0.207` | `0.400–0.473` | **`0.879–0.906`**（全 5 层 `0.879–0.906`） | **+67 ~ +78 pp** |

> 即使在仅含单一 `π₀` 桶 `[0.3, 0.6)` 的 `SolarHourly` 上，`SplitCP-1S` 的 `Cov_Pos` 仍塌缩至 **`0.692–0.788`**（日间切片 `0.732`），而 `NP-HurdlePi0-ACI-Env` 与 `EC-HurdlePi0-BinaryGate`（`GBDT`）精准维持 **`0.906 / 0.915`**（`DLinear / PatchTST` 的 `ACI-Set` 分别为 `0.896 / 0.905`）。

## 4. 核心发现 3：等 `Cov_Pos = 0.900` 精确线性插值帕累托效率（`GBDT`，3 种子均值）

可视化见 [fig2_phase2_pareto_matched.png](fig2_phase2_pareto_matched.png) 与 [fig4_phase2_model_agnostic_and_ablation.png](fig4_phase2_model_agnostic_and_ablation.png)。仅纳入 `bracketed = True`（严格跨越 `0.900`）的方法：

| 数据集 | **`NP-Hurdle-Wz-Env` (Ours)** `W_Zero / FAR_Zero` | **`NP-Hurdle-Wz-Set` (Ours)** `W_Zero / FAR_Zero` | `MondrianPi0-LogCQR` `W_Zero / FAR_Zero` | `PerSeries-SplitCP-1S` `W_Zero / FAR_Zero` | `PureDensity` `W_Zero / FAR_Zero` | 相对 `SplitCP` `W_Zero` 降幅 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `CarParts` | `2.217 / 0.997` | **`2.074 / 0.998`** | `2.720 / 1.000` | `2.124` (未达标 0.77) | `2.407 / 1.000` | vs `LogCQR` **-23.8%** / vs `PureF+` **-13.8%** |
| `M5` | **`1.540 / 0.732`** | **`1.536 / 0.740`** | `2.126 / 0.999` | `2.630 / 0.993` | `2.790 / 1.000` | **-41.4%**（`FAR` **-26.7 pp**） |
| `USGSQuakes` | **`0.957 / 0.699`** | `0.963 / 0.708` | `1.270 / 1.000` | `1.513 / 0.996` | `1.588 / 1.000` | **-36.8%**（`FAR` **-30.1 pp**） |
| `RainDaily`（连续） | **`4.614 / 1.000`** | `4.930 / 1.000` | `4.776 / 1.000` | `7.122 / 0.984` | `7.633 / 1.000` | **-35.2%**（`BinaryGate FAR = 0.698`） |
| `SolarHourly`（连续） | **`0.014 / 0.027`** | —（见 §6 说明） | `0.409` (未达标 0.953) | `3.194 / 1.000` | `0.154` (未达标) | **-99.6%**（`FAR` **-97.3 pp**） |

- **全 5 个数据集、`W_Zero` 第 1 名全部由 `NP-Hurdle-Wz` 包揽**（且 `M5` 上 `NP-Hurdle-Wa-Set` 夺得最低 **`W_All = 3.156`**，验证 Theorem 2(a) 目标 2；`RainDaily` 上 `PosOnly-LogCQR` 在 `α=0.02` 切换 `tag="98"` 分位头造成非单调尖峰，即使取其最优 `tag="90"` 点 `α=0.075, Cov_Pos=0.895` 仍有 `W_Zero = 10.01`，比 `NP-Hurdle-Wz-Env` `4.614` 宽 `+117%`）。
- **跨 4 骨干模型无关性**（`α=0.10`）：相对同享事件时钟的 `PosOnly-LogCQR-EC-ACI`，`NP-Hurdle-Wz-Env` 在 `M5 / USGSQuakes / RainDaily` 上将 `W_Env_Zero` 削减 **`-55% ~ -63%`**；`CarParts` 上 `NP-HurdlePi0-ACI-Set` 相对 `PosOnly-LogCQR-EC-ACI` 在 `GBDT/DLinear/PatchTST` 上将 `W_Zero` 削减 **`-19.5% / -25.3% / -34.0%`**。
- **1,000 次序列级 Cluster Bootstrap 95% CI**（`GBDT seed=42, α=0.10`）：
  - `M5`：`NP-Hurdle-Wz-Env` `Cov_Pos = 0.902 [0.898, 0.906]`、`W_Zero = 1.549 [1.487, 1.618]`、`FAR_Zero = 0.734 [0.718, 0.752]`（vs `MondrianPi0-LogCQR` `Cov_Pos = 0.871 [0.867, 0.875]`、`W_Zero = 1.906 [1.840, 1.975]`、`FAR = 0.997 [0.994, 0.998]`，置信区间完全不重叠！）。
  - `USGSQuakes`：`NP-HurdlePi0-ACI-Set` `Cov_Pos = 0.901 [0.894, 0.908]` vs `PerSeries-SplitCP-1S` `0.556 [0.475, 0.616]`、`MondrianPi0-LogCQR` `0.721 [0.665, 0.761]`；`NP-Hurdle-Wz-Env` `FAR_Zero = 0.700 [0.634, 0.768]`。
  - `RainDaily`：`NP-Hurdle-Wz-Env` `Cov_Pos = 0.901 [0.893, 0.909]` vs `PerSeries-SplitCP-1S` `0.755 [0.734, 0.776]`、`MondrianPi0-LogCQR` `0.871 [0.860, 0.881]`。

## 5. 核心发现 4：受控 + 真实多视界 `ROC-AUC × π₀` 相变规律

可视化见 [fig3_phase2_phase_transition.png](fig3_phase2_phase_transition.png)。
- **受控模拟**（[phase_transition_grid.csv](phase_transition_grid.csv)）：相对 `PureF+` 的 `W_Zero` 降幅几乎纯由 `ROC-AUC` 决定（`0.50→0.70→0.80→0.88→0.94→0.98` 对应 `0%→11%→27%→50%→74%→91%`），相对等 `Cov_Pos=0.90` 的 `SplitCP-1S` 在高零率段进一步放大（`AUC=0.80` 时 `19.8% → 32.0%`）。
- **真实多视界相变轨迹**（[horizon_interp90.csv](horizon_interp90.csv)，匹配 `Cov_Pos = 0.900`）：
  - `M5`（`h = 1 → 7 → 14`）：`AUC 0.854 → 0.841 → 0.832`｜相对 `SplitCP` 降幅 **`41.3% → 36.5% → 32.7%`**｜相对 `PureF+` **`45.3% → 40.3% → 37.2%`**；
  - `RainDaily`（`h = 1 → 3 → 7`）：`AUC 0.879 → 0.836 → 0.828`｜相对 `SplitCP` 降幅 **`33.7% → 16.4% → 12.9%`**｜相对 `PureF+` **`27.0% → 21.2% → 20.0%`**；
  - `USGSQuakes`（`h = 1 → 3 → 7`）：`AUC 0.862 → 0.859 → 0.857`（余震持久聚集）｜相对 `SplitCP` 降幅稳定在 **`36.3% → 37.1% → 37.0%`**；
  - `SolarHourly`（`h = 1 → 6 → 24`）：`AUC 0.999 → 0.996 → 0.998`｜相对 `SplitCP` 降幅 **`99.6% → 92.8% → 88.9%`**。

## 6. 核心发现 5：事件时钟 vs 日历时钟消融与诚实边界

消融文件：[ablation_event_clock.csv](ablation_event_clock.csv)。在极端零率层 `[0.9, 1.0]` 上（目标 `0.900`）：

| 数据集 | `Static` | `Cal-Clock γ=0.02` | `Cal-Clock γ=0.05` | **`Event-Clock` 全 6 组超参（`γ∈[0.005,0.05], B∈[200,1000]`）** |
| :--- | :---: | :---: | :---: | :---: |
| `CarParts` | `0.909` | `0.913` | `0.897` | **`0.915–0.924`**（`[0,0.3)`：`0.890–0.896`） |
| `M5` | `0.927` | `0.755` | **`0.608`** | **`0.899–0.902`**（极度稳健！） |
| `USGSQuakes` | `0.909` | `0.335` | **`0.135`** | **`0.900–0.901`**（较日历时钟 **+76.6 pp**！） |
| `RainDaily` | `0.887` | `0.317` | **`0.042`** | **`0.873–0.883`**（整体 `0.895–0.896`，**+83.8 pp**！） |

**必须诚实写进论文 Limitations / Trade-offs 的 3 条发现**：
1. **`W_Zero` 与 `Winkler / NV-49` 的目标函数权衡**：`NP-Hurdle-Wz` 依 Theorem 2(a) 主动在高发生率日分配更宽区间以极小化零日浪费，因此在 `M5` 等中高发生率数据集上，`PosOnly-LogCQR-EC-ACI` 的 `Winkler`（`4.77–4.91` vs `5.48–5.84`）与 `NV-49`（`5.87–5.90` vs `6.72–7.10`）略低；论文应按业务目标清晰推荐 `Wz`（压零态误报宽）、`Wa`（压全期宽）与 `BinaryGate`（压二值误报率 `FAR_Zero`）。
2. **强季节性漂移连续序列下双侧 `Set` 下界偏移**：在 `SolarHourly`（夏→冬切换）上，树模型 `GBDT` 的正值均值外推偏高使双侧 LogNormal `Set` 的下界 `lo` 略高于冬季低出力，导致 `GBDT` `Wz-Set` 覆盖降至 `0.781`（而 **`DLinear / PatchTST` 的 `ACI-Set` 保持 `0.896 / 0.905`**，且 **`GBDT` 单侧包络 `Wz-Env` / `ACI-Env` 与 `BinaryGate` 分别保持 `0.945 / 0.906 / 0.915`**，`W_Zero = 0.086 / 0.097 / 0.138`）。建议强季节性连续物理序列默认采用单侧包络 `-Env`。
3. **非季节性经典滤波器的适用域**：`TSB` 在无强日周期的 `CarParts / M5 / USGSQuakes / RainDaily` 上与 `NP-Hurdle` 结合良好（`AUC = 0.746 / 0.840 / 0.836 / 0.853`），但在强 24 小时周期的 `SolarHourly` 上仅获 `AUC = 0.692`（因缺乏昼夜季节项），不应用于高周期能源出力。

## 7. 下一步进入论文写作阶段（Phase 3）的建议

- 问题验证（Phase 1 + Phase 2）已**全部达标闭环**，具备投稿 **NeurIPS / ICML / IJF / TMLR** 的完整实证与理论骨架：
  1. 精修图表细节（依据视觉 QA 报告微调重叠标注与坐标范围）；
  2. 编写完整 LaTeX 稿件（含 Theorem 1–3 与 Corollary 1b 证明附录、5 数据集表、4 骨干模型无关表、多视界相变图与消融表）；
  3. 可选加分项：补充 **多步预测 `SolarHourly` 非确定性晨昏过渡切片** 或 **Gamma/LogNormal 混合密度消融**（应对连续偏态分布审稿追问）。
