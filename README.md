# FrictionLab AI

**基于多通道力传感时序的冰-金属摩擦系数物理引导预测、注意力可解释定位、质量门校准与共形不确定度量化**

<p>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/ML-Physics--Guided%20Ensemble-0E7490" alt="Physics-Guided Ensemble">
  <img src="https://img.shields.io/badge/Deep%20Learning-PGAP--Net%20v3%20%C2%B7%2089.6k-D97706" alt="PGAP-Net v3">
  <img src="https://img.shields.io/badge/Calibration-Mondrian%20Conformal%2090%25-10B981" alt="Mondrian Conformal">
  <img src="https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED" alt="ONNX Runtime">
  <img src="https://img.shields.io/badge/pytest-19%20passed-brightgreen" alt="Tests">
  <img src="https://img.shields.io/badge/License-GPL--3.0-blue" alt="License GPL-3.0">
  <img src="https://img.shields.io/badge/Release-v3.0.0-4F46E5" alt="Release v3.0.0">
  <a href="https://github.com/Tangseng525/frictionlab-ai/actions/workflows/ci.yml"><img src="https://github.com/Tangseng525/frictionlab-ai/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
</p>

![FrictionLab AI 3D 实验台重建封面](docs/assets/cover.jpg)

> 面向全国大学生物理实验竞赛「金属与冰的摩擦系数测量」自研装置导出的多通道力传感器 CSV，**FrictionLab AI** 构建了一套从 **数据完整性审计 → 物理先验特征净化集成 → PGAP-Net v3 稳态注意力定位 → Platt 校准质量门 → Mondrian 分层共形预测 → ONNX 离线部署与 3D 名义运动重建** 的端到端多任务学习系统。  
> 在 5 折分层分组交叉验证（`StratifiedGroupKFold × 3 种子`）下取得 **MAE `0.0284 ± 0.0004`、`R² = 0.634 ± 0.010`**（较全段均值物理基线 `0.0512` 降 **44.5%**），PGAP-Net v3 首超随机森林（`0.0309` vs `0.0311`），质量门 ROC-AUC 达 **`0.774`**，90% 目标共形区间总体实测覆盖 **`90.7%`**。  
> 项目团队：FrictionLab AI 项目组 ｜ 人工智能导论（理工）课程大作业 ｜ 2026 年 12 月

---

## 目录

- [一、研究背景与核心技术挑战](#一研究背景与核心技术挑战)
- [二、核心方法与技术创新](#二核心方法与技术创新)
  - [2.1 数据完整性审计与多模态特征工程](#21-数据完整性审计与多模态特征工程)
  - [2.2 物理先验引导的特征净化集成（T1 主读数引擎）](#22-物理先验引导的特征净化集成t1-主读数引擎)
  - [2.3 PGAP-Net v3：物理引导注意力池化网络（T1 + T3 可解释性）](#23-pgap-net-v3物理引导注意力池化网络t1--t3-可解释性)
  - [2.4 Platt 校准质量门与 Mondrian 分层共形预测（T2 + 不确定度量化）](#24-platt-校准质量门与-mondrian-分层共形预测t2--不确定度量化)
  - [2.5 留一族外推与科研边界（E4 & E6）](#25-留一族外推与科研边界e4--e6)
  - [2.6 ONNX 离线部署工程与物理驱动 3D 名义运动重建](#26-onnx-离线部署工程与物理驱动-3d-名义运动重建)
- [三、端到端系统架构](#三端到端系统架构)
- [四、离线软件功能实景展示](#四离线软件功能实景展示)
- [五、E1–E6 完整评测汇总](#五e1e6-完整评测汇总)
- [六、Windows 安装包下载与全流程复现](#六windows-安装包下载与全流程复现)
- [七、项目结构、文档索引与团队分工](#七项目结构文档索引与团队分工)

---

## 一、研究背景与核心技术挑战

在低温冰-金属滑动摩擦实验中，自研多通道力传感器以 CSV 形式同步记录切向拉力 `F(t)`、三轴加速度 `(ax, ay, az)`、三轴角速度 `(gx, gy, gz)` 与温度 `T(t)`。把原始时序转化为可靠物理量 μ，面临三个典型工程与算法难题：

1. **原始数据高重复与标签口径漂移**：原始 408 个实验 CSV 中混有 **164 条完全重复副本**，若按文件名划分将导致严重的训练集—测试集泄漏；历史规则管线 `v2` 与旧版 `APP` 在 166 条重合样本上 Pearson 相关系数仅 **`r = 0.661`**（`MAE = 0.0420`），存在 `0.02–0.04` 的固有规则偏差。
2. **稳态平台定位脆弱**：实际牵引曲线常夹杂启停冲击、粘滑尖峰、贴冰漂移与多段拉动，整段均值物理基线 `B0-simple` 的 R² 仅 **`0.015`**（`MAE = 0.0512`）。"选对哪一段稳态平台"是 μ 读数精度的核心瓶颈。
3. **小样本过拟合与缺乏分布无关不确定度**：去重后仅 **229 条独立波形**，传统黑盒深度时序模型极易过拟合；且点估计本身不告知"本次读数有多可信、是否应触发人工复核"。

FrictionLab AI 通过 **严格数据审计 + 物理先验约束 + 可解释注意力读数 + 校准质量门 + 分层共形预测**，系统性攻克上述痛点，并将完整推理链封装为零云端依赖的离线桌面工具。

---

## 二、核心方法与技术创新

### 2.1 数据完整性审计与多模态特征工程

- **SHA256 内容哈希去重**：408 个原始 CSV → **229 条独立波形**（剔除 164 条完全重复副本，保留 `raw_manifest.csv` 溯源记录）。其中 **227 条**具备有效 μ 标签（均值 `0.1248`、标准差 `0.0710`、中位 `0.1124`、范围 `0.030–0.484`），弱监督质量标签为 **162 条可用 / 67 条需复核**（正类占比 `29.3%`）。
- **三版标签口径审计与统一重算**：定量比对历史 `v2`（OK 212 / 244）与 `APP`（有效 185），166 条重合样本上 `r = 0.661`、`MAE = 0.0420`、中位绝对差 `0.0194`。全量统一采用 `v5` C 核心（`friction_plain.exe --list`）重算，输出包含 μ、`Sμ`、稳态起止、CV、尖峰比例、基线与正压力等 44 列标准标签 `data/labels_v5.csv`。
- **完整 Z 轴通道修复与双模态表征**：修复历史 CSV 表头解析中 Z 轴通道缺失问题，构建：
  - **96 维表格特征**（`data/features.csv`）：力形态特征 **58 维** + 三轴惯性/振动特征 **25 维** + 工况上下文 **13 维**；
  - **8 通道 × 192 点重采样张量**（`data/windows.npz`）：含通道有效掩码与稳态区间弱监督掩码，供深度时序模型使用。
- **防泄漏评估协议**：全部回归与分类实验采用 **`StratifiedGroupKFold(n_splits=5)`**，按「`实验族 + 工况码`」分组，固定随机种子 `42 / 2025 / 2026`；测试折全程不参与标准化、早停或阈值标定。

<p align="center">
  <img src="docs/assets/figures/fig_label_bland_altman.png" width="540" alt="v2 与 APP 标签版本一致性 Bland-Altman 图">
  <br><sub>图 1：历史 v2 与 APP 标签在 166 条重合样本上的 Bland-Altman 一致性分析（r = 0.661，MAE = 0.0420），证明统一采用 v5 核心重算的必要性。</sub>
</p>

### 2.2 物理先验引导的特征净化集成（T1 主读数引擎）

- **极简物理先验 `Physics-Huber`**：仅使用 3 个活跃段分位特征（如 `f_act_q25`，与真值 μ 的 Spearman 秩相关系数达 **`ρ = 0.755`**），配合 4 参数 Huber 稳健回归即可取得 **MAE `0.0305 ± 0.0012`、R² `0.575 ± 0.049`**，验证了物理强先验在小样本下的抗过拟合优势。
- **E2 输入消融驱动的特征净化**：固定 RandomForest 在 5 折 × 3 种子上对比 5 组特征子集，发现 **仅 58 维力信号特征（MAE `0.0305`, R² `0.546`）优于 96 维全特征（`0.0311`, `0.533`）**；仅工况上下文 13 维时 R² 跌至 **`−0.113`**。这证实惯性/上下文特征在小样本下会引入估计方差，核心信息集中在力学波形本身。
- **最优主集成**：据此将特征净化后的 `GBR-Huber(力58维)`（单模最优 **`0.0295 ± 0.0006`**, R² **`0.585`**）与 `Physics-Huber` 线性融合：
  $$\hat{\mu}_{\mathrm{ens}} = 0.4 \cdot \hat{\mu}_{\mathrm{Physics\text{-}Huber}} + 0.6 \cdot \hat{\mu}_{\mathrm{GBR\text{-}Huber}(\text{force58})}$$
  在 5 折分组交叉验证下取得 **MAE `0.0284 ± 0.0004`、R² `0.634 ± 0.010`**，较全段均值基线 `0.0512` 降低 **44.5%**。

<p align="center">
  <img src="docs/assets/figures/fig_all_models_comparison.png" width="49%" alt="E1 16 个模型主任务对比">
  <img src="docs/assets/figures/fig_input_ablation.png" width="49%" alt="E2 输入特征组消融实验">
  <br><sub>图 2：左为 E1 全 16 个模型 5 折分组交叉验证 MAE 对比；右为 E2 输入特征组消融，直接支撑 v3.0 将 GBR-Huber(力58维) 纳入主集成。</sub>
</p>

### 2.3 PGAP-Net v3：物理引导注意力池化网络（T1 + T3 可解释性）

为在端到端深度学习中兼顾精度与物理可解释性，本项目设计了轻量化 **PGAP-Net v3（89,635 参数）**：

- **共享多尺度残差编码器**：`Stem Conv1D(8→32)` + **3 块残差膨胀卷积**（通道 `64`，膨胀率 `dilation = 1 / 2 / 4`，`GroupNorm + GELU`），兼顾局部尖峰抑制与长程平台感知。
- **温度缩放聚焦注意力头**：输出时序权重 $\alpha_t = \mathrm{Softmax}(z_t / \tau)$（可学习温度 $\tau \in [0.5, 3]$），直接定位稳态滑动平台区间。
- **无自由回归参数的物理读数层**：强制模型严格通过物理平均公式输出摩擦系数，彻底消除黑盒尺度漂移：
  $$\mu_{\mathrm{PGAP}} = \sum_{t=1}^{T} \alpha_t \cdot \frac{F_t - b}{N}$$
- **联合多任务损失与折内 Platt 校准**：协同监督稳态区间、回归误差与信号质量头（`MLP(77→64→1)` + 折内 Platt 概率校准）：
  $$\mathcal{L} = 20\,\mathcal{L}_{\mathrm{reg}}(\mathrm{Huber}) + 0.8\,\mathcal{L}_{\mathrm{BCE}} + 0.5\,\mathcal{L}_{\mathrm{Dice}} + 0.2\,\mathcal{L}_{q} + 0.02\,\mathcal{L}_{\mathrm{ent}}$$
- **实测突破**：在 5 折分组 CV 下取得 **MAE `0.0309 ± 0.0051`、R² `0.489`**，**首次超越经典树模型 `RandomForest`（`0.0311`）**，并显著优于最强端到端深度基线 `CNN-BiGRU`（`0.0347`）。在固定物理读数公式的 E3 注意力消融中，R² 从均匀注意力 `0.020` 跃升至 **`0.489`**（Oracle 稳态窗上界 **`0.686`**），注意力平均 IoU 为 **`0.273 ± 0.223`**，落在真实稳态窗内的概率质量占比达 **`33.3%`**。

<p align="center">
  <img src="docs/assets/figures/fig_pgap_architecture.png" width="52%" alt="PGAP-Net v3 网络架构">
  <img src="docs/assets/figures/fig_attention_examples.png" width="46%" alt="PGAP-Net v3 注意力定位示例">
  <br><sub>图 3：左为 PGAP-Net v3 结构与联合损失；右为不同样本的注意力权重 α(t) 与 v5 稳态区间（琥珀色阴影）对比。</sub>
</p>

### 2.4 Platt 校准质量门与 Mondrian 分层共形预测（T2 + 不确定度量化）

- **校准质量门（T2）**：对比 6 类监督分类器与无监督异常检测对照 `IsolationForest`。将 `LogisticRegression(C=0.1, class_weight=balanced)`（正类 F1 最高 **`0.586`**）与 `GradientBoosting` 等权融合并执行 **折内 Platt 概率校准**，得到 `LR+GBDT校准集成`：
  - **ROC-AUC = `0.774`**、**Accuracy = `76.7%`**、**PR-AUC = `0.578`**（远超无监督 `IsolationForest` 的 `0.575`）；
  - 质量分级阈值 `< 35%` 可用、`35%–65%` 建议复核、`≥ 65%` 高风险。
- **噪声隔离效应（E6）**：主集成在质量「可用」子集（`n=162`）上 **MAE = `0.0274`、R² = `0.703`**，而在「需复核」子集（`n=65`）上 **MAE = `0.0318`、R² = `−0.028`**，证明质量门可有效隔离高噪声波形。
- **Mondrian 分层共形预测（90% 目标）**：基于 5 折分组 OOF 残差，分别对「可用层」与「复核层」标定分布无关的分位半宽，替代旧版启发式误差带：

| 分层 | 样本数 `n` | 半宽 `q90` | 实测覆盖率（目标 90%） | RMSE |
|---|---:|---:|---:|---:|
| **总体 OOF** | 227 | `±0.0696` | **`90.7%`** | `0.0434` |
| **可用层（`quality_label=0`）** | 162 | `±0.0661` | **`90.7%`** | `0.0404` |
| **复核层（`quality_label=1`）** | 65 | `±0.0753` | **`92.3%`** | `0.0500` |

<p align="center">
  <img src="docs/assets/figures/fig_quality_roc_pr.png" width="49%" alt="E5 质量分类 ROC 与 PR 曲线">
  <img src="docs/assets/figures/fig_error_analysis.png" width="49%" alt="E6 分层与按实验族误差分析">
  <br><sub>图 4：左为 E5 质量分类 ROC/PR 曲线；右为 E6 质量分层箱线图、OOF 散点与按实验族 MAE 分布。</sub>
</p>

### 2.5 留一族外推与科研边界（E4 & E6）

去重后的随机 KFold（`R² = 0.541`）与分组 `StratifiedGroupKFold`（`R² = 0.543`）高度接近，证明重复泄漏已完全受控。进一步在 8 个主要实验族上执行**留一族外推（Leave-One-Family-Out, LOFO）**：

- **外推稳健工况**：压强×温度(Y) `R² = 0.860`（`MAE = 0.0212`）、速度预实验 `R² = 0.747`（`0.0228`）、粗糙度×温度 `0.474`、组合(Z) `0.466`；
- **外推薄弱工况与长尾**：速度族 `R² = 0.065`（因跨族 μ 方差极小）、长程温度（`n=2`）`MAE = 0.0942`、高摩擦 `μ > 0.35` 区间存在低估趋势。后续需补充多金属与宽温域样本，并将 Arrhenius 温度项 / Stribeck 速度项等物理本构引入正则约束。

### 2.6 ONNX 离线部署工程与物理驱动 3D 名义运动重建

- **双后端一致性推理**：5 折 PGAP-Net v3 权重全部导出为 ONNX Runtime 模型（`outputs/models/pgap_fold*.onnx`），数值对齐误差 **`max|Δα| ≤ 2.26e-6`**、**`max|Δqlogit| ≤ 9.54e-6`**；桌面安装包零 PyTorch 依赖，完全离线本地运行。
- **单一规则源与 CI 质量门**：阈值、诊断规则、OOD 边界检测（训练集 1%–99% 分位包络）与运动摘要集中收敛于 `02_代码/src/core/rules.py`；配套 `19` 项 `pytest`（核心规则、IO、推理回归、无头 UI 冒烟与 3D 资源完整性）+ `ruff` 静态检查 + GitHub Actions CI 自动验证。
- **物理驱动 3D 名义运动重建**：使用 Blender 5.3.1（Cycles OptiX GPU，CC0 HDRI/PBR）脚本化构建冰槽冷台、拉丝不锈钢滑块与黄铜砝码，离线渲染 17 帧多视角透明滑块精灵图集与倒影图集（`6477×213`），按 CSV 归一化力与惯性信号实时驱动滑块推进并高亮稳态高权区。**边界声明**：3D 视口与参考影片为基于力/惯性信号的**名义位移重建演示**，不能替代真实位移编码器或高速相机计量。

---

## 三、端到端系统架构

![FrictionLab AI v3.0 端到端技术架构](docs/assets/architecture.svg)

---

## 四、离线软件功能实景展示

所有模型与规则均封装进本地 PyQt5 + ONNX 离线桌面客户端（无云端上传、无需 Python 环境）。以下为 7 个核心技术场景的实机运行截图：

| 单样本实时推理与稳态注意力定位（正常样本 `000`） | 高风险样本拦截与复核层共形展宽（异常样本 `137`） |
|---|---|
| ![正常样本推理与共形区间](docs/assets/ui-predict.png) | ![高风险拦截与诊断告警](docs/assets/ui-predict-risk.png) |
| <sub>`03.csv`（速度预实验）：预测 **μ = `0.0636`**（标签 `0.0648`，误差 `−0.0011`），LR+GBDT 风险 `18.3%`（综合 **`28.6%`**，质量可用）；共形 90% 区间 `[0.0000, 0.1297]` 与稳态高权区同轴对齐。</sub> | <sub>`z423(2).csv`（组合 Z）：综合风险 **`72.7%`**（LR+GBDT **`93.2%`**），质量门精准触发「高风险」拦截；共形区间自动展宽至 **`[0.0133, 0.1638]`** 并输出平台波动 CV=0.94 与分量分歧诊断。</sub> |
| **多通道惯性时序切换与高 μ 归因（粗糙度样本 `046`）** | **17 帧 Cycles 3D 名义运动重建大屏（样例 `020`）** |
| ![三轴加速度通道切换与高摩擦归因](docs/assets/ui-predict-imu.png) | ![3D 名义运动重建大屏视口](docs/assets/ui-3d-zoom.png) |
| <sub>`c2514.csv`（粗糙度×温度）：预测 **μ = `0.1935`**（标签 `0.2036`），切换至 **三轴加速度 `(ax/ay/az)`** 波形检查启停冲击；右侧局部特征归因凸显 `f_act_q25`（`+0.0211`）正向拉高贡献。</sub> | <sub>独立 `1080×580` 大屏视口，加载样例 `020`（`c1010.csv`）停驻于稳态高权区（`6.4 / 12.3s`），同步呈现归一化推力矢量、速度与时间轴琥珀色稳态高权带。</sub> |
| **批量 CSV 并行筛查与风险-摩擦二维分布** | **229 条波形数据审计与物理相关性图谱** |
| ![批量筛查与二维风险分布](docs/assets/ui-batch.png) | ![数据审计与物理相关性图谱](docs/assets/ui-overview.png) |
| <sub>后台线程并行解析最多 30 个 CSV（内置 6 条样例端到端仅 **`344 ms`**），按安全可用 / 建议复核 / 高风险分区投影，支持表头排序、双击跳转单样本复核与汇总 CSV 导出。</sub> | <sub>动态呈现 μ 概率密度（KDE）、质量分层双环（可用 `70.7%` / 需复核 `29.3%`）、10 大实验族分布及 `f_act_q25` vs `μ` 散点（Spearman **`ρ = 0.755`**）。</sub> |

| 动态评测指标中心（100% 读取 `outputs/metrics/` 与 `conformal_cal.json`） | CSV 驱动 3D 运动重建动图 & Cycles 参考帧 |
|---|---|
| ![模型引擎与实证指标中心](docs/assets/ui-model.png) | <img src="docs/assets/viewport-demo.gif" width="440" alt="CSV 实时 3D 运动重建演示"><br><img src="docs/assets/blender-film.jpg" width="440" alt="Blender 5.3.1 Cycles 电影参考帧"> |
| <sub>汇总 E1 主对比、E3 注意力三阶跃升、5 折分组防泄漏协议、ONNX 离线后端状态及 Blender 720p 参考影片入口。</sub> | <sub>上：样例 `020` CSV 驱动 17 帧图集实时回放动图；下：Blender 5.3.1 Cycles OptiX 渲染电影参考帧（150 帧 · 720p · 30fps）。</sub> |

---

## 五、E1–E6 完整评测汇总

所有数字均由 `02_代码/outputs/metrics/results_summary.json` 与 `outputs/models/conformal_cal.json` 动态生成，完整全量表见 **[docs/EVALUATION.md](docs/EVALUATION.md)**。

| 实验 | 核心模型 / 协议 | 关键实测指标（5 折 StratifiedGroupKFold） | 核心结论 |
|---|---|---|---|
| **E1 回归** | `0.4×PH + 0.6×GBR-力58` | **MAE `0.0284 ± 0.0004`** · **R² `0.634 ± 0.010`** | 较基线 `B0-simple`（`0.0512`）降 **44.5%** |
| **E1 单模** | `GBR-Huber(力58维)` / `Physics-Huber` | `0.0295 ± 0.0006` / `0.0305 ± 0.0012` | 力形态特征净化显著降低方差 |
| **E1 深度** | `PGAP-Net v3`（89.6k，ONNX 5 折） | **MAE `0.0309 ± 0.0051`** · **R² `0.489`** | **首超 `RandomForest`（`0.0311`）**，优于 `CNN-BiGRU`（`0.0347`） |
| **E2 消融** | 58 维纯力 vs 96 维全特征 vs 13 维上下文 | `0.0305` / `0.0311` / `0.0555`（R² `−0.113`） | 物理信号形态主导预测信息 |
| **E3 注意力** | 均匀 / PGAP-Net v3 / Oracle 稳态窗 | R²：`0.020` → **`0.489`** → `0.686` | 平均 IoU `0.273 ± 0.223`；稳态概率质量 `33.3%` |
| **E4 外推** | 随机 vs 分组 / 留一族外推（LOFO） | R² `0.541` vs `0.543`；Y 族 **`0.860`** / 速度 `0.065` | 重复泄漏已受控；跨族边界清晰 |
| **E5 质量门** | `LR+GBDT校准集成` vs `IsolationForest` | **ROC-AUC `0.774`** · **Acc `76.7%`**（vs `0.575`） | `LogisticRegression` 正类 F1 达 **`0.586`** |
| **共形校准** | Mondrian 分层共形（90% 目标） | 总体 **`90.7%`**（`±0.0696`） | 可用 `90.7%`（`±0.0661`）· 复核 `92.3%`（`±0.0753`） |
| **E6 分层** | 主集成按质量标签分层 | 可用 `n=162`: **R² `0.703`** / MAE `0.0274` | 需复核 `n=65`: R² `−0.028` / MAE `0.0318` |

---

## 六、Windows 安装包下载与全流程复现

### 6.1 普通用户：Windows 独立安装包（无需 Python / PyTorch / CUDA）

1. 前往 **[Releases · v3.0.0](https://github.com/Tangseng525/frictionlab-ai/releases/tag/v3.0.0)**（或 [最新 Release](https://github.com/Tangseng525/frictionlab-ai/releases/latest)），下载 `FrictionLabAI_Setup_v3.0.0.exe`（**102.4 MB**）与 `SHA256SUMS.txt`。
2. （可选）校验 SHA256 完整性：
   ```powershell
   certutil -hashfile FrictionLabAI_Setup_v3.0.0.exe SHA256
   ```
   ```text
   76998317db416ae17370e19b4eb88254f1b757322e1ef2798ed23430511ace8f  FrictionLabAI_Setup_v3.0.0.exe
   ```
3. 双击安装，或静默安装至指定目录（如 D 盘）：
   ```powershell
   FrictionLabAI_Setup_v3.0.0.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /CURRENTUSER /DIR="D:\Apps\FrictionLab AI"
   ```
4. 若 Windows SmartScreen 弹出提示，点击 **更多信息 → 仍要运行**（课程开源项目未购买商业代码签名证书）。全部推理完全本地离线运行，不上传任何实验数据。

### 6.2 开发者：轻量运行与完整训练复现

```bash
cd 02_代码
pip install -r requirements-app.txt   # 轻量推理端（无 PyTorch，自动启用 ONNX Runtime）
python src/desktop_app.py             # 启动本地离线桌面工作台
```

完整复现数据工程、训练、导出、图表、报告、PPT、视频、测试与打包：

```bash
cd 02_代码
pip install -r requirements-dev.txt
python src/data_build.py              # 1. SHA256 去重：408 → 229 条，96 维特征 + 8×192 张量
python src/models_classic.py          # 2. E1/E2/E4/E5 + Mondrian 共形校准 + LR+GBDT 集成
python src/deep_models.py --stage main
python src/deep_models.py --stage quality
python src/pgap_net.py                # 3. PGAP-Net v3 5 折训练与折内 Platt 校准
python src/interpret.py               # 4. E6 误差结构与汇总 results_summary.json
python src/export_pgap_onnx.py        # 5. 导出 5 折 ONNX（max|Δalpha| <= 2.26e-6）
python src/make_figures.py            # 6. 重绘全部出版级科研图表
python src/make_ppt_assets.py         # 7. 生成汇报 PPT 差异化背景与定制图表
python src/build_report_latex.py      # 8. 编译 37 页 LaTeX 报告 PDF（公开匿名版）
python src/build_ppt.py               # 9. 生成 16 页汇报 PPT（公开匿名版）
python src/build_video.py             # 10. 合成 1080p 30fps 神经语音汇报视频（<= 175s）
ruff check src tests                  # 11. 静态代码检查
QT_QPA_PLATFORM=offscreen python -m pytest -q   # 12. 19 项单元/回归/无头 UI 测试
python packaging/build_exe.py         # 13. PyInstaller onedir 独立桌面包
python packaging/build_installer.py   # 14. Inno Setup 6 Windows 安装包
```

---

## 七、项目结构、文档索引与团队分工

### 目录结构

- **`02_代码/`**：核心源码（`src/`、`src/core/`）、229 条去重波形与 v5 标签（`data/`）、5 折 `.pt` / `.onnx` 模型与共形校准文件（`outputs/models/`）、完整评测指标（`outputs/metrics/`）、17 帧 Cycles 3D 图集（`assets/`）、19 项测试（`tests/`）及打包脚本（`packaging/`）。
- **`03_报告/`**：37 页 LaTeX 课程大作业报告（公开匿名版 PDF + `latex/` 源码与图表）。
- **`04_PPT/`**：16 页 16:9 汇报 PPT（公开匿名版，放大字号，全篇页码统一，动态注入 `metrics/`）。
- **`05_视频/`**：`1920×1080` `30fps` 神经语音汇报视频与同步 `.srt` 字幕。
- **`06_截图/`**：8 张实机运行截图与 3D 运动重建帧存档。
- **`docs/`**：[MODEL_CARD.md](docs/MODEL_CARD.md) · [EVALUATION.md](docs/EVALUATION.md) · 架构 SVG · 7 张软件实景截图 · 7 张出版级科研图表。
- **开源治理**：[CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [CITATION.cff](CITATION.cff) · [LICENSE](LICENSE)（GPL-3.0-or-later）。

### 团队角色分工（公开匿名版）

公开仓库提交历史严格保持匿名（`FrictionLab AI <frictionlab-ai@users.noreply.github.com>`），不含个人姓名、学号、手机号或本地署名配置（`02_代码/team_local.json` 已加入 `.gitignore`）。

| 角色 | 主要分工 |
|---|---|
| 数据与实验 | 实验装置调试与数据采集；原始数据 SHA256 去重核对、v2/APP/v5 标签版本审计与质量弱监督规则验证 |
| 建模与评估 | 96 维特征工程；经典/物理/深度模型与 PGAP-Net v3 训练、E1–E6 消融评估、Platt 校准质量门与 Mondrian 共形预测 |
| 系统与文档 | 5 折 ONNX 离线推理封装、PyQt5 本地桌面工作台、`core/rules.py` 与 CI 测试、Blender 5.3.1 3D 建模渲染、打包与报告/PPT/视频制作 |

<p align="right"><sub>FrictionLab AI · v3.0.0 · 2026</sub></p>
