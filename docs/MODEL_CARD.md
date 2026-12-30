# 模型卡（Model Card）— FrictionLab AI v3.0.0

> 适用版本：`FrictionLab AI 3.0.0`（Aurora Telemetry Studio，2026-12）  
> 适用范围：全国大学生物理实验竞赛「金属与冰的摩擦系数测量」自研装置导出的多通道力传感器 CSV；教学与科研辅助用途。

## 1. 模型概述

| 项目 | 内容 |
|---|---|
| 任务 1（T1） | 摩擦系数 μ 回归：由 96 维物理/形态特征预测 μ |
| 任务 2（T2） | 信号质量判别：预测该次测量是否「需复核」（弱监督标签） |
| 任务 3（T3） | 稳态区间可解释性：PGAP-Net v3 输出温度缩放注意力 `α_t`，定位稳态平台 |
| 主读数模型 | `0.4 × Physics-Huber + 0.6 × GBR-Huber(力58维)` 加权集成 |
| 不确定度校准 | **Mondrian 分层共形预测**（`outputs/models/conformal_cal.json`，目标 90% 覆盖率） |
| 质量门模型 | **LR+GBDT 校准集成**（折内 Platt 校准，`outputs/models/quality_ensemble.joblib`）+ PGAP-Net v3 多任务质量头；阈值 35% / 65% |
| 深度可解释模型 | **PGAP-Net v3**（89,635 参数，3 块膨胀残差 + 温度缩放 Softmax）：5 折 `.pt` + 5 折 ONNX Runtime |
| 训练数据 | `data/features.csv`（229 条独立波形，227 条 μ 有效）；`data/raw/*.csv` |
| 输出 | μ 点估计、Mondrian 90% 共形区间、质量风险概率与判定、稳态注意力区间、自动诊断与 17 帧 Cycles 3D 名义运动重建 |

## 2. 数据与标签

- **SHA256 去重**：408 个原始 CSV → **229 条独立波形**（剔除 164 条完全重复副本）。
- **标签版本审计**：历史 v2 与 APP 在 166 条重合样本上 Pearson `r = 0.661`、`MAE = 0.0420`、中位绝对差 `0.0194`。本项目统一采用 **v5 核心重算标签**。
- **质量弱监督标签**：229 条中 162 条「可用」、67 条「需复核」（29.3%）；E6 误差分层中 65 条需复核样本具有有效 μ。
- **μ 标签统计（227 条有效）**：均值 `0.1248`、标准差 `0.0710`、中位 `0.1124`、范围 `0.030–0.484`。

## 3. 核心算法与架构（v3.0）

- **主集成模型**：`0.4 × Physics-Huber`（仅 3 个活跃段分位特征，4 参数）+ `0.6 × GBR-Huber(力58维)`（剔除冗余惯性/上下文噪声，单模最优 `0.0295`）。
- **PGAP-Net v3**：共享编码器（Stem 32 + 3 个残差膨胀卷积 64，dilation 1/2/4）→ 温度缩放 Softmax 注意力（`τ ∈ [0.5, 3]`）→ 无自由回归参数物理读数层 `μ = Σ α_t · (F_t − b)/N` → Platt 校准质量多任务头。联合损失：`20·L_reg + 0.8·BCE + 0.5·Dice + 0.2·L_q + 0.02·L_ent`。
- **LR+GBDT 校准质量集成**：LogisticRegression（`C=0.1`, balanced）与 GradientBoosting 等权融合 + 折内 Platt 校准，ROC-AUC 达 **`0.774`**、Accuracy **`76.7%`**。
- **Mondrian 分层共形预测**：在 5 折分组 OOF 残差上按质量层（可用 / 复核）分别标定 90% 分位宽度，彻底替代旧版启发式区间。
- **ONNX Runtime 离线部署**：5 折 PGAP-Net v3 导出 ONNX（`max|Δalpha| <= 2.26e-6`、`max|Δqlogit| <= 9.54e-6`），打包版无 PyTorch 依赖，完全本地运行。

## 4. 关键实测指标（5 折 StratifiedGroupKFold）

| 模型 / 模块 | MAE | R² | 备注 |
|---|---:|---:|---|
| **集成（0.4 PH + 0.6 GBR-力58）** | **0.0284 ± 0.0004** | **0.634 ± 0.010** | 较 B0-simple（0.0512）降 **44.5%** |
| GBR-Huber(力58维) | 0.0295 ± 0.0006 | 0.585 ± 0.012 | 最优单模型 |
| Physics-Huber（4 参数） | 0.0305 ± 0.0012 | 0.575 ± 0.049 | 极简物理先验 |
| **PGAP-Net v3（89.6k）** | **0.0309 ± 0.0051** | **0.489 ± 0.279** | **首次超越 RandomForest（0.0311）** |
| RandomForest（96 维） | 0.0311 ± 0.0003 | 0.543 ± 0.007 | 经典树基准 |
| CNN-BiGRU（深度基线） | 0.0347 ± 0.0045 | 0.449 ± 0.210 | 最强端到端深度基线 |
| 质量可用子集（n=162） | 0.0274 | 0.703 | 主集成分层表现 |
| 需复核子集（n=65） | 0.0318 | −0.028 | 误差显著高于可用子集 |
| Oracle 稳态窗（上界） | 0.0104 | 0.686 | 理想稳态定位上界 |

**Mondrian 共形覆盖率验证（目标 90%）**：总体 OOF 实测 **`90.7%`**（`q90 = ±0.0696`）、可用层 **`90.7%`**（`q90 = ±0.0661`）、复核层 **`92.3%`**（`q90 = ±0.0753`）。

**质量分类（E5）**：`LR+GBDT校准集成` Accuracy **`76.7%`**、ROC-AUC **`0.774`**；`LogisticRegression` 正类 F1 **`0.586`**；无监督 `IsolationForest` AUC 仅 **`0.575`**。

## 5. 适用场景与边界声明

- **适用**：课程/科研辅助读数、批量数据初筛、复核优先级排序、实验过程可视化与教学演示。
- **边界**：
  - μ 标签由规则管线 v5 生成，非独立计量金标准；
  - 留一族外推中速度族 R² 仅 `0.065`，跨工况泛化仍需补采多金属数据与物理本构约束；
  - 3D 视口（17 帧 Cycles 多视角图集）与 Blender 720p 参考影片均为基于归一化力的**名义位移演示**，不能替代真实位移编码器或高速相机；
  - 质量门定位为人工复核前的风险提示，不宜用于全自动剔除。

## 6. 复现命令

```bash
cd 02_代码
pip install -r requirements-dev.txt
python src/models_classic.py
python src/pgap_net.py
python src/deep_models.py --stage main
python src/deep_models.py --stage quality
python src/interpret.py
python src/export_pgap_onnx.py
QT_QPA_PLATFORM=offscreen python -m pytest -q
```

详见 [EVALUATION.md](EVALUATION.md) 与 [CHANGELOG.md](../CHANGELOG.md)。
