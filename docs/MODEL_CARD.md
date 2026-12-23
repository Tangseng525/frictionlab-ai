# 模型卡（Model Card）— FrictionLab AI v2.2

> 适用版本：`FrictionLab AI 2.2`（提交 `main`，2026-12）  
> 适用范围：全国大学生物理实验竞赛「金属与冰的摩擦系数测量」自研装置导出的多通道力传感器 CSV；教学与科研辅助用途。

## 1. 模型概述

| 项目 | 内容 |
|---|---|
| 任务 1（T1） | 摩擦系数 μ 回归：由 96 维物理特征预测 μ |
| 任务 2（T2） | 信号质量判别：预测该次测量是否「需复核」（弱监督标签） |
| 任务 3（T3） | 稳态区间可解释性：PGAP-Net 输出时间注意力 `α_t`，定位真正参与读数的稳态段 |
| 主读数模型 | `0.6 × Physics-Huber + 0.4 × GBR-Huber` 加权集成（`outputs/models/ensemble_weights.json`） |
| 质量模型 | `RandomForestClassifier`（5 折集成） + PGAP-Net 多任务质量头；阈值 35% / 65% |
| 可解释模型 | PGAP-Net（`SteadySegNet`）：5 折 `.pt` 检查点 + 5 折 ONNX Runtime 推理（无 PyTorch 兜底） |
| 训练数据 | `data/features.csv`（229 条独立波形，227 条 μ 有效）；`data/raw/*.csv` 原始多通道时序 |
| 输入 | 96 维统计 / 形态 / 频域特征（力 58 + 惯性 25 + 上下文 13）与 8×192 重采样张量 |
| 输出 | μ 点估计、近似 90% 波动区间、质量风险概率与判定、稳态注意力区间、自动诊断与 3D 名义运动重建 |

## 2. 数据与标签

- **去重**：408 个原始 CSV 经 SHA256 内容去重得到 **229 条独立波形**（含 164 条完全重复副本；按文件名统计会高估样本量）。
- **标签版本审计**：历史存在 v2 / APP / v5 三版规则标签。v2 与 APP 在 166 条重合样本上 Pearson `r = 0.661`、`MAE = 0.042`、中位绝对差 `0.019`；三版差异约 `0.02–0.04`。本项目统一采用 **v5 核心重算标签**。
- **质量弱监督标签**：229 条中 162 条「可用」、67 条「需复核」（29.3%）；E6 误差分层中 65 条需复核样本具有有效 μ。
- **μ 标签统计（227 条有效）**：均值 0.1248、标准差 0.0710、中位 0.1124、范围 0.030–0.484。
- **标签性质**：μ 由规则测量管线 v5 生成，**不是独立计量金标准**；下游指标反映的是「与 v5 规则读数的一致性」。

## 3. 特征工程

| 特征组 | 维度 | 说明 |
|---|---:|---|
| 力信号特征 | 58 | 活跃段统计（均值 / 中位 / 分位数 / 标准差 / 斜率）、峰值、平台波动、采样间隔、静息段噪声、频域能量等 |
| 惯性特征 | 25 | 三轴加速度与角速度的 RMS / 最大绝对值、与力的相关系数、窗口内 RMS、惯量力估计等 |
| 工况上下文 | 13 | 正压力 N、温度、时长、采样率、基线等上下文变量 |
| 时序张量 | 8 × 192 | 力、三轴加速度、三轴角速度、温度按稳态窗重采样，用于 PGAP-Net 与深度基线 |

> **Z 轴解析修复与 v2.2 重训**：原始表头形如 `YSC-4211-110-085加速度_Z`，旧版表头分类器因判断 `"Y" in c` 将 Z 轴误判为 Y 轴（目标键已占用而忽略），导致旧特征表中 `acc_az_*` 与 `gyro_gz_*` 恒为 0。新版解析器（`src/io_utils.py`）已修复并支持中英文、带单位、无表头与列序自动判定；v2.2 通过 `src/rebuild_features_from_dataset.py` 重建 `features.csv` 与 `windows.npz`（229/229 条样本恢复 Z 轴通道），并全量重训经典 / 物理 / 深度 / PGAP-Net / 质量模型与重新导出 5 折 ONNX。重训后主任务集成 MAE 0.0291 → **0.0289**、R² 0.627 → **0.631**，PGAP-Net R² 0.307 → **0.402**、注意力 IoU 0.264 → **0.284**，质量分类 LR F1 0.545 → **0.586**、GradientBoosting AUC **0.758**；推理端 `src/inference.py` 已移除旧的 Z 轴缺失兼容逻辑。

## 4. 训练与评估协议

- **验证协议**：`StratifiedGroupKFold(n_splits=5, shuffle=True)`，按原始按键 / 记录分组，防止同一波形的重叠窗口跨折泄漏；重复随机种子 **42 / 2025 / 2026**，报告均值 ± 标准差。
- **质量分类**（`src/models_classic.py`）：LogisticRegression（C=0.1，class_weight=balanced）、GradientBoosting（200 树，lr=0.03，depth=2）、RandomForest / ExtraTrees（500 树）、HistGradientBoosting 与无监督 IsolationForest 对照；v2.2 经超参对比后引入 GradientBoosting 并将 LR 正则 C 由 1.0 调至 0.1。
- **经典 / 物理模型**（`src/models_classic.py`）：
  - `Physics-Huber`：仅 3 个活跃段分位特征（4 参数），`HuberRegressor(epsilon=1.35, alpha=1e-3)`，OOF MAE 0.0305。
  - `GBR-Huber`：`GradientBoostingRegressor(n_estimators=300, learning_rate=0.03, max_depth=2, subsample=0.9, loss="huber")`。
  - 对照：Ridge、SVR（QuantileTransformer + RBF）、RandomForest（500 树）、ExtraTrees（500 树）、HistGBDT、KNN、MLP。
- **PGAP-Net**（`src/pgap_net.py`）：`SteadySegNet(in_ch=8, ctx_dim=13)` 三层膨胀残差卷积 → 时间概率 → 归一化注意力 `α_t`；物理读数层 `μ = Σ α_t · ((F_t − b)/N)` 无自由回归参数；联合优化读数损失与质量多任务头。`epochs=120, batch=32, lr=1.5e-3, weight_decay=1e-4, cosine schedule, patience=20`，5 折内层 6 折早停。
- **深度基线**（`src/deep_models.py`）：1D-CNN、BiGRU、CNN-BiGRU、MLP 等，小样本下均弱于物理特征模型。
- **ONNX 导出**（`src/export_pgap_onnx.py`）：5 折 legacy ONNX（opset 17），与 PyTorch 输出误差 < 1e-6；无 PyTorch 环境自动切换。

## 5. 主要指标

| 任务 / 模型 | MAE | R² | 备注 |
|---|---:|---:|---|
| 集成（0.6 PH + 0.4 GBR） | **0.0289 ± 0.0006** | **0.631 ± 0.019** | MAPE 32.3%，Spearman 0.767 |
| 质量可用子集（n=162） | 0.0277 | 0.717 | 质量门筛选后 |
| 需复核子集（n=65） | 0.0314 | −0.022 | 误差显著更大 |
| Physics-Huber（4 参数） | 0.0305 | 0.575 | 仅 3 个活跃段特征 |
| 物理基线 B0-simple | 0.0512 | 0.015 | 全段均值 |
| 最优深度基线 CNN-BiGRU | 0.0347 | 0.449 | 小样本下仍弱于物理特征 |
| PGAP-Net（学习注意力） | 0.0332 | 0.402 | 注意力 IoU 0.284 |
| Oracle 稳态窗（上界） | 0.0104 | 0.686 | 理想稳态区间 |

质量分类（E5）：LogisticRegression（C=0.1）正类 F1 **0.586**；GradientBoosting ROC-AUC **0.758**、RandomForest **0.754**；无监督 IsolationForest AUC 仅 **0.575**。完整 E1–E6 表格见 [EVALUATION.md](EVALUATION.md)。

## 6. 不确定性、阈值与 OOD

- **质量阈值**：风险概率 `< 35%` 可用、`35%–65%` 建议复核、`≥ 65%` 高风险；由 `src/core/rules.py` 唯一定义，界面展示规则与来源。
- **近似 90% 区间**：`σ² = RMSE_oof(q)² + 0.5 × Var(Physics-Huber, GBR-Huber, RandomForest)`，`RMSE_oof(q)` 在可用（0.03942）与需复核（0.05005）间按风险概率插值；区间 `μ ± 1.645·σ`。为启发式合成，**非严格共形预测**。
- **OOD 提示**：上传文件不在训练集或基线由启发式估计时告警；统计 96 维特征超出训练集 P1–P99 的比例（>10% 提示、>15% 判为分布外风险）。
- **上传基线**：训练样例使用 v5 基线；上传新 CSV 采用启发式静息基线估计，界面显式标注分布差异。

## 7. 适用场景与禁止用途

**适用**：课程/科研辅助读数、批量数据初筛、复核优先级排序、实验过程可视化与教学演示。  
**不适用 / 禁止**：
- 不作为计量校准、工程安全或竞赛最终评分的唯一依据；
- 不用于跨装置、跨材料体系的外推结论而未重新验证（留一族外推中速度族 R² 仅 0.065）；
- 不将 3D 视口与 Blender 参考影片当作真实运动计量（由力累积与惯性微动重建，不含位移编码器 / 高速相机）；
- 不将质量门当作自动剔除规则（ROC-AUC 0.70–0.75，仅作人工复核前风险提示）。

## 8. 局限与后续计划

1. 样本仅 229 条、实验族不均，Ra / 转速等元数据缺失；计划补测多金属与更密集温度 / 速度 / 压强 / 粗糙度工况。
2. μ 标签由规则管线生成，存在 0.02–0.04 标签噪声下界；计划引入冰摩擦物理本构（Arrhenius、犁沟项、Stribeck、压力熔化）。
3. 注意力 IoU 0.284，稳态定位仍是精度瓶颈；计划多尺度窗口候选 + 排序学习，并探索 IcesAEs / PUTany / ML-Tribo 迁移。
4. 质量分类 AUC 0.70–0.75；计划多标签缺陷分类、共形预测与主动学习。
5. Z 轴特征已修复解析并在 v2.2 重训中启用：集成 MAE 0.0291 → 0.0289、R² 0.627 → 0.631，PGAP-Net R² 0.307 → 0.402、注意力 IoU 0.264 → 0.284；质量分类同步优化（LR C=0.1、加入 GBDT）。
6. 3D 为名义重建；计划加装位移编码器或视觉标定，接入 ESP32 实时采集与自动配重识别。

## 9. 复现与版本

```bash
cd 02_代码
pip install -r requirements-dev.txt
python src/rebuild_features_from_dataset.py   # 如需从 raw CSV 重建特征与窗口
python src/models_classic.py
python src/deep_models.py --stage main
python src/pgap_net.py
python src/deep_models.py --stage quality
python src/interpret.py
python src/export_pgap_onnx.py
QT_QPA_PLATFORM=offscreen python -m pytest -q
```

- 代码与模型工件：`02_代码/src/`、`02_代码/outputs/models/`、`02_代码/outputs/metrics/`
- 评测明细：[EVALUATION.md](EVALUATION.md)
- 变更记录：[CHANGELOG.md](../CHANGELOG.md)
