# 评测协议与实验结果（E1–E7）

> 本页所有数字均来自 `02_代码/outputs/metrics/` 与 `outputs/predictions/` 中的脚本产物；经典模型与深度模型统一使用随机种子 **42 / 2025 / 2026**（至少 3 个种子），汇总表给出 **均值 ± 标准差**。
> 回归与质量任务采用 **5 折分组交叉验证（StratifiedGroupKFold，按原始按键/记录分组）**，避免同一波形的窗口泄漏。
> 逐样本 OOF：`outputs/predictions/oof_e1_classic_seed*.csv`、`oof_e1_deep_seed*.csv`、`oof_e1_pgap_seed*.csv`（227 条有效 μ，每样本恰在一个验证折）；`oof_e5_quality_seed*.csv`、`oof_e5_qualitycnn_seed*.csv`（229 条，每样本恰在一个验证折）。

## 0. 数据与标签审计

| 项目 | 数值 | 说明 |
|---|---|---|
| 原始 CSV | 408 | 含 164 条完全重复副本 |
| SHA256 内容去重 | 229 条独立波形 | 按内容哈希而非文件名去重 |
| μ 有效 | 227 条 | 2 条因稳态窗口无效缺失 μ |
| 质量可用 / 需复核 | 162 / 67 | 质量弱监督正类占 29.3%；E6 误差分层中 65 条需复核具有有效 μ |
| 特征 / 重采样 | 96 维 / 8×192 | 力 58 + 惯性 25 + 上下文 13；主特征版本 `f96-v5.1` |
| v2 ↔ APP 标签一致性 | r = 0.661，MAE = 0.0420 | 166 条重合样本，中位绝对差 0.0194；统一采用 v5 核心重算标签 |

μ 标签统计（227 条有效）：均值 0.1248、标准差 0.0710、中位 0.1124、范围 0.030–0.484。

## E1 主任务：μ 回归模型对比

经典模型与超参数未变；深度时序模型在第三阶段按 3 个种子重训，下面深度的“±”为**跨种子标准差**（`e1_deep_by_seed.csv` / `e1_deep_summary.csv`），经典为跨种子标准差（`e1_regression_by_seed.csv`）。

| 模型 | 家族 | MAE（均值 ± 标准差） | R²（均值 ± 标准差） |
|---|---|---:|---:|
| 集成(Physics-Huber 0.6 + GBR-Huber 0.4) | 经典/物理/集成 | 0.0291 ± 0.0007 | 0.627 ± 0.019 |
| Physics-Huber | 经典/物理/集成 | 0.0305 ± 0.0012 | 0.575 ± 0.049 |
| GBR-Huber | 经典/物理/集成 | 0.0306 ± 0.0003 | 0.557 ± 0.013 |
| RandomForest | 经典/物理/集成 | 0.0314 ± 0.0005 | 0.535 ± 0.009 |
| ExtraTrees | 经典/物理/集成 | 0.0318 ± 0.0002 | 0.519 ± 0.007 |
| HistGradientBoosting | 经典/物理/集成 | 0.0322 ± 0.0006 | 0.537 ± 0.017 |
| PGAP-Net | 深度时序 | 0.0335 ± 0.0007 | 0.368 ± 0.054 |
| SVR | 经典/物理/集成 | 0.0338 ± 0.0015 | 0.527 ± 0.025 |
| KNN | 经典/物理/集成 | 0.0366 ± 0.0005 | 0.418 ± 0.025 |
| MLP | 经典/物理/集成 | 0.0380 ± 0.0026 | 0.452 ± 0.088 |
| CNN-BiGRU | 深度时序 | 0.0380 ± 0.0013 | 0.396 ± 0.043 |
| BiGRU | 深度时序 | 0.0400 ± 0.0009 | 0.335 ± 0.015 |
| Ridge | 经典/物理/集成 | 0.0409 ± 0.0016 | 0.393 ± 0.053 |
| 1D-CNN | 深度时序 | 0.0410 ± 0.0005 | 0.308 ± 0.023 |
| 物理基线(B0-simple 全段均值) | 经典/物理/集成 | 0.0512 ± 0.0000 | 0.015 ± 0.000 |

**结论**：0.6×Physics-Huber + 0.4×GBR-Huber 集成取得最优 MAE **0.0291 ± 0.0007**、R² **0.627 ± 0.019**；
仅用 4 个参数的 Physics-Huber（MAE 0.0305）仍优于 96 维随机森林与全部端到端深度时序模型；深度模型中 PGAP-Net 最优（MAE 0.0335 ± 0.0007）。
质量可用子集（n=162）上集成模型 MAE 0.0277、R² 0.718。

> 第三阶段重训前仓库旧深度表为单 seed 值（如 CNN-BiGRU 0.0371、PGAP 0.0353）；重训时统一设置 CPU 单线程（小模型多线程争用严重）并按 3 个种子重跑，数值变化属于重训结果，未手工改写任何指标。

## E2 输入特征组消融

| 输入特征组 | 维度 | MAE | R² |
|---|---:|---:|---:|
| 仅力信号特征 | 58 | 0.0305 | 0.546 |
| 力+惯性 | 83 | 0.0308 | 0.541 |
| 力+工况上下文 | 71 | 0.0309 | 0.536 |
| 力+惯性+上下文(全部) | 96 | 0.0313 | 0.527 |
| 仅工况上下文(参照) | 13 | 0.0555 | -0.113 |

**结论**：58 维力形态/频域特征略优于 96 维全特征；仅工况上下文 R² 为负，说明 μ 信息主要来自力信号本身。

## E3 注意力定位消融

生成脚本：`02_代码/src/interpret.py` 中的 `generate_e3_attention_ablation()`；固定使用 PGAP 5 折分组 CV（seed=42）的逐样本 OOF 注意力（`outputs/predictions/attention_pgap.npz`），样本为 μ 有效的 227 条，输出 `outputs/metrics/e3_attention_ablation.csv`（在报告所需五列外追加 `seed`、`n` 列）。

| 注意力方式 | MAE | RMSE | R² | 相关系数 |
|---|---:|---:|---:|---:|
| 均匀注意力(整段平均) | 0.0509 | 0.0701 | 0.020 | 0.586 |
| Oracle稳态窗(v5) | 0.0104 | 0.0397 | 0.686 | 0.879 |
| PGAP-Net学习注意力 | 0.0327 | 0.0535 | 0.430 | 0.702 |

**结论**：读数公式固定时，仅改变注意力区间即让 R² 从 0.020 → 0.430 → 0.686；PGAP-Net 注意力与 v5 稳态区间平均 IoU 为 0.281（`e6_attention_iou.csv`），稳态定位仍是主要改进空间。

> **与旧报告表格的差异说明（未改报告迁就代码）**：均匀注意力与 Oracle 行与旧报告逐位一致；PGAP 学习注意力行旧报告为 MAE 0.0353 / R² 0.307，是因为旧报告读取的是重训前保存的 `attention_pgap.npz`。第三阶段按 3 种子重训 seed=42 PGAP 后，注意力与读数更新为 0.0327 / R² 0.430，因此当前脚本产物与旧报告该项不再相同；差异原因即模型重训，不是 E3 计算口径变化（重训前运行同一脚本已核对为旧值完全一致）。

## E4 评估协议与留一族外推

| 评测协议 | MAE | R² |
|---|---:|---:|
| 分组StratifiedGroupKFold | 0.0314 ± 0.0005 | 0.535 |
| 留一族外推:压强×温度(W) | 0.0261 | 0.248 |
| 留一族外推:压强×温度(Y) | 0.0206 | 0.862 |
| 留一族外推:四段组合 | 0.0285 | 0.316 |
| 留一族外推:粗糙度×温度 | 0.0375 | 0.463 |
| 留一族外推:粗糙度重复 | 0.0388 | 0.405 |
| 留一族外推:组合(Z) | 0.0583 | 0.429 |
| 留一族外推:速度 | 0.0195 | 0.007 |
| 留一族外推:速度预实验 | 0.0222 | 0.763 |
| 随机KFold | 0.0313 ± 0.0001 | 0.539 |

**结论**：随机 KFold 与分组 KFold 几乎一致（R² 0.539 vs 0.535），重复泄漏受控；留一族外推中压强×温度(Y)、速度预实验较好，速度族 R² 仅 0.007，跨工况泛化仍有限。

## E5 质量分类

经典质量模型（3 种子均值，`e5_quality_summary.csv`）：

| 模型 | Accuracy | 正类 F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|
| LogisticRegression | 0.706 | 0.545 | 0.701 | 0.514 |
| HistGradientBoosting | 0.713 | 0.497 | 0.734 | 0.520 |
| ExtraTrees | 0.721 | 0.463 | 0.745 | 0.543 |
| RandomForest | 0.732 | 0.439 | 0.749 | 0.564 |
| IsolationForest(无监督) | 0.645 | 0.393 | 0.571 | 0.332 |

深度质量模型（3 种子均值 ± 标准差，`e5_deep_quality_summary.csv`）：

| 模型 | Accuracy | 正类 F1 | F1-macro | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|
| QualityCNN(深度) | 0.606 ± 0.055 | 0.437 ± 0.019 | 0.564 ± 0.028 | 0.597 ± 0.033 | 0.385 ± 0.026 |

**结论**：LogisticRegression 正类 F1 最高 0.545；RandomForest / ExtraTrees 的 ROC-AUC 最高 0.749 / 0.745；QualityCNN 深度质量头 ROC-AUC 0.597，未超过经典树模型；无监督 IsolationForest AUC 仅 0.571，说明质量弱监督标签不可缺。

## E6 误差结构、区间校准与覆盖率实测

按质量标签分层（5 折分组 OOF）：

| 质量标签 | n | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| 可用（0） | 162 | 0.0277 | 0.0394 | 0.718 |
| 需复核（1） | 65 | 0.0317 | 0.0500 | -0.030 |

按实验族分层：`e6_error_by_family.csv`（数值与上一阶段一致）。

注意力与稳态区间平均 IoU = 0.281（`e6_attention_iou.csv`）。

### 区间校准与覆盖率实测

`src/interpret.py` 输出 `outputs/metrics/uncertainty_calibration.json`，包含分组 OOF RMSE（全量 227 / 可用 162 / 需复核 65）、残差分位（q05/q10/q50/q90/q95）与绝对残差分位；`core.rules.uncertainty_interval` 优先读取该 JSON，文件缺失或损坏时回退原常量（0.04273 / 0.03942 / 0.05005，现有区间数值保持不变）。

在 227 条 seed=42 OOF 样本上（质量概率取 OOF RF 与 OOF PGAP 各 0.5 的部署同口径合成，见 `uncertainty_calibration.json` 的 `coverage.qprob_source`）实测：

| 分组 | n | 名义覆盖率 | 覆盖率实测 | 平均区间宽度 | 中位区间宽度 | 平均 sigma |
|---|---:|---:|---:|---:|---:|---:|
| 全部有效样本 | 227 | 90% | 93.4% | 0.1407 | 0.1344 | 0.0433 |
| 质量可用 (0) | 162 | 90% | 93.8% | 0.1397 | 0.1333 | 0.0429 |
| 需复核 (1) | 65 | 90% | 92.3% | 0.1432 | 0.1383 | 0.0445 |

**结论**：名义 90% 启发式区间实测覆盖率 93.4%（偏差 +3.4 个百分点），略偏保守但接近名义水平（未超过 5 个百分点阈值）；没有通过调整区间宽度去凑覆盖率。区间仍标注为“启发式近似、非严格共形预测”，UI 与报告统一显示「覆盖率实测」。详见 `outputs/metrics/e6_interval_coverage.csv` 与 `results_summary.json`。

## E7 FFT 频段并行实验（v1 主特征 vs v2 归一化频率）

背景：输入为 192 点时间归一化重采样，长记录实际采样率下降，Nyquist 可能远低于 3Hz，v1 固定 1Hz/3Hz 切分会出现高频段恒为 0。v2 仅将 6 个频域特征改为按 Nyquist 比例（1/3、2/3 Nyquist）切分与归一化频率（cycles/sample）表示，其余 90 维完全一致；主特征 `data/features.csv` 未替换，v2 仅作为并行实验分支保存在 `outputs/experiments/features_v2.csv`。

同一套模型、同一套分组折、同样 3 个种子下的对比（完整表见 `outputs/metrics/e7_fft_v2_comparison.csv`）：

| 任务 | 模型 | 指标 | v1 主特征 | v2 FFT 归一化 | 结论 |
|---|---|---|---:|---:|---|
| 回归 | Ensemble | MAE / R² | 0.0291 / 0.627 | 0.0289 / 0.630 | R² +0.0026，未达预设实质提升阈值 |
| 回归 | GBR-Huber | MAE / R² | 0.0306 / 0.557 | 0.0303 / 0.564 | 略有提升 |
| 回归 | RandomForest | MAE / R² | 0.0314 / 0.535 | 0.0314 / 0.539 | 基本持平 |
| 质量 | RandomForest | F1 / ROC-AUC | 0.439 / 0.749 | 0.447 / 0.744 | ROC-AUC 降 0.0057 |
| 质量 | LogisticRegression | F1 / ROC-AUC | 0.545 / 0.701 | 0.562 / 0.706 | 略有提升 |

**决策**：**保留主特征集 v1，不切换**。v2 对回归最优集成仅有 +0.0026 R² 的微弱提升（未达 +0.005 且 MAE 改善仅 0.0001），同时质量 RandomForest ROC-AUC 下降 0.0057，且频域特征尺度语义变化会增加报告解释成本；因此 v2 保留为并行实验分支，记录于 `outputs/metrics/e7_fft_v2_decision.json`。

## PGAP-Net checkpoint 训练集口径

- 外层 5 折分组 CV：每折从外层训练集再按分组切 6 份，**5/6 训练、1/6 内层验证早停**（`StratifiedGroupKFold(n_splits=6)`），保存的是**内层早停模型**，不是在外折全量训练集上重训的模型；因此部署 checkpoint 的训练样本数约为外折训练集的 5/6。
- 元数据记录在 `outputs/models/pgap_checkpoints.json`（`training_protocol=inner_early_stopping`、每折外折/内层训练/内层验证样本数、seed、fold），checkpoint 内也写入 `train_protocol`。
- seed=42 的 5 折 checkpoint 为部署版（`outputs/models/pgap_seed42_fold{0..4}.pt`），重训后由 `export_pgap_onnx.export_all()` 自动同步导出 5 个 ONNX 与 `pgap_norm.json`（实测 ONNX vs PyTorch：max|Δalpha| ≤ 2.8e-8、max|Δqlogit| ≤ 6.8e-7）；固定输入回归期望值随之更新（`tests/test_inference_regression.py`：样本 000/020 的 `pred_pgap` 变为 0.037475/0.094364，`q_pgap` 变为 0.365428/0.542235）。
- seed=2025/2026 仅用于多随机种子波动统计，checkpoint 单独保存于 `outputs/models/experiments/pgap_seed{seed}_fold{k}.pt`，不覆盖部署工件。
- 目前没有外层全量重训部署版；若后续需要，应单独命名为 `pgap_seed42_fold{k}_full.pt/.onnx` 并另行评估，不覆盖上述工件。

## 特征性能优化等价性

- `features.py` 的滑动中位数改用 `sliding_window_view` 向量化（仅两端少量点保留截断窗口循环），Hampel 复用同一实现；`preprocess.py` 的 `robust_baseline` / `estimate_baseline_upload` 用滑窗视图一次计算全部窗口 `np.std`，消除逐窗重复计算。
- 惯性力质量常数优先取标签/元数据 `质量kg`（`process_one` 写入 `rec["mass_kg"]`），缺失或非法时才回退 `DEFAULT_MASS_KG = 0.3926`。
- 全量 229 条记录重算特征与固化 `data/features.csv` 逐列最大差异 **3.6e-12 < 1e-9**；`data/features.csv` 与 `data/windows.npz` 的 SHA256 与优化前完全一致（详见 `tests/test_stage3_reproducibility.py`）。

## 复现实验

```bash
cd 02_代码
pip install -r requirements-dev.txt
python src/models_classic.py          # 经典 E1/E2/E4/E5 + 真实 OOF + *_by_seed.csv
python src/deep_models.py --stage main    # 1D-CNN/BiGRU/CNN-BiGRU 3 seeds + OOF
python src/deep_models.py --stage quality # QualityCNN 3 seeds + OOF + 汇总
python src/pgap_net.py                # PGAP 3 seeds + 部署 seed42 重训 + ONNX 自动导出
python src/interpret.py               # E3 消融、区间校准 JSON、E6 覆盖率/宽度、汇总
python src/fft_v2_experiment.py       # E7 FFT v2 并行对比（不改主特征）
QT_QPA_PLATFORM=offscreen python -m pytest -q
python -m ruff check src tests
```
