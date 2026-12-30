# Changelog

本项目遵循语义化版本；课程大作业公开发布版均为匿名「FrictionLab AI 项目组」。

## [3.0.0] — 2026-12

### 算法、共形校准与质量门跃升
- **主集成升级**：引入基于 E2 消融结果的 `GBR-Huber(力58维)` 特征净化模型，构造 `0.4 × Physics-Huber + 0.6 × GBR-Huber(力58维)` 加权集成；5 折分层分组交叉验证（StratifiedGroupKFold × 3 种子）下取得 **MAE `0.0284 ± 0.0004`**、**R² `0.634 ± 0.010`**，较全段均值物理基线 `0.0512` 降低 **44.5%**；
- **PGAP-Net v3（89,635 参数）**：3 块膨胀残差卷积（dilation 1/2/4）+ 温度缩放 Softmax 聚焦注意力（`τ ∈ [0.5, 3]`）+ 无自由回归参数物理读数层 $\mu_{\mathrm{PGAP}} = \sum_t \alpha_t (F_t - b)/N$ + 联合多任务损失 `20·L_reg + 0.8·BCE + 0.5·Dice + 0.2·L_q + 0.02·L_ent`，MAE 降至 **`0.0309 ± 0.0051`**、R² 升至 **`0.489`**，**首次超越 RandomForest（`0.0311`）**；
- **LR+GBDT 校准质量门**：LogisticRegression（`C=0.1`, balanced）与 GradientBoosting 等权融合并做折内 Platt 概率校准，Accuracy **`76.7%`**、ROC-AUC 升至 **`0.774`**（显著优于无监督 `IsolationForest` `0.575`）；
- **Mondrian 分层共形预测（90% 目标）**：在 5 折分组 OOF 残差上按质量层分别标定分位半宽，总体实测覆盖 **`90.7%`**（`±0.0696`）、可用层 **`90.7%`**（`±0.0661`）、复核层 **`92.3%`**（`±0.0753`），彻底替代旧版启发式区间。

### ONNX 离线部署与 3D 名义运动重建
- 重新导出 5 折 PGAP-Net v3 至 ONNX Runtime（`max|Δalpha| <= 2.26e-6`、`max|Δqlogit| <= 9.54e-6`），打包版无 PyTorch 依赖，完全本地离线推理；
- 重建 CNC 冰槽冷台、拉丝不锈钢滑块与黄铜砝码 Blender 5.3.1 模型，Cycles OptiX 离线渲染 17 帧多视角透明滑块精灵图集与倒影图集（`6477×213`），以及 150 帧 720p 30fps 参考影片 `frictionlab_ice_slide.mp4`；
- `pytest` **19/19 通过**、`ruff check src tests` 0 错误，通过 GitHub Actions CI 自动验证。

### 本地桌面工作台功能升级
- 完善离线工作台 4 个核心模块：单样本实时推理与共形区间游标尺（含多通道推力/注意力、三轴加速度、温度/角速度波形切换及局部特征归因）、批量 CSV 筛查与二维风险-摩擦分布视图、229 条独立波形数据审计图谱、动态读取 `outputs/metrics/` 的模型评测中心；
- 新增 `3D 运动重建大屏精览` 独立视口与 `core/rules.py` 单一规则诊断源。

### 报告、PPT、视频与开源治理
- 37 页 LaTeX 报告全面同步 v3.0 动态数据与 0 Error / 0 严重溢出排版；
- 16 页汇报 PPT（全篇放大字号提升演示可读性，4 套浅色 + 3 套深色差异化背景，页码位置与字号统一，100% 动态读取 `metrics/`）；
- 全新 1080p 30fps `edge-tts` 神经语音汇报视频（平滑淡入淡出转场，`≤ 175s`）与精确 `.srt` 字幕；
- 新增 `CONTRIBUTING.md`、`SECURITY.md`、GitHub Issue/PR 模板与 `v3.0.0` 安装包 `FrictionLabAI_Setup_v3.0.0.exe`；`packaging/build_exe.py` 完整打包 `outputs/metrics/`、`outputs/models/` 与 17 帧 3D 图集。

## [2.2.0] — 2026-12

- 修复历史 Z 轴表头解析 bug，全量重训模型（MAE `0.0289`、R² `0.631`）；
- 新增 Inno Setup 6 中文 Windows 安装包、拖拽 CSV、小窗口滚动布局与 3 分钟汇报视频。

## [2.1.0] — 2026-12

- 新增 Blender Cycles 实时 3D 运动视口、PyInstaller `onedir` 独立桌面包、ONNX Runtime 双后端推理、`src/core/rules.py` 单一规则来源与 18 项 pytest + GitHub Actions CI。

## [2.0.0] — 2026-12

- 从规则管线升级为本地 PyQt5 桌面工作台，新增 Blender Cycles 参考影片、批量分析、数据总览与导出功能。

## [1.0.0] — 2026-11

- 数据工程（408 → 229 条独立波形，SHA256 去重，96 维特征）、E1–E6 评测矩阵、LaTeX 报告与汇报 PPT。
