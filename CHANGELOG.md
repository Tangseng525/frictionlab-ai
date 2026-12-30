# Changelog

本项目遵循语义化版本；课程大作业公开发布版均为匿名「FrictionLab AI 项目组」。

## [3.0.0] — 2026-12

### 革命性前端重构：Aurora Telemetry Studio v3.0
- 彻底摆脱传统灰框与左侧 80px 窄栏，升级为 **深空黑曜石 `#050812` × 极光光谱精密仪器** 视觉系统；
- 顶部悬浮 `Command Deck`（纯矢量几何冰晶徽标 + 发光 `SegmentedDock` 导航舱），释放 100% 横向视野；
- 新增 4 个纯 `QPainter` 科学仪器自绘组件：`ConformalRuler`（Mondrian 共形区间与 4 模型指针同轴游标尺）、`MultiChannelWaveChart`（推力+注意力 / 三轴加速度 / 温度+角速度三模态发光示波器，与 3D 视口双向联动）、`BatchRadarChart`（风险-摩擦二维发光散点雷达图）、`PhysicsScatterChart`（`f_act_q25` vs `μ` 趋势散点图）。

### Blender 5.3.1 多视角 3D 舞台
- 重建 CNC 加工冰槽冷台、拉丝 304 不锈钢滑块与滚花黄铜砝码高精模型，Cycles OptiX 离线渲染 **17 帧多视角透明金属滑块精灵图集** 与 **17 帧倒影图集**（`6477×213`），60 fps 丝滑透视折射与稳态琥珀色高光；
- 重渲 1080p `poster.jpg` 海报与全新 150 帧 720p 30fps 电影级参考片 `frictionlab_ice_slide.mp4`。

### 算法、校准与可靠性跃升
- **主集成升级**：`0.4 × Physics-Huber + 0.6 × GBR-Huber(力58维)`，5 折分组 OOF MAE 降至 **`0.0284 ± 0.0004`**、R² 升至 **`0.634 ± 0.010`**（较物理基线 `0.0512` 降 **44.5%**）；
- **PGAP-Net v3**（89,635 参数）：3 块膨胀残差卷积 + 温度缩放聚焦注意力 + 联合损失，MAE 降至 **`0.0309`**、R² 升至 **`0.489`**，**首次超越 RandomForest（`0.0311`）**；
- **质量门校准**：新增折内 Platt 校准的 `LR+GBDT校准集成`，Accuracy **`76.7%`**、ROC-AUC 升至 **`0.774`**（样例 `000` 风险降至 `28.6%`，消除误报）；
- **Mondrian 分层共形预测**（90% 目标）：5 折分组 OOF 实测总覆盖 **`90.7%`**（`q90 = ±0.0696`）、可用层 **`90.7%`**（`±0.0661`）、复核层 **`92.3%`**（`±0.0753`），彻底替代旧版启发式区间；
- 重新导出 5 折 ONNX Runtime 推理模型（`max|Δalpha| <= 2.26e-6`），`pytest` **19/19 通过**、`ruff` 0 错误。

### 报告、PPT、视频与开源治理
- 37 页 LaTeX 报告全面同步 v3.0 动态数据与 0 Error / 0 严重溢出排版；
- 16 页杂志/科研发布会级汇报 PPT（4 套浅色 + 3 套深色差异化背景，全篇页码统一，100% 动态读取 `metrics/`）；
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
