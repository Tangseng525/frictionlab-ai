# Changelog

本项目遵循语义化版本；课程大作业公开发布版均为匿名「FrictionLab AI 项目组」。

## [2.1.0] — 2026-12

### 新增
- **CSV 实时 3D 运动视口**：`src/motion3d_pane.py` 使用 Blender Cycles 预渲染冰面背景板、透明金属滑块与冰面倒影（Poly Haven HDRI / ambientCG PBR，CC0），按当前 CSV 的运动学实时绘制；支持点击播放/暂停、拖动回看、稳态段琥珀色轨迹、接触阴影、LED 辉光、冰尘粒子与流光扫掠；推进曲线平滑且强制单调，固定机位贴冰面沿轨道直线稳定滑行。
- **独立桌面软件**：PyInstaller `onedir` 打包（版本信息 `2.1.0.0`、图标、首次运行引导）；`启动工作台.bat` 优先启动 exe；`EngineLoader(QThread)` 后台加载、`PredictWorker` / `BatchWorker` 后台推理。
- **工程化**：`src/core/rules.py` 单一规则来源（阈值 35%/65%、近似 90% 区间、OOD、诊断）；`src/core/paths.py` 统一源码/冻结路径；旧版 Streamlit 归档至 `src/legacy/`。
- **测试与 CI**：pytest 18 项（规则、固定输入→输出回归、双后端一致性、CSV 解析、标题栏/工具按钮点击、3D 素材与数据更新、offscreen UI 冒烟）；`ruff`；GitHub Actions；`requirements-app.txt` / `requirements-dev.txt` / `requirements-lock.txt`。
- **界面体验**：支持把 CSV 直接拖入窗口导入；推理/重建期间 3D 视口显示轻量加载提示；小窗口（如 1180×660）自动启用透明纵向滚动，避免卡片压缩重叠；快捷键 `Ctrl+O` / `Ctrl+E` / `Ctrl+1..4`；标题栏最小化 / 最大化 / 关闭按钮修复点击被拖动区域吞掉的问题。
- **CSV 解析稳健性**：支持中英文、带单位（`Force (N)` / `Time(s)` / `GyroZ (deg/s)`）、无表头、time/force 任意列序与中文编码（GBK/GB18030/UTF-8）；修复 Z 轴表头被传感器序列号前缀误判的历史问题（冻结模型推理侧保持与训练一致，详见 `docs/MODEL_CARD.md`）。
- **汇报材料**：全新 16 页分析型研报 PPT（深色封面/演示/结论页 + 冷白证据页、定制 E1/E5/E6 图表、演讲者备注）；36 页 LaTeX 报告同步更新。
- **仓库主页**：专业 README（徽章、封面、架构 SVG、界面截图、3D 动画 GIF、指标表、快速开始、复现流程、边界声明）；`docs/EVALUATION.md`、`docs/MODEL_CARD.md`、`CHANGELOG.md`、`CITATION.cff`；仓库简介与 13 个 topics。

### 修复
- `screen_dpr()` 缺少 `QApplication` 导入导致图标模糊。
- 全局鼠标移动过滤与 3D 视口逐帧背景缩放造成卡顿；批量 / 单样本推理阻塞 UI。
- `torch.load(..., weights_only=False)` 改为 `weights_only=True`。
- 报告旧 μ 统计（0.1085 等）与数据集不符，修正为 0.1248 / 0.0710 / 0.1124 / 0.030–0.484。

### 安全与隐私
- 公开仓库历史重建为匿名单一作者，不含成员姓名、学号与邮箱；旧仓库改为私有归档；署名报告 / PPT 仅由本地 `team_local.json` 生成到 `提交/`。

## [2.0.0] — 2026-12

- 从规则管线与离线实验脚本升级为本地 PyQt5 桌面工作台（深色液态玻璃界面）；新增 3D Blender Cycles 参考影片、批量分析、数据总览、模型说明与 JSON/CSV 导出。
- 报告与 PPT 完成问题—应用导向重做。

## [1.0.0] — 2026-11

- 数据工程：408 → 229 条独立波形（SHA256 去重）、v5 标签统一、96 维物理特征与 8×192 时序张量。
- 模型：Physics-Huber + GBR-Huber 集成（MAE 0.0291 / R² 0.627）、PGAP-Net 稳态注意力、质量分类与 E1–E6 评测矩阵。
- 交付：LaTeX 报告、汇报 PPT 与初始 GitHub 仓库。
