# FrictionLab AI

> **基于多通道力传感时序的冰-金属摩擦系数智能预测与质量评估**  
> 人工智能导论（理工）课程大作业  
> 项目团队：FrictionLab AI 项目组

FrictionLab AI 面向全国大学生物理实验竞赛"金属与冰的摩擦系数测量"自研装置导出的多通道力传感器数据，构建了一套**从原始时序读数、判断测量是否可信、解释模型依据**的完整多任务学习系统，并配套交互工作台、报告与汇报材料。

![智能读数桌面工作台](06_截图/01_智能读数.png)

## 核心结果

| 任务 | 最优模型 | 指标（5 折分组交叉验证） |
|---|---|---|
| T1 摩擦系数 μ 回归 | 集成模型（0.6×Physics-Huber + 0.4×GBR-Huber） | **MAE = 0.0291 ± 0.0007**，**R² = 0.627 ± 0.019**，MAPE = 32.4%，Spearman = 0.765 |
| T1（质量可用子集） | 同上 | 162 条可用样本：MAE = 0.0277，**R² = 0.718**；65 条需复核样本 R² = −0.030 |
| T2 信号质量判别 | 逻辑回归 / ExtraTrees | 正类 F1 = 0.545；ROC-AUC = 0.745（ExtraTrees）；无监督 IsolationForest AUC 仅 0.571 |
| T3 可解释性 | PGAP-Net 注意力 | 均匀注意力 / 学习注意力 / Oracle 稳态窗：R² = 0.020 / 0.307 / 0.686，注意力 IoU = 0.264 |
| 对比基线 | 物理基线 B0-simple（全段均值） | MAE = 0.0512，R² = 0.015 |
| 深度模型 | 最优 CNN-BiGRU | MAE = 0.0371，R² = 0.341（小样本下弱于物理特征模型） |

**一句话结论**：在 229 条独立波形、标签由规则管线生成的条件下，物理先验特征 + 稳健集成模型显著优于端到端深度模型；"选对稳态平台"是 μ 读数精度的核心瓶颈（Oracle 上界 R²=0.686），质量门可把可信子集上的 R² 提升到 0.718。

## 项目亮点

- **严谨的数据工程**：408 个原始 CSV → SHA256 内容去重 229 条独立波形；发现并量化 v2 / APP / v5 三版标签差异（v2 与 APP 的 μ 相关系数仅 0.661），统一采用最新 v5 标签，并把标签版本差异写成"标签鲁棒性"分析。
- **物理引导的模型设计**：`Physics-Huber` 仅使用 3 个活跃段分位特征（4 个参数）即达 MAE 0.0305；`PGAP-Net` 用弱监督稳态注意力 + 无自由参数的物理读数层 `μ = Σ α_t·((F_t − b)/N)` + 质量多任务头，注意力热图直接解释"模型看的是哪一段平台"。
- **完整的实验矩阵 E1–E6**：主模型对比、输入消融、注意力消融（均匀/学习/Oracle）、评估协议与标签鲁棒性（随机 KFold / 分组 KFold / 留一族外推）、质量判别（含无监督对照）、可解释性与误差分析。
- **本地桌面工作台（PyQt5 · 液态玻璃 · 独立打包）**：智能读数（导入 CSV → 集成 μ + 近似 90% 区间 + 分布外提示 → 质量门 → **按当前 CSV 实时重建的 3D 视口** → 稳态注意力曲线 → 自动诊断 → JSON/CSV 导出）/ 批量分析（最多 30 个 CSV 或一键 6 条内置样例，后台线程执行）/ 数据总览 / 模型与说明。深色冷调氛围背景 + 半透明玻璃卡片 + Inter / Inter Tight 字体 + 自绘图表，使用 4 枚 3D 玻璃图标；完全本地运行，数据不出本机，入口 `02_代码/启动工作台.bat`。
- **CSV 驱动的实时 3D 运动重建**：桌面 3D 视口（30 fps 软件透视投影）读取**当前样例或上传 CSV** 经 `reconstruct_motion` 得到的推进/竖向微动/横向摆动/归一化推力序列，实时绘制冰面轨道、金属滑块位姿、稳态高权轨迹（琥珀色）与推力箭头——切换文件即完全重建，而非固定演示视频。
- **Blender Cycles 参考影片与素材**：`src/blender_scene.py` 程序化建模磨砂冰面、拉丝金属滑块、铜质传感环与景深光斑（Poly Haven CC0 HDRI `studio_kontrast_04`、ambientCG CC0 PBR `Ice003`/`Metal011`），渲染 150 帧 1280×720 参考片；其冷调虚化帧用作视口背景，可通过“模型与说明”页按钮用系统播放器观看。

![智能读数](06_截图/01_智能读数.png)
![批量分析](06_截图/02_批量分析.png)
![Blender 3D 运动重建帧](06_截图/05_3D运动重建帧.jpg)

## 项目结构

```
大作业/
├── 00_规划/               课题调研与设计方案、大作业规划
├── 01_资料/               课程资料与模板（按需放入）
├── 02_代码/               代码、数据、模型与结果（运行说明见 02_代码/README.md）
│   ├── src/               数据工程、特征、模型、解释、桌面工作台、Blender 场景、报告/PPT 脚本
│   │   ├── core/          共享业务规则（质量阈值/诊断/不确定性/OOD）与路径解析（源码与打包通用）
│   │   └── legacy/        归档的旧版 Streamlit 网页演示
│   ├── tests/             pytest 单测、固定输入→固定输出回归、offscreen UI 冒烟测试
│   ├── packaging/         PyInstaller 打包脚本、Windows 版本信息与图标资源
│   ├── data/              229 条独立波形、v5 标签、96 维特征、重采样张量
│   ├── assets/            Blender 参考影片与海报、CC0 HDRI/PBR、Inter 字体、3D 玻璃图标（来源见 assets/CREDITS.md）
│   └── outputs/           审计产物、指标、OOF 预测、模型工件（.pt/.onnx）、图表
├── 03_报告/               最终报告（LaTeX 源码 + 编译 PDF）
│   └── latex/             main.tex、figures/（可用 XeLaTeX 重新编译）
├── 04_PPT/                汇报 PPT（16 页，16:9 分析型研报风格）
├── 05_视频/               讲解视频暂未生成（按需另行录制）
├── 06_截图/               桌面工作台截图（4 页）与 Blender 3D 影帧
└── 07_临时文件/           中间产物（不进入提交）
```

## 快速开始

```bash
cd 02_代码
# 方式 A（推荐）：直接运行已打包的独立应用（无需安装 Python；本机已构建在 dist/，克隆仓库后先执行 python packaging\build_exe.py 生成）
dist\FrictionLabAI\FrictionLabAI.exe

# 方式 B：源码运行（只装桌面端轻量依赖，不含 PyTorch，自动使用 ONNX Runtime 5 折 PGAP-Net）
pip install -r requirements-app.txt
python src/desktop_app.py           # 或双击 启动工作台.bat（优先调用已打包 exe）

# 方式 C：完整开发/复现环境（训练、图表、报告、测试）
pip install -r requirements-dev.txt   # 或 requirements.txt（等价）；锁定版本见 requirements-lock.txt
```

完整复现（数据工程 → 经典基线 → 深度模型 → PGAP-Net → 可解释分析 → 图表/报告/PPT）：

```bash
python src/data_build.py
python src/models_classic.py
python src/deep_models.py --stage main
python src/pgap_net.py
python src/deep_models.py --stage quality
python src/interpret.py
python src/make_figures.py          # 出版级图表
python src/build_report_latex.py    # LaTeX 报告（默认匿名公开版，同时生成带署名提交版）
python src/build_ppt.py             # 16 页汇报 PPT（默认匿名公开版；--personal 生成署名版）
```

> 早期 Streamlit 网页演示版已归档到 `src/legacy/streamlit_app.py`（`streamlit run src/legacy/streamlit_app.py`），仅供对照，不再维护；其诊断规则已统一委托 `src/core/rules.py`。
> 3D 影片重新渲染（可选）：`blender -b --factory-startup -P src/blender_scene.py -- --mode anim --frames-dir <目录>`，再用 ffmpeg 合成 MP4；详见 `src/blender_scene.py` 文件头说明。
> 公开仓库不包含个人身份信息：带署名的报告 / PPT 由本地 `02_代码/team_local.json`（已 gitignore）生成到 `提交/`，默认输出均为匿名“FrictionLab AI 项目组”；本地打包与测试命令见下文“工程化与验证”。

详细入口、输出说明与可复现性设置见 [02_代码/README.md](02_代码/README.md)。

## 工程化与验证

- **独立桌面软件**：PyQt5 界面通过 PyInstaller 打包为 `dist/FrictionLabAI/FrictionLabAI.exe`（onedir，内嵌图标与 `2.1.0.0` 版本信息、首次运行引导）；推理不依赖 PyTorch —— `inference.py` 优先使用 PyTorch，缺失时自动切换 ONNX Runtime（5 折 PGAP-Net 已导出为 `outputs/models/pgap_seed42_fold*.onnx`，数值误差 < 1e-6）；源码与打包版共用 `src/core/paths.py` 路径解析。打包脚本：`python packaging/build_exe.py`。
- **非阻塞启动与交互**：启动画面极简（Logo + 一行状态 + 进度条），模型由 `EngineLoader(QThread)` 在后台分步加载（进度回调到启动页）；单样本读数与批量分析分别在 `PredictWorker` / `BatchWorker` 线程中执行（推理引擎加锁），界面不再假死；移除了全局鼠标事件过滤，3D 视口缓存背景图层，交互流畅。
- **单一规则来源**：质量阈值（35%/65%）、自动诊断、近似 90% 区间、OOD 提示与名义位移摘要集中在 `src/core/rules.py`；桌面端、旧版网页与测试共用同一实现，并写入 JSON 导出与界面。
- **测试与 CI**：`pytest` 共 11 项 —— 规则单测、固定输入→固定输出回归（样例 000/020 的 6 个读数落点）、PyTorch↔ONNX 一致性、上传路径确定性、offscreen UI 冒烟（自动截取 4 页）；GitHub Actions（`.github/workflows/ci.yml`）包含 `ruff` 静态检查与无 PyTorch 的 pytest 任务；`pyproject.toml` 统一 ruff / pytest / mypy 配置。
- **依赖与锁定**：`requirements-app.txt`（轻量运行时：numpy/pandas/scipy/sklearn/PyQt5/onnxruntime）、`requirements-dev.txt`（训练+图表+报告+测试）、`requirements.txt`（兼容入口=dev）、`requirements-lock.txt`（实测版本锁定）。
- **界面不确定性表达**：主读数下方显示“近似 90% 区间”（由分组 OOF 残差 RMSE 0.0394/0.0501 与分量模型分歧启发式合成，并注明非严格共形预测）与 OOD 胶囊（已知样例“分布内”；上传文件/启发式基线提示“分布外风险”并说明原因）；质量门卡片展示阈值规则与来源。
- **许可提示**：PyQt5 为 GPL v3，课程/开源使用无碍；若未来闭源商用分发，建议改用 LGPL 的 PySide6。

## 报告与汇报

- 最终报告（LaTeX 排版）：[03_报告/FrictionLabAI_大作业报告.pdf](03_报告/FrictionLabAI_大作业报告.pdf)
- LaTeX 源码：[03_报告/latex/main.tex](03_报告/latex/main.tex)
- 汇报 PPT（16 页）：[04_PPT/FrictionLabAI_汇报PPT.pptx](04_PPT/FrictionLabAI_汇报PPT.pptx)
- 设计文档：[00_规划/课题调研与设计方案.md](00_规划/课题调研与设计方案.md)

## 项目分工（角色）

| 角色 | 主要分工 |
|---|---|
| 数据与实验 | 实验装置调试与数据采集；原始数据核对、清洗、标签版本审计与质量标签规则验证 |
| 建模与评估 | 数据工程与特征工程；模型训练、消融与评估；可解释性分析与稳态注意力研究 |
| 系统与文档 | 文献与开源工作调研；图表与可视化设计；工作台开发与测试；报告与 PPT 整理 |

## 更新说明（2026-12-19 v2.1）

- **CSV 实时 3D 运动重建**：新增 `Motion3DPane`（软件透视投影 + 金属/冰面材质感绘制，30 fps，缓存背景图层）：按**当前 CSV** 的推进/竖向微动/横向摆动/归一化推力实时更新滑块位姿、轨迹（稳态段琥珀着色）、推力箭头与时间轴；支持播放/暂停/拖动与随文件切换自动重算。Blender Cycles 150 帧参考影片保留为概念片（可在“模型与说明”页打开）。
- **独立桌面软件与首次引导**：新增 `packaging/build_exe.py`（PyInstaller onedir、版本信息 `2.1.0.0`、图标、内嵌数据/模型/素材）；模型改由 `EngineLoader(QThread)` 后台分步加载，启动页简化为 Logo + 单行状态 + 进度条；首次运行显示三步引导（可在 `%APPDATA%/FrictionLabAI/config.json` 记录）。新增 `outputs/models/pgap_seed42_fold*.onnx`，无 PyTorch 环境自动使用 ONNX Runtime，数值与 PyTorch 一致（<1e-6）。
- **性能与响应修复**：移除全局鼠标移动过滤与逐帧背景缩放（修复卡顿）；单样本推理与批量分析迁移到后台线程（`PredictWorker` / `BatchWorker`），计算期间禁用相关控件并显示状态提示，解决“点按钮没反应”。
- **工程化**：新增 `src/core/`（`paths.py` 统一源码/打包路径；`rules.py` 统一阈值/诊断/区间/OOD）、`src/legacy/` 归档 Streamlit 旧版（诊断委托 core）；`tests/` 11 项 pytest（含固定输入→输出回归与 offscreen UI 冒烟）；`.github/workflows/ci.yml`；`pyproject.toml`；`requirements-app.txt` / `requirements-dev.txt` / `requirements-lock.txt`；`torch.load(..., weights_only=True)` 安全加载。
- **不确定性与边界**：界面新增近似 90% 区间、OOD 提示（上传文件/启发式基线显式告警）与质量阈值来源说明，并写入 JSON 导出；3D 影片与视口均标注“名义位移重建，非真实位移计量”。
- **隐私与仓库重建**：公开仓库已重建为匿名历史（唯一作者 `FrictionLab AI <frictionlab-ai@users.noreply.github.com>`，旧提交对象不再公开可访问）；署名版报告 / PPT 仅由本地 gitignore 的 `team_local.json` 生成到 `提交/`；修正报告中过期 μ 统计（均值 0.1248、标准差 0.0710、中位 0.1124、范围 0.030–0.484）。
- 视频：按用户要求暂未生成，`05_视频/` 目录留空。

## 数据与声明

- 数据来自全国大学生物理实验竞赛（创新）"金属与冰的摩擦系数测量"自研装置，仅用于课程学习与科研交流。
- μ 标签由规则测量管线 v5 生成，不是独立计量金标准；上传新文件的基线估计为启发式实现。本工具仅用于教学/科研辅助，**不替代计量校准**。
- 3D 视口与 Blender 参考影片均为基于力累积与惯性微动的**名义位移重建演示**，不含位移编码器或高速相机的真实运动测量；参考影片为样例 020 的离线渲染。
- 主要参考：Liefferink et al., *Phys. Rev. X* 11, 011025 (2021)；相关开源仓库与工具（IcesAEs、ice-friction、ML-Tribo、EDM-Hierarchical-ML、torch-friction 等）详见报告参考文献与 `00_规划/课题调研与设计方案.md`。
