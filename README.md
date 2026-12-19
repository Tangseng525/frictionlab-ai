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
- **本地桌面工作台（PyQt5 · 液态玻璃）**：智能读数（导入 CSV → 集成 μ → 质量门 → Blender 3D 影片 → 稳态注意力曲线 → 自动诊断 → JSON/CSV 导出）/ 批量分析（最多 30 个 CSV 或一键 6 条内置样例）/ 数据总览 / 模型与说明。深色冷调氛围背景 + 半透明玻璃卡片 + Inter / Inter Tight 字体 + 自绘图表，使用 4 枚 3D 玻璃图标；完全本地运行，数据不出本机，入口 `02_代码/启动工作台.bat`。
- **Blender Cycles 3D 运动重建影片**：场景脚本化建模（磨砂冰面、拉丝金属滑块、铜质传感环、景深与虚化光斑），使用 Poly Haven CC0 HDRI（`studio_kontrast_04`）与 ambientCG CC0 PBR 贴图（`Ice003` / `Metal011`）；运动由样例 020 的力/惯性名义位移驱动，150 帧 · 1280×720 · 30 fps，桌面端用 OpenCV 逐帧循环播放（明确标注“名义位移重建，非真实位移计量”）。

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
│   ├── data/              229 条独立波形、v5 标签、96 维特征、重采样张量
│   ├── assets/            Blender 影片与海报、CC0 HDRI/PBR、Inter 字体、3D 玻璃图标（来源见 assets/CREDITS.md）
│   └── outputs/           审计产物、指标、OOF 预测、模型工件、图表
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
pip install -r requirements.txt
python src/desktop_app.py           # 启动本地桌面工作台（或直接双击 启动工作台.bat）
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

> 早期 Streamlit 网页演示版仍保留在 `src/app.py`（`streamlit run src/app.py`），仅作可选入口；推荐使用本地桌面工作台。
> 3D 影片重新渲染（可选）：`blender -b --factory-startup -P src/blender_scene.py -- --mode anim --frames-dir <目录>`，再用 ffmpeg 合成 MP4；详见 `src/blender_scene.py` 文件头说明。
> 公开仓库不包含个人身份信息：带署名的报告 / PPT 由本地 `02_代码/team_local.json`（已 gitignore）生成到 `提交/`，默认输出均为匿名“FrictionLab AI 项目组”。

详细入口、输出说明与可复现性设置见 [02_代码/README.md](02_代码/README.md)。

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

## 更新说明（2026-12-19 修订）

- **本地桌面应用**：新增 PyQt5 桌面工作台 `src/desktop_app.py`（入口 `启动工作台.bat`），将原网页演示升级为可本地部署的应用：深色冷调背景 + 液态玻璃卡片 + Inter / Inter Tight 字体 + 4 枚 3D 玻璃导航图标 + 自绘波浪信号图 / 环形图 / 直方图 / 水平条；4 个页面（智能读数、批量分析、数据总览、模型与说明），支持样例 / 导入 CSV、质量门、自动诊断、JSON / 运动学 / 批量 CSV 导出。
- **Blender 3D 影片**：新增 `src/prepare_blender_motion.py` 与 `src/blender_scene.py`，在 Blender 5.3 Cycles（OptiX GPU）中程序化建模并渲染 150 帧 1280×720 影片（`assets/blender/frictionlab_ice_slide.mp4`）：磨砂冰面 + 拉丝金属滑块 + 景深与虚化光斑；使用 Poly Haven `studio_kontrast_04` HDRI 与 ambientCG `Ice003` / `Metal011` PBR 贴图（均为 CC0），替换原先简陋的 Plotly 方块搭建；桌面端用 OpenCV 逐帧循环播放，支持播放 / 暂停 / 进度拖动。
- **素材与字体**：下载并整理 Inter / Inter Tight / JetBrains Mono（SIL OFL，生成静态字重）、CC0 HDRI/PBR 贴图与 AI 生成的 3D 玻璃图标（透明 PNG）；来源与许可记录在 `02_代码/assets/CREDITS.md`。
- **界面重设计**：整体重做桌面端视觉与信息层级（大字号 μ 读数、质量门卡片、稳态区间注意力曲线、Blender 影窗、诊断列表），所有界面元素按设备像素比渲染，截图分辨率 2464×1480。
- **隐私与仓库清理**：公开仓库与提交历史中不再包含成员姓名、学号与个人邮箱；署名版报告 / PPT 改由本地 gitignore 配置生成到 `提交/`，仓库内报告、PPT、README 与代码均为匿名版本；同时修正报告中过期的 μ 标签统计（均值 0.1248、标准差 0.0710、中位 0.1124、范围 0.030–0.484）。
- **文档同步**：报告第 4.8 节、摘要、结论与附录、PPT 第 3/4/5/12/13/14/15/16 页与 README 全部改为桌面工作台 + Blender 3D 叙事，并重绘架构图。
- 视频：按用户要求暂未生成，`05_视频/` 目录留空。

## 数据与声明

- 数据来自全国大学生物理实验竞赛（创新）"金属与冰的摩擦系数测量"自研装置，仅用于课程学习与科研交流。
- μ 标签由规则测量管线 v5 生成，不是独立计量金标准；上传新文件的基线估计为启发式实现。本工具仅用于教学/科研辅助，**不替代计量校准**。
- 3D 影片为基于力累积与惯性微动的**名义位移重建演示**（Blender Cycles 离线渲染，样例 020），不含位移编码器或高速相机的真实运动测量。
- 主要参考：Liefferink et al., *Phys. Rev. X* 11, 011025 (2021)；相关开源仓库与工具（IcesAEs、ice-friction、ML-Tribo、EDM-Hierarchical-ML、torch-friction 等）详见报告参考文献与 `00_规划/课题调研与设计方案.md`。
