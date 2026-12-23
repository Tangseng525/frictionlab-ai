# 02_代码 · FrictionLab AI 运行说明

> 对应大作业评分项"代码与可复现性（10 分）"。项目根目录见上一级 [README.md](../README.md)。

## 1. 运行环境

- 操作系统：Windows 11（代码本身跨平台，`build_report_latex.py` 生成 LaTeX 源码并调用 XeLaTeX 编译 PDF）
- Python：3.12（Anaconda）
- 核心依赖：见 [requirements.txt](requirements.txt)。实测版本：torch 2.14.1（CUDA 可用）、scikit-learn 1.5.1、pandas 2.2.2、numpy 1.26.4、scipy 1.13.1、matplotlib 3.9.2、plotly 5.24.1、PyQt5 5.15.10、opencv-python 4.10.0、joblib、python-docx、python-pptx；3D 影片由 Blender 5.3（Cycles OptiX GPU）离线渲染
- 安装：`pip install -r requirements.txt`（无 GPU 时 PyTorch 自动使用 CPU）
- 本地桌面工作台（推荐）：优先运行打包版 `dist\FrictionLabAI\FrictionLabAI.exe`（或双击 `启动工作台.bat`，会自动优先调用 exe）；源码运行 `python src/desktop_app.py`。全部推理在本机完成，不需要浏览器与网络
- 依赖分层：`requirements-app.txt`（轻量运行时，无 PyTorch，使用 ONNX Runtime 5 折 PGAP-Net）/ `requirements-dev.txt`（训练+报告+测试）/ `requirements-lock.txt`（锁定版本）；桌面端在无 PyTorch 环境自动切换 ONNX，数值与 PyTorch 一致（<1e-6）
- 质量保障：`pytest -q`（规则单测 + 固定输入→固定输出回归 + PyTorch/ONNX 一致性 + 标题栏/工具按钮点击 + 3D 视口素材与数据更新 + 批量失败隔离/导出 N 一致性/阈值单一来源 + offscreen UI 冒烟）；`ruff check src tests` 静态检查；GitHub Actions 配置见仓库 `.github/workflows/ci.yml`
- 3D 视口素材：`assets/blender/viewport_plate.jpg`（冰面背景板）、`viewport_slider.png`（透明金属滑块）、`viewport_reflection.png`（冰面倒影）、`viewport_meta.json`（轨道投影与光点）；重新生成：`blender -b --factory-startup -P src/blender_scene.py -- --mode viewport --res 2000x900 --samples 128` 后执行 `python src/make_viewport_assets.py`；PPT 素材：`python src/make_ppt_assets.py`
- 可选重新打包：`pip install -r requirements-app.txt pyinstaller && python packaging\build_exe.py`（输出 `dist/FrictionLabAI/FrictionLabAI.exe`，含图标、版本信息 2.1.0.0 与首次运行引导；打包目录约 400MB，属构建产物、未纳入 Git，克隆仓库后可用此命令重新生成）。可用 `python packaging/build_exe.py --selftest` 验证关键数据/模型/指标文件是否齐全。

## 2. 数据获取与放置

- 原始数据：物理竞赛"金属与冰的摩擦系数测量"自研装置导出的 YSC 力传感器 CSV。原始 408 个文件经 SHA256 去重后得到 **229 条独立波形**，已随项目放在 `data/raw/000.csv`–`228.csv`，对应关系见 `data/raw/raw_manifest.csv`（记录原始路径、文件名、SHA256 与重复次数）。
- 标签：使用 2026-11-17 版 v5 C 核心（`friction_plain.exe --list`）对 229 条独立波形重算，结果保存为 `data/labels_v5.csv`（包含 μ、Sμ、稳态起止、CV、尖峰比例、质量标记、正压力 N 等 44 列）。仓库已包含该文件，**无需重新运行物理竞赛原始程序**。
- 处理后的数据：
  - `data/dataset.csv`：229 条记录的元数据、标签、质量弱监督标签与重采样统计
  - `data/features.csv`：96 维特征矩阵
  - `data/windows.npz`：8 通道 × 192 点重采样张量、通道掩码、稳态区间掩码
- 若需要从原始竞赛目录重新构建（可选）：`python src/data_build.py --src "原03-04_修订版路径" --recompute-labels`。仓库内默认直接复用已生成的清单与标签。
- **`labels_v5.csv` 改写说明**：`python src/data_build.py`（不带 `--recompute-labels`）会读取现有标签、对齐 `id` / `file_name_local` 后**重写** `data/labels_v5.csv`（不改变 μ 等规则列口径）；只有带 `--recompute-labels` 时才会调用 `friction_plain.exe --list` **全量重算并覆盖**该文件（需要原始竞赛程序）。不想改动该文件时请使用 `python src/data_build.py --help` 了解参数并避免重复运行。
- 解析失败的单条 CSV 会被显式排除并在 `outputs/audit/data_audit.json` 的 `parse_failure_count` / `parse_failures` 中记录，不再以零填充混入训练集。
- 特征口径版本与列清单写入 `data/feature_meta.json`（模型保存时同时写入 `feature_version` 与列清单），推理端启动时会校验一致性。

## 3. 目录结构

```
02_代码/
├── README.md                 本文件
├── requirements.txt          依赖列表
├── data/
│   ├── raw/                  229 个去重原始 CSV + raw_manifest.csv
│   ├── labels_v5.csv         v5 核心重算标签
│   ├── dataset.csv           标签 + 元数据 + 质量标签
│   ├── features.csv          96 维特征
│   ├── feature_meta.json     特征口径版本与列清单（推理端校验）
│   └── windows.npz           重采样时序张量
├── assets/
│   ├── blender/             Blender 参考影片/海报 + 3D 视口素材（viewport_plate/slider/reflection/meta）
│   ├── hdri/                Poly Haven studio_kontrast_04（CC0）
│   ├── pbr/                 ambientCG Ice003 / Metal011 贴图（CC0）
│   ├── fonts/               Inter / Inter Tight / JetBrains Mono 静态字重（SIL OFL）
│   ├── icons/               3D 玻璃导航图标与品牌 Logo（透明 PNG）
│   ├── ui/                  虚化背景与下拉箭头
│   └── CREDITS.md           全部素材来源与许可
├── outputs/
│   ├── audit/                数据审计 JSON/CSV
│   ├── metrics/              全部实验指标 CSV/JSON
│   ├── predictions/          OOF 预测、注意力权重
│   ├── models/               训练好的模型工件（.joblib / .pt）
│   ├── blender/              motion_020.json（Blender 动画运动参数）
│   ├── ppt_assets/           PPT 封面/背景、圆角截图与 E1/E5/E6 定制图表（由 make_ppt_assets.py 生成）
│   └── figures/              全部结果图（PNG）
└── src/
    ├── io_utils.py           原始 CSV 读取（GBK/UTF-8 回退、列名标准化）
    ├── features.py           96 维特征提取
    ├── data_build.py         数据工程：去重、标签对齐、重采样、特征、审计
    ├── models_classic.py     E1/E2/E4/E5 经典/物理模型、输入消融、协议对比、质量分类
    ├── deep_models.py        1D-CNN / BiGRU / CNN-BiGRU 与 QualityCNN
    ├── pgap_net.py           PGAP-Net（稳态分割注意力 + 物理读数 + 质量多任务）
    ├── interpret.py          E6 可解释性与误差分析、结果汇总
    ├── make_figures.py       出版级图表重绘（统一字体/配色/间距，避免重叠）
    ├── inference.py          集成模型 + PGAP-Net 5 折推理封装
    ├── core/                 共享核心：paths.py（路径）+ rules.py（阈值/诊断/不确定性/OOD/运动摘要）+ preprocess.py（预处理/基线/质量标签）+ metrics_view.py（指标展示字典）
    ├── legacy/               归档的旧版 Streamlit 网页演示（诊断委托 core.rules）
    ├── motion3d.py           基于 CSV 的名义位移/微动重建（Plotly 场景 + 运动学摘要）
    ├── motion3d_pane.py      CSV 实时 3D 运动视口：Cycles 背景板/透明滑块/倒影 + 固定机位直线滑行、实时阴影、LED 辉光、冰尘与流光
    ├── desktop_theme.py      液态玻璃视觉系统与自绘组件：玻璃卡片、波纹图、环形图、直方图、水平条、标题栏控制
    ├── desktop_app.py        本地桌面工作台（PyQt5：智能读数 / 批量分析 / 数据总览 / 模型与说明；QThread 后台加载与推理、首次引导、快捷键）
    ├── export_pgap_onnx.py   导出 PGAP-Net 5 折 ONNX 与标准化统计量（无 PyTorch 兜底推理）
    ├── blender_scene.py      Blender 5.3 场景脚本（Cycles OptiX：150 帧参考影片 + `--mode viewport` 视口素材）
    ├── make_viewport_assets.py  视口素材后期：辉光/分级/暗角、滑块裁切、冰面倒影与投影元数据
    ├── make_ppt_assets.py    汇报 PPT 视觉素材：封面/章节背景、圆角截图、E1/E5/E6 定制图表
    ├── prepare_blender_motion.py  由样例 020 生成 Blender 动画运动参数
    ├── team_config.py        署名隔离：默认匿名输出，仅本地 team_local.json 存在时生成署名提交版
    ├── report_template.tex   LaTeX 报告正文模板（XeLaTeX + ctexart）
    ├── build_report_latex.py LaTeX 报告生成、表格填充与编译（公开版 + 署名提交版）
    └── build_ppt.py          汇报 PPT 生成（16 页，咨询研报式视觉系统；公开版 + 署名提交版）
```

## 4. 运行入口（按顺序）

```bash
cd 02_代码
pip install -r requirements.txt

# 1) 数据工程（复用仓库内 data/raw 与 labels_v5.csv，生成数据集/特征/审计图）
# 注意：该命令会重写 data/labels_v5.csv 的 id/file_name_local 对齐列；--recompute-labels 会全量覆盖重算
python src/data_build.py

# 2) 经典/物理模型：E1 主对比、E2 输入消融、E4 协议对比、E5 质量分类（约 3–5 分钟）
python src/models_classic.py

# 3) 深度时序模型主实验：1D-CNN / BiGRU / CNN-BiGRU（约 2–3 分钟，GPU 更快）
python src/deep_models.py --stage main

# 4) PGAP-Net 5 折训练（约 1–2 分钟）
python src/pgap_net.py

# 5) 深度质量分类器 QualityCNN
python src/deep_models.py --stage quality

# 6) 可解释性与结果汇总（E6，生成 results_summary.json）
python src/interpret.py

# 7) 重绘出版级图表（报告/PPT 共用）
python src/make_figures.py

# 8) 启动本地桌面工作台（推荐；或双击 启动工作台.bat）
python src/desktop_app.py

# 可选：归档的旧版网页演示（非主要交付入口）
streamlit run src/legacy/streamlit_app.py
```

可选重新渲染 3D 影片（需要本机 Blender 5.x 与 GPU）：
```bash
python src/export_pgap_onnx.py           # 重新导出 ONNX 5 折（可选）
python src/prepare_blender_motion.py 020
blender -b --factory-startup -P src/blender_scene.py -- --mode anim --samples 36 --res 1280x720 --frames-dir ../07_临时文件/bl_frames
# 再用 ffmpeg 将 frame_%04d.png 合成为 assets/blender/frictionlab_ice_slide.mp4
```
（示例中 Blender 的可执行文件路径按本机安装位置替换。）

可选重建报告与 PPT（需要本机安装 MiKTeX/TeX Live 的 XeLaTeX）：

```bash
python src/build_report_latex.py   # 生成 03_报告/latex/main.tex 并编译为 PDF
python src/build_ppt.py            # 生成 04_PPT/*.pptx
```

> 说明：`models_classic.py` 固定不启用可选 XGBoost（`HAS_XGB=False`），以确保只安装 `requirements.txt` 的环境与报告结果完全一致。

## 5. 可复现性说明

- 随机种子：经典模型 42 / 2025 / 2026；深度模型 seed = 42，折内 seed = 42 + fold；所有 `random_state` 已固定。
- 数据划分：`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)`，分组键 = `实验族 + 文件名工况码`；深度模型内部早停验证集按分组再切 15%，测试折不参与任何拟合/早停/阈值选择。
- 输出：所有指标（`outputs/metrics/*.csv/json`）、OOF 预测（`outputs/predictions/`）、模型权重（`outputs/models/`）、图表（`outputs/figures/`）均由脚本自动生成。
- 复现差异：经典模型与特征工程完全确定性可复现；GPU 非确定性算子可能使深度模型末位小数有微小波动。
- 硬件与耗时参考：NVIDIA GPU（PyTorch CUDA 可用）下数据工程约 10 s、经典实验约 3–5 min、深度主实验约 2–3 min、PGAP-Net 约 1–2 min；纯 CPU 下深度训练会慢 3–5 倍。

## 6. 与报告章节的对应关系

| 报告章节 | 对应代码与输出 |
|---|---|
| 第 2 章 数据预处理 | `src/data_build.py`、`src/features.py`、`data/*`、`outputs/audit/*`、`outputs/figures/fig_data_funnel.png` 等 |
| 第 3 章 模型设计与参数 | `src/models_classic.py`、`src/deep_models.py`、`src/pgap_net.py` |
| 第 4 章 实验结果与对比 | `outputs/metrics/e1_*.csv`、`e2_*.csv`、`e3_*.csv`、`e4_*.csv`、`e5_*.csv`、`e6_*.csv`、`outputs/figures/*`、`06_截图/*` |
| 系统演示 | `src/desktop_app.py`、`src/desktop_theme.py`、`src/blender_scene.py`、`assets/`、`src/inference.py`、`outputs/models/*` |
| 报告/PPT 生成 | `src/build_report_latex.py`、`src/build_ppt.py`、`src/team_config.py` |

## 7. 注意事项与局限

- 上传不在训练集内的新 CSV 时，`inference.py` 使用启发式基线估计（起始静息 / 末端静息 / 低方差窗），与 v5 基线可能存在偏差；仓库样例使用 v5 基线以获得与训练一致的预处理。
- PGAP-Net 的注意力弱监督来自 v5 稳态区间（规则知识蒸馏），其 IoU 指标评估的是跨折泛化一致性，并非完全无监督发现。
- 本工具仅用于教学与科研辅助，不替代计量校准。
- 3D 影片为名义位移重建演示（样例 020 的力/惯性驱动，Blender Cycles 离线渲染），不构成真实位移或速度计量；公开仓库不包含个人身份信息，署名版报告/PPT 仅由本地 `team_local.json` 生成至 `提交/`。
