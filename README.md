# FrictionLab AI

**基于多通道力传感时序的冰-金属摩擦系数智能预测、共形校准与质量评估**

<p>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/GUI-Aurora%20Telemetry%20v3.0-22D3EE?logo=qt&logoColor=white" alt="Aurora Telemetry v3.0">
  <img src="https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED" alt="ONNX Runtime">
  <img src="https://img.shields.io/badge/Calibration-Mondrian%20Conformal%2090%25-10B981" alt="Mondrian Conformal">
  <img src="https://img.shields.io/badge/3D-Blender%205.3.1%20Cycles-F5792A?logo=blender&logoColor=white" alt="Blender 5.3.1">
  <img src="https://img.shields.io/badge/pytest-19%20passed-brightgreen" alt="Tests">
  <img src="https://img.shields.io/badge/Release-v3.0.0-4F46E5" alt="Release v3.0.0">
  <a href="https://github.com/Tangseng525/frictionlab-ai/actions/workflows/ci.yml"><img src="https://github.com/Tangseng525/frictionlab-ai/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
</p>

![FrictionLab AI 封面](docs/assets/cover.jpg)

> 面向全国大学生物理实验竞赛「金属与冰的摩擦系数测量」自研装置导出的多通道力传感器 CSV：  
> 在 **Aurora Telemetry Studio v3.0** 离线桌面工作台中，把一条原始时序读数转化为 **可信 μ 点估计 + Mondrian 90% 共形置信区间 + 校准质量门 + 17 帧 Cycles 3D 运动重建 + 批量风险雷达**。  
> 项目团队：FrictionLab AI 项目组 ｜ 人工智能导论（理工）课程大作业 ｜ 2026 年 12 月

---

## v3.0.0 核心亮点

- **革命性前端重构 — Aurora Telemetry Studio**：深空黑曜石 `#050812` × 极光光谱精密仪器 UI，悬浮 `Command Deck`（矢量几何冰晶徽标 + 发光分段导航舱），新增 **4 个纯 `QPainter` 科学仪器组件**：`ConformalRuler`（共形游标尺）、`MultiChannelWaveChart`（三模态荧光示波器）、`BatchRadarChart`（风险-摩擦二维散点雷达图）、`PhysicsScatterChart`（`f_act_q25` vs `μ` 趋势图）。
- **Blender 5.3.1 多视角 3D 舞台**：Cycles OptiX 离线渲染 **17 帧多视角透明金属滑块精灵图集**与倒影图集（`6477×213`），60 fps 丝滑跟随 CSV 推进与冰面折射；另附全新 150 帧 720p 电影级参考片。
- **主集成误差再创新低**：`0.4 × Physics-Huber + 0.6 × GBR-Huber(力58维)` 在 5 折分组交叉验证下取得 **MAE `0.0284 ± 0.0004`**、**R² `0.634 ± 0.010`**（较基线 `0.0512` 降 **44.5%**）。
- **PGAP-Net v3 首超随机森林**：3 块膨胀残差（89,635 参数）+ 温度缩放聚焦注意力 + 端到端联合损失，MAE **`0.0309`**、R² **`0.489`**（超越 `RandomForest` `0.0311`）。
- **LR+GBDT 校准质量门 + Mondrian 共形预测**：质量分类 ROC-AUC 升至 **`0.774`**（Accuracy `76.7%`）；90% 目标共形区间 5 折 OOF 实测总体覆盖 **`90.7%`**（可用层 `90.7%` / 复核层 `92.3%`）。

---

## Windows 下载与安装

> 普通用户**无需安装 Python、PyTorch 或 CUDA**，下载安装包双击即用；全部推理与 3D 渲染完全本地离线运行，不上传任何数据。

1. 前往 **[Releases · v3.0.0](https://github.com/Tangseng525/frictionlab-ai/releases/tag/v3.0.0)**（或 [最新 Release](https://github.com/Tangseng525/frictionlab-ai/releases/latest)）。
2. 在 **Assets** 中下载 `FrictionLabAI_Setup_v3.0.0.exe`（**102.4 MB**）与 `SHA256SUMS.txt`。
3. （可选）完整性校验：
   ```powershell
   certutil -hashfile FrictionLabAI_Setup_v3.0.0.exe SHA256
   ```
   ```text
   76998317db416ae17370e19b4eb88254f1b757322e1ef2798ed23430511ace8f  FrictionLabAI_Setup_v3.0.0.exe
   ```
4. **静默安装（支持指定 D 盘目录）**：
   ```powershell
   FrictionLabAI_Setup_v3.0.0.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /CURRENTUSER /DIR="D:\Apps\FrictionLab AI"
   ```
5. 若 SmartScreen 提示“Windows 已保护你的电脑”，点击 **更多信息 → 仍要运行**（课程开源项目未购买商业代码签名证书）。

---

## 界面预览（Aurora Telemetry Studio v3.0）

| 01 实时测控 · 60fps 3D 舞台 & 共形游标尺 | 02 批量筛查 · 二维风险-摩擦雷达图 |
|---|---|
| ![实时测控](docs/assets/ui-1.png) | ![批量筛查](docs/assets/ui-2.png) |
| **03 冰面图谱** · 229 条波形 / KDE / Spearman 散点 | **04 模型引擎** · 动态指标中心 / Blender 参考片 |
| ![冰面图谱](docs/assets/ui-3.png) | ![模型引擎](docs/assets/ui-4.png) |

**CSV 驱动 17 帧多视角 3D 运动重建演示（样例 020，琥珀色为稳态高权区）**：

<p>
  <img src="docs/assets/viewport-demo.gif" width="520" alt="CSV 实时 3D 运动重建 GIF 演示">
  <img src="docs/assets/blender-film.jpg" width="460" alt="Blender 5.3.1 Cycles 电影参考帧">
</p>

> 边界说明：3D 视口与 Blender 720p 参考影片均为基于归一化力与惯性信号的**名义位移重建演示**，不能替代真实位移编码器或高速相机计量。

---

## 系统架构

![FrictionLab AI v3.0 系统架构](docs/assets/architecture.svg)

---

## 关键实测结果（5 折分组交叉验证）

| 任务 | 最优方案 | 指标（`outputs/metrics/` 动态生成） | 说明 |
|---|---|---|---|
| **T1 μ 回归** | `0.4 × Physics-Huber + 0.6 × GBR-力58` | **MAE `0.0284 ± 0.0004`** · **R² `0.634 ± 0.010`** | 较物理基线 `0.0512` 降 **44.5%** |
| **T1 深度可解释** | `PGAP-Net v3`（89.6k，ONNX 5 折） | **MAE `0.0309 ± 0.0051`** · **R² `0.489`** | **首超 RandomForest（`0.0311`）**，稳态质量占比 `33.3%` |
| **T1 质量分层** | 主集成（E6 分层） | 可用（n=162）：MAE `0.0274` / **R² `0.703`** | 需复核（n=65）：MAE `0.0318` / R² `−0.028` |
| **T2 质量门** | `LR+GBDT校准集成`（折内 Platt） | **ROC-AUC `0.774`** · **Acc `76.7%`** | `LogisticRegression` F1 **`0.586`**；无监督 IF 仅 `0.575` |
| **共形校准** | Mondrian 分层共形预测（90% 目标） | 总体覆盖 **`90.7%`**（`±0.0696`） | 可用层 `90.7%`（`±0.0661`）· 复核层 `92.3%`（`±0.0753`） |
| **E3 注意力消融** | 固定物理读数层 `μ = Σ α_t (F_t − b)/N` | R²：`0.020`（均匀）→ **`0.489`**（v3）→ `0.686`（Oracle） | 注意力平均 IoU `0.273 ± 0.223` |

完整 E1–E6 评测表见 **[docs/EVALUATION.md](docs/EVALUATION.md)**，模型设计与适用边界见 **[docs/MODEL_CARD.md](docs/MODEL_CARD.md)**。

---

## 快速开始与复现全流程

```bash
cd 02_代码
pip install -r requirements-app.txt   # 轻量桌面运行（无 PyTorch，自动 ONNX 推理）
python src/desktop_app.py             # 启动 Aurora Telemetry Studio v3.0
```

完整训练、导出、图表、报告、PPT、视频与打包复现：

```bash
cd 02_代码
pip install -r requirements-dev.txt
python src/data_build.py              # SHA256 去重：408 → 229 条，96 维特征 + 8×192 张量
python src/models_classic.py          # E1/E2/E4/E5 + Mondrian 共形校准 + LR+GBDT 集成
python src/deep_models.py --stage main
python src/pgap_net.py                # PGAP-Net v3 5 折训练与折内 Platt 校准
python src/interpret.py               # E6 误差结构与汇总 results_summary.json
python src/export_pgap_onnx.py        # 导出 5 折 ONNX（max|Δalpha| <= 2.26e-6）
python src/make_figures.py            # 出版级图表
python src/build_report_latex.py      # 37 页 LaTeX 报告 PDF（公开匿名版）
python src/build_ppt.py               # 16 页杂志级 PPT（公开匿名版）
python src/build_video.py             # 1080p 30fps 神经语音视频（<= 175s）
ruff check src tests
QT_QPA_PLATFORM=offscreen python -m pytest -q   # 19/19 通过
python packaging/build_exe.py         # PyInstaller 独立桌面包
python packaging/build_installer.py   # Inno Setup 6 Windows 安装包
```

---

## 项目结构与交付物

- **`02_代码/`**：核心源码、229 条去重波形、v5 标签、5 折 ONNX 模型、17 帧 3D 图集、`tests/`（19 项 pytest）与 `packaging/`。
- **`03_报告/`**：37 页 LaTeX 报告 PDF（0 Error / 0 严重溢出）与源码。
- **`04_PPT/`**：16 页 16:9 汇报 PPT（4 套浅色 + 3 套深色差异化背景，全篇页码统一，动态数据注入）。
- **`05_视频/`**：`1920×1080` `30fps` 神经语音汇报视频（`170.67s`，平滑淡入淡出转场）与 `.srt` 字幕。
- **`docs/`**：[MODEL_CARD.md](docs/MODEL_CARD.md) · [EVALUATION.md](docs/EVALUATION.md) · 界面截图、GIF 与架构 SVG。
- **开源治理**：[CHANGELOG.md](CHANGELOG.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [CITATION.cff](CITATION.cff) · [LICENSE](LICENSE)（GPL-3.0-or-later）。

---

## 隐私与团队分工

公开仓库提交历史严格匿名（`FrictionLab AI <frictionlab-ai@users.noreply.github.com>`），不含个人姓名、学号、手机号或私有配置（`02_代码/team_local.json` 已 `.gitignore`）。

| 角色 | 主要分工 |
|---|---|
| 数据与实验 | 实验装置调试与数据采集；原始数据去重核对、标签版本审计与质量弱监督规则验证 |
| 建模与评估 | 96 维特征工程；经典/深度模型与 PGAP-Net v3 训练、Mondrian 共形校准与 E1–E6 评估 |
| 系统与文档 | Aurora Telemetry Studio v3.0 重构、Blender 5.3.1 3D 建模渲染、打包测试、报告/PPT/视频制作 |

<p align="right"><sub>FrictionLab AI · v3.0.0 · 2026</sub></p>
