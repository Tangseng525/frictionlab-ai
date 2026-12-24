# FrictionLab AI

**基于多通道力传感时序的冰-金属摩擦系数智能预测与质量评估**

<p>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/GUI-PyQt5%205.15-41CD52?logo=qt&logoColor=white" alt="PyQt5">
  <img src="https://img.shields.io/badge/Inference-ONNX%20Runtime-005CED" alt="ONNX Runtime">
  <img src="https://img.shields.io/badge/Training-PyTorch%202.14-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/3D-Blender%205.3%20Cycles-F5792A?logo=blender&logoColor=white" alt="Blender">
  <img src="https://img.shields.io/badge/pytest-18%20passed-brightgreen" alt="Tests">
  <img src="https://img.shields.io/badge/Release-v2.2.0-0E7490" alt="Release v2.2.0">
  <img src="https://img.shields.io/badge/Installer-Windows%20x64-0078D4?logo=windows&logoColor=white" alt="Windows Installer">
  <a href="https://github.com/Tangseng525/frictionlab-ai/actions/workflows/ci.yml"><img src="https://github.com/Tangseng525/frictionlab-ai/actions/workflows/ci.yml/badge.svg?branch=main" alt="CI"></a>
</p>

![FrictionLab AI 封面](docs/assets/cover.jpg)

> 面向全国大学生物理实验竞赛「金属与冰的摩擦系数测量」自研装置导出的多通道力传感器 CSV：  
> 把一条原始时序读数，转化为 **可信的 μ 读数 + 质量结论 + 过程解释 + 可批量归档的研究结果**。  
> 项目团队：FrictionLab AI 项目组 ｜ 人工智能导论（理工）课程大作业 ｜ 2026 年 12 月

---

## Windows 下载与安装

> 普通用户**无需安装 Python、PyTorch、CUDA 或任何依赖**，下载安装包后双击即可完成安装；应用完全本地运行，不联网、不上传数据。

### 1. 下载

1. 打开 **[Releases · v2.2.0](https://github.com/Tangseng525/frictionlab-ai/releases/tag/v2.2.0)**（或 [最新 Release](https://github.com/Tangseng525/frictionlab-ai/releases/latest)）。
2. 在页面下方 **Assets** 中下载：
   - `FrictionLabAI_Setup_v2.2.0.exe`（Windows 安装包，100.6 MB）
   - `SHA256SUMS.txt`（安装包校验值）
3. （可选）校验安装包完整性：在下载目录打开 PowerShell / CMD 执行

```powershell
certutil -hashfile FrictionLabAI_Setup_v2.2.0.exe SHA256
```

v2.2.0 安装包的 SHA256 为：

```text
417c3c027621fded3c190c1ec4049f7eb70804a509a84a67b0ec43659c50874b
```

将输出与上方 SHA256（或 `SHA256SUMS.txt`、Release 说明）对比，一致即可安装。

### 2. 安装步骤

1. 双击运行 `FrictionLabAI_Setup_v2.2.0.exe`。
2. 若 Windows Defender SmartScreen 提示“Windows 已保护你的电脑”（本项目未购买商业代码签名证书），点击 **更多信息 → 仍要运行**。
3. 按中文安装向导依次操作：
   - **欢迎页**：查看软件简介，点击“下一步”。
   - **许可协议**：阅读并接受 GPL-3.0-or-later 许可证。
   - **选择安装模式**：可选“为所有用户安装”（默认安装到 `C:\Program Files\FrictionLab AI`，需要管理员权限）或“仅为我安装”（默认 `%LOCALAPPDATA%\Programs\FrictionLab AI`，无需管理员权限）。
   - **选择目标位置**：可点击“浏览”自由修改安装路径（例如 `D:\Apps\FrictionLab AI`）。
   - **选择开始菜单文件夹**：默认 `FrictionLab AI`，可修改或禁用。
   - **选择附加任务**：可勾选“创建桌面快捷方式”（默认勾选）。
   - **准备安装 → 安装**：等待解压完成（约 390 MB 程序文件，通常数十秒）。
   - **完成**：可勾选“立即启动 FrictionLab AI”，首次启动会显示三步使用引导。
4. 安装完成后，可从桌面快捷方式、开始菜单 `FrictionLab AI` 或 Windows 搜索启动应用。

### 3. 卸载

- **Windows 11**：设置 → 应用 → 已安装的应用 → 搜索 `FrictionLab AI` → `…` → 卸载。
- **Windows 10**：设置 → 应用 → 应用和功能 → `FrictionLab AI` → 卸载；或控制面板 → 程序和功能。
- 也可从开始菜单 → `FrictionLab AI` → **卸载 FrictionLab AI** 启动卸载程序。
- 卸载会移除程序文件、开始菜单/桌面快捷方式与注册表卸载项；用户配置 `%APPDATA%\FrictionLabAI\config.json` 与日志 `%LOCALAPPDATA%\FrictionLabAI\frictionlab.log` 会保留，如需彻底清理可手动删除这两个文件夹。

### 4. 系统要求

| 项目 | 要求 |
|---|---|
| 操作系统 | Windows 10 1809（x64）或 Windows 11（x64） |
| 磁盘空间 | 安装后约 390 MB；建议预留 1 GB 可用空间 |
| 内存 | 4 GB 及以上（推荐 8 GB） |
| 显卡 | 无需独立显卡；推理使用 ONNX Runtime CPU，首次加载模型约 4 秒 |
| 网络 | 安装与运行均不需要联网（完全本地推理） |
| 显示 | 建议 1440×900 及以上；1366×768 等小屏幕自动启用滚动布局 |
| Python | **不需要**（安装包已内置运行时、模型、数据与 3D 素材） |

### 5. 常见问题

- **双击后 SmartScreen 拦截？** 点击“更多信息 → 仍要运行”。本项目为课程开源项目，未购买商业代码签名证书；可先按上文校验 SHA256。
- **提示需要管理员权限？** 在安装模式对话框选择“仅为我安装”即可无需管理员权限安装到当前用户目录；或右键安装包选择“以管理员身份运行”为所有用户安装。
- **首次启动较慢？** 首次加载 5 折 ONNX 模型约 4 秒，启动页会显示进度；后续启动更快。若启动失败，日志位于 `%LOCALAPPDATA%\FrictionLabAI\frictionlab.log`。
- **如何更新？** 下载新版安装包覆盖安装即可，安装程序会保留您的配置与桌面/开始菜单快捷方式；卸载旧版不会删除用户配置。
- **静默安装（机房/实验室批量部署）**：
  ```powershell
  FrictionLabAI_Setup_v2.2.0.exe /VERYSILENT /SUPPRESSMSGBOXES /NORESTART /CURRENTUSER /DIR="D:\Apps\FrictionLab AI"
  ```

---

## 目录

- [Windows 下载与安装](#windows-下载与安装)
- [为什么做这个项目](#为什么做这个项目)
- [核心能力](#核心能力)
- [关键结果](#关键结果)
- [界面预览](#界面预览)
- [系统架构](#系统架构)
- [快速开始](#快速开始)
- [复现全流程](#复现全流程)
- [项目结构](#项目结构)
- [实验矩阵 E1–E6](#实验矩阵-e1e6)
- [工程化与质量保障](#工程化与质量保障)
- [局限与边界声明](#局限与边界声明)
- [素材、许可与致谢](#素材许可与致谢)
- [报告、PPT 与汇报视频](#报告ppt-与汇报视频)
- [模型卡与版本记录](#模型卡与版本记录)
- [隐私与仓库历史](#隐私与仓库历史)
- [团队分工（角色）](#团队分工角色)

---

## 为什么做这个项目

物理实验竞赛装置每次牵引会产生一条多通道 CSV（力、三轴加速度、三轴角速度、温度、时间）。要得到可用的 μ，研究者需要依次判断静息基线、去除启停瞬间与尖峰、找到真正的稳态平台、判断测量是否平稳或存在多次牵引，最后逐条核对抄录。现有规则管线 v5 虽能自动读数，但换工况需要重调参数、只输出数值而不说明可信度，且 v2 / APP / v5 三版标签口径并不一致。

来自本项目数据的直接证据：

| 实际现象 | 数据 | 对研究的影响 |
|---|---|---|
| 重复记录多 | 408 个原始 CSV → 229 条独立波形（含 164 条完全重复副本） | 不按内容去重会高估精度 |
| 标签口径不一致 | v2 与 APP 在 166 条重合样本上 r = 0.661，MAE = 0.042，中位差 0.019 | 同一记录 μ 可能不同 |
| 低质量占比高 | 67 / 229 条需复核（29.3%） | 近三成数据需人工排查 |
| 单文件不直观 | 只有数值与原始曲线 | 难以确认启停与牵引次数 |

**核心问题**：如何把一条 CSV 直接转化为「可信读数 + 质量结论 + 过程解释 + 可汇总结果」，减少人工复核与整理成本？

---

## 核心能力

| 模块 | 做了什么 | 关键设计 |
|---|---|---|
| **可信 μ 读数** | 集成模型输出 μ，并同时展示 Physics-Huber、GBR-Huber、RandomForest 与 PGAP-Net 分量 | 0.6×Physics-Huber（仅 4 个物理参数）+ 0.4×GBR-Huber 残差校正；样例 000 预测 0.0624（标签 0.0648） |
| **质量门与自动诊断** | 输出质量风险概率与「可用 / 建议复核 / 高风险」判定；提示采样间隔、尖峰、平台波动、静息段不足、多段牵引等 | 阈值 35% / 65% 写在共享规则 `src/core/rules.py`，来源与用途在界面可查；质量门定位为复核前风险提示 |
| **不确定性表达** | 主读数下方显示近似 90% 区间；对上传文件 / 启发式基线给出 OOD 提示 | `sigma² = RMSE_oof(q)² + 0.5·Var(分量模型)`，并明确标注「非严格共形预测」与基线启发式估计边界 |
| **CSV 实时 3D 运动视口** | 按**当前 CSV** 的推进 / 归一化推力实时重建滑块沿轨道的直线滑行、稳态轨迹、推力与时间轴 | Blender Cycles 预渲染冰面背景板、透明金属滑块与冰面倒影；推进曲线平滑且强制单调，固定机位贴冰面直线滑行（微动不驱动可见位移）；Qt 实时叠加接触阴影、LED 辉光、冰尘粒子与流光扫掠，30 fps 约 4 ms/帧 |
| **可解释性** | PGAP-Net 稳态注意力 `μ = Σ α_t·((F_t − b)/N)` 无自由回归参数，注意力曲线直接回答「模型看的是哪一段」 | 均匀 / 学习 / Oracle 稳态窗对照 R² = 0.020 / 0.402 / 0.686；平均 IoU 0.284 |
| **本地桌面工作台** | 四页面：智能读数 / 批量分析 / 数据总览 / 模型与说明；无边框液态玻璃界面；JSON / CSV 导出 | PyQt5 + QThread 后台加载与推理；无 PyTorch 环境自动切换 ONNX Runtime 5 折模型；PyInstaller 独立 exe 与首次引导 |
| **工程化交付** | 共享核心模块、pytest 回归与 UI 冒烟、ruff、GitHub Actions、依赖分层与锁定 | `core/` 单一规则来源；旧版 Streamlit 归档到 `src/legacy/`；18 项测试覆盖规则、固定输入→固定输出、双后端一致性、CSV 解析、界面点击与 3D 素材；支持 CSV 拖拽导入、加载提示与小窗口滚动 |

---

## 关键结果

| 任务 | 最优方案 | 指标（5 折分组交叉验证） | 解读 |
|---|---|---|---|
| **T1 μ 回归** | 集成（0.6×Physics-Huber + 0.4×GBR-Huber） | **MAE = 0.0289 ± 0.0006**，**R² = 0.631 ± 0.019**，MAPE 32.3%，Spearman 0.767 | 显著优于全段均值基线（MAE 0.0512，R² 0.015）与全部深度基线（最优 CNN-BiGRU MAE 0.0347；PGAP-Net 0.0332） |
| **T1 质量可用子集** | 同上 | n = 162：MAE = 0.0277，**R² = 0.717**；需复核 n = 65：MAE 0.0314，R² = −0.022 | 质量门可把可信子集上的读数精度进一步提高 |
| **T2 质量判别** | LogisticRegression / RandomForest / ExtraTrees | 正类 F1 = 0.586（LR）；ROC-AUC = 0.758（GradientBoosting）/ 0.754（RF） | 无监督 IsolationForest AUC 仅 0.575，质量弱监督标签不可缺 |
| **T3 可解释性** | PGAP-Net 稳态注意力 | 均匀 / 学习 / Oracle 稳态窗 R² = 0.020 / 0.402 / 0.686；注意力 IoU = 0.284 | 稳态区间定位是读数精度的核心瓶颈（Oracle 上界 0.686） |
| **E2 输入消融** | 仅力信号特征（58 维） | MAE 0.0305，R² 0.546；全部 96 维 MAE 0.0311，R² 0.533 | 小样本下冗余惯性 / 上下文增加方差；支持 4 参数 Physics-Huber 的设计 |
| **E4 协议与泛化** | 分组 KFold / 留一族外推 | 随机 KFold vs 分组 KFold：R² 0.541 vs 0.543；留一族：压强×温度(Y) 0.860、速度预实验 0.747、速度族 0.065 | 重复泄漏受控；跨工况外推仍是主要限制 |
| **E6 误差结构** | 按质量 / 实验族分层 | 组合(Z) MAE 0.0492；长程温度（n=2）MAE 0.0812；μ > 0.35 存在系统性低估 | 后续需补充多金属 / 多工况样本与物理约束 |

**一句话结论**：在 229 条独立波形、标签由规则管线生成的条件下，物理先验特征 + 稳健集成显著优于端到端深度模型；质量门把可信子集上的 R² 提升到 0.717，而稳态区间定位决定读数精度的上限。

完整 E1–E6 表格、阈值/区间/OOD 公式与复现命令见 **[docs/EVALUATION.md](docs/EVALUATION.md)**；数据、特征、训练超参数、适用边界与后续计划见 **[docs/MODEL_CARD.md](docs/MODEL_CARD.md)**。

---

## 界面预览

| 智能读数 · 质量门 · CSV 实时 3D | 批量分析 · 后台线程 |
|---|---|
| ![智能读数](docs/assets/ui-predict.png) | ![批量分析](docs/assets/ui-batch.png) |
| **数据总览** · 229 条波形 / 质量构成 / 实验族 | **模型与说明** · 输出映射 / 评测 / 素材边界 |
| ![数据总览](docs/assets/ui-overview.png) | ![模型与说明](docs/assets/ui-model.png) |

**CSV 实时 3D 视口** —— 不是固定演示视频：每一帧的滑块位姿、稳态轨迹、倒影与辉光都由当前 CSV 的运动学重建结果驱动。

<p>
  <img src="docs/assets/viewport.png" width="560" alt="CSV 实时 3D 视口">
  <img src="docs/assets/blender-film.jpg" width="430" alt="Blender Cycles 参考影片帧">
</p>

- 左：桌面端 `Motion3DPane`（30 fps，固定机位；Blender Cycles 预渲染冰面 + 透明金属滑块 + 倒影，再叠加实时阴影 / 辉光 / 冰尘 / 流光）；推进曲线平滑且强制单调，滑块贴冰面沿轨道直线稳定滑行，切换样例或上传新 CSV 即完全重建，支持点击播放 / 拖动回看。
- 右：Blender Cycles 参考影片帧（150 帧 · 1280×720 · 30 fps），可在「模型与说明」页用系统播放器打开。
- 3D 视口与参考影片均为**名义位移重建演示**（由力累积与惯性微动重建，不含位移编码器或高速相机），用于辅助判断启停与多段牵引，不替代真实运动计量。

**CSV 实时 3D 运动重建动画（样例 020，琥珀色为稳态区间）**：

<p><img src="docs/assets/viewport-demo.gif" width="620" alt="CSV 实时 3D 运动重建动画演示"></p>

- 支持把任意 CSV 直接拖入窗口导入；后台推理期间 3D 视口显示轻量加载提示，完成后立即重建；
- 解析器兼容中英文表头、带单位表头（`Force (N)` / `Time(s)` / `GyroZ (deg/s)`）、无表头列序自动判定与 GBK/GB18030/UTF-8 编码；
- 小窗口（如 1366×768 屏幕）自动启用透明纵向滚动，卡片不再压缩重叠；`Ctrl+O` 导入、`Ctrl+E` 导出、`Ctrl+1..4` 切页。

---

## 系统架构

![FrictionLab AI 系统架构](docs/assets/architecture.svg)

- **输入**：多通道 CSV → 96 维统计 / 形态 / 频域特征 + 8×192 重采样张量。
- **三路模型与规则**：物理集成（主读数）、PGAP-Net（稳态注意力 + 质量头）、可解释规则引擎（诊断 / 阈值 / OOD）。
- **输出**：μ 读数与近似 90% 区间、质量风险与判定、稳态注意力区间、CSV 实时 3D 视口、自动诊断与批量导出。

---

## 快速开始

```bash
cd 02_代码
```

**方式 A（推荐普通用户）：下载 Windows 安装包，无需 Python**

前往 [Releases](https://github.com/Tangseng525/frictionlab-ai/releases/latest) 下载 `FrictionLabAI_Setup_v2.2.0.exe`，双击按向导安装（详见上文 [Windows 下载与安装](#windows-下载与安装)）。

**方式 B（开发者）：本地构建独立应用与安装包**

```bash
cd 02_代码
pip install -r requirements-app.txt pyinstaller
python packaging\build_exe.py         # 生成 dist\FrictionLabAI\FrictionLabAI.exe（约 390 MB）
# 安装 Inno Setup 6（仅打包安装包需要）：
winget install JRSoftware.InnoSetup
python packaging\build_installer.py   # 生成 dist\installer\FrictionLabAI_Setup_v2.2.0.exe
```

**方式 C：源码运行（轻量桌面依赖，不含 PyTorch，自动使用 ONNX Runtime 5 折 PGAP-Net）**

```bash
pip install -r requirements-app.txt
python src/desktop_app.py
```

**方式 D：完整开发 / 复现环境（训练、图表、报告、PPT 与测试）**

```bash
pip install -r requirements-dev.txt   # 或 requirements.txt（等价）；锁定版本见 requirements-lock.txt
```

> 环境：Windows 11 + Python 3.12；界面与推理完全本地运行，数据不出本机；首次运行会显示三步引导（可在 `%APPDATA%/FrictionLabAI/config.json` 关闭）。打包版运行日志位于 `%LOCALAPPDATA%/FrictionLabAI/frictionlab.log`。
>
> 常用快捷键：`Ctrl+O` 导入 CSV、`Ctrl+E` 导出 JSON、`Ctrl+1..4` 切换页面；双击标题栏最大化 / 还原。

---

## 复现全流程

```bash
cd 02_代码

# 1) 数据工程与特征
python src/data_build.py

# 2) 经典 / 物理模型、深度模型、PGAP-Net 与解释
python src/models_classic.py
python src/deep_models.py --stage main
python src/pgap_net.py
python src/deep_models.py --stage quality
python src/interpret.py

# 3) 出版级图表、报告与 PPT
python src/make_figures.py
python src/build_report_latex.py     # 默认匿名公开版；--personal 生成署名提交版
python src/build_ppt.py              # 默认匿名公开版；--personal 生成署名提交版

# 4) 3D 视口素材（可选，需要本地 Blender 5.3 + Cycles GPU）与 PPT 素材
blender -b --factory-startup -P src/blender_scene.py -- --mode viewport --res 2000x900 --samples 128
python src/make_viewport_assets.py
python src/make_ppt_assets.py

# 5) 测试、打包
QT_QPA_PLATFORM=offscreen python -m pytest -q
python packaging/build_exe.py
```

> 仓库已包含去重后的 229 条波形、v5 标签、特征表、5 折 ONNX 模型与全部指标产物，无需重新运行竞赛原始程序即可复现图表、报告与桌面端推理。

---

## 项目结构

```
大作业/
├── README.md                   本文件（项目总览与入口）
├── docs/
│   ├── EVALUATION.md           E1–E6 完整指标表、阈值 / 区间 / OOD 规则与复现命令
│   ├── MODEL_CARD.md           模型卡：数据、特征、训练协议、指标、适用边界与后续计划
│   └── assets/                 README 封面、界面截图、3D 视口、动画 GIF 与架构图
├── CHANGELOG.md                版本变更记录（v1.0 → v2.2）
├── CITATION.cff                引用元数据（匿名项目组）
├── 00_规划/                    课题调研与设计方案、大作业规划
├── 01_资料/                    课程资料与模板
├── 02_代码/                    代码、数据、模型与结果（详见 02_代码/README.md）
│   ├── src/
│   │   ├── core/               共享规则（阈值 / 诊断 / 区间 / OOD）与源码/打包路径解析
│   │   ├── desktop_app.py      PyQt5 工作台（QThread 加载 / 推理、快捷键、自动截图）
│   │   ├── desktop_theme.py    液态玻璃视觉系统与自绘组件
│   │   ├── motion3d_pane.py    CSV 实时 3D 视口（Cycles 素材 + 实时光影合成）
│   │   ├── motion3d.py         名义位移 / 微动重建
│   │   ├── inference.py        PyTorch / ONNX Runtime 双后端推理
│   │   ├── legacy/             归档的旧版 Streamlit 演示
│   │   ├── blender_scene.py    Blender Cycles 场景、参考影片与视口素材渲染
│   │   ├── make_viewport_assets.py / make_ppt_assets.py  素材后期与 PPT 图表生成
│   │   └── build_report_latex.py / build_ppt.py           报告与 PPT 生成
│   ├── tests/                  18 项 pytest：规则、固定输入→输出回归、双后端一致性、CSV 解析、界面点击与 3D 素材、UI 冒烟
│   ├── packaging/              PyInstaller 打包脚本、Inno Setup 安装包脚本（installer.iss）、中文语言文件与向导品牌图
│   ├── data/                   229 条独立波形、v5 标签、96 维特征、重采样张量
│   ├── assets/                 Blender 影片 / 视口素材、CC0 HDRI 与 PBR 贴图、字体、图标
│   └── outputs/                指标、OOF 预测、模型（.pt/.onnx）、图表与 PPT 素材
├── 03_报告/                    最终报告 PDF（37 页）与 LaTeX 源码
├── 04_PPT/                     汇报 PPT（16 页，16:9）
├── 05_视频/                    汇报视频 MP4（1080p，约 2 分 49 秒，PPT 放映 + 中文旁白）
├── 06_截图/                    桌面工作台截图（4 页）与 Blender 3D 参考帧
└── 07_临时文件/                中间产物（不进入提交）
```

---

## 实验矩阵 E1–E6

| 编号 | 实验 | 回答的问题 | 关键结论 |
|---|---|---|---|
| E1 | 主模型对比（15 个模型） | 物理特征集成是否优于深度模型？ | 集成 MAE 0.0289 最优；4 参数 Physics-Huber 0.0305；最优深度基线 CNN-BiGRU 0.0347 |
| E2 | 输入特征组消融 | 哪类特征真正有用？ | 58 维力形态特征最优；仅工况上下文 R² 为负 |
| E3 | 注意力定位消融 | 读数精度的上限由什么决定？ | 均匀 / 学习 / Oracle R² = 0.020 / 0.402 / 0.686 |
| E4 | 评估协议与留一族外推 | 是否存在泄漏？跨工况能否泛化？ | 随机 vs 分组 KFold 几乎一致；速度族 R² 0.065，外推受限 |
| E5 | 质量分类 | 能否先判断测量能不能信？ | LR F1 0.586；GBDT AUC 0.758；无监督 IF 仅 0.575 |
| E6 | 误差与质量分层 | 误差集中在哪里？ | 可用样本 R² 0.717 vs 需复核 −0.022；组合(Z) / 长程温度误差较大 |

---

## 工程化与质量保障

- **独立桌面软件**：PyInstaller `onedir` 打包为 `dist/FrictionLabAI/FrictionLabAI.exe`（内嵌图标、版本信息 `2.2.0.0`、首次运行引导、数据与模型）；推理不依赖 PyTorch —— 缺失时自动切换 ONNX Runtime（5 折 PGAP-Net 与 PyTorch 数值误差 < 1e-6，已在测试中校验）。
- **非阻塞交互**：模型由 `EngineLoader(QThread)` 后台分步加载并更新启动页进度；单样本读数与批量分析分别在 `PredictWorker` / `BatchWorker` 线程执行（推理引擎加锁）；移除了全局鼠标移动过滤，3D 视口缓存 Blender 背景图层；标题栏按钮接受按下事件，不再被拖动区域吞掉点击。
- **单一规则来源**：质量阈值（35% / 65%）、自动诊断、近似 90% 区间、OOD 提示与名义位移摘要集中在 `src/core/rules.py`；桌面端、旧版网页与测试共用同一实现，并写入 JSON 导出。
- **测试与 CI**：`pytest` 共 **18 项** —— 规则单测、固定输入→固定输出回归（样例 000 / 020 的 6 个读数落点）、PyTorch ↔ ONNX 一致性、CSV 解析（中英文 / 带单位 / 无表头 / 列序）、上传路径确定性、标题栏 / 工具按钮点击、3D 视口素材与数据更新、offscreen UI 冒烟（自动截取 4 页）；`ruff check src tests` 通过；GitHub Actions 见 `.github/workflows/ci.yml`。
- **依赖与锁定**：`requirements-app.txt`（轻量运行时：numpy / pandas / scipy / scikit-learn / PyQt5 / onnxruntime）、`requirements-dev.txt`（训练 + 图表 + 报告 + 测试）、`requirements.txt`（兼容入口）、`requirements-lock.txt`（实测版本锁定）。
- **CSV 导入与交互细节**：支持把 CSV 直接拖入窗口导入（文件对话框 / 拖拽共用解析入口）；解析器兼容中英文表头、带单位（`Force (N)` / `Time(s)` / `GyroZ (deg/s)`）、无表头列序自动判定与 GBK/GB18030/UTF-8；推理/重建期间 3D 视口显示加载提示，小窗口自动启用透明纵向滚动。
- **安全与健壮性**：`torch.load(..., weights_only=True)` 加载检查点；推理引擎线程锁；启动异常写入 `%LOCALAPPDATA%/FrictionLabAI/frictionlab.log`；上传基线启发式与 OOD 状态在界面显式标注。

---

## 局限与边界声明

- 样本仅 229 条、实验族分布不均，Ra / 转速等元数据缺失严重；留一族外推在速度族等工况上明显下降。
- μ 标签由规则测量管线 v5 生成，**不是独立计量金标准**；三版规则差异约 0.02–0.04，构成精度下界。
- 质量分类 ROC-AUC 约 0.74–0.76，尚不足以自动剔除低质量样本；质量门定位为**人工复核前的风险提示**。
- 上传新 CSV 时的静息基线为启发式估计，与训练 v5 基线分布可能不同；界面会给出 OOD 提醒，正式分析请人工确认基线。
- 3D 视口与 Blender 参考影片均为**名义位移重建演示**：推进由力累积重建，竖向 / 横向微动由加速度与角速度重建；视口对推进曲线做平滑与单调稳定化、微动不驱动可见位移（仅保留极小幅度的阴影/倒影呼吸），保证滑块贴冰面沿轨道直线滑行；不含位移编码器或高速相机，不替代真实运动计量。
- 近似 90% 波动区间为启发式合成（OOF 残差 + 分量分歧），**不是严格共形预测**；若用于论文结论请以分组交叉验证指标为准。
- **Z 轴解析修复与 v2.2 重训**：旧版表头分类器曾把带序列号前缀的 `…加速度_Z` / `…角速度_Z` 误判为 Y 轴（被忽略），导致旧特征中 `az/gz` 相关列恒为 0；新版解析器已修复并支持中英文、带单位与无表头列序自动判定，v2.2 已用修复后的特征与完整 Z 轴通道重建特征、全量重训经典 / 深度 / PGAP-Net / 质量模型并重新导出 ONNX（详见 [MODEL_CARD.md](docs/MODEL_CARD.md)）。

---

## 素材、许可与致谢

- **3D 环境与材质（CC0 1.0）**：[Poly Haven — studio_kontrast_04](https://polyhaven.com/a/studio_kontrast_04) HDRI；[ambientCG — Ice003](https://ambientcg.com/view?id=Ice003)、[Metal011](https://ambientcg.com/view?id=Metal011) PBR 贴图。
- **字体（SIL OFL 1.1）**：Inter、Inter Tight、JetBrains Mono（Google Fonts 静态实例）。
- **工具**：Blender 5.3（Cycles 离线渲染）、PyQt5 5.15（GPL v3）、ONNX Runtime 1.20（MIT）、PyTorch、scikit-learn、NumPy / pandas / SciPy / Matplotlib。
- **许可提示**：本项目代码以 **GPL-3.0-or-later** 发布（见 [LICENSE](LICENSE)，与 PyQt5 GPL v3 兼容）；若未来需要闭源商用分发，建议迁移至 LGPL 的 PySide6 并重新评估许可。
- 图标、界面背景与所有截图均由本项目脚本生成或自绘；完整来源与许可见 [`02_代码/assets/CREDITS.md`](02_代码/assets/CREDITS.md)。

---

## 报告、PPT 与汇报视频

- **最终报告（37 页，LaTeX 排版，按课程模板五部分组织）**：[03_报告/FrictionLabAI_大作业报告.pdf](03_报告/FrictionLabAI_大作业报告.pdf)；源码：[03_报告/latex/main.tex](03_报告/latex/main.tex)。报告包含统一训练配置表（激活 / 损失 / 优化器 / 学习率 / batch / epoch / 正则化 / 早停）、80/20 外层划分与 15% 内层早停验证比例、缺失值处理、E1–E6 对比实验与 5 条可执行改进建议。
- **汇报 PPT（16 页，16:9，全文字号放大 14%，含 16 页演讲者备注）**：[04_PPT/FrictionLabAI_汇报PPT.pptx](04_PPT/FrictionLabAI_汇报PPT.pptx)。
- **汇报视频（1080p，约 2 分 49 秒，PPT 放映录屏 + 中文旁白，满足 3 分钟内要求）**：[05_视频/FrictionLabAI_汇报视频.mp4](05_视频/FrictionLabAI_汇报视频.mp4)。
- **评分提交包（本地 `提交/`）**：署名版报告 PDF、LaTeX 源码压缩包、代码压缩包、署名版 PPT 与汇报视频。

## 模型卡与版本记录

- **模型卡**：[docs/MODEL_CARD.md](docs/MODEL_CARD.md) — 任务定义、数据与标签审计、特征工程、训练协议与超参数、E1–E6 指标、不确定性 / OOD、适用与禁止用途、Z 轴修复与 v2.2 重训结果。
- **评测明细**：[docs/EVALUATION.md](docs/EVALUATION.md) — 15 个模型完整指标表、消融、协议对比、质量分类与误差分层。
- **版本记录**：[CHANGELOG.md](CHANGELOG.md) — v1.0 → v2.0 → v2.1 → v2.2 的功能、修复与隐私变更。
- **引用**：[CITATION.cff](CITATION.cff) — 匿名项目组引用元数据。
- **许可证**：[LICENSE](LICENSE) — GPL-3.0-or-later。

## 隐私与仓库历史

- 公开仓库提交历史已重建为匿名单一作者（`FrictionLab AI <frictionlab-ai@users.noreply.github.com>`），不包含成员姓名、学号与个人邮箱；旧版含身份信息的仓库已改为私有归档。
- 带署名的报告 / PPT 仅由本地 `02_代码/team_local.json`（已 `.gitignore`）生成到 `提交/` 目录，不进入公开仓库；公开仓库中的报告、PPT 与 README 均为「FrictionLab AI 项目组」匿名版本。
- 评分提交材料位于本地 `提交/`：署名版报告 PDF、LaTeX 源码压缩包、代码压缩包、署名版汇报 PPT 与汇报视频 MP4。

---

## 团队分工（角色）

| 角色 | 主要分工 |
|---|---|
| 数据与实验 | 实验装置调试与数据采集；原始数据核对、清洗、标签版本审计与质量标签规则验证 |
| 建模与评估 | 数据工程与特征工程；模型训练、消融与评估；可解释性分析与稳态注意力研究 |
| 系统与文档 | 文献与开源工作调研；图表与可视化设计；桌面工作台开发、3D 视口与打包测试；报告与 PPT 整理 |

---

## 引用与参考

- Liefferink et al., *Phys. Rev. X* **11**, 011025 (2021) — 冰-金属摩擦物理与速度 / 温度依赖。
- 相关开源项目：IcesAEs、ice-friction、ML-Tribo、EDM-Hierarchical-ML、torch-friction 等；详见 [`00_规划/课题调研与设计方案.md`](00_规划/课题调研与设计方案.md) 与报告参考文献。

<p align="right"><sub>FrictionLab AI · 人工智能导论（理工） · 2026</sub></p>
