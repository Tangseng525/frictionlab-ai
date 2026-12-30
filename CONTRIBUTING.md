# Contributing to FrictionLab AI

感谢你关注并愿意参与 **FrictionLab AI** 的改进！

## 开发环境

```bash
cd 02_代码
pip install -r requirements-dev.txt
```

## 分支与提交规范

1. 从 `main` 拉取功能分支（如 `feat/multiscale-window` 或 `fix/csv-encoding`）。
2. 提交前请确保代码通过静态检查与全部单元测试：
   ```bash
   ruff check src tests
   QT_QPA_PLATFORM=offscreen python -m pytest -q
   ```
3. 提交信息建议采用 Conventional Commits 风格（`feat:`、`fix:`、`docs:`、`perf:`、`test:`、`chore:`）。
4. **严禁提交任何个人隐私信息**（姓名、学号、电话、私有邮箱或 `02_代码/team_local.json`），以及大体积临时构建目录（`dist/`、`build/`、`07_临时文件/`）。

## 核心目录说明

- `02_代码/src/core/`：统一规则层（阈值、共形区间、诊断、OOD）与路径解析；
- `02_代码/src/models_classic.py`、`pgap_net.py`、`deep_models.py`：训练与校准管线；
- `02_代码/src/desktop_theme.py`、`desktop_app.py`、`motion3d_pane.py`：Aurora Telemetry Studio v3.0 前端与 3D 视口；
- `02_代码/tests/`：规则单测、数值回归、ONNX 一致性与 UI 冒烟测试。

## 报告与文档一致性

若改动模型或重训产生新指标，请同步运行 `src/interpret.py`、`src/make_figures.py`、`src/build_report_latex.py`、`src/build_ppt.py`（均动态读取 `outputs/metrics/`），并附上最新测试结果截图或日志。
