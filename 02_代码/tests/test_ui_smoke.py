# -*- coding: utf-8 -*-
"""桌面 UI 冒烟测试：以 offscreen 模式启动桌面工作台并自动截取 4 个页面。

复用 `--shots` 自动截图流程，验证：
- QThread 后台加载模型并成功显示主窗口；
- 智能读数、批量分析（后台线程）、数据总览、模型与说明均可渲染；
- 3D 视口与图表控件未抛出运行时异常。
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.ui

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "src" / "desktop_app.py"


def test_desktop_shots_smoke(tmp_path):
    if not APP.exists():
        pytest.skip("desktop_app.py not found")
    out = tmp_path / "shots"
    env = os.environ.copy()
    env.setdefault("QT_QPA_PLATFORM", "offscreen")
    env["QT_QPA_PLATFORM"] = env["QT_QPA_PLATFORM"] or "offscreen"
    proc = subprocess.run([sys.executable, str(APP), "--shots", str(out)], cwd=str(ROOT), env=env,
                          capture_output=True, text=True, timeout=240)
    assert proc.returncode == 0, f"stderr tail:\n{proc.stderr[-1200:]}\nstdout tail:\n{proc.stdout[-800:]}"
    names = ["desktop_01_predict.png", "desktop_02_batch.png", "desktop_03_overview.png", "desktop_04_model.png"]
    for n in names:
        f = out / n
        assert f.exists(), f"missing {n}"
        assert f.stat().st_size > 80_000, f"{n} too small ({f.stat().st_size} bytes)"
