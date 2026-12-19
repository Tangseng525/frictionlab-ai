# -*- coding: utf-8 -*-
"""界面交互与 3D 视口素材回归：标题栏按钮可点击、Blender 视口素材完整且随 CSV 更新。"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

pytestmark = pytest.mark.ui


@pytest.fixture(scope="module")
def qapp():
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app


def test_titlebar_buttons_clickable(qapp):
    """WindowControl 按钮位于 DragHeader 内，按下事件必须被按钮接受，不能冒泡触发拖动。"""
    from PyQt5.QtCore import Qt
    from PyQt5.QtTest import QTest
    from PyQt5.QtWidgets import QVBoxLayout

    from desktop_app import DragHeader
    from desktop_theme import IconToolButton, WindowControl

    class Header(DragHeader):
        def __init__(self):
            super().__init__()
            lay = QVBoxLayout(self)
            self.wc = WindowControl()
            lay.addWidget(self.wc)
            self.tool = IconToolButton("plus", "test")
            lay.addWidget(self.tool)
            self.setFixedSize(220, 130)

    h = Header()
    h.show()
    qapp.processEvents()
    hits = {"min": 0, "max": 0, "close": 0, "tool": 0}
    h.wc.minimize.connect(lambda: hits.__setitem__("min", hits["min"] + 1))
    h.wc.maximize.connect(lambda: hits.__setitem__("max", hits["max"] + 1))
    h.wc.close.connect(lambda: hits.__setitem__("close", hits["close"] + 1))
    h.tool.clicked.connect(lambda: hits.__setitem__("tool", hits["tool"] + 1))
    for btn in (h.wc.b_min, h.wc.b_max, h.wc.b_close, h.tool):
        QTest.mouseClick(btn, Qt.LeftButton)
        qapp.processEvents()
    h.close()
    assert hits == {"min": 1, "max": 1, "close": 1, "tool": 1}, hits


def test_motion_pane_assets_and_data(qapp, engine):
    from PyQt5.QtGui import QPixmap
    from motion3d_pane import BLENDER_DIR, Motion3DPane
    from io_utils import read_sensor_csv

    for f in ("viewport_plate.jpg", "viewport_slider.png", "viewport_reflection.png", "viewport_meta.json"):
        assert (BLENDER_DIR / f).exists(), f"missing 3D asset {f}"
    meta = json.loads((BLENDER_DIR / "viewport_meta.json").read_text(encoding="utf-8"))
    us = [s["u"] for s in meta["track"]]
    assert 0.05 < min(us) < 0.30 and 0.70 < max(us) < 0.95

    pane = Motion3DPane()
    pane.resize(360, 200)
    assert pane.assets_ok
    raw = read_sensor_csv(BLENDER_DIR.parents[1] / "data" / "raw" / "000.csv")
    pane.set_data(raw, 3.2, 3.85, alpha=None, sample_label="000")
    assert pane.loaded
    assert pane.duration > 1.0
    # 直线稳定滑行回归：推进单调不回退，横向偏移锁定在视觉直线范围内
    assert np.all(np.diff(pane.progress) >= -1e-9)
    assert float(pane.progress[0]) == 0.0 and abs(float(pane.progress[-1]) - 1.0) < 1e-6
    assert float(np.abs(pane.latw).max()) < 0.02
    pane.seek(0.4)
    assert abs(pane.position_frac() - 0.4) < 1e-3
    pane.set_playing(False)
    qapp.processEvents()
    pm = pane.grab()
    assert isinstance(pm, QPixmap) and not pm.isNull()
    img = pm.toImage()
    # 视口应包含冰蓝背景与金属滑块，非纯色
    arr = np.frombuffer(img.bits().asstring(img.byteCount()), dtype=np.uint8).reshape(img.height(), img.bytesPerLine())[:, : img.width() * 4]
    rgb = arr.reshape(img.height(), img.width(), 4)[..., :3].astype(float)
    assert float(rgb.std()) > 18.0
    pane.close()
