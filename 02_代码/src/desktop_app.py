# -*- coding: utf-8 -*-
"""FrictionLab AI 桌面工作台（PyQt5 · 液态玻璃界面 · 本地推理）。

启动：
    python src/desktop_app.py          # 或双击 02_代码/启动工作台.bat
    python src/desktop_app.py --shots <dir>   # 自动逐页截图用于报告/PPT

功能：智能读数（集成 μ、质量门、CSV 实时 3D 运动视口、稳态注意力、自动诊断、导出）、
批量分析、数据总览、模型与说明。全部在本地运行，数据不出本机。
"""
from __future__ import annotations

import datetime
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PyQt5.QtCore import (QEvent, QObject, QPointF, QRect, QRectF, QSize, QThread, QTimer, Qt, QUrl,
                          pyqtSignal)
from PyQt5.QtGui import (QBrush, QColor, QCursor, QDesktopServices, QFont, QIcon, QImage, QKeySequence,
                         QLinearGradient, QPainter, QPainterPath, QPalette, QPen, QPixmap, QRadialGradient)
from PyQt5.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QDialog, QFileDialog, QFrame,
                             QHBoxLayout, QHeaderView, QLabel, QMainWindow, QShortcut, QSizePolicy, QStackedWidget,
                             QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from core.metrics_view import fmt as metric_fmt, load_metrics_view  # noqa: E402
from core.paths import ASSETS, DATA, OUT, ROOT  # noqa: E402
from core.preprocess import WIN_LEN  # noqa: E402
from core.rules import (RISK_HIGH, RISK_LOW, VERDICT_RULE_SOURCE, VERDICT_RULE_TEXT,  # noqa: E402
                        build_diagnostics, motion_summary, ood_check, uncertainty_interval, verdict_of)
from desktop_theme import (AMBER, AMBER_SOFT, BG_FALLBACK, BLENDER_DIR, CYAN, CYAN_DEEP, DARK_TEXT, DonutChart,
                            GlassCard, GlassCombo, GlassSlider, GlassSpin, GREEN, HBarWidget, HistogramWidget,
                            INK, INK2, INK3, INK4, IconToolButton, Pill, PillButton, ROSE, UI_DIR,
                            WaveChart, WindowControl, font, icon_pixmap, label, paint_glass_card, register_fonts,
                            screen_dpr, Motion3DPane)
from inference import InferenceEngine, load_ensemble_weights  # noqa: E402
from io_utils import read_sensor_csv, read_sensor_csv_bytes  # noqa: E402

LEVEL_COLORS = {"ok": GREEN, "warn": AMBER, "danger": ROSE}
COMPONENT_MODELS = ("Physics-Huber", "GBR-Huber", "RandomForest", "PGAP-Net")
BATCH_MAX_FILES = 30
BUILTIN_BATCH_COUNT = 6

VIDEO_PATH = BLENDER_DIR / "frictionlab_ice_slide.mp4"
POSTER_PATH = BLENDER_DIR / "poster.jpg"
BACKDROP_PATH = UI_DIR / "backdrop.jpg"
DEFAULT_SAMPLE = "000"
FILM_SAMPLE = "020"


def _weights_text(weights: dict) -> str:
    """由集成权重的单一来源生成人类可读文本。"""
    return (f"{float(weights['physics_huber']):g} * Physics-Huber + "
            f"{float(weights['gbr_huber']):g} * GBR-Huber")


# ============================================================================= 小组件
class DragHeader(QWidget):
    """可拖动的顶部区域（按住拖动窗口，双击最大化/还原）。"""

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            wh = self.window().windowHandle()
            if wh is not None:
                wh.startSystemMove()

    def mouseDoubleClickEvent(self, e):
        win = self.window()
        if win.isMaximized():
            win.showNormal()
        else:
            win.showMaximized()


class RailItem(QWidget):
    clicked = pyqtSignal(int)

    def __init__(self, index: int, icon_name: str, short: str, tip: str, parent=None):
        super().__init__(parent)
        self.index = index
        self.icon_name = icon_name
        self.short = short
        self.active = False
        self._hover = False
        self.setFixedSize(62, 66)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(tip)

    def set_active(self, active: bool):
        self.active = active
        self.update()

    def enterEvent(self, e):
        self._hover = True
        self.update()

    def leaveEvent(self, e):
        self._hover = False
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._pressed = True
            e.accept()
        else:
            super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton:
            if getattr(self, "_pressed", False) and self.rect().contains(e.pos()):
                self.clicked.emit(self.index)
            self._pressed = False
            e.accept()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(0.5, 0.5, self.width() - 1, self.height() - 1)
        if self.active:
            p.setPen(QPen(QColor(255, 255, 255, 60), 1))
            p.setBrush(QColor(255, 255, 255, 34))
            p.drawRoundedRect(r, 18, 18)
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(255, 255, 255, 245))
            p.drawRoundedRect(QRectF(-11, self.height() / 2 - 13, 4, 26), 2, 2)
        elif self._hover:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(255, 255, 255, 20))
            p.drawRoundedRect(r, 18, 18)
        pm = icon_pixmap(self.icon_name, 34)
        if not pm.isNull():
            if not self.active:
                p.setOpacity(0.86 if not self._hover else 1.0)
            p.drawPixmap(QPointF((self.width() - 34) / 2, 8), pm)
            p.setOpacity(1.0)
        p.setPen(QColor(255, 255, 255, 255 if self.active else 190))
        p.setFont(font(10.6, 600 if self.active else 500))
        p.drawText(QRectF(0, 45, self.width(), 18), Qt.AlignCenter, self.short)
        p.end()


class IconRail(QWidget):
    changed = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedWidth(80)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 16, 8, 12)
        lay.setSpacing(4)
        logo = QLabel()
        logo.setAlignment(Qt.AlignCenter)
        pm = icon_pixmap("logo", 46, small=True)
        if not pm.isNull():
            logo.setPixmap(pm)
        logo.setToolTip("FrictionLab AI 桌面工作台")
        lay.addWidget(logo, 0, Qt.AlignHCenter)
        lay.addSpacing(12)
        self.items = []
        specs = [(0, "read", "读数", "智能读数：预测 μ、质量门、3D 运动重建与自动诊断（Ctrl+1）"),
                 (1, "batch", "批量", "批量分析：多文件汇总表与 CSV 导出（Ctrl+2）"),
                 (2, "overview", "总览", "数据总览：数据集规模、分布与标签审计（Ctrl+3）"),
                 (3, "model", "说明", "模型与说明：输出映射、评测协议与素材来源（Ctrl+4）")]
        for idx, icon, short, tip in specs:
            it = RailItem(idx, icon, short, tip)
            it.clicked.connect(self._on_item)
            lay.addWidget(it, 0, Qt.AlignHCenter)
            self.items.append(it)
        lay.addStretch(1)
        self.status_dot = QLabel("●")
        self.status_dot.setAlignment(Qt.AlignCenter)
        self.status_dot.setStyleSheet("color: rgba(110,231,183,240); font-size: 10px; background: transparent;")
        lay.addWidget(self.status_dot)
        ver = label("v" + APP_VERSION, 10, INK4, 600, tracking=0.5)
        ver.setAlignment(Qt.AlignCenter)
        lay.addWidget(ver)
        self.set_active(0)

    def _on_item(self, idx: int):
        self.set_active(idx)
        self.changed.emit(idx)

    def set_active(self, idx: int):
        for it in self.items:
            it.set_active(it.index == idx)

    def paintEvent(self, e):
        p = QPainter(self)
        paint_glass_card(p, QRectF(self.rect()), 26.0, 1.0, None)
        p.end()


class StatBlock(QWidget):
    def __init__(self, caption: str, value: str = "—", color: QColor = INK, size: float = 25, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(1)
        self.val = label(value, size, color, 600, display=True, tracking=-0.6)
        self.cap = label(caption, 10.8, INK3, 500)
        lay.addWidget(self.val)
        lay.addWidget(self.cap)
        self.setAttribute(Qt.WA_TranslucentBackground, True)

    def set_value(self, text: str):
        self.val.setText(text)

    def set_color(self, color: QColor):
        self.val.setStyleSheet(f"color: rgba({color.red()},{color.green()},{color.blue()},{color.alpha()}); background: transparent;")


class KpiCard(GlassCard):
    def __init__(self, caption: str, value: str, sub: str = "", color: QColor = INK, parent=None):
        super().__init__(parent, radius=22.0, strength=0.95, sheen=True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 14, 18, 12)
        lay.setSpacing(2)
        self.cap = label(caption, 11.2, INK3, 500)
        self.val = label(value, 30, color, 600, display=True, tracking=-1.0)
        self.sub = label(sub, 10.8, INK3, 500)
        lay.addWidget(self.cap)
        lay.addWidget(self.val)
        lay.addWidget(self.sub)

    def set_value(self, value: str):
        self.val.setText(value)


class DiagItemWidget(QWidget):
    def __init__(self, sev: str, title: str, text: str, parent=None):
        super().__init__(parent)
        self.sev = sev
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 5, 0, 5)
        lay.setSpacing(10)
        dot = QWidget()
        dot.setFixedSize(12, 28)
        dot.paintEvent = self._paint_dot  # type: ignore
        self._dot = dot
        lay.addWidget(dot, 0, Qt.AlignTop)
        col = QVBoxLayout()
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(2)
        self.t = label(title, 12.4, INK, 600)
        self.x = label(text, 11.3, INK3, 400, wrap=True)
        col.addWidget(self.t)
        col.addWidget(self.x)
        lay.addLayout(col, 1)
        self.setAttribute(Qt.WA_TranslucentBackground, True)

    def _paint_dot(self, e=None):
        p = QPainter(self._dot)
        p.setRenderHint(QPainter.Antialiasing, True)
        col = {"ok": GREEN, "warn": AMBER, "danger": ROSE}.get(self.sev, AMBER)
        glow = QColor(col); glow.setAlpha(70)
        p.setPen(Qt.NoPen); p.setBrush(glow)
        p.drawEllipse(QPointF(6, 11), 6.5, 6.5)
        p.setBrush(col)
        p.drawEllipse(QPointF(6, 11), 3.6, 3.6)
        p.end()


class Toast(QLabel):
    """底部居中的轻提示（自动消失）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)
        self.hide()

    def show_msg(self, text: str, ms: int = 2600):
        self.setText(text)
        self.setFont(font(12.5, 600))
        fm = self.fontMetrics()
        w = fm.horizontalAdvance(text) + 48
        self.setFixedSize(w, 40)
        parent = self.parentWidget()
        if parent:
            self.move((parent.width() - w) // 2, parent.height() - 68)
        self.setStyleSheet("""
            QLabel { background: rgba(8, 28, 44, 225); color: white; border: 1px solid rgba(255,255,255,0.26);
                     border-radius: 20px; }
        """)
        self.raise_()
        self.show()
        self._timer.start(ms)


class GlassDialogError:
    pass


# ============================================================================= 页面 1：智能读数
class PredictPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.eng: InferenceEngine = win.engine
        self.ds: pd.DataFrame = win.ds
        fm = self.eng.feat_df[self.eng.feature_cols].astype(float)
        self.feat_bounds = (fm.quantile(0.01), fm.quantile(0.99))
        self.current_ci = None
        self.current_ood = None
        self.current_raw = None
        self.current_res = None
        self.current_minfo = None
        self.current_id: str | None = None
        self.current_label: float | None = None
        self.current_qtruth: int | None = None
        self.current_N: float | None = None
        self.ensemble_weights = dict(load_ensemble_weights())
        self._busy = False
        self._worker = None
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self._build()
        self._fill_samples()

    # ---------- UI 构建
    def _build(self):
        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(14)

        left = QVBoxLayout()
        left.setContentsMargins(0, 0, 0, 0)
        left.setSpacing(10)

        # 顶部控制条
        ctl = QHBoxLayout()
        ctl.setContentsMargins(2, 0, 0, 0)
        ctl.setSpacing(8)
        self.chip = Pill("智能读数 · READING", CYAN, dot=True, size=11, height=28, pad_h=13)
        ctl.addWidget(self.chip)
        ctl.addStretch(1)
        self.combo = GlassCombo(width=308)
        self.combo.currentIndexChanged.connect(self._on_sample_changed)
        ctl.addWidget(self.combo)
        ctl.addWidget(label("N", 11.5, INK3, 600))
        self.spin = GlassSpin(width=96)
        self.spin.setToolTip("正压力 N（N）：默认 3.85 N（铁块 5×5×2 cm）；更换配重后按 m·g 修改")
        ctl.addWidget(self.spin)
        self.btn_import = PillButton("导入 CSV", "glass", height=38)
        self.btn_import.clicked.connect(self.win.import_csv)
        ctl.addWidget(self.btn_import)
        left.addLayout(ctl)

        # 大号读数 + 质量结论
        res_row = QHBoxLayout()
        res_row.setContentsMargins(2, 0, 0, 0)
        res_row.setSpacing(14)
        num_col = QVBoxLayout()
        num_col.setContentsMargins(0, 0, 0, 0)
        num_col.setSpacing(0)
        num_col.addWidget(label("预测摩擦系数  μ", 14, INK2, 600, tracking=1.2))
        self.mu_big = label("—", 84, INK, 600, display=True, tracking=-3.2)
        self.mu_big.setMinimumHeight(96)
        num_col.addWidget(self.mu_big)
        res_row.addLayout(num_col)
        side = QVBoxLayout()
        side.setContentsMargins(0, 16, 0, 4)
        side.setSpacing(6)
        vrow = QHBoxLayout()
        vrow.setContentsMargins(0, 0, 0, 0)
        vrow.setSpacing(8)
        self.verdict_pill = Pill("—", GREEN, dot=True, size=12, height=30)
        self.verdict_pill.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        vrow.addWidget(self.verdict_pill)
        self.ood_pill = Pill("分布内", CYAN, dot=False, size=10.8, height=28, pad_h=11)
        self.ood_pill.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.ood_pill.setToolTip("OOD 提示：对比 96 维特征与训练集 P1–P99 范围；上传文件或启发式基线会给出风险提示")
        vrow.addWidget(self.ood_pill)
        vrow.addStretch(1)
        side.addLayout(vrow)
        self.sub_line = label("", 13, INK2, 500)
        side.addWidget(self.sub_line)
        self.ci_line = label("", 11.6, INK3, 500)
        side.addWidget(self.ci_line)
        self.meta_line = label("", 11.2, INK4, 500)
        side.addWidget(self.meta_line)
        side.addStretch(1)
        res_row.addLayout(side, 1)
        left.addLayout(res_row)

        self.blurb = label(
            "从一条多通道 CSV 出发：物理特征集成模型给出可信的摩擦系数读数，质量门评估单次测量可信度，"
            "PGAP-Net 注意力定位稳态区间，Blender Cycles 影片还原金属滑块在冰面上的滑动过程。",
            13.0, INK2, 400, wrap=True)
        self.blurb.setMaximumWidth(760)
        left.addWidget(self.blurb)

        # 分量模型行（类似参考稿的温度行）
        comps = QHBoxLayout()
        comps.setContentsMargins(2, 2, 0, 2)
        comps.setSpacing(30)
        self.c_ph = StatBlock("Physics-Huber", "—", INK, 23)
        self.c_gb = StatBlock("GBR-Huber", "—", INK, 23)
        self.c_rf = StatBlock("RandomForest", "—", INK, 23)
        self.c_pg = StatBlock("PGAP-Net", "—", INK, 23)
        for wdg in (self.c_ph, self.c_gb, self.c_rf, self.c_pg):
            comps.addWidget(wdg)
        comps.addStretch(1)
        left.addLayout(comps)

        # 波形图卡片
        chart_card = GlassCard(radius=24.0, strength=1.0, animate=True)
        cl = QVBoxLayout(chart_card)
        cl.setContentsMargins(20, 16, 20, 14)
        cl.setSpacing(6)
        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(label("力信号与稳态注意力区间", 14.5, INK, 600))
        self.chart_meta = label("", 11.0, INK3, 500)
        head.addWidget(self.chart_meta)
        head.addStretch(1)
        self.btn_export_csv = PillButton("导出运动 CSV", "ghost", height=30, size=11.5)
        self.btn_export_csv.clicked.connect(self.win.export_motion_csv)
        head.addWidget(self.btn_export_csv)
        cl.addLayout(head)
        self.wave = WaveChart()
        cl.addWidget(self.wave, 1)
        left.addWidget(chart_card, 1)

        root.addLayout(left, 1)

        # ---------------- 右栏 ----------------
        rail = QVBoxLayout()
        rail.setContentsMargins(0, 0, 0, 0)
        rail.setSpacing(12)

        # 3D 影片卡片
        vid_card = GlassCard(radius=24.0, strength=1.0, animate=True)
        vl = QVBoxLayout(vid_card)
        vl.setContentsMargins(16, 14, 16, 12)
        vl.setSpacing(8)
        vh = QHBoxLayout()
        vh.setSpacing(8)
        vh.addWidget(label("3D 运动重建", 14.5, INK, 600))
        self.film_chip = Pill("CSV 实时驱动", CYAN, dot=False, size=10.5, height=24, pad_h=10)
        vh.addWidget(self.film_chip)
        vh.addStretch(1)
        vl.addLayout(vh)
        self.motion3d = Motion3DPane()
        self.motion3d.state_changed.connect(self._on_video_state)
        vl.addWidget(self.motion3d, 1)
        ctrl = QHBoxLayout()
        ctrl.setSpacing(10)
        self.btn_play = PillButton("播放", "glass", height=30, size=11.8)
        self.btn_play.setFixedWidth(74)
        self.btn_play.clicked.connect(self._toggle_video)
        ctrl.addWidget(self.btn_play)
        self.slider = GlassSlider()
        self.slider.setRange(0, 1000)
        self.slider.sliderMoved.connect(self._on_slider)
        ctrl.addWidget(self.slider, 1)
        self.time_lab = label("0.0 / 5.0 s", 11.2, INK3, 500)
        self.time_lab.setFixedWidth(86)
        self.time_lab.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        ctrl.addWidget(self.time_lab)
        vl.addLayout(ctrl)
        rail.addWidget(vid_card)

        # 质量门卡片
        q_card = GlassCard(radius=24.0, strength=1.0, warm=False)
        ql = QVBoxLayout(q_card)
        ql.setContentsMargins(18, 14, 18, 12)
        ql.setSpacing(6)
        qh = QHBoxLayout()
        qh.addWidget(label("质量门", 14.0, INK, 600))
        qh.addStretch(1)
        self.q_pill = Pill("—", GREEN, dot=True, size=11, height=26)
        qh.addWidget(self.q_pill)
        ql.addLayout(qh)
        qrow = QHBoxLayout()
        qrow.setSpacing(10)
        self.q_big = label("—", 30, INK, 600, display=True, tracking=-1.0)
        qrow.addWidget(self.q_big)
        qrow.addWidget(label("风险概率", 11.2, INK3, 500), 0, Qt.AlignBottom)
        qrow.addStretch(1)
        ql.addLayout(qrow)
        self.q_bars = HBarWidget()
        self.q_bars.set_items([("RandomForest", 0.0, "0.0%"), ("PGAP-Net 质量头", 0.0, "—")],
                              row_h=27, label_frac=0.42, val_w=64, font_size=11.6)
        self.q_bars.setMaximumHeight(62)
        ql.addWidget(self.q_bars)
        rule_lab = label("阈值：" + VERDICT_RULE_TEXT, 10.0, INK4, 500, wrap=True)
        rule_lab.setToolTip(VERDICT_RULE_SOURCE)
        ql.addWidget(rule_lab)
        rail.addWidget(q_card)

        # 自动诊断卡片
        d_card = GlassCard(radius=24.0, strength=1.0)
        dl = QVBoxLayout(d_card)
        dl.setContentsMargins(18, 14, 18, 12)
        dl.setSpacing(4)
        dh = QHBoxLayout()
        dh.addWidget(label("自动诊断", 14.0, INK, 600))
        self.diag_count = Pill("0 项", None, size=10.5, height=24, pad_h=10)
        dh.addWidget(self.diag_count)
        dh.addStretch(1)
        dl.addLayout(dh)
        self.diag_box = QVBoxLayout()
        self.diag_box.setSpacing(2)
        dl.addLayout(self.diag_box)
        dl.addStretch(1)
        rail.addWidget(d_card, 1)

        rail_w = QWidget()
        rail_w.setLayout(rail)
        rail_w.setFixedWidth(366)
        rail_w.setAttribute(Qt.WA_TranslucentBackground, True)
        root.addWidget(rail_w)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick_time)
        self._timer.setInterval(120)

    def showEvent(self, e):
        super().showEvent(e)
        if self.isVisible():
            self._timer.start(120)
            if hasattr(self, "motion3d"):
                self.motion3d.resume_animation()

    def hideEvent(self, e):
        self._timer.stop()
        if hasattr(self, "motion3d"):
            self.motion3d.pause_animation()
        super().hideEvent(e)

    def pause_animation(self):
        self._timer.stop()
        if hasattr(self, "motion3d"):
            self.motion3d.pause_animation()

    def resume_animation(self):
        if self.isVisible():
            self._timer.start(120)
        if hasattr(self, "motion3d"):
            self.motion3d.resume_animation()

    def _fill_samples(self):
        self.combo.blockSignals(True)
        for i, row in self.ds.iterrows():
            rid = str(row["id"])
            mu = float(row["摩擦系数mu"])
            q = int(row.get("quality_label", 0)) if "quality_label" in row else 0
            if np.isfinite(mu):
                self.combo.addItem(f"样例 {rid} · {row['source_name']} · μ {mu:.4f} · {'可用' if q == 0 else '需复核'}", rid)
            else:
                self.combo.addItem(f"样例 {rid} · {row['source_name']} · μ 无效 · 需复核", rid)
        self.combo.blockSignals(False)
        idx = self.combo.findData(DEFAULT_SAMPLE)
        self.combo.setCurrentIndex(max(0, idx))

    # ---------- 交互
    def _on_video_state(self, playing: bool):
        self.btn_play.setText("暂停" if playing else "播放")

    def _toggle_video(self):
        self.motion3d.toggle()

    def _on_slider(self, v: int):
        self.motion3d.seek(v / 1000.0)
        self._tick_time()

    def _tick_time(self):
        if getattr(self.motion3d, "loaded", False):
            frac = self.motion3d.position_frac()
            if not self.slider.isSliderDown():
                self.slider.blockSignals(True)
                self.slider.setValue(int(frac * 1000))
                self.slider.blockSignals(False)
            dur = self.motion3d.duration
            self.time_lab.setText(f"{frac * dur:.1f} / {dur:.1f} s")

    def _on_sample_changed(self, idx: int):
        if idx < 0:
            return
        rid = self.combo.itemData(idx)
        if rid is None:
            return
        if self._busy:
            # 上一次计算尚未完成：还原选择，避免连续触发造成卡顿
            self.combo.blockSignals(True)
            cur = self.current_id or DEFAULT_SAMPLE
            j = self.combo.findData(cur)
            if j >= 0:
                self.combo.setCurrentIndex(j)
            self.combo.blockSignals(False)
            return
        self.load_sample(str(rid))

    def _set_busy(self, busy: bool, text: str = ""):
        self._busy = busy
        for w in (self.combo, self.spin, self.btn_import):
            w.setEnabled(not busy)
        if busy:
            self.win.set_status("计算中 · 请稍候…")
        elif text:
            self.win.set_status(text)

    def load_sample(self, rid: str):
        if self._busy:
            return
        hit = self.ds.loc[self.ds["id"] == rid]
        if hit.empty:
            return
        row = hit.iloc[0]
        N = float(self.spin.value())
        mu_val = float(row["摩擦系数mu"])
        truth_reason = ""
        if np.isfinite(mu_val):
            truth = {"mu": mu_val, "q": int(row.get("quality_label", 0)),
                     "name": str(row["source_name"]), "family": str(row["实验族"]), "id": rid}
        else:
            truth = None
            truth_reason = (f"v5 标签 μ 无效（非数值），不计算误差（{row['source_name']} · {row['实验族']}）")
        # CSV 读取放到后台线程，避免界面线程阻塞
        self._start_worker(None, rid, float(row["基线F_N"]), N, truth, f"样例 {rid}",
                           raw_loader=lambda: read_sensor_csv(DATA / "raw" / f"{rid}.csv"),
                           truth_reason=truth_reason)

    def predict_uploaded(self, raw: dict, filename: str, N: float) -> bool:
        if self._busy:
            self.win.toast.show_msg("正在计算当前样例，请稍候再导入文件")
            return False
        self._start_worker(raw, None, None, N, None, filename)
        return True

    def _start_worker(self, raw, known_id, known_baseline, N, truth, source_label,
                      raw_loader=None, truth_reason: str = ""):
        self._set_busy(True)
        meta = {"truth": truth, "source_label": source_label, "N": float(N),
                "sample_id": known_id, "truth_reason": truth_reason}
        w = PredictWorker(self.eng, raw, known_id, known_baseline, N,
                          meta=meta, raw_loader=raw_loader, parent=self)
        w.done.connect(self._on_worker_done)
        w.failed.connect(self._on_worker_failed)
        self._worker = w
        w.start()

    def _on_worker_done(self, payload: dict):
        self._worker = None
        self._set_busy(False)
        self.apply_result(payload["res"], payload["raw"], payload["minfo"], payload["N"],
                          truth=payload["truth"], source_label=payload["source_label"],
                          sample_id=payload.get("sample_id"), truth_reason=payload.get("truth_reason", ""))

    def _on_worker_failed(self, msg: str):
        self._worker = None
        self._set_busy(False)
        self.win.set_status("计算失败")
        self.win.toast.show_msg("推理失败：" + msg[:60])

    def apply_result(self, res: dict, raw: dict, minfo: dict, N_val: float, truth: dict | None = None,
                     source_label: str = "", sample_id: str | None = None, truth_reason: str = ""):
        self.current_res = res
        self.current_raw = raw
        self.current_minfo = minfo
        self.current_N = float(N_val)
        truthful = truth if truth and truth.get("mu") is not None and np.isfinite(float(truth["mu"])) else None
        self.current_label = float(truthful["mu"]) if truthful else None
        self.current_qtruth = truthful.get("q") if truthful else None
        self.current_id = (truthful["id"] if truthful else (truth.get("id") if truth else sample_id))
        self.current_source = source_label
        mu = float(res["pred_ensemble"])
        self.mu_big.setText(f"{mu:.4f}")
        qprob = float(res["quality_prob"])
        verdict, vkey = verdict_of(qprob)
        qcol = LEVEL_COLORS[vkey]
        self.verdict_pill.setText(verdict)
        self.verdict_pill.set_color(qcol)
        self.verdict_pill._recalc()
        self.verdict_pill.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.q_pill.setText(verdict)
        self.q_pill.set_color(qcol)
        self.q_pill._recalc()
        if truthful:
            err = mu - truthful["mu"]
            self.sub_line.setText(f"标签 μ = {truthful['mu']:.4f}  ｜  误差 {err:+.4f}  ｜  {truthful['name']}（{truthful['family']}）")
            qtxt = "可用" if truthful["q"] == 0 else "需复核"
            self.meta_line.setText(f"v5 标签质量：{qtxt}  ｜  基线 {res['baseline']:.4f} N  ｜  dt {res['dt']:.2f} s  ｜  {res['n_points']} 点 / {res['duration']:.1f} s")
        elif truth_reason:
            self.sub_line.setText(truth_reason)
            self.meta_line.setText(f"基线 {res['baseline']:.4f} N  ｜  dt {res['dt']:.2f} s  ｜  {res['n_points']} 点 / {res['duration']:.1f} s")
        else:
            self.sub_line.setText(f"上传文件：{source_label}  ｜  正压力 {N_val:.2f} N  ｜  基线估计 {res['baseline']:.4f} N")
            self.meta_line.setText(f"上传文件不在训练集中：基线由启发式估计，结果仅供演示  ｜  dt {res['dt']:.2f} s  ｜  {res['duration']:.1f} s")
        # 不确定性与分布外提示（单一规则来源：core.rules）
        ui = uncertainty_interval(res, qprob)
        self.current_ci = ui
        cov = ui.get("coverage_measured")
        cov_txt = f"  ｜  覆盖率实测 {cov * 100:.1f}%（名义 90%）" if cov is not None else ""
        self.ci_line.setText(f"近似 90% 区间 [{ui['lo']:.4f}, {ui['hi']:.4f}]  ｜  分量分歧 σ={ui['component_std']:.4f}{cov_txt}")
        self.ci_line.setToolTip(ui["note"])
        known_id = self.current_id
        ood = ood_check(res, known_id=known_id, feature_bounds=self.feat_bounds,
                        baseline_estimated=(known_id is None))
        self.current_ood = ood
        ood_col = GREEN if ood["level"] == "in" else (AMBER if ood["level"] == "warn" else ROSE)
        self.ood_pill.setText(ood["label"])
        self.ood_pill.set_color(ood_col)
        self.ood_pill._recalc()
        self.ood_pill.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.ood_pill.setToolTip(ood["text"])
        # 分量
        self.c_ph.set_value(f"{res['pred_huber']:.4f}")
        self.c_gb.set_value(f"{res['pred_gbr']:.4f}")
        self.c_rf.set_value(f"{res['pred_rf']:.4f}")
        self.c_pg.set_value("—" if res.get("pred_pgap") is None or not np.isfinite(res.get("pred_pgap", np.nan)) else f"{res['pred_pgap']:.4f}")
        # 波形图
        alpha = res.get("alpha")
        self.wave.set_data(res["force_phys"], alpha if alpha is not None else None, float(res["duration"]))
        npts = len(res["force_phys"])
        self.chart_meta.setText(f"重采样 8×{npts}  ｜  时长 {res['duration']:.1f} s  ｜  峰值归一化力 {minfo['peak_force']:.3f}")
        # 质量门
        self.q_big.setText(f"{qprob * 100:.1f}%")
        rf_pct = float(res["quality_prob_rf"]) * 100
        pg_raw = res.get("quality_prob_pgap")
        if pg_raw is not None and np.isfinite(pg_raw):
            pg_item = ("PGAP-Net 质量头", float(pg_raw) * 100, f"{float(pg_raw) * 100:.1f}%")
        else:
            pg_item = ("PGAP-Net 质量头", 0.0, "—")
        self.q_bars.set_items([("RandomForest", rf_pct, f"{rf_pct:.1f}%"), pg_item],
                              row_h=27, label_frac=0.42, val_w=64, font_size=11.6)
        # 诊断
        while self.diag_box.count():
            it = self.diag_box.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        items = build_diagnostics(res, raw, qprob)
        show = items[:3] if len(items) > 3 else items
        for it in show:
            self.diag_box.addWidget(DiagItemWidget(it["sev"], it["title"], it["text"]))
        if len(items) > len(show):
            self.diag_box.addWidget(label(f"另有 {len(items) - len(show)} 项提示，详见导出 JSON 报告。", 11.0, INK4, 500))
        nwarn = sum(1 for it in items if it["sev"] != "ok")
        self.diag_count.setText("正常" if nwarn == 0 else f"{nwarn} 项提示")
        # 3D 运动重建随当前 CSV 的运动学实时更新（复用 Worker 已重建的数组，界面线程不重算）
        sid_label = ("样例 " + str(known_id)) if known_id else source_label[:20]
        self.motion3d.set_data(raw, res["baseline"], float(N_val), res.get("alpha"), sample_label=sid_label,
                               motion=minfo.get("_motion"))
        self.film_chip.setText("CSV 实时驱动 · " + sid_label)
        self.film_chip._recalc()
        self._tick_time()
        self.win.set_status(f"模型就绪 · {source_label}")

    def snapshot_payload(self) -> dict | None:
        if self.current_res is None:
            return None
        res = self.current_res
        qprob = float(res["quality_prob"])
        verdict, _ = verdict_of(qprob)
        weights = res.get("ensemble_weights") or self.ensemble_weights
        return {
            "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "source": self.current_source,
            "sample_id": self.current_id,
            "normal_force_N": float(self.current_N if self.current_N is not None else self.spin.value()),
            "prediction": {
                "mu_ensemble": float(res["pred_ensemble"]),
                "physics_huber": float(res["pred_huber"]),
                "gbr_huber": float(res["pred_gbr"]),
                "random_forest": float(res["pred_rf"]),
                "pgap_net": None if res.get("pred_pgap") is None or not np.isfinite(res.get("pred_pgap", np.nan)) else float(res["pred_pgap"]),
                "weights": _weights_text(weights),
            },
            "quality": {
                "risk_probability": qprob,
                "risk_rf": float(res["quality_prob_rf"]),
                "risk_pgap": None if not np.isfinite(res.get("quality_prob_pgap", np.nan)) else float(res["quality_prob_pgap"]),
                "verdict": verdict,
                "diagnostics": build_diagnostics(res, self.current_raw, qprob),
            },
            "uncertainty": self.current_ci,
            "ood": self.current_ood,
            "thresholds": {"low": RISK_LOW, "high": RISK_HIGH, "rule": VERDICT_RULE_TEXT, "source": VERDICT_RULE_SOURCE},
            "signal": {"baseline_N": float(res["baseline"]), "dt_s": float(res["dt"]), "duration_s": float(res["duration"]),
                       "n_points": int(res["n_points"]), "resampled_points": int(len(res["force_phys"]))},
            "label": None if self.current_label is None else {"mu": self.current_label, "quality_label": self.current_qtruth},
            "motion_summary": {k: float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v
                               for k, v in self.current_minfo.items() if k not in ("motion", "_motion") and not str(k).startswith("_")},
            "note": "μ 为基于多通道力传感时序的智能读数；3D 影片为名义位移重建演示，不是真实位移计量。",
        }


# ============================================================================= 页面 2：批量分析
class BatchPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.eng: InferenceEngine = win.engine
        self.ds: pd.DataFrame = win.ds
        self.results: list[dict] = []
        self._busy = False
        self._worker = None
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self._build()

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)
        head = QHBoxLayout()
        head.setSpacing(12)
        left = QVBoxLayout()
        left.setSpacing(4)
        left.addWidget(Pill("批量分析 · BATCH", CYAN, dot=True, size=11, height=26, pad_h=12))
        left.addWidget(label("批量读数与质量筛查", 27, INK, 600, display=True, tracking=-0.8))
        left.addWidget(label("一次分析多个 CSV：汇总预测 μ、分量模型、质量风险与判定，并导出结构化 CSV。", 12.5, INK2, 500))
        head.addLayout(left, 1)
        btns = QHBoxLayout()
        btns.setSpacing(8)
        self.btn_pick = PillButton("选择多个 CSV", "primary", height=40)
        self.btn_pick.clicked.connect(self.pick_files)
        self.btn_builtin = PillButton(f"分析内置样例 ×{BUILTIN_BATCH_COUNT}", "glass", height=40)
        self.btn_builtin.clicked.connect(self.run_builtin)
        self.btn_export = PillButton("导出汇总 CSV", "glass", height=40)
        self.btn_export.clicked.connect(self.export_csv)
        btns.addWidget(self.btn_pick); btns.addWidget(self.btn_builtin); btns.addWidget(self.btn_export)
        head.addLayout(btns)
        root.addLayout(head)

        kpis = QHBoxLayout()
        kpis.setSpacing(12)
        self.k_files = KpiCard("已分析文件", "0", "等待选择 CSV 或运行内置样例", INK)
        self.k_mu = KpiCard("平均预测 μ", "—", "全部分析结果", CYAN)
        self.k_review = KpiCard("需复核占比", "—", f"风险概率 ≥ {RISK_LOW * 100:.0f}%", AMBER)
        self.k_ms = KpiCard("平均推理耗时", "—", "单文件端到端（含特征与 3D 参数）", INK)
        for k in (self.k_files, self.k_mu, self.k_review, self.k_ms):
            kpis.addWidget(k, 1)
        root.addLayout(kpis)

        card = GlassCard(radius=24.0, strength=1.0)
        cl = QVBoxLayout(card)
        cl.setContentsMargins(18, 14, 18, 14)
        cl.setSpacing(8)
        cl.addWidget(label("汇总表（双击已知样例可在“智能读数”中查看详情）", 12.5, INK2, 600))
        self.table = QTableWidget(0, 9)
        cols = ["来源", "预测 μ", "质量风险", "判定", "Huber", "GBR", "RF", "PGAP", "说明"]
        self.table.setHorizontalHeaderLabels(cols)
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setFocusPolicy(Qt.NoFocus)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.Fixed)
        widths = [200, 88, 88, 98, 78, 78, 78, 78]
        for i, w in enumerate(widths):
            self.table.setColumnWidth(i, w)
        hh.setSectionResizeMode(8, QHeaderView.Stretch)
        self.table.verticalHeader().setDefaultSectionSize(44)
        pal = self.table.palette()
        pal.setColor(QPalette.Base, QColor(0, 0, 0, 0))
        pal.setColor(QPalette.Window, QColor(0, 0, 0, 0))
        self.table.setPalette(pal)
        self.table.viewport().setAutoFillBackground(False)
        self.table.setAttribute(Qt.WA_TranslucentBackground, True)
        hh.setStyleSheet("""
            QHeaderView { background-color: transparent; border: none; }
            QHeaderView::section { background-color: rgba(255,255,255,0.085); color: rgba(255,255,255,0.86);
                                   border: none; border-bottom: 1px solid rgba(255,255,255,0.16);
                                   padding: 8px 6px; font-weight: 600; font-size: 11.5px; }
        """)
        self.table.setStyleSheet("""
            QTableWidget { background-color: transparent; border: none; color: white; gridline-color: transparent; outline: 0; }
            QTableWidget::item { border-bottom: 1px solid rgba(255,255,255,0.08); padding: 4px 8px; color: rgba(255,255,255,0.92); }
            QTableWidget::item:selected { background-color: rgba(103,232,249,0.16); color: white; }
            QScrollBar:vertical { background: transparent; width: 8px; margin: 2px; }
            QScrollBar::handle:vertical { background: rgba(255,255,255,0.22); border-radius: 4px; min-height: 28px; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
            QTableCornerButton::section { background-color: transparent; border: none; }
        """)
        self.table.cellDoubleClicked.connect(self._open_row)
        cl.addWidget(self.table, 1)
        self.empty_hint = label(f"尚未分析文件。点击右上角“分析内置样例 ×{BUILTIN_BATCH_COUNT}”即可体验批量读数、质量判定与导出；"
                                "也可以选择自己导出的力传感器 CSV（支持 GBK / UTF-8，按表头关键词识别列）。",
                                12.0, INK3, 500, wrap=True)
        cl.addWidget(self.empty_hint)
        root.addWidget(card, 1)

    def _set_busy(self, busy: bool):
        self._busy = busy
        for b in (self.btn_pick, self.btn_builtin, self.btn_export):
            b.setEnabled(not busy)

    def pick_files(self):
        if self._busy:
            return
        files, _ = QFileDialog.getOpenFileNames(self, "选择力传感器 CSV（可多选）", str(Path.home()), "CSV 文件 (*.csv)")
        if not files:
            return
        if len(files) > BATCH_MAX_FILES:
            self.win.toast.show_msg(f"单次最多分析 {BATCH_MAX_FILES} 个文件，已截取前 {BATCH_MAX_FILES} 个")
        items = [{"kind": "file", "path": str(f), "name": Path(f).name} for f in files[:BATCH_MAX_FILES]]
        self._start_items(items)

    def run_builtin(self):
        if self._busy:
            return
        ids = sorted(self.ds["id"].astype(str).tolist())
        n = len(ids)
        picks = [ids[int(round(k * (n - 1) / max(BUILTIN_BATCH_COUNT - 1, 1)))]
                 for k in range(BUILTIN_BATCH_COUNT)]
        picks[0] = "000"
        self._start_items([{"kind": "builtin", "id": rid} for rid in picks])

    def _start_items(self, items):
        self._set_busy(True)
        N = float(self.win.predict_page.spin.value())
        self.win.toast.show_msg(f"正在分析 {len(items)} 个文件（后台线程，界面不阻塞）…")
        w = BatchWorker(self.eng, items, N, parent=self)
        w.progress.connect(lambda i, n, name: self.win.toast.show_msg(f"正在分析 {i}/{n}：{str(name)[:26]}"))
        w.done.connect(self._on_batch_done)
        w.failed.connect(self._on_batch_failed)
        self._worker = w
        w.start()

    def _on_batch_done(self, out: list):
        self._worker = None
        self._set_busy(False)
        self.results = out
        self._refresh()

    def _on_batch_failed(self, msg: str):
        self._worker = None
        self._set_busy(False)
        self.win.toast.show_msg("批量分析失败：" + msg[:60])

    def _refresh(self):
        rows = self.results
        n = len(rows)
        ok = [r for r in rows if r.get("res") is not None]
        self.k_files.set_value(f"{n}")
        self.k_files.sub.setText("含读取失败项" if any(r.get("err") for r in rows) else "已全部完成分析")
        if ok:
            mus = [float(r["res"]["pred_ensemble"]) for r in ok]
            self.k_mu.set_value(f"{np.mean(mus):.4f}")
            self.k_mu.sub.setText(f"中位 {np.median(mus):.4f} ｜ 范围 {min(mus):.4f}–{max(mus):.4f}")
            share = sum(1 for r in ok if r["q"] >= RISK_LOW) / len(ok) * 100
            self.k_review.set_value(f"{share:.0f}%")
            self.k_review.sub.setText(f"{sum(1 for r in ok if r['q'] >= RISK_LOW)} / {len(ok)} 条提示复核或高风险")
            ms = [r["ms"] for r in ok if r.get("ms")]
            self.k_ms.set_value(f"{np.mean(ms):.0f} ms" if ms else "—")
        else:
            self.k_mu.set_value("—"); self.k_review.set_value("—"); self.k_ms.set_value("—")
        self.table.setRowCount(0)
        for r in rows:
            i = self.table.rowCount()
            self.table.insertRow(i)
            if r.get("err"):
                vals = [r["source"], "—", "—", "读取失败", "—", "—", "—", "—", r["err"]]
                colors = [None] * 8 + [ROSE]
            else:
                res = r["res"]
                pg = res.get("pred_pgap")
                pg_txt = "—" if pg is None or not np.isfinite(pg) else f"{pg:.4f}"
                vals = [r["source"], f"{res['pred_ensemble']:.4f}", f"{r['q'] * 100:.1f}%", r["verdict"],
                        f"{res['pred_huber']:.4f}", f"{res['pred_gbr']:.4f}", f"{res['pred_rf']:.4f}", pg_txt, r["note"]]
                rcol = LEVEL_COLORS.get(r.get("vkey", "ok"), GREEN)
                colors = [None, CYAN, rcol, rcol, None, None, None, None, None]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setTextAlignment(Qt.AlignCenter if 1 <= j <= 7 else (Qt.AlignVCenter | Qt.AlignLeft))
                it.setFont(font(11.6 if j == 8 else 12.0, 600 if j in (1, 3) else 500))
                if colors[j] is not None:
                    c = colors[j]
                    it.setForeground(QBrush(QColor(c.red(), c.green(), c.blue(), 245)))
                else:
                    it.setForeground(QBrush(QColor(255, 255, 255, 225)))
                self.table.setItem(i, j, it)
        self.empty_hint.setVisible(n == 0)
        if n:
            self.win.toast.show_msg(f"分析完成：{n} 个文件")

    def _open_row(self, row: int, col: int):
        if row < 0 or row >= len(self.results):
            return
        rid = self.results[row].get("id")
        if rid:
            self.win.show_page(0)
            idx = self.win.predict_page.combo.findData(rid)
            if idx >= 0:
                self.win.predict_page.combo.setCurrentIndex(idx)

    def export_csv(self):
        if not self.results:
            self.win.toast.show_msg("暂无可导出的批量结果")
            return
        path, _ = QFileDialog.getSaveFileName(self, "导出批量汇总 CSV", str(Path.home() / "frictionlab_batch.csv"), "CSV (*.csv)")
        if not path:
            return
        recs = []
        for r in self.results:
            rec = {"来源": r["source"], "样例ID": r.get("id") or "", "状态": "读取失败" if r.get("err") else "完成"}
            if r.get("err"):
                rec["说明"] = r["err"]
            else:
                res = r["res"]
                rec.update({"预测μ": round(float(res["pred_ensemble"]), 5),
                            "Huber": round(float(res["pred_huber"]), 5), "GBR": round(float(res["pred_gbr"]), 5),
                            "RF": round(float(res["pred_rf"]), 5),
                            "PGAP": None if res.get("pred_pgap") is None or not np.isfinite(res["pred_pgap"]) else round(float(res["pred_pgap"]), 5),
                            "质量风险": round(float(r["q"]), 4), "判定": r["verdict"],
                            "耗时_ms": round(float(r["ms"]), 1), "说明": r["note"]})
            recs.append(rec)
        pd.DataFrame(recs).to_csv(path, index=False, encoding="utf-8-sig")
        self.win.toast.show_msg(f"已导出汇总 CSV：{Path(path).name}")


# ============================================================================= 页面 3：数据总览
class OverviewPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.ds: pd.DataFrame = win.ds
        self.M = getattr(win, "metrics", None) or load_metrics_view()
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self._build()

    def _build(self):
        ds = self.ds
        M = self.M
        D = M.get("data", {}) if isinstance(M, dict) else {}
        LA = M.get("label_audit", {}) if isinstance(M, dict) else {}
        ATT = M.get("attention", {}) if isinstance(M, dict) else {}
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)
        head = QVBoxLayout()
        head.setSpacing(4)
        head.addWidget(Pill("数据总览 · DATASET", CYAN, dot=True, size=11, height=26, pad_h=12))

        mus = ds["摩擦系数mu"].astype(float)
        mus_valid = mus[np.isfinite(mus)]
        qlab = ds["quality_label"].astype(int) if "quality_label" in ds.columns else pd.Series(np.zeros(len(ds)), dtype=int)
        n_total = len(ds)
        n_review_ds = int(qlab.sum())
        n_fam_ds = ds["实验族"].nunique()

        raw_n = D.get("raw_files")
        unique_n = D.get("unique_waveforms")
        mu_valid_n = D.get("mu_valid")
        features_n = D.get("features")
        ok_n = D.get("quality_ok")
        review_n = D.get("quality_review")
        ok_i = int(ok_n) if ok_n is not None else (n_total - n_review_ds)
        review_i = int(review_n) if review_n is not None else n_review_ds
        total_i = max(ok_i + review_i, 1)
        ratio = D.get("review_ratio") if D.get("review_ratio") is not None else review_i / total_i
        raw_txt = f"{int(raw_n)}" if raw_n is not None else "—"
        unique_txt = f"{int(unique_n)}" if unique_n is not None else f"{n_total}"
        mu_valid_txt = f"{int(mu_valid_n)}" if mu_valid_n is not None else f"{len(mus_valid)}"
        features_txt = f"{int(features_n)}" if features_n is not None else "—"
        n_fam = int(D.get("families")) if D.get("families") is not None else n_fam_ds

        head.addWidget(label(f"{unique_txt} 条独立波形与质量画像", 27, INK, 600, display=True, tracking=-0.8))
        head.addWidget(label(f"{raw_txt} 个原始 CSV 经 SHA256 内容去重与 v5 规则核心重算，形成 {unique_txt} 条独立波形、"
                             f"{features_txt} 维特征与 {ok_i} / {review_i} 的质量弱监督标签。", 12.5, INK2, 500))
        root.addLayout(head)

        kpis = QHBoxLayout()
        kpis.setSpacing(12)
        k1 = KpiCard("独立波形", unique_txt, f"{raw_txt} CSV → SHA256 内容去重", INK)
        mu_mean = D.get("mu", {}).get("mean")
        mu_med = D.get("mu", {}).get("median")
        mu_min = D.get("mu", {}).get("min")
        mu_max = D.get("mu", {}).get("max")
        if mu_mean is not None:
            k2 = KpiCard("μ 均值 / 中位", f"{mu_mean:.4f}",
                         f"中位 {metric_fmt(mu_med, 4)} ｜ 范围 {metric_fmt(mu_min, 3)}–{metric_fmt(mu_max, 3)}", CYAN)
        else:
            k2 = KpiCard("μ 均值 / 中位", f"{mus_valid.mean():.4f}",
                         f"中位 {mus_valid.median():.4f} ｜ 范围 {mus_valid.min():.3f}–{mus_valid.max():.3f}", CYAN)
        k3 = KpiCard("需复核样本", f"{review_i}", f"占比 {ratio * 100:.1f}% ｜ 可用 {ok_i}", AMBER)
        k4 = KpiCard("实验族", f"{n_fam}", "粗糙度 / 温度 / 压强 / 速度 / 组合工况", INK)
        for k in (k1, k2, k3, k4):
            kpis.addWidget(k, 1)
        root.addLayout(kpis)

        grid = QHBoxLayout()
        grid.setSpacing(12)
        colL = QVBoxLayout()
        colL.setSpacing(12)
        hist_card = GlassCard(radius=24.0, animate=True)
        hl = QVBoxLayout(hist_card)
        hl.setContentsMargins(20, 14, 20, 12)
        hl.setSpacing(4)
        hh = QHBoxLayout()
        hh.addWidget(label(f"μ 分布（有效 {mu_valid_txt} 条）", 14.0, INK, 600))
        hh.addStretch(1)
        hh.addWidget(label(f"f_act_q25 与 μ 的 Spearman ρ = {metric_fmt(ATT.get('spearman_act_q25_mu'), 3)}", 11.0, INK3, 500))
        hl.addLayout(hh)
        hist = HistogramWidget()
        hist.set_values(mus_valid.values)
        hist.setMinimumHeight(150)
        hl.addWidget(hist, 1)
        colL.addWidget(hist_card, 1)

        fam_card = GlassCard(radius=24.0)
        fl = QVBoxLayout(fam_card)
        fl.setContentsMargins(20, 14, 20, 12)
        fl.setSpacing(4)
        fl.addWidget(label("实验族样本数", 14.0, INK, 600))
        fam = ds["实验族"].value_counts()
        pairs = [(str(k), float(v), f"{int(v)} 条") for k, v in fam.items()]
        vmax = max([p[1] for p in pairs] + [1.0])
        half = (len(pairs) + 1) // 2
        fam_row = QHBoxLayout()
        fam_row.setSpacing(12)
        for part in (pairs[:half], pairs[half:]):
            hb = HBarWidget()
            hb.set_items(part, highlight=None, row_h=24, color=CYAN, vmax=vmax, label_frac=0.46,
                         val_w=52, font_size=11.4)
            hb.setMinimumHeight(len(part) * 24 + 6)
            fam_row.addWidget(hb, 1)
        fl.addLayout(fam_row, 1)
        colL.addWidget(fam_card, 1)
        grid.addLayout(colL, 1)

        colR = QVBoxLayout()
        colR.setSpacing(12)
        donut_card = GlassCard(radius=24.0, animate=True)
        dl = QVBoxLayout(donut_card)
        dl.setContentsMargins(20, 14, 20, 12)
        dl.setSpacing(2)
        dl.addWidget(label("质量标签构成", 14.0, INK, 600))
        donut = DonutChart()
        donut.setMinimumHeight(176)
        donut.set_values([ok_i, review_i], ["质量可用", "需复核"], [QColor(125, 231, 250), QColor(251, 191, 36)],
                         f"{ratio * 100:.1f}%", "需复核占比")
        dl.addWidget(donut, 1)
        colR.addWidget(donut_card, 1)

        audit_card = GlassCard(radius=24.0)
        al = QVBoxLayout(audit_card)
        al.setContentsMargins(20, 14, 20, 14)
        al.setSpacing(6)
        al.addWidget(label("数据与标签审计", 14.0, INK, 600))
        exact_dup = D.get("exact_duplicate_rows")
        exact_dup_txt = f"{int(exact_dup)}" if exact_dup is not None else "—"
        points = [
            ("去重", f"{raw_txt} CSV → {unique_txt} 条独立波形；含 {exact_dup_txt} 条完全重复副本，按内容哈希而非文件名去重。"),
            ("标签口径", f"v2 与 APP 重合 {metric_fmt(LA.get('overlap'), 0)} 条：r = {metric_fmt(LA.get('pearson_r'), 3)}、"
                         f"MAE = {metric_fmt(LA.get('mae'), 3)}，同一记录可能读出不同 μ；统一采用 v5 核心重算。"),
            ("质量弱监督", f"缺陷/不稳定指标 + 稳态 CV、尖峰与样本数规则 → {ok_i} 可用 / {review_i} 需复核（{ratio * 100:.1f}%）。"),
            ("特征与重采样", f"整条记录时间归一化重采样 8×{WIN_LEN}；{features_txt} 维特征 = 力 58 + 惯性 25 + 上下文 13。"),
        ]
        for tag, txt in points:
            row = QVBoxLayout()
            row.setSpacing(1)
            t = label(tag, 11.8, CYAN, 600)
            x = label(txt, 11.5, INK2, 400, wrap=True)
            row.addWidget(t); row.addWidget(x)
            al.addLayout(row)
        al.addStretch(1)
        colR.addWidget(audit_card, 1)
        grid.addLayout(colR, 1)
        root.addLayout(grid, 1)


# ============================================================================= 页面 4：模型与说明
class ModelPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.M = getattr(win, "metrics", None) or load_metrics_view()
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self._build()

    def _build(self):
        M = self.M
        E1 = M.get("e1", {}) if isinstance(M, dict) else {}
        E2 = M.get("e2", {}) if isinstance(M, dict) else {}
        E3 = M.get("e3", {}) if isinstance(M, dict) else {}
        E5 = M.get("e5", {}) if isinstance(M, dict) else {}
        EQ = M.get("error_by_quality", []) if isinstance(M, dict) else []

        def _num(v):
            return float(v) if isinstance(v, (int, float)) and np.isfinite(v) else 0.0

        def _bar_item(text, row):
            v = row.get("mae") if isinstance(row, dict) else None
            return (text, _num(v), metric_fmt(v, 4))

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)
        head = QVBoxLayout()
        head.setSpacing(4)
        head.addWidget(Pill("模型与说明 · ABOUT", CYAN, dot=True, size=11, height=26, pad_h=12))
        head.addWidget(label("输出由什么产生，边界在哪里", 27, INK, 600, display=True, tracking=-0.8))
        head.addWidget(label("四类界面输出分别来自物理特征集成、PGAP-Net 与传统信号规则；结果可追溯、可复现，3D 影片明确标注为名义位移重建。", 12.5, INK2, 500))
        root.addLayout(head)

        row1 = QHBoxLayout()
        row1.setSpacing(12)
        m_card = GlassCard(radius=24.0, animate=True)
        ml = QVBoxLayout(m_card)
        ml.setContentsMargins(20, 14, 20, 14)
        ml.setSpacing(6)
        mh = QHBoxLayout()
        mh.addWidget(label("主任务结果 E1 · MAE（越低越好）", 14.0, INK, 600))
        mh.addStretch(1)
        mh.addWidget(label("5 折分组 CV × 3 种子", 11.0, INK3, 500))
        ml.addLayout(mh)
        w = load_ensemble_weights()
        e1_best = {"mae": E1.get("best_mae")}
        physics = E1.get("physics_huber") or {}
        gbr = E1.get("gbr_huber") or {}
        pgap_row = E1.get("pgap_net") or {}
        if not pgap_row:
            pgap_row = next((x for x in E1.get("deep_models", []) if "pgap" in str(x.get("model", "")).lower()), {})
        deep_best = E1.get("deep_best") or {}
        b0_row = {"mae": (E1.get("b0_simple") or {}).get("mae")}
        bar_items = [
            _bar_item(f"集成（{float(w['physics_huber']):g} PH + {float(w['gbr_huber']):g} GBR）", e1_best),
            _bar_item("Physics-Huber（4 参数）", physics),
            _bar_item("GBR-Huber", gbr),
            _bar_item("PGAP-Net（弱监督注意力）", pgap_row),
            _bar_item(f"{deep_best.get('model') or '深度模型'}（深度最优）", deep_best),
            _bar_item("B0-simple 全段均值基线", b0_row),
        ]
        mb = HBarWidget()
        mb.set_items(bar_items, highlight=0, row_h=31, color=CYAN)
        ml.addWidget(mb, 1)
        row1.addWidget(m_card, 1)

        src_card = GlassCard(radius=24.0)
        sl = QVBoxLayout(src_card)
        sl.setContentsMargins(20, 14, 20, 14)
        sl.setSpacing(8)
        sl.addWidget(label("四类输出的来源", 14.0, INK, 600))
        rows = [
            ("μ 读数", f"Physics-Huber + GBR-Huber 集成；{len(COMPONENT_MODELS)} 个分量模型对照，"
                       f"主读数 MAE {metric_fmt(E1.get('best_mae'), 4)}", CYAN),
            ("质量风险", "RandomForest 质量分类 + PGAP-Net 质量头；给出可用 / 建议复核 / 高风险", GREEN),
            ("稳态定位", "PGAP-Net 弱监督注意力选择稳态区间，μ = Σα·(F−b)/N 无自由回归参数", AMBER),
            ("3D 与诊断", "实时 3D 视口按当前 CSV 的力/惯性名义位移驱动（30 fps 软件投影）；诊断来自可解释规则引擎", QColor(196, 181, 253)),
        ]
        for title, desc, col in rows:
            r = QVBoxLayout()
            r.setSpacing(2)
            trow = QHBoxLayout()
            trow.setSpacing(8)
            chip = QLabel("")
            chip.setFixedSize(8, 8)
            chip.setStyleSheet(f"background: rgba({col.red()},{col.green()},{col.blue()},235); border-radius: 4px;")
            trow.addWidget(chip)
            trow.addWidget(label(title, 12.6, INK, 600))
            trow.addStretch(1)
            r.addLayout(trow)
            r.addWidget(label(desc, 11.4, INK2, 400, wrap=True))
            sl.addLayout(r)
        sl.addStretch(1)
        row1.addWidget(src_card, 1)
        root.addLayout(row1, 1)

        row2 = QHBoxLayout()
        row2.setSpacing(12)
        ev_card = GlassCard(radius=24.0)
        el = QVBoxLayout(ev_card)
        el.setContentsMargins(20, 14, 20, 14)
        el.setSpacing(6)
        el.addWidget(label("评测协议与关键证据", 14.0, INK, 600))
        eq0 = next((x for x in EQ if int(x.get("quality_label") or 0) == 0), {})
        eq1 = next((x for x in EQ if int(x.get("quality_label") or 0) == 1), {})
        e3u, e3l, e3o = E3.get("uniform") or {}, E3.get("learned") or {}, E3.get("oracle") or {}
        e2f, e2a = E2.get("force_only") or {}, E2.get("all") or {}
        best_f1 = E5.get("best_f1") or {}
        best_auc = E5.get("best_auc") or {}
        runner = E5.get("best_auc_runner_up") or {}
        f1_model = best_f1.get("model") or "—"
        auc_model = best_auc.get("model") or "—"
        runner_model = runner.get("model") or "—"
        ev = [
            f"· 分组交叉验证：按“实验族 × 工况码”分组，5 折 × 3 种子；集成 MAE = "
            f"{metric_fmt(E1.get('best_mae'), 4)} ± {metric_fmt(E1.get('best_mae_std'), 4)}、"
            f"R² = {metric_fmt(E1.get('best_r2'), 3)} ± {metric_fmt(E1.get('best_r2_std'), 3)}。",
            f"· 质量门筛选后：可用子集（{metric_fmt(eq0.get('n'), 0)} 条）MAE {metric_fmt(eq0.get('mae'), 4)} / "
            f"R² {metric_fmt(eq0.get('r2'), 3)}；需复核子集（{metric_fmt(eq1.get('n'), 0)} 条）R² {metric_fmt(eq1.get('r2'), 3)}。",
            f"· E3 注意力消融：均匀 / 学习 / Oracle 稳态窗 R² = {metric_fmt(e3u.get('r2'), 3)} / "
            f"{metric_fmt(e3l.get('r2'), 3)} / {metric_fmt(e3o.get('r2'), 3)}，稳态定位是精度上限的关键。",
            f"· E2 输入消融：仅 {metric_fmt(e2f.get('n_features'), 0)} 维力形态特征（{metric_fmt(e2f.get('mae'), 4)}）"
            f"优于 {metric_fmt(e2a.get('n_features'), 0)} 维全特征（{metric_fmt(e2a.get('mae'), 4)}），小样本下物理先验更有效。",
            f"· E5 质量分类：{f1_model} 正类 F1 最高 {metric_fmt(best_f1.get('value'), 3)}；"
            f"{auc_model} / {runner_model} ROC-AUC 最高 {metric_fmt(best_auc.get('value'), 3)} / "
            f"{metric_fmt(runner.get('value'), 3)}。",
        ]
        for t in ev:
            el.addWidget(label(t, 11.6, INK2, 400, wrap=True))
        el.addStretch(1)
        row2.addWidget(ev_card, 1)

        about_card = GlassCard(radius=24.0)
        abl = QVBoxLayout(about_card)
        abl.setContentsMargins(20, 14, 20, 14)
        abl.setSpacing(6)
        abl.addWidget(label("3D 重建与素材来源", 14.0, INK, 600))
        notes = [
            ("3D 重建", "桌面 3D 视口随当前样例 / 上传 CSV 实时重建滑块位姿、轨迹与推力箭头（30 fps · 名义位移演示，非真实计量）。"),
            ("Blender 参考片", "Blender 5.3 Cycles OptiX 渲染 150 帧 720p 概念片（样例 020），可点击下方按钮播放。"),
            ("CC0 素材", "HDRI：Poly Haven「studio_kontrast_04」；PBR 贴图：ambientCG「Ice003」「Metal011」。"),
            ("界面与字体", "PyQt5 自绘液态玻璃组件；Inter / Inter Tight（SIL OFL）与 3D 玻璃图标；背景为 Blender 渲染帧虚化图。"),
            ("开源仓库", "github.com/Tangseng525/frictionlab-ai（代码、数据、模型与素材说明随仓库分发）。"),
        ]
        for tag, txt in notes:
            trow = QHBoxLayout()
            trow.setSpacing(10)
            tg = label(tag, 11.4, CYAN, 600)
            tg.setFixedWidth(74)
            trow.addWidget(tg, 0, Qt.AlignTop)
            tx = label(txt, 11.4, INK2, 400, wrap=True)
            trow.addWidget(tx, 1)
            abl.addLayout(trow)
        film_btn = PillButton("播放 Blender 参考影片（样例 020）", "ghost", height=30, size=11.2)
        film_btn.clicked.connect(self._open_film)
        abl.addWidget(film_btn, 0, Qt.AlignLeft)
        abl.addStretch(1)
        row2.addWidget(about_card, 1)
        root.addLayout(row2, 1)

        foot = label("FrictionLab AI Desktop v" + APP_VERSION + " · 本地推理，数据不出本机 · 独立打包 / 回归测试 / CI 可复现", 11.0, INK4, 500)
        foot.setAlignment(Qt.AlignCenter)
        root.addWidget(foot)


    def _open_film(self):
        if VIDEO_PATH.exists():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(VIDEO_PATH)))


# ============================================================================= 主窗口
class MainWindow(QWidget):
    def __init__(self, engine: InferenceEngine, ds: pd.DataFrame):
        super().__init__()
        self.engine = engine
        self.ds = ds
        # 启动时一次性读取汇总指标，所有页面共享同一字典；文件缺失时内部优雅降级
        self.metrics = load_metrics_view()
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.Window)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setWindowTitle("FrictionLab AI · 桌面工作台")
        icon_file = UI_DIR.parent / "icons" / "logo_sm.png"
        if icon_file.exists():
            self.setWindowIcon(QIcon(str(icon_file)))
        self.setMinimumSize(1180, 740)
        self._bg_scaled: QPixmap | None = None
        self._bg_src = QPixmap(str(BACKDROP_PATH)) if BACKDROP_PATH.exists() else QPixmap()
        self._build_ui()
        self._fit_to_screen()
        self._resizer = EdgeResizeFilter(self)
        QApplication.instance().installEventFilter(self._resizer)

    def _fit_to_screen(self):
        scr = QApplication.primaryScreen()
        avail = scr.availableGeometry() if scr else QRect(0, 0, 1440, 900)
        w = min(1440, max(1180, avail.width() - 48))
        h = min(900, max(740, avail.height() - 60))
        self.resize(w, h)
        self.move(avail.x() + (avail.width() - w) // 2, avail.y() + (avail.height() - h) // 2)

    # ---------- UI
    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 12, 18, 14)
        outer.setSpacing(8)
        # 顶部栏
        header = DragHeader()
        header.setFixedHeight(52)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(94, 0, 2, 0)
        hl.setSpacing(8)
        brand_col = QVBoxLayout()
        brand_col.setSpacing(0)
        t1 = label("FRICTIONLAB AI  ·  本地桌面工作台", 10.4, INK3, 600, tracking=1.6)
        t1.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        t2 = label("冰-金属摩擦系数智能预测与质量评估", 19.2, INK, 600, display=True, tracking=-0.3)
        t2.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        brand_col.addWidget(t1)
        brand_col.addWidget(t2)
        hl.addLayout(brand_col)
        hl.addStretch(1)
        self.status_pill = Pill("● 模型加载中…", None, size=11.2, height=30, pad_h=13)
        hl.addWidget(self.status_pill)
        hl.addSpacing(4)
        self.tool_import = IconToolButton("plus", "导入 CSV（Ctrl+O）")
        self.tool_export = IconToolButton("download", "导出当前读数 JSON（Ctrl+E）")
        self.tool_info = IconToolButton("info", "模型与说明")
        self.tool_import.clicked.connect(self.import_csv)
        self.tool_export.clicked.connect(self.export_json)
        self.tool_info.clicked.connect(lambda: self.show_page(3))
        for b in (self.tool_import, self.tool_export, self.tool_info):
            hl.addWidget(b)
        hl.addSpacing(4)
        self.win_ctrl = WindowControl()
        self.win_ctrl.minimize.connect(self.showMinimized)
        self.win_ctrl.maximize.connect(self._toggle_max)
        self.win_ctrl.close.connect(self.close)
        hl.addWidget(self.win_ctrl)
        outer.addWidget(header)

        # 全局快捷键：与工具提示保持一致（Ctrl+O 导入 / Ctrl+E 导出 / Ctrl+1..4 切换页面）
        for seq, fn in (("Ctrl+O", self.import_csv), ("Ctrl+E", self.export_json)):
            sc = QShortcut(QKeySequence(seq), self)
            sc.activated.connect(fn)
        for idx in range(4):
            sc = QShortcut(QKeySequence(f"Ctrl+{idx + 1}"), self)
            sc.activated.connect(lambda i=idx: self.show_page(i))

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(14)
        self.rail = IconRail()
        self.rail.changed.connect(self._switch_page)
        body.addWidget(self.rail)

        self.stack = QStackedWidget()
        self.stack.setAttribute(Qt.WA_TranslucentBackground, True)
        self.stack.setStyleSheet("QStackedWidget { background: transparent; }")
        self.predict_page = PredictPage(self)
        self.batch_page = BatchPage(self)
        self.overview_page = OverviewPage(self)
        self.model_page = ModelPage(self)
        for pg in (self.predict_page, self.batch_page, self.overview_page, self.model_page):
            self.stack.addWidget(pg)
        body.addWidget(self.stack, 1)
        outer.addLayout(body, 1)
        self.toast = Toast(self)
        self.status_pill.setText("● 本地模型已就绪")
        self.status_pill._recalc()

    def _toggle_max(self):
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()

    def _switch_page(self, idx: int):
        if hasattr(self, "toast"):
            self.toast.hide()
        self.stack.setCurrentIndex(idx)
        self.rail.set_active(idx)

    def show_page(self, idx: int):
        self.rail.set_active(idx)
        self._switch_page(idx)

    def hideEvent(self, e):
        if hasattr(self, "predict_page"):
            self.predict_page.pause_animation()
        super().hideEvent(e)

    def showEvent(self, e):
        super().showEvent(e)
        if hasattr(self, "predict_page"):
            self.predict_page.resume_animation()

    def changeEvent(self, e):
        super().changeEvent(e)
        if e.type() == QEvent.WindowStateChange and hasattr(self, "predict_page"):
            if self.isMinimized() or not self.isVisible():
                self.predict_page.pause_animation()
            else:
                self.predict_page.resume_animation()

    def closeEvent(self, e):
        """关窗时暂停定时器并等待后台 QThread 安全退出。"""
        if hasattr(self, "predict_page"):
            self.predict_page.pause_animation()
        workers = []
        for page_name in ("predict_page", "batch_page"):
            page = getattr(self, page_name, None)
            if page is not None:
                w = getattr(page, "_worker", None)
                if w is not None:
                    workers.append(w)
        for w in workers:
            if w.isRunning():
                w.requestInterruption()
                w.wait()
        super().closeEvent(e)

    def set_status(self, text: str):
        self.status_pill.setText("● " + text)
        self.status_pill._recalc()

    # ---------- 背景绘制
    def resizeEvent(self, e):
        self._bg_scaled = None
        super().resizeEvent(e)

    def _ensure_bg(self):
        if self._bg_scaled is None and not self._bg_src.isNull():
            dpr = max(1.0, float(self.devicePixelRatioF()))
            tw, th = int(round(self.width() * dpr)), int(round(self.height() * dpr))
            pm = self._bg_src.scaled(tw, th, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
            x_off = max(0, (pm.width() - tw) // 2)
            y_off = max(0, (pm.height() - th) // 2)
            cropped = pm.copy(x_off, y_off, min(tw, pm.width()), min(th, pm.height()))
            cropped.setDevicePixelRatio(dpr)
            self._bg_scaled = cropped

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        w, h = self.width(), self.height()
        path = QPainterPath()
        path.addRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), 20, 20)
        p.setClipPath(path)
        p.fillRect(self.rect(), BG_FALLBACK)
        self._ensure_bg()
        if self._bg_scaled is not None:
            p.drawPixmap(0, 0, self._bg_scaled)
        # 舞台暗角：左侧更深，顶部与底部渐暗
        g1 = QLinearGradient(0, 0, w * 0.72, h * 0.2)
        g1.setColorAt(0.0, QColor(4, 16, 24, 172))
        g1.setColorAt(0.45, QColor(4, 16, 24, 96))
        g1.setColorAt(0.8, QColor(4, 16, 24, 20))
        g1.setColorAt(1.0, QColor(4, 16, 24, 0))
        p.fillRect(self.rect(), QBrush(g1))
        g2 = QLinearGradient(0, 0, 0, h * 0.3)
        g2.setColorAt(0.0, QColor(4, 16, 24, 95))
        g2.setColorAt(1.0, QColor(4, 16, 24, 0))
        p.fillRect(self.rect(), QBrush(g2))
        g3 = QLinearGradient(0, h * 0.72, 0, h)
        g3.setColorAt(0.0, QColor(4, 16, 24, 0))
        g3.setColorAt(1.0, QColor(4, 16, 24, 92))
        p.fillRect(self.rect(), QBrush(g3))
        # 顶部右侧冷光、底部暖光
        rg = QRadialGradient(QPointF(w * 0.84, h * 0.06), w * 0.42)
        rg.setColorAt(0.0, QColor(56, 189, 248, 38))
        rg.setColorAt(1.0, QColor(56, 189, 248, 0))
        p.fillRect(self.rect(), QBrush(rg))
        rg2 = QRadialGradient(QPointF(w * 0.30, h * 0.98), w * 0.38)
        rg2.setColorAt(0.0, QColor(251, 146, 60, 26))
        rg2.setColorAt(1.0, QColor(251, 146, 60, 0))
        p.fillRect(self.rect(), QBrush(rg2))
        # 细边描线
        p.setClipping(False)
        p.setPen(QPen(QColor(255, 255, 255, 46), 1.2))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)
        p.end()

    # ---------- 导入 / 导出
    def import_csv(self):
        if getattr(self.predict_page, "_busy", False):
            self.show_page(0)
            self.toast.show_msg("正在计算当前样例，请稍候再导入文件")
            return
        fp, _ = QFileDialog.getOpenFileName(self, "导入力传感器 CSV", str(Path.home()), "CSV 文件 (*.csv)")
        if not fp:
            return
        p = Path(fp)
        try:
            raw = read_sensor_csv_bytes(p.read_bytes(), source=p.name)
        except Exception as e:
            self.show_page(0)
            self.toast.show_msg(f"读取失败：{e}")
            return
        self.show_page(0)
        started = self.predict_page.predict_uploaded(raw, p.name, float(self.predict_page.spin.value()))
        if started:
            self.toast.show_msg(f"已读取 {p.name}，正在后台推理（界面不阻塞）…")

    def export_json(self):
        payload = self.predict_page.snapshot_payload()
        if payload is None:
            self.toast.show_msg("当前没有可导出的读数")
            return
        default = str(Path.home() / f"frictionlab_{payload.get('sample_id') or 'report'}.json")
        path, _ = QFileDialog.getSaveFileName(self, "导出单次读数报告", default, "JSON (*.json)")
        if not path:
            return
        Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        self.toast.show_msg(f"已导出 JSON 报告：{Path(path).name}")

    def export_motion_csv(self):
        minfo = self.predict_page.current_minfo
        if not minfo or "motion" not in minfo:
            self.toast.show_msg("当前没有可导出的运动数据")
            return
        sid = self.predict_page.current_id or "upload"
        default = str(Path.home() / f"frictionlab_motion_{sid}.csv")
        path, _ = QFileDialog.getSaveFileName(self, "导出运动学 CSV（名义位移重建）", default, "CSV (*.csv)")
        if not path:
            return
        minfo["motion"].to_csv(path, index=False, encoding="utf-8-sig")
        self.toast.show_msg(f"已导出运动 CSV：{Path(path).name}")


class EdgeResizeFilter(QObject):
    """无边框窗口的 8 方向缩放（Qt 5.15 startSystemResize）。"""

    def __init__(self, win: MainWindow):
        super().__init__(win)
        self.win = win

    def _edges(self, gp):
        if self.win.isMaximized() or not self.win.isVisible():
            return None
        r = self.win.frameGeometry()
        m = 7
        if not (r.left() - m <= gp.x() <= r.right() + m and r.top() - m <= gp.y() <= r.bottom() + m):
            return None
        e = None
        if abs(gp.x() - r.left()) <= m:
            e = Qt.LeftEdge
        elif abs(gp.x() - r.right()) <= m:
            e = Qt.RightEdge
        if abs(gp.y() - r.top()) <= m:
            e = (e | Qt.TopEdge) if e is not None else Qt.TopEdge
        elif abs(gp.y() - r.bottom()) <= m:
            e = (e | Qt.BottomEdge) if e is not None else Qt.BottomEdge
        return e

    def eventFilter(self, obj, ev):
        # 仅在“鼠标按下”时检测窗口边缘，避免全局 MouseMove 过滤造成卡顿
        if ev.type() == QEvent.MouseButtonPress and ev.button() == Qt.LeftButton:
            if isinstance(obj, QWidget) and obj.window() is self.win:
                e = self._edges(QCursor.pos())
                if e is not None:
                    wh = self.win.windowHandle()
                    if wh is not None:
                        wh.startSystemResize(e)
                        return True
        return False

# ============================================================================= 启动与首次引导
APP_VERSION = "2.1"


def _config_file() -> Path:
    root = Path(os.environ.get("APPDATA", str(Path.home()))) / "FrictionLabAI"
    root.mkdir(parents=True, exist_ok=True)
    return root / "config.json"


def load_config() -> dict:
    try:
        p = _config_file()
        if p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        pass
    return {}


def save_config(cfg: dict) -> None:
    try:
        _config_file().write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def _log_path() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "FrictionLabAI"
    base.mkdir(parents=True, exist_ok=True)
    return base / "frictionlab.log"


def _log(msg: str) -> None:
    """启动与错误日志（便于排查源码 / 打包版运行问题）。"""
    try:
        with open(_log_path(), "a", encoding="utf-8") as f:
            f.write(f"[{datetime.datetime.now().isoformat(timespec='seconds')}] {msg}\n")
    except Exception:
        pass


class EngineLoader(QThread):
    """后台线程加载推理引擎，避免阻塞启动画面与主线程。"""

    progress = pyqtSignal(str)
    loaded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def run(self):
        try:
            engine = InferenceEngine(progress_cb=self.progress.emit)
            self.loaded.emit(engine)
        except Exception as exc:  # pragma: no cover - 运行期保护
            import traceback
            self.failed.emit(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")


class PredictWorker(QThread):
    """后台单样本推理线程：避免在 UI 线程执行模型推理导致界面卡顿/无响应。"""

    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, engine, raw, known_id=None, known_baseline=None, normal_force=3.85, meta=None,
                 raw_loader=None, parent=None):
        super().__init__(parent)
        self.engine = engine
        self.raw = raw
        self.raw_loader = raw_loader
        self.known_id = known_id
        self.known_baseline = known_baseline
        self.normal_force = float(normal_force)
        self.meta = meta or {}

    def run(self):
        try:
            raw = self.raw
            if raw is None and self.raw_loader is not None:
                raw = self.raw_loader()
            res = self.engine.predict(raw, known_id=self.known_id, known_baseline=self.known_baseline,
                                      normal_force=self.normal_force)
            minfo = motion_summary(raw, res["baseline"], self.normal_force)
            self.done.emit({"res": res, "raw": raw, "minfo": minfo, **self.meta})
        except Exception as exc:  # pragma: no cover
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class BatchWorker(QThread):
    """后台批量推理线程：逐个文件推理并回报进度，保持 UI 始终可交互。"""

    progress = pyqtSignal(int, int, str)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, engine, items: list, normal_force: float = 3.85, parent=None):
        super().__init__(parent)
        self.engine = engine
        self.items = items
        self.normal_force = float(normal_force)

    def run(self):
        out = []
        try:
            total = len(self.items)
            for idx, it in enumerate(self.items):
                if self.isInterruptionRequested():
                    break
                name = it.get("id") or it.get("name", "")
                self.progress.emit(idx + 1, total, str(name))
                source = it.get("name") or (f"样例 {it.get('id')}" if it.get("id") else str(name))
                item_id = it.get("id") if it.get("kind") != "file" else None
                try:
                    if it["kind"] == "file":
                        pth = Path(it["path"])
                        source = pth.name
                        try:
                            raw = read_sensor_csv_bytes(pth.read_bytes(), source=pth.name)
                        except Exception as exc:
                            out.append({"source": pth.name, "id": None, "err": f"读取失败：{exc}"})
                            continue
                        t0 = time.time()
                        res = self.engine.predict(raw, known_id=None, known_baseline=None,
                                                  normal_force=self.normal_force)
                        ms = (time.time() - t0) * 1000
                        q = float(res["quality_prob"])
                        verdict, vkey = verdict_of(q)
                        out.append({"source": pth.name, "id": None, "res": res, "q": q, "verdict": verdict, "vkey": vkey,
                                    "ms": ms, "note": "上传文件，基线为启发式估计", "err": None})
                    else:
                        rid = it["id"]
                        row = self.engine.ds_df.loc[self.engine.ds_df["id"] == rid].iloc[0]
                        source = f"样例 {rid} · {row['source_name']}"
                        raw = read_sensor_csv(DATA / "raw" / f"{rid}.csv")
                        t0 = time.time()
                        res = self.engine.predict(raw, known_id=rid, known_baseline=float(row["基线F_N"]),
                                                  normal_force=self.normal_force)
                        ms = (time.time() - t0) * 1000
                        q = float(res["quality_prob"])
                        verdict, vkey = verdict_of(q)
                        mu_label = float(row["摩擦系数mu"])
                        err = float(res["pred_ensemble"]) - mu_label
                        note = (f"{row['实验族']} ｜ 标签 {mu_label:.4f} ｜ 误差 {err:+.4f}" if np.isfinite(mu_label)
                                else f"{row['实验族']} ｜ 标签 μ 无效（非数值），不计算误差")
                        out.append({"source": source, "id": rid, "res": res, "q": q,
                                    "verdict": verdict, "vkey": vkey, "ms": ms, "note": note, "err": None})
                except Exception as exc:
                    out.append({"source": source, "id": item_id,
                                "err": f"分析失败：{type(exc).__name__}: {exc}"})
                    continue
            self.done.emit(out)
        except Exception as exc:  # pragma: no cover
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class SplashWindow(QWidget):
    """极简启动画面：Logo + 应用名 + 一行加载状态 + 进度条。"""

    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setFixedSize(560, 260)
        self.status = "正在加载模型…"
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(33)
        scr = QApplication.primaryScreen().availableGeometry()
        self.move(scr.x() + (scr.width() - 560) // 2, scr.y() + (scr.height() - 260) // 2)

    def _tick(self):
        self._phase = (self._phase + 0.024) % 1.0
        self.update()

    def set_status(self, text: str):
        self.status = text
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        path = QPainterPath()
        path.addRoundedRect(QRectF(8, 8, 544, 244), 26, 26)
        g = QLinearGradient(0, 0, 560, 260)
        g.setColorAt(0, QColor(6, 26, 42)); g.setColorAt(0.55, QColor(10, 44, 68)); g.setColorAt(1, QColor(12, 74, 100))
        p.fillPath(path, QBrush(g))
        p.setPen(QPen(QColor(255, 255, 255, 78), 1.2)); p.drawPath(path)
        logo = icon_pixmap("logo", 96, small=False)
        if not logo.isNull():
            p.drawPixmap(QPointF(56, 82), logo)
        p.setPen(QColor(255, 255, 255, 245))
        p.setFont(font(32, 600, display=True, tracking=-0.8))
        p.drawText(QRectF(178, 88, 330, 44), Qt.AlignVCenter | Qt.AlignLeft, "FrictionLab AI")
        p.setPen(QColor(255, 255, 255, 175))
        p.setFont(font(12.5, 500))
        p.drawText(QRectF(180, 136, 340, 22), Qt.AlignVCenter | Qt.AlignLeft, self.status)
        p.setPen(Qt.NoPen); p.setBrush(QColor(255, 255, 255, 34))
        p.drawRoundedRect(QRectF(180, 182, 320, 4), 2, 2)
        seg = 88.0
        x = 180 + (320 - seg) * self._phase
        pg = QLinearGradient(x, 0, x + seg, 0)
        pg.setColorAt(0, QColor(125, 231, 250, 0)); pg.setColorAt(0.5, QColor(125, 231, 250, 245)); pg.setColorAt(1, QColor(125, 231, 250, 0))
        p.setBrush(QBrush(pg)); p.drawRoundedRect(QRectF(x, 182, seg, 4), 2, 2)
        p.end()


class OnboardingDialog(QDialog):
    """首次运行引导：介绍主要流程、本地运行与 3D 影片边界。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setModal(True)
        self.setFixedSize(700, 500)
        self.start_import = False
        self.setStyleSheet("""
            QCheckBox { color: rgba(255,255,255,0.86); font-size: 12.5px; spacing: 8px; }
            QCheckBox::indicator { width: 17px; height: 17px; border-radius: 5px; border: 1px solid rgba(255,255,255,0.5);
                                   background: rgba(255,255,255,0.08); }
            QCheckBox::indicator:checked { background: #67E8F9; border-color: #67E8F9; }
        """)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(38, 34, 38, 30)
        lay.setSpacing(10)
        top = QHBoxLayout()
        top.addWidget(Pill("欢迎 · WELCOME", CYAN, dot=True, size=11, height=28, pad_h=13))
        top.addStretch(1)
        top.addWidget(label(f"v{APP_VERSION}", 11, INK4, 600))
        lay.addLayout(top)
        lay.addWidget(label("三步开始使用 FrictionLab AI", 28, INK, 600, display=True, tracking=-0.8))
        lay.addWidget(label("把多通道力传感 CSV 变成可信的摩擦系数读数、质量结论与 3D 运动重建。", 13.0, INK2, 500))
        lay.addSpacing(6)
        steps = [
            ("01", "智能读数", "选择样例或导入 CSV，得到集成 μ、近似 90% 区间、质量判定与自动诊断。", CYAN),
            ("02", "3D 运动重建", "3D 视口按当前 CSV 的力与惯性实时重建金属滑块滑行（名义位移，非真实计量）。", AMBER),
            ("03", "批量分析与数据总览", "批量分析多个 CSV 并导出；在总览与模型说明查看数据画像与评测证据。", GREEN),
        ]
        for num, title, desc, col in steps:
            row = QHBoxLayout()
            row.setSpacing(14)
            badge = QLabel(num)
            badge.setFixedSize(42, 42)
            badge.setAlignment(Qt.AlignCenter)
            badge.setFont(font(16, 600, display=True))
            badge.setStyleSheet(f"color: rgba(6,30,44,255); background: rgba({col.red()},{col.green()},{col.blue()},240); border-radius: 21px;")
            row.addWidget(badge, 0, Qt.AlignTop)
            colv = QVBoxLayout()
            colv.setSpacing(2)
            colv.addWidget(label(title, 14.5, INK, 600))
            colv.addWidget(label(desc, 12.0, INK2, 400, wrap=True))
            row.addLayout(colv, 1)
            lay.addLayout(row)
        lay.addStretch(1)
        lay.addWidget(label("全部计算在本机完成，数据不会上传；阈值来源与 3D 边界见“模型与说明”页。",
                            11.2, INK3, 500, wrap=True))
        bot = QHBoxLayout()
        bot.setSpacing(10)
        self.check = QCheckBox("不再显示首次引导")
        self.check.setChecked(True)
        bot.addWidget(self.check)
        bot.addStretch(1)
        b_import = PillButton("导入我的 CSV", "glass", height=40)
        b_start = PillButton("开始体验", "primary", height=40)
        b_import.clicked.connect(self._import)
        b_start.clicked.connect(self.accept)
        bot.addWidget(b_import)
        bot.addWidget(b_start)
        lay.addLayout(bot)

    def _import(self):
        self.start_import = True
        self.accept()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        path = QPainterPath()
        path.addRoundedRect(QRectF(2, 2, self.width() - 4, self.height() - 4), 28, 28)
        g = QLinearGradient(0, 0, self.width(), self.height())
        g.setColorAt(0, QColor(6, 24, 40, 250)); g.setColorAt(0.55, QColor(10, 42, 66, 250)); g.setColorAt(1, QColor(14, 68, 92, 250))
        p.fillPath(path, QBrush(g))
        p.setPen(QPen(QColor(255, 255, 255, 96), 1.3)); p.drawPath(path)
        rg = QRadialGradient(QPointF(self.width() * 0.85, 0), 280)
        rg.setColorAt(0, QColor(56, 189, 248, 52)); rg.setColorAt(1, QColor(56, 189, 248, 0))
        p.setClipPath(path)
        p.fillRect(self.rect(), QBrush(rg))
        p.end()

    def showEvent(self, e):
        super().showEvent(e)
        par = self.parentWidget()
        if par is not None:
            g = par.frameGeometry()
            self.move(g.x() + (g.width() - self.width()) // 2, g.y() + (g.height() - self.height()) // 2)
        self.raise_()
        self.activateWindow()


def _run_onboarding(win: "MainWindow", cfg: dict):
    dlg = OnboardingDialog(win)
    if dlg.exec_() == QDialog.Accepted:
        if dlg.check.isChecked():
            cfg["onboarding_seen"] = True
            cfg["version"] = APP_VERSION
            save_config(cfg)
        if dlg.start_import:
            QTimer.singleShot(80, win.import_csv)


def main():
    shots_dir = None
    if "--shots" in sys.argv:
        i = sys.argv.index("--shots")
        if i + 1 < len(sys.argv):
            shots_dir = Path(sys.argv[i + 1])
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    if hasattr(Qt, "HighDpiScaleFactorRoundingPolicy"):
        try:
            QApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
        except Exception:
            pass
    app = QApplication(sys.argv)
    app.setApplicationName("FrictionLab AI")
    register_fonts()
    app.setFont(font(13))
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(4, 18, 27))
    pal.setColor(QPalette.WindowText, INK)
    pal.setColor(QPalette.Text, INK)
    pal.setColor(QPalette.Base, QColor(8, 28, 44))
    pal.setColor(QPalette.ButtonText, INK)
    app.setPalette(pal)

    holder: dict = {}
    _log(f"start frozen={getattr(sys, 'frozen', False)} exe={sys.executable} cwd={os.getcwd()} shots={shots_dir}")
    loading = SplashWindow()
    loading.show()
    app.processEvents()

    def on_loaded(engine):
        _log("engine loaded: backend=" + str(getattr(engine, "pgap_backend", "?")))
        try:
            holder["engine"] = engine
            loading.close()
            ds = engine.ds_df
            win = MainWindow(engine, ds)
            holder["win"] = win
            win.show()
            QTimer.singleShot(30, lambda: win.predict_page.load_sample(DEFAULT_SAMPLE))
            if shots_dir is not None:
                shots_dir.mkdir(parents=True, exist_ok=True)
                run_shot_sequence(app, win, shots_dir)
            else:
                cfg = load_config()
                if not cfg.get("onboarding_seen"):
                    QTimer.singleShot(700, lambda: _run_onboarding(win, cfg))
        except Exception:
            import traceback
            _log("on_loaded failed: " + traceback.format_exc())
            app.quit()

    def on_failed(msg: str):
        _log("engine failed: " + msg)
        loading.set_status("加载失败：" + msg.splitlines()[0][:64])
        if shots_dir is not None:
            app.quit()
            return
        from PyQt5.QtWidgets import QMessageBox
        QMessageBox.critical(None, "FrictionLab AI", "模型加载失败：\n" + msg)
        app.quit()

    loader = EngineLoader()
    holder["loader"] = loader
    loader.progress.connect(loading.set_status)
    loader.loaded.connect(on_loaded)
    loader.failed.connect(on_failed)
    loader.start()
    sys.exit(app.exec_())


def run_shot_sequence(app: QApplication, win: MainWindow, out_dir: Path):
    """自动逐页截图，用于验证界面与生成报告/PPT 截图（UI smoke test 亦复用）。"""

    def grab(name):
        pm = win.grab()
        pm.save(str(out_dir / name), "PNG")
        print("[shot]", name, pm.width(), pm.height())

    def step0():
        win.predict_page.motion3d.seek(0.40)
        win.predict_page.motion3d.set_playing(False)
        win.predict_page.slider.setValue(400)
        win.predict_page._tick_time()
        QTimer.singleShot(450, lambda: (grab("desktop_01_predict.png"), QTimer.singleShot(200, step1)))

    def step1():
        win.show_page(1)
        win.batch_page.run_builtin()

        def wait_batch():
            if getattr(win.batch_page, "_busy", False):
                QTimer.singleShot(200, wait_batch)
            else:
                grab("desktop_02_batch.png")
                QTimer.singleShot(220, step2)

        QTimer.singleShot(250, wait_batch)

    def step2():
        win.show_page(2)
        QTimer.singleShot(700, lambda: (grab("desktop_03_overview.png"), QTimer.singleShot(200, step3)))

    def step3():
        win.show_page(3)
        QTimer.singleShot(700, lambda: (grab("desktop_04_model.png"), QTimer.singleShot(250, lambda: (win.show_page(0), app.quit()))))

    QTimer.singleShot(2600, step0)


if __name__ == "__main__":
    main()
