# -*- coding: utf-8 -*-
"""FrictionLab AI 桌面工作台（PyQt5 · 液态玻璃界面 · 本地推理）。

启动：
    python src/desktop_app.py          # 或双击 02_代码/启动工作台.bat
    python src/desktop_app.py --shots <dir>   # 自动逐页截图用于报告/PPT

功能：智能读数（集成 μ、质量门、3D Blender 影片、稳态注意力、自动诊断、导出）、
批量分析、数据总览、模型与说明。全部在本地运行，数据不出本机。
"""
from __future__ import annotations

import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PyQt5.QtCore import QEvent, QObject, QPointF, QRect, QRectF, QSize, QTimer, Qt, QUrl, pyqtSignal, QPropertyAnimation, QEasingCurve
from PyQt5.QtGui import (QBrush, QColor, QCursor, QDesktopServices, QFont, QIcon, QImage, QLinearGradient,
                         QPainter, QPainterPath, QPalette, QPen, QPixmap, QRadialGradient)
from PyQt5.QtWidgets import (QAbstractItemView, QApplication, QFileDialog, QFrame, QGraphicsOpacityEffect,
                             QHBoxLayout, QHeaderView, QLabel, QMainWindow, QSizePolicy, QSpacerItem,
                             QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
SUBMIT = ROOT.parent / "提交"
ASSETS = ROOT / "assets"
sys.path.insert(0, str(SRC))

from desktop_theme import (AMBER, AMBER_SOFT, BG_FALLBACK, BLENDER_DIR, CYAN, CYAN_DEEP, DARK_TEXT, DonutChart,
                            GlassCard, GlassCombo, GlassSlider, GlassSpin, GREEN, HBarWidget, HistogramWidget,
                            INK, INK2, INK3, INK4, IconToolButton, Pill, PillButton, ROSE, UI_DIR, VideoPane,
                            WaveChart, WindowControl, font, icon_pixmap, label, paint_glass_card, register_fonts,
                            screen_dpr)
from inference import InferenceEngine
from io_utils import read_sensor_csv, read_sensor_csv_bytes
from motion3d import reconstruct_motion

VIDEO_PATH = BLENDER_DIR / "frictionlab_ice_slide.mp4"
POSTER_PATH = BLENDER_DIR / "poster.jpg"
BACKDROP_PATH = UI_DIR / "backdrop.jpg"
DEFAULT_SAMPLE = "000"
FILM_SAMPLE = "020"


# ============================================================================= 逻辑工具
def verdict_of(q: float) -> tuple[str, QColor]:
    if q < 0.35:
        return "质量可用", GREEN
    if q < 0.65:
        return "建议复核", AMBER
    return "高风险", ROSE


def motion_summary(raw: dict, baseline: float, normal_force: float = 3.85) -> dict:
    """与 motion3d.build_motion_figure 相同口径的名义位移重建摘要（不构建 Plotly 图）。"""
    m = reconstruct_motion(raw, baseline, normal_force=normal_force, n_frames=36)
    t = np.asarray(m["t"], dtype=float)
    active = np.asarray(m["active"], dtype=float)
    lift = np.asarray(m["lift"], dtype=float)
    lateral = np.asarray(m["lateral"], dtype=float)
    progress = np.asarray(m["progress"], dtype=float)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    duration = float(t[-1] - t[0]) if len(t) else 0.0
    return {
        "n_points": int(len(t)), "dt": dt, "duration": duration,
        "peak_force": float(np.nanmax(m["f_norm"])),
        "mean_active_force": float(np.nanmean(active[active > 1e-6])) if np.any(active > 1e-6) else 0.0,
        "active_ratio": float(np.mean(active > max(0.02, 0.2 * float(np.nanmax(active))))) if np.nanmax(active) > 0 else 0.0,
        "max_lift": float(np.nanmax(lift)), "n_frames": 36,
        "motion": pd.DataFrame({
            "时间_s": t, "原始力_N": m["F"], "物理归一化力_f": m["f_norm"],
            "名义推进_0到1": progress, "名义位移_mm（按1m轨道示例）": progress * 1000.0,
            "相对速度_0到1": m["vel_norm"], "竖向微动_mm": lift * 1000.0, "横向微动_mm": lateral * 1000.0,
        }),
    }


def build_diagnostics(res: dict, raw: dict, qprob: float) -> list[dict]:
    f = res.get("features", {})
    items: list[dict] = []

    def add(sev, title, text):
        items.append({"sev": sev, "title": title, "text": text})

    dt = float(f.get("meta_dt", res.get("dt", 0.0)) or 0.0)
    dur = float(res.get("duration", 0.0) or 0.0)
    spike = float(f.get("f_spike_ratio", 0.0) or 0.0)
    pcv = float(f.get("f_plateau_cv", 0.0) or 0.0)
    active_frac = float(f.get("f_act_frac", 0.0) or 0.0)
    if dt > 0.25:
        add("warn", "采样间隔偏大", f"中位采样间隔约 {dt:.2f} s，稳态平台细节可能不足；建议按 0.1–0.2 s 采集。")
    if spike > 0.10:
        add("warn", "尖峰比例偏高", f"Hampel 尖峰比例 {spike * 100:.1f}%，建议检查传感器接线与牵引启停瞬间。")
    if pcv > 0.30:
        add("warn", "稳态平台波动较大", f"自适应平台 CV = {pcv:.2f}，建议延长匀速牵引段并检查冰面平整度。")
    if active_frac > 0.85:
        add("warn", "静息段不足", f"活跃段占比 {active_frac * 100:.0f}%，建议在牵引前后各保留约 2 s 静息。")
    if dur < 5:
        add("warn", "记录时长偏短", f"有效时长约 {dur:.1f} s，建议延长采样以覆盖完整启动—稳态—停止过程。")
    T = raw.get("T")
    if T is None or np.isfinite(np.asarray(T, dtype=float)).mean() < 0.5:
        add("warn", "温度通道缺失", "未检测到有效温度通道；建议人工记录温度变化。")
    comp = [res.get("pred_huber"), res.get("pred_gbr"), res.get("pred_rf")]
    comp = [float(x) for x in comp if x is not None and np.isfinite(x)]
    if len(comp) >= 3 and (max(comp) - min(comp)) > 0.015:
        add("warn", "分量模型存在分歧", f"Physics-Huber / GBR / RF 读数 {min(comp):.4f}–{max(comp):.4f}，建议结合原始曲线复核稳态区间。")
    if qprob >= 0.65:
        add("danger", "质量风险较高", f"质量风险概率 {qprob * 100:.1f}%，建议重新测量或人工核对稳态平台后再采用。")
    elif qprob >= 0.35:
        add("warn", "质量门提示复核", f"质量风险概率 {qprob * 100:.1f}%，建议对照原始曲线确认无明显尖峰、漂移或多事件干扰。")
    fp = np.asarray(res.get("force_phys", []), dtype=float)
    if fp.size >= 8:
        thr = max(0.02, 0.35 * float(np.nanmax(fp)))
        above = fp > thr
        runs, s = [], None
        for i, flag in enumerate(above):
            if flag and s is None:
                s = i
            elif not flag and s is not None:
                if i - s >= 2:
                    runs.append((s, i))
                s = None
        if s is not None and len(above) - s >= 2:
            runs.append((s, len(above)))
        if len(runs) >= 2:
            add("warn", "检测到多段牵引事件", f"力曲线中存在 {len(runs)} 个明显活跃段，建议按单次牵引切分后分别读数。")
    if not items:
        add("ok", "未发现明显质量风险", "采样间隔、平台稳定性、尖峰比例与温度通道均在合理范围，可按当前集成读数采用，并通过重复测量确认一致性。")
    return items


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

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self.rect().contains(e.pos()):
            self.clicked.emit(self.index)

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
        specs = [(0, "read", "读数", "智能读数：预测 μ、质量门、3D 运动重建与自动诊断"),
                 (1, "batch", "批量", "批量分析：多文件汇总表与 CSV 导出"),
                 (2, "overview", "总览", "数据总览：数据集规模、分布与标签审计"),
                 (3, "model", "说明", "模型与说明：输出映射、评测协议与素材来源")]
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
        ver = label("v2.0", 10, INK4, 600, tracking=0.5)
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
        self.current_raw = None
        self.current_res = None
        self.current_minfo = None
        self.current_id: str | None = None
        self.current_label: float | None = None
        self.current_qtruth: int | None = None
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
        self.verdict_pill = Pill("—", GREEN, dot=True, size=12, height=30)
        self.verdict_pill.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        side.addWidget(self.verdict_pill, 0, Qt.AlignLeft)
        self.sub_line = label("", 13, INK2, 500)
        side.addWidget(self.sub_line)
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
        self.film_chip = Pill("Blender · 样例 020 演示", CYAN, dot=False, size=10.5, height=24, pad_h=10)
        vh.addWidget(self.film_chip)
        vh.addStretch(1)
        vl.addLayout(vh)
        self.video = VideoPane(VIDEO_PATH, POSTER_PATH)
        self.video.setMinimumHeight(172)
        self.video.setMaximumHeight(206)
        self.video.state_changed.connect(self._on_video_state)
        vl.addWidget(self.video, 1)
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
        self.q_bars.set_items([("RandomForest", 0.0, "0.0%"), ("PGAP-Net 质量头", 0.0, "0.0%")],
                              row_h=27, label_frac=0.42, val_w=64, font_size=11.6)
        self.q_bars.setMaximumHeight(62)
        ql.addWidget(self.q_bars)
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
        self._timer.start(120)

        self.video.set_playing(True)

    def _fill_samples(self):
        self.combo.blockSignals(True)
        for i, row in self.ds.iterrows():
            rid = str(row["id"])
            mu = float(row["摩擦系数mu"])
            q = int(row.get("quality_label", 0)) if "quality_label" in row else 0
            self.combo.addItem(f"样例 {rid} · {row['source_name']} · μ {mu:.4f} · {'可用' if q == 0 else '需复核'}", rid)
        self.combo.blockSignals(False)
        idx = self.combo.findData(DEFAULT_SAMPLE)
        self.combo.setCurrentIndex(max(0, idx))

    # ---------- 交互
    def _on_video_state(self, playing: bool):
        self.btn_play.setText("暂停" if playing else "播放")

    def _toggle_video(self):
        self.video.toggle()

    def _on_slider(self, v: int):
        self.video.seek(v / 1000.0)

    def _tick_time(self):
        if self.video.cap is not None:
            frac = self.video.position_frac()
            if not self.slider.isSliderDown():
                self.slider.blockSignals(True)
                self.slider.setValue(int(frac * 1000))
                self.slider.blockSignals(False)
            pos = frac * self.video.duration_s()
            self.time_lab.setText(f"{pos:.1f} / {self.video.duration_s():.1f} s")

    def _on_sample_changed(self, idx: int):
        if idx < 0:
            return
        rid = self.combo.itemData(idx)
        if rid is None:
            return
        self.load_sample(str(rid))

    def load_sample(self, rid: str):
        ds = self.ds
        hit = ds.loc[ds["id"] == rid]
        if hit.empty:
            return
        row = hit.iloc[0]
        raw = read_sensor_csv(DATA / "raw" / f"{rid}.csv")
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            res = self.eng.predict(raw, known_id=rid, known_baseline=float(row["基线F_N"]),
                                   normal_force=float(self.spin.value()))
            minfo = motion_summary(raw, res["baseline"], float(self.spin.value()))
        finally:
            QApplication.restoreOverrideCursor()
        truth = {"mu": float(row["摩擦系数mu"]), "q": int(row.get("quality_label", 0)),
                 "name": str(row["source_name"]), "family": str(row["实验族"]), "id": rid}
        self.apply_result(res, raw, minfo, float(self.spin.value()), truth=truth, source_label=f"样例 {rid}")

    def predict_uploaded(self, raw: dict, filename: str, N: float):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            res = self.eng.predict(raw, known_id=None, known_baseline=None, normal_force=N)
            minfo = motion_summary(raw, res["baseline"], N)
        finally:
            QApplication.restoreOverrideCursor()
        self.apply_result(res, raw, minfo, N, truth=None, source_label=filename)

    def apply_result(self, res: dict, raw: dict, minfo: dict, N_val: float, truth: dict | None = None,
                     source_label: str = ""):
        self.current_res = res
        self.current_raw = raw
        self.current_minfo = minfo
        self.current_label = truth["mu"] if truth else None
        self.current_qtruth = truth["q"] if truth else None
        self.current_id = truth["id"] if truth else None
        self.current_source = source_label
        mu = float(res["pred_ensemble"])
        self.mu_big.setText(f"{mu:.4f}")
        qprob = float(res["quality_prob"])
        verdict, qcol = verdict_of(qprob)
        self.verdict_pill.setText(verdict)
        self.verdict_pill.set_color(qcol)
        self.verdict_pill._recalc()
        self.verdict_pill.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.q_pill.setText(verdict)
        self.q_pill.set_color(qcol)
        self.q_pill._recalc()
        if truth:
            err = mu - truth["mu"]
            self.sub_line.setText(f"标签 μ = {truth['mu']:.4f}  ｜  误差 {err:+.4f}  ｜  {truth['name']}（{truth['family']}）")
            qtxt = "可用" if truth["q"] == 0 else "需复核"
            self.meta_line.setText(f"v5 标签质量：{qtxt}  ｜  基线 {res['baseline']:.4f} N  ｜  dt {res['dt']:.2f} s  ｜  {res['n_points']} 点 / {res['duration']:.1f} s")
        else:
            self.sub_line.setText(f"上传文件：{source_label}  ｜  正压力 {N_val:.2f} N  ｜  基线估计 {res['baseline']:.4f} N")
            self.meta_line.setText(f"上传文件不在训练集中：基线由启发式估计，结果仅供演示  ｜  dt {res['dt']:.2f} s  ｜  {res['duration']:.1f} s")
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
        pg_pct = float(pg_raw) * 100 if pg_raw is not None and np.isfinite(pg_raw) else 0.0
        self.q_bars.set_items([("RandomForest", rf_pct, f"{rf_pct:.1f}%"),
                               ("PGAP-Net 质量头", pg_pct, f"{pg_pct:.1f}%")],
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
        # 影片说明 & 顶部状态
        if truth and truth["id"] == FILM_SAMPLE:
            self.film_chip.setText("Blender · 当前样例 020 重建")
        else:
            self.film_chip.setText("Blender · 样例 020 演示影片")
        self.win.set_status(f"模型就绪 · {source_label}")

    def snapshot_payload(self) -> dict | None:
        if self.current_res is None:
            return None
        res = self.current_res
        qprob = float(res["quality_prob"])
        verdict, _ = verdict_of(qprob)
        feats = {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v)
                 for k, v in res.get("features", {}).items()}
        return {
            "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "source": self.current_source,
            "sample_id": self.current_id,
            "normal_force_N": float(self.spin.value()),
            "prediction": {
                "mu_ensemble": float(res["pred_ensemble"]),
                "physics_huber": float(res["pred_huber"]),
                "gbr_huber": float(res["pred_gbr"]),
                "random_forest": float(res["pred_rf"]),
                "pgap_net": None if res.get("pred_pgap") is None or not np.isfinite(res.get("pred_pgap", np.nan)) else float(res["pred_pgap"]),
                "weights": "0.6 * Physics-Huber + 0.4 * GBR-Huber",
            },
            "quality": {
                "risk_probability": qprob,
                "risk_rf": float(res["quality_prob_rf"]),
                "risk_pgap": None if not np.isfinite(res.get("quality_prob_pgap", np.nan)) else float(res["quality_prob_pgap"]),
                "verdict": verdict,
                "diagnostics": build_diagnostics(res, self.current_raw, qprob),
            },
            "signal": {"baseline_N": float(res["baseline"]), "dt_s": float(res["dt"]), "duration_s": float(res["duration"]),
                       "n_points": int(res["n_points"]), "resampled_points": int(len(res["force_phys"]))},
            "label": None if self.current_label is None else {"mu": self.current_label, "quality_label": self.current_qtruth},
            "motion_summary": {k: float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v
                               for k, v in self.current_minfo.items() if k != "motion"},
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
        b1 = PillButton("选择多个 CSV", "primary", height=40)
        b1.clicked.connect(self.pick_files)
        b2 = PillButton("分析内置样例 ×6", "glass", height=40)
        b2.clicked.connect(self.run_builtin)
        b3 = PillButton("导出汇总 CSV", "glass", height=40)
        b3.clicked.connect(self.export_csv)
        btns.addWidget(b1); btns.addWidget(b2); btns.addWidget(b3)
        head.addLayout(btns)
        root.addLayout(head)

        kpis = QHBoxLayout()
        kpis.setSpacing(12)
        self.k_files = KpiCard("已分析文件", "0", "等待选择 CSV 或运行内置样例", INK)
        self.k_mu = KpiCard("平均预测 μ", "—", "全部分析结果", CYAN)
        self.k_review = KpiCard("需复核占比", "—", "风险概率 ≥ 35%", AMBER)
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
        self.empty_hint = label("尚未分析文件。点击右上角“分析内置样例 ×6”即可体验批量读数、质量判定与导出；"
                                "也可以选择自己导出的力传感器 CSV（支持 GBK / UTF-8，按表头关键词识别列）。",
                                12.0, INK3, 500, wrap=True)
        cl.addWidget(self.empty_hint)
        root.addWidget(card, 1)

    def pick_files(self):
        files, _ = QFileDialog.getOpenFileNames(self, "选择力传感器 CSV（可多选）", str(Path.home()), "CSV 文件 (*.csv)")
        if not files:
            return
        files = files[:30]
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.win.toast.show_msg(f"正在分析 {len(files)} 个 CSV …")
        QApplication.processEvents()
        out = []
        N = float(self.win.predict_page.spin.value())
        try:
            for fp in files:
                p = Path(fp)
                try:
                    raw = read_sensor_csv_bytes(p.read_bytes(), source=p.name)
                except Exception as e:
                    out.append({"source": p.name, "id": None, "err": f"读取失败：{e}"})
                    continue
                t0 = time.time()
                res = self.eng.predict(raw, known_id=None, known_baseline=None, normal_force=N)
                dt_ms = (time.time() - t0) * 1000
                q = float(res["quality_prob"])
                verdict, col = verdict_of(q)
                out.append({"source": p.name, "id": None, "res": res, "q": q, "verdict": verdict, "col": col,
                            "ms": dt_ms, "note": "上传文件，基线为启发式估计", "err": None})
        finally:
            QApplication.restoreOverrideCursor()
        self.results = out
        self._refresh()

    def run_builtin(self):
        ids = sorted(self.ds["id"].astype(str).tolist())
        n = len(ids)
        picks = [ids[int(round(k * (n - 1) / 5))] for k in range(6)]
        # 固定包含样例 000 作为代表
        picks[0] = "000"
        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.win.toast.show_msg("正在分析 6 条内置样例 …")
        QApplication.processEvents()
        out = []
        N = float(self.win.predict_page.spin.value())
        try:
            for rid in picks:
                row = self.ds.loc[self.ds["id"] == rid].iloc[0]
                raw = read_sensor_csv(DATA / "raw" / f"{rid}.csv")
                t0 = time.time()
                res = self.eng.predict(raw, known_id=rid, known_baseline=float(row["基线F_N"]), normal_force=N)
                dt_ms = (time.time() - t0) * 1000
                q = float(res["quality_prob"])
                verdict, col = verdict_of(q)
                err = float(res["pred_ensemble"]) - float(row["摩擦系数mu"])
                out.append({"source": f"样例 {rid} · {row['source_name']}", "id": rid, "res": res, "q": q,
                            "verdict": verdict, "col": col, "ms": dt_ms,
                            "note": f"{row['实验族']} ｜ 标签 {float(row['摩擦系数mu']):.4f} ｜ 误差 {err:+.4f}", "err": None})
        finally:
            QApplication.restoreOverrideCursor()
        self.results = out
        self._refresh()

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
            share = sum(1 for r in ok if r["q"] >= 0.35) / len(ok) * 100
            self.k_review.set_value(f"{share:.0f}%")
            self.k_review.sub.setText(f"{sum(1 for r in ok if r['q'] >= 0.35)} / {len(ok)} 条提示复核或高风险")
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
                colors = [None, CYAN, r["col"], r["col"], None, None, None, None, None]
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
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self._build()

    def _build(self):
        ds = self.ds
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(12)
        head = QVBoxLayout()
        head.setSpacing(4)
        head.addWidget(Pill("数据总览 · DATASET", CYAN, dot=True, size=11, height=26, pad_h=12))
        head.addWidget(label("229 条独立波形与质量画像", 27, INK, 600, display=True, tracking=-0.8))
        head.addWidget(label("408 个原始 CSV 经 SHA256 内容去重与 v5 规则核心重算，形成 229 条独立波形、96 维特征与 162 / 67 的质量弱监督标签。", 12.5, INK2, 500))
        root.addLayout(head)

        mus = ds["摩擦系数mu"].astype(float)
        mus_valid = mus[np.isfinite(mus)]
        qlab = ds["quality_label"].astype(int) if "quality_label" in ds.columns else pd.Series(np.zeros(len(ds)), dtype=int)
        n_total = len(ds)
        n_review = int(qlab.sum())
        n_fam = ds["实验族"].nunique()
        kpis = QHBoxLayout()
        kpis.setSpacing(12)
        k1 = KpiCard("独立波形", f"{n_total}", "408 CSV → SHA256 内容去重", INK)
        k2 = KpiCard("μ 均值 / 中位", f"{mus_valid.mean():.4f}", f"中位 {mus_valid.median():.4f} ｜ 范围 {mus_valid.min():.3f}–{mus_valid.max():.3f}", CYAN)
        k3 = KpiCard("需复核样本", f"{n_review}", f"占比 {n_review / n_total * 100:.1f}% ｜ 可用 {n_total - n_review}", AMBER)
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
        hh.addWidget(label("μ 分布（有效 227 条）", 14.0, INK, 600))
        hh.addStretch(1)
        hh.addWidget(label("f_act_q25 与 μ 的 Spearman ρ = 0.755", 11.0, INK3, 500))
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
        donut.set_values([n_total - n_review, n_review], ["质量可用", "需复核"], [QColor(125, 231, 250), QColor(251, 191, 36)],
                         f"{n_review / n_total * 100:.1f}%", "需复核占比")
        dl.addWidget(donut, 1)
        colR.addWidget(donut_card, 1)

        audit_card = GlassCard(radius=24.0)
        al = QVBoxLayout(audit_card)
        al.setContentsMargins(20, 14, 20, 14)
        al.setSpacing(6)
        al.addWidget(label("数据与标签审计", 14.0, INK, 600))
        points = [
            ("去重", "408 CSV → 229 条独立波形；含 164 条完全重复副本，按内容哈希而非文件名去重。"),
            ("标签口径", "v2 与 APP 重合 166 条：r = 0.661、MAE = 0.042，同一记录可能读出不同 μ；统一采用 v5 核心重算。"),
            ("质量弱监督", "缺陷/不稳定指标 + 稳态 CV、尖峰与样本数规则 → 162 可用 / 67 需复核（29.3%）。"),
            ("特征与重采样", "整条记录时间归一化重采样 8×192；96 维特征 = 力 58 + 惯性 25 + 上下文 13。"),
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
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self._build()

    def _build(self):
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
        mb = HBarWidget()
        mb.set_items([("集成（0.6 PH + 0.4 GBR）", 0.0291, "0.0291"), ("Physics-Huber（4 参数）", 0.0305, "0.0305"),
                      ("GBR-Huber", 0.0306, "0.0306"), ("PGAP-Net（弱监督注意力）", 0.0353, "0.0353"),
                      ("CNN-BiGRU（深度最优）", 0.0371, "0.0371"), ("B0-simple 全段均值基线", 0.0512, "0.0512")],
                     highlight=0, row_h=31, color=CYAN)
        ml.addWidget(mb, 1)
        row1.addWidget(m_card, 1)

        src_card = GlassCard(radius=24.0)
        sl = QVBoxLayout(src_card)
        sl.setContentsMargins(20, 14, 20, 14)
        sl.setSpacing(8)
        sl.addWidget(label("四类输出的来源", 14.0, INK, 600))
        rows = [
            ("μ 读数", "Physics-Huber + GBR-Huber 集成；4 个分量模型对照，主读数 MAE 0.0291", CYAN),
            ("质量风险", "RandomForest 质量分类 + PGAP-Net 质量头；给出可用 / 建议复核 / 高风险", GREEN),
            ("稳态定位", "PGAP-Net 弱监督注意力选择稳态区间，μ = Σα·(F−b)/N 无自由回归参数", AMBER),
            ("3D 与诊断", "Blender Cycles 影片基于名义位移重建；自动诊断来自可解释规则引擎", QColor(196, 181, 253)),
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
        ev = [
            "· 分组交叉验证：按“实验族 × 工况码”分组，5 折 × 3 种子；集成 MAE = 0.0291 ± 0.0007、R² = 0.627 ± 0.019。",
            "· 质量门筛选后：可用子集（162 条）MAE 0.0277 / R² 0.718；需复核子集（65 条）R² −0.030。",
            "· E3 注意力消融：均匀 / 学习 / Oracle 稳态窗 R² = 0.020 / 0.307 / 0.686，稳态定位是精度上限的关键。",
            "· E2 输入消融：仅 58 维力形态特征（0.0305）优于 96 维全特征（0.0313），小样本下物理先验更有效。",
            "· E5 质量分类：Logistic 正类 F1 最高 0.545；ExtraTrees / RandomForest ROC-AUC 最高 0.745–0.749。",
        ]
        for t in ev:
            el.addWidget(label(t, 11.6, INK2, 400, wrap=True))
        el.addStretch(1)
        row2.addWidget(ev_card, 1)

        about_card = GlassCard(radius=24.0)
        abl = QVBoxLayout(about_card)
        abl.setContentsMargins(20, 14, 20, 14)
        abl.setSpacing(6)
        abl.addWidget(label("3D 影片与素材来源", 14.0, INK, 600))
        notes = [
            ("3D 影片", "Blender 5.3 · Cycles OptiX GPU 渲染，150 帧 @30fps；滑块运动来自样例 020 的力 / 惯性名义位移重建（非真实位移计量）。"),
            ("CC0 素材", "HDRI：Poly Haven「studio_kontrast_04」；PBR 贴图：ambientCG「Ice003」「Metal011」。"),
            ("字体与图标", "Inter / Inter Tight / JetBrains Mono（SIL OFL）；导航 3D 玻璃图标为本项目生成并抠图。"),
            ("界面实现", "PyQt5 自绘液态玻璃组件、图表与 OpenCV 视频面板；背景为 Blender 渲染帧的冷调虚化氛围图。"),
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
        abl.addStretch(1)
        row2.addWidget(about_card, 1)
        root.addLayout(row2, 1)

        foot = label("FrictionLab AI Desktop v2.0 · 本地推理，数据不出本机 · 报告与 PPT 由仓库脚本一键生成", 11.0, INK4, 500)
        foot.setAlignment(Qt.AlignCenter)
        root.addWidget(foot)


# ============================================================================= 主窗口
class MainWindow(QWidget):
    def __init__(self, engine: InferenceEngine, ds: pd.DataFrame):
        super().__init__()
        self.engine = engine
        self.ds = ds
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

    def showEvent(self, e):
        super().showEvent(e)
        for w in self.findChildren(QWidget):
            w.setMouseTracking(True)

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
        self.predict_page.predict_uploaded(raw, p.name, float(self.predict_page.spin.value()))
        self.toast.show_msg(f"已读取 {p.name} 并完成本地推理")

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
        t = ev.type()
        if t == QEvent.MouseMove or t == QEvent.HoverMove:
            if isinstance(obj, QWidget) and obj.window() is self.win and not self.win.isMaximized():
                e = self._edges(QCursor.pos())
                if e is not None:
                    if (e & Qt.LeftEdge and e & Qt.TopEdge) or (e & Qt.RightEdge and e & Qt.BottomEdge):
                        self.win.setCursor(Qt.SizeFDiagCursor)
                    elif (e & Qt.RightEdge and e & Qt.TopEdge) or (e & Qt.LeftEdge and e & Qt.BottomEdge):
                        self.win.setCursor(Qt.SizeBDiagCursor)
                    elif e & (Qt.LeftEdge | Qt.RightEdge):
                        self.win.setCursor(Qt.SizeHorCursor)
                    else:
                        self.win.setCursor(Qt.SizeVerCursor)
                elif self.win.cursor().shape() != Qt.ArrowCursor:
                    self.win.unsetCursor()
        elif t == QEvent.MouseButtonPress and ev.button() == Qt.LeftButton:
            if isinstance(obj, QWidget) and obj.window() is self.win:
                e = self._edges(QCursor.pos())
                if e is not None:
                    wh = self.win.windowHandle()
                    if wh is not None:
                        wh.startSystemResize(e)
                        return True
        return False


# ============================================================================= 启动
def make_splash_pixmap() -> QPixmap:
    dpr = screen_dpr()
    pm = QPixmap(int(round(620 * dpr)), int(round(340 * dpr)))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    path = QPainterPath()
    path.addRoundedRect(QRectF(8, 8, 604, 324), 28, 28)
    g = QLinearGradient(0, 0, 620, 340)
    g.setColorAt(0, QColor(6, 26, 42)); g.setColorAt(0.55, QColor(10, 44, 68)); g.setColorAt(1, QColor(12, 74, 100))
    p.fillPath(path, QBrush(g))
    p.setPen(QPen(QColor(255, 255, 255, 70), 1.2)); p.drawPath(path)
    logo = icon_pixmap("logo", 120, small=False)
    if not logo.isNull():
        p.drawPixmap(QPointF(46, 92), logo)
    p.setPen(QColor(255, 255, 255, 245))
    p.setFont(font(34, 600, display=True, tracking=-0.8))
    p.drawText(QRectF(190, 104, 400, 46), Qt.AlignVCenter | Qt.AlignLeft, "FrictionLab AI")
    p.setPen(QColor(255, 255, 255, 190))
    p.setFont(font(13.5, 500))
    p.drawText(QRectF(192, 152, 410, 24), Qt.AlignVCenter | Qt.AlignLeft, "桌面工作台 · 本地推理")
    p.setPen(QColor(255, 255, 255, 150))
    p.setFont(font(11.5, 500))
    p.drawText(QRectF(192, 190, 410, 22), Qt.AlignVCenter | Qt.AlignLeft, "正在加载集成模型、PGAP-Net 与数据集 …")
    # 进度条
    p.setPen(Qt.NoPen); p.setBrush(QColor(255, 255, 255, 34))
    p.drawRoundedRect(QRectF(192, 236, 360, 4), 2, 2)
    p.setBrush(QColor(125, 231, 250, 230))
    p.drawRoundedRect(QRectF(192, 236, 230, 4), 2, 2)
    p.setPen(QColor(255, 255, 255, 130)); p.setFont(font(10.5, 500))
    p.drawText(QRectF(192, 262, 380, 20), Qt.AlignVCenter | Qt.AlignLeft, "μ 读数 · 质量门 · Blender 3D 运动重建 · 批量分析 · 自动诊断")
    p.end()
    return pm


def main():
    shots_dir = None
    if "--shots" in sys.argv:
        i = sys.argv.index("--shots")
        if i + 1 < len(sys.argv):
            shots_dir = Path(sys.argv[i + 1])
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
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

    splash_pm = make_splash_pixmap()
    from PyQt5.QtWidgets import QSplashScreen
    splash = QSplashScreen(splash_pm, Qt.WindowStaysOnTopHint | Qt.FramelessWindowHint)
    splash.setAttribute(Qt.WA_TranslucentBackground, True)
    splash.show()
    app.processEvents()

    t0 = time.time()
    engine = InferenceEngine()
    ds = engine.ds_df
    print(f"[engine] loaded in {time.time() - t0:.2f}s, samples={len(ds)}")

    win = MainWindow(engine, ds)
    win.show()
    splash.finish(win)
    win.predict_page.load_sample(DEFAULT_SAMPLE)

    if shots_dir is not None:
        shots_dir.mkdir(parents=True, exist_ok=True)
        run_shot_sequence(app, win, shots_dir)
    sys.exit(app.exec_())


def run_shot_sequence(app: QApplication, win: MainWindow, out_dir: Path):
    """自动逐页截图，用于验证界面与生成报告/PPT 截图。"""
    seq = []

    def grab(name):
        pm = win.grab()
        pm.save(str(out_dir / name), "PNG")
        print("[shot]", name, pm.width(), pm.height())

    def step0():
        # 暂停在暖色末尾帧附近并截取智能读数页
        win.predict_page.video.seek(0.90)
        win.predict_page.video.set_playing(False)
        win.predict_page.slider.setValue(900)
        QTimer.singleShot(450, lambda: (grab("desktop_01_predict.png"), QTimer.singleShot(200, step1)))

    def step1():
        win.show_page(1)
        win.batch_page.run_builtin()
        QTimer.singleShot(700, lambda: (grab("desktop_02_batch.png"), QTimer.singleShot(200, step2)))

    def step2():
        win.show_page(2)
        QTimer.singleShot(700, lambda: (grab("desktop_03_overview.png"), QTimer.singleShot(200, step3)))

    def step3():
        win.show_page(3)
        QTimer.singleShot(700, lambda: (grab("desktop_04_model.png"), QTimer.singleShot(250, lambda: (win.show_page(0), app.quit()))))

    QTimer.singleShot(2400, step0)


if __name__ == "__main__":
    main()
