# -*- coding: utf-8 -*-
"""FrictionLab AI 桌面工作台（PyQt5 · 液态玻璃界面 · 本地推理）。

启动：
    python src/desktop_app.py          # 或双击 02_代码/启动工作台.bat
    python src/desktop_app.py --shots <dir> [--size 1280x800]   # 自动逐页截图用于报告/PPT/UI 检查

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
                        attention_steady_stats, build_diagnostics, motion_summary, ood_check,
                        uncertainty_interval, verdict_of)
from desktop_theme import (AMBER, AMBER_SOFT, BG_FALLBACK, BLENDER_DIR, CYAN, CYAN_DEEP, DARK_TEXT, DonutChart,
                            GlassCard, GlassCombo, GlassLineEdit, GlassSlider, GlassSpin, GREEN, HBarWidget,
                            HistogramWidget, INK, INK2, INK3, INK4, IconToolButton, Pill, PillButton, ROSE, UI_DIR,
                            WaveChart, WindowControl, font, icon_pixmap, label, paint_glass_card, register_fonts,
                            screen_dpr, Motion3DPane)
from inference import InferenceEngine, load_ensemble_weights  # noqa: E402
from io_utils import read_sensor_csv, read_sensor_csv_bytes  # noqa: E402
from report_export import write_report  # noqa: E402

LEVEL_COLORS = {"ok": GREEN, "warn": AMBER, "danger": ROSE}
COMPONENT_MODELS = ("Physics-Huber", "GBR-Huber", "RandomForest", "PGAP-Net")
BATCH_MAX_FILES = 30
BUILTIN_BATCH_COUNT = 6

VIDEO_PATH = BLENDER_DIR / "frictionlab_ice_slide.mp4"
POSTER_PATH = BLENDER_DIR / "poster.jpg"
BACKDROP_PATH = UI_DIR / "backdrop.jpg"
DEFAULT_SAMPLE = "000"
FILM_SAMPLE = "020"
_FORCED_SIZE: tuple[int, int] | None = None


class SortableItem(QTableWidgetItem):
    """表格排序项：按数值/等级键排序而不按显示文本字典序。"""

    def __init__(self, text: str, sort_key):
        super().__init__(text)
        self.sort_key = sort_key

    def __lt__(self, other):
        if isinstance(other, SortableItem):
            try:
                return self.sort_key < other.sort_key
            except Exception:
                pass
        return super().__lt__(other)


def batch_export_records(rows: list[dict]) -> list[dict]:
    """把批量结果整理为导出记录（汇总 CSV 与筛选子集导出共用）。"""
    recs = []
    for r in rows:
        rec = {"来源": r["source"], "样例ID": r.get("id") or "", "状态": "读取失败" if r.get("err") else "完成"}
        if r.get("err"):
            rec["说明"] = r["err"]
        else:
            res = r["res"]
            ui = r.get("ci") or {}
            ood = r.get("ood") or {}
            rec.update({"预测μ": round(float(res["pred_ensemble"]), 5),
                        "Huber": round(float(res["pred_huber"]), 5), "GBR": round(float(res["pred_gbr"]), 5),
                        "RF": round(float(res["pred_rf"]), 5),
                        "PGAP": None if res.get("pred_pgap") is None or not np.isfinite(res["pred_pgap"]) else round(float(res["pred_pgap"]), 5),
                        "质量风险": round(float(r["q"]), 4), "判定": r["verdict"],
                        "区间下限": None if ui.get("lo") is None else round(float(ui["lo"]), 5),
                        "区间上限": None if ui.get("hi") is None else round(float(ui["hi"]), 5),
                        "OOD": ood.get("label", ""), "基线N": round(float(res["baseline"]), 5),
                        "耗时_ms": round(float(r["ms"]), 1), "说明": r["note"]})
        recs.append(rec)
    return recs


def filter_batch_rows(rows: list[dict], query: str = "", review_only: bool = False,
                      failed_only: bool = False) -> list[dict]:
    """批量表格筛选：搜索（来源/样例/说明）+ 仅看需复核 + 仅看失败。"""
    q = (query or "").strip().lower()
    out = []
    for r in rows:
        failed = bool(r.get("err"))
        if failed_only and not failed:
            continue
        if review_only and (failed or float(r.get("q", 0.0)) < RISK_LOW):
            continue
        if q:
            hay = " ".join(str(x) for x in (r.get("source"), r.get("id"), r.get("note"), r.get("err"),
                                            (r.get("ood") or {}).get("label"))).lower()
            if q not in hay:
                continue
        out.append(r)
    return out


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
        self.feat_bounds = self.eng.feature_bounds()
        self.current_ci = None
        self.current_ood = None
        self.current_raw = None
        self.current_res = None
        self.current_minfo = None
        self.current_id: str | None = None
        self.current_label: float | None = None
        self.current_qtruth: int | None = None
        self.current_N: float | None = None
        self.current_steady: dict | None = None
        self.current_contrib: dict = {}
        self._want_contrib = False
        self._last_req: dict | None = None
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
        self.combo = GlassCombo(width=344, searchable=True)
        self.combo.setToolTip("可输入样例编号、来源、实验族或“需复核”进行搜索过滤")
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
        self.steady_line = label("", 11.4, INK3, 500)
        side.addWidget(self.steady_line)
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
        # Top 特征敏感度（仅打开开关后按需计算并显示）
        self.sens_line = label("", 10.8, INK3, 500)
        self.sens_line.setVisible(False)
        left.addWidget(self.sens_line)

        # 波形图卡片
        chart_card = GlassCard(radius=24.0, strength=1.0, animate=True)
        cl = QVBoxLayout(chart_card)
        cl.setContentsMargins(20, 14, 20, 12)
        cl.setSpacing(5)
        head = QHBoxLayout()
        head.setSpacing(8)
        head.addWidget(label("力信号与稳态注意力区间", 14.5, INK, 600))
        head.addStretch(1)
        self.btn_report = PillButton("导出小报告", "ghost", height=28, size=11.2)
        self.btn_report.setToolTip("导出可读的 HTML / Markdown 小报告（与 JSON 同源：snapshot_payload）")
        self.btn_report.clicked.connect(lambda: self.win.export_report())
        head.addWidget(self.btn_report)
        self.btn_export_csv = PillButton("导出运动 CSV", "ghost", height=28, size=11.2)
        self.btn_export_csv.clicked.connect(self.win.export_motion_csv)
        head.addWidget(self.btn_export_csv)
        cl.addLayout(head)
        head2 = QHBoxLayout()
        head2.setSpacing(8)
        self.chart_meta = label("", 11.0, INK3, 500)
        head2.addWidget(self.chart_meta)
        head2.addStretch(1)
        self.btn_attn = PillButton("注意力 α", "ghost", height=28, size=11.0, checkable=True)
        self.btn_attn.setChecked(True)
        self.btn_attn.setToolTip("显示/隐藏第二 Y 轴注意力曲线（与稳态区间共用琥珀色图例）")
        self.btn_attn.clicked.connect(self._on_toggle_attention)
        head2.addWidget(self.btn_attn)
        self.btn_sens = PillButton("特征敏感度", "ghost", height=28, size=11.0, checkable=True)
        self.btn_sens.setToolTip("打开后按需计算 Top 特征局部置换敏感度（默认关闭，不增加每次推理开销）")
        self.btn_sens.clicked.connect(self._on_toggle_sensitivity)
        head2.addWidget(self.btn_sens)
        cl.addLayout(head2)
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
        self.btn_vectors = PillButton("矢量", "ghost", height=24, size=10.2, checkable=True)
        self.btn_vectors.setChecked(True)
        self.btn_vectors.setToolTip("显示/隐藏速度 v 与摩擦力 F_f 矢量叠加（方向与长度来自当前 CSV 重建轨迹）")
        self.btn_vectors.clicked.connect(self._on_toggle_vectors)
        vh.addWidget(self.btn_vectors)
        vl.addLayout(vh)
        self.motion3d = Motion3DPane()
        self.motion3d.state_changed.connect(self._on_video_state)
        vl.addWidget(self.motion3d, 1)
        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)
        self.btn_play = PillButton("播放", "glass", height=30, size=11.5)
        self.btn_play.setFixedWidth(58)
        self.btn_play.clicked.connect(self._toggle_video)
        ctrl.addWidget(self.btn_play)
        self.btn_speed = PillButton("1×", "ghost", height=30, size=11.2)
        self.btn_speed.setFixedWidth(46)
        self.btn_speed.setToolTip("播放倍速：0.5× / 1× / 2×（仅改变演示速度，轨迹仍由真实 CSV 驱动）")
        self.btn_speed.clicked.connect(self._toggle_speed)
        ctrl.addWidget(self.btn_speed)
        self.slider = GlassSlider()
        self.slider.setRange(0, 1000)
        self.slider.sliderMoved.connect(self._on_slider)
        ctrl.addWidget(self.slider, 1)
        self.time_lab = label("0.0 / 5.0 s", 11.0, INK3, 500)
        self.time_lab.setFixedWidth(78)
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
        if self.combo.lineEdit() is not None:
            self.combo.lineEdit().setCursorPosition(0)

    # ---------- 交互
    def _on_video_state(self, playing: bool):
        self.btn_play.setText("暂停" if playing else "播放")

    def _toggle_video(self):
        self.motion3d.toggle()

    def _toggle_speed(self):
        self.motion3d.cycle_speed()
        self.btn_speed.setText(self.motion3d.speed_text())

    def _on_toggle_vectors(self, checked: bool):
        self.motion3d.set_vectors_visible(bool(checked))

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
        # 可搜索下拉选定后把光标归零，避免长文本从右侧滚动导致开头被裁掉
        if self.combo.lineEdit() is not None:
            self.combo.lineEdit().deselect()
            self.combo.lineEdit().setCursorPosition(0)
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
                      raw_loader=None, truth_reason: str = "", compute_contrib: bool | None = None):
        self._set_busy(True)
        want_contrib = self._want_contrib if compute_contrib is None else bool(compute_contrib)
        self._last_req = {"known_id": known_id, "known_baseline": known_baseline, "N": float(N),
                          "truth": truth, "source_label": source_label, "truth_reason": truth_reason}
        meta = {"truth": truth, "source_label": source_label, "N": float(N),
                "sample_id": known_id, "truth_reason": truth_reason, "compute_contrib": want_contrib}
        w = PredictWorker(self.eng, raw, known_id, known_baseline, N,
                          meta=meta, raw_loader=raw_loader, parent=self, compute_contrib=want_contrib)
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
        # 若计算期间用户打开了特征敏感度开关，自动按需补算一次
        if self._want_contrib and not payload.get("compute_contrib") and self.current_raw is not None:
            QTimer.singleShot(0, self._rerun_with_contrib)

    def _rerun_with_contrib(self):
        """仅重算当前结果的特征敏感度（后台线程），不改读数值与导出 N。"""
        req = self._last_req
        if req is None or self._busy or self.current_raw is None:
            return
        self._start_worker(self.current_raw, req["known_id"], req["known_baseline"], self.current_N,
                           req["truth"], req["source_label"], truth_reason=req["truth_reason"],
                           compute_contrib=True)

    def _on_toggle_attention(self, checked: bool):
        self.wave.set_attention_visible(bool(checked))

    def _on_toggle_sensitivity(self, checked: bool):
        self._want_contrib = bool(checked)
        if not self._want_contrib:
            self.current_contrib = {}
            self.sens_line.setVisible(False)
            return
        if self._busy:
            return
        if self.current_raw is None or self._last_req is None:
            self._want_contrib = False
            self.btn_sens.setChecked(False)
            self.win.toast.show_msg("请先完成一次读数，再开启特征敏感度")
            return
        if self.current_res is not None and self.current_res.get("contrib"):
            self.current_contrib = dict(self.current_res["contrib"])
            self._update_sens_line()
            return
        self._rerun_with_contrib()

    def _update_sens_line(self):
        contrib = self.current_contrib or {}
        if not contrib:
            self.sens_line.setVisible(False)
            return
        top = sorted(contrib.items(), key=lambda kv: abs(float(kv[1])), reverse=True)[:3]
        txt = "  ｜  ".join(f"{k} {float(v):+.4f}" for k, v in top)
        self.sens_line.setText("Top 特征敏感度（局部置换 Δμ）：" + txt)
        self.sens_line.setToolTip("打开“特征敏感度”开关后按需计算；Δμ 为把该特征替换为训练集中位数后的集成读数变化，正负号表示推高/拉低 μ。")
        self.sens_line.setVisible(True)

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
        cov_txt = f"  ｜  覆盖率实测 {cov * 100:.1f}%" if cov is not None else ""
        self.ci_line.setText(f"近似 90% 区间 [{ui['lo']:.4f}, {ui['hi']:.4f}]  ｜  σ_分量 {ui['component_std']:.4f}{cov_txt}")
        self.ci_line.setToolTip(ui["note"])
        # 稳态区间起止时间与注意力落入稳态区的质量占比（规则统一来自 core.rules）
        alpha = res.get("alpha")
        st = attention_steady_stats(alpha, float(res["duration"]))
        self.current_steady = st
        if st.get("available"):
            self.steady_line.setText(
                f"稳态区间 {st['start_s']:.1f}–{st['end_s']:.1f} s  ｜  "
                f"注意力稳态质量占比 {st['mass_frac'] * 100:.1f}%")
            self.steady_line.setToolTip("稳态区间由 PGAP-Net 注意力高权段确定（alpha ≥ 稳态阈值 × max）；质量占比 = 稳态段注意力之和 / 全部注意力之和。")
        else:
            self.steady_line.setText("稳态区间不可用：无 PGAP 注意力输出")
            self.steady_line.setToolTip("当前没有可用的 PGAP-Net 后端或注意力权重全零，不绘制稳态带与注意力曲线。")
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
        # Top 特征敏感度（仅在开关开启且结果携带 contrib 时显示）
        self.current_contrib = dict(res.get("contrib") or {}) if self._want_contrib else {}
        if self._want_contrib:
            self._update_sens_line()
        else:
            self.sens_line.setVisible(False)
        # 波形图（稳态带使用与规则一致的起止比例；无 alpha 时不画带）
        band = None
        if st.get("available") and float(res["duration"]) > 0:
            band = (st["start_s"] / float(res["duration"]), st["end_s"] / float(res["duration"]))
        elif alpha is not None:
            band = (0.0, 0.0)
        self.wave.set_attention_visible(bool(self.btn_attn.isChecked()))
        self.wave.set_data(res["force_phys"], alpha if alpha is not None else None, float(res["duration"]),
                           band=band)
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
                               motion=minfo.get("_motion"), mu=mu)
        self.film_chip.setText("CSV 实时驱动 · " + sid_label)
        self.film_chip._recalc()
        if hasattr(self, "btn_speed"):
            self.btn_speed.setText(self.motion3d.speed_text())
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
            "steady": self.current_steady,
            "feature_sensitivity": {str(k): float(v) for k, v in (self.current_contrib or {}).items()},
            "feature_version": getattr(self.eng, "feature_version", None),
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
        self._retry_indices: list[int] | None = None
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
        left.addWidget(label("一次分析多个 CSV：汇总 μ、质量风险、判定、区间、OOD 与基线，并导出结构化 CSV。", 12.5, INK2, 500))
        head.addLayout(left, 1)
        btns = QHBoxLayout()
        btns.setSpacing(8)
        self.btn_pick = PillButton("选择多个 CSV", "primary", height=40)
        self.btn_pick.clicked.connect(self.pick_files)
        self.btn_builtin = PillButton(f"分析内置样例 ×{BUILTIN_BATCH_COUNT}", "glass", height=40)
        self.btn_builtin.clicked.connect(self.run_builtin)
        self.btn_cancel = PillButton("取消", "danger", height=40)
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_run)
        self.btn_export = PillButton("导出汇总 CSV", "glass", height=40)
        self.btn_export.clicked.connect(self.export_csv)
        btns.addWidget(self.btn_pick); btns.addWidget(self.btn_builtin)
        btns.addWidget(self.btn_cancel); btns.addWidget(self.btn_export)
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
        cl.setContentsMargins(18, 12, 18, 12)
        cl.setSpacing(8)
        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        top_row.addWidget(label("汇总表（点击表头排序，双击已知样例可在“智能读数”中查看详情）", 12.2, INK2, 600))
        top_row.addStretch(1)
        self.search = GlassLineEdit(placeholder="搜索来源 / 样例 / 说明…", width=206, height=32, size=11.4)
        self.search.textChanged.connect(self._on_filter_changed)
        top_row.addWidget(self.search)
        self.btn_only_review = PillButton("仅看需复核", "ghost", height=30, size=11.0, checkable=True)
        self.btn_only_review.clicked.connect(self._on_filter_changed)
        top_row.addWidget(self.btn_only_review)
        self.btn_only_failed = PillButton("仅看失败", "ghost", height=30, size=11.0, checkable=True)
        self.btn_only_failed.clicked.connect(self._on_filter_changed)
        top_row.addWidget(self.btn_only_failed)
        cl.addLayout(top_row)
        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self.filter_info = label("", 11.0, INK4, 500)
        action_row.addWidget(self.filter_info)
        action_row.addStretch(1)
        self.btn_retry = PillButton("重试失败项", "ghost", height=28, size=11.0)
        self.btn_retry.setEnabled(False)
        self.btn_retry.clicked.connect(self.retry_failed)
        action_row.addWidget(self.btn_retry)
        self.btn_export_subset = PillButton("导出需复核/失败", "glass", height=28, size=11.0)
        self.btn_export_subset.setEnabled(False)
        self.btn_export_subset.clicked.connect(self.export_subset)
        action_row.addWidget(self.btn_export_subset)
        cl.addLayout(action_row)
        self.table = QTableWidget(0, 12)
        cols = ["来源", "预测 μ", "质量风险", "判定", "90% 区间", "OOD", "基线 N", "Huber", "GBR", "RF", "PGAP", "说明"]
        self.table.setHorizontalHeaderLabels(cols)
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setFocusPolicy(Qt.NoFocus)
        self.table.setWordWrap(False)
        self.table.setSortingEnabled(True)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QHeaderView.Fixed)
        hh.setSectionsClickable(True)
        hh.setSortIndicatorShown(True)
        hh.setToolTip("点击表头排序：数值列按数值排序，其余按文本/等级")
        widths = [146, 62, 64, 74, 114, 70, 60, 64, 64, 64, 64]
        for i, w in enumerate(widths):
            self.table.setColumnWidth(i, w)
        hh.setSectionResizeMode(11, QHeaderView.Stretch)
        self.table.verticalHeader().setDefaultSectionSize(42)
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
                                   padding: 8px 4px; font-weight: 600; font-size: 11.0px; }
            QHeaderView::section:hover { background-color: rgba(255,255,255,0.14); }
        """)
        self.table.setStyleSheet("""
            QTableWidget { background-color: transparent; border: none; color: white; gridline-color: transparent; outline: 0; }
            QTableWidget::item { border-bottom: 1px solid rgba(255,255,255,0.08); padding: 4px 6px; color: rgba(255,255,255,0.92); }
            QTableWidget::item:selected { background-color: rgba(103,232,249,0.16); color: white; }
            QScrollBar:vertical { background: transparent; width: 8px; margin: 2px; }
            QScrollBar::handle:vertical { background: rgba(255,255,255,0.22); border-radius: 4px; min-height: 28px; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
            QTableCornerButton::section { background-color: transparent; border: none; }
        """)
        self.table.cellDoubleClicked.connect(self._open_row)
        cl.addWidget(self.table, 1)
        self.empty_hint = label(f"尚未分析文件。点击右上角“分析内置样例 ×{BUILTIN_BATCH_COUNT}”即可体验批量读数、质量判定与导出；"
                                "也可以选择自己导出的力传感器 CSV（支持 GBK / UTF-8，按表头关键词识别列），或将多个 CSV 直接拖入窗口。",
                                12.0, INK3, 500, wrap=True)
        cl.addWidget(self.empty_hint)
        root.addWidget(card, 1)

    def _set_busy(self, busy: bool):
        self._busy = busy
        for b in (self.btn_pick, self.btn_builtin, self.btn_export):
            b.setEnabled(not busy)
        self.btn_cancel.setEnabled(busy)
        self._sync_action_states()

    def _sync_action_states(self):
        has_rows = bool(self.results)
        has_failed = any(r.get("err") for r in self.results)
        self.btn_retry.setEnabled((not self._busy) and has_failed)
        self.btn_export_subset.setEnabled((not self._busy) and has_rows)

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

    def _start_items(self, items, retry_indices: list[int] | None = None):
        if self._busy:
            self.win.toast.show_msg("批量分析进行中，请等待完成或先取消")
            return
        self._retry_indices = list(retry_indices) if retry_indices else None
        self._set_busy(True)
        N = float(self.win.predict_page.spin.value())
        self.win.toast.show_msg(f"正在分析 {len(items)} 个文件（后台线程，界面不阻塞）…")
        w = BatchWorker(self.eng, items, N, parent=self)
        w.progress.connect(lambda i, n, name: self.win.toast.show_msg(f"正在分析 {i}/{n}：{str(name)[:26]}"))
        w.done.connect(self._on_batch_done)
        w.failed.connect(self._on_batch_failed)
        self._worker = w
        w.start()

    def cancel_run(self):
        w = self._worker
        if w is not None and w.isRunning():
            w.requestInterruption()
            self.btn_cancel.setEnabled(False)
            self.win.toast.show_msg("正在取消：当前文件完成后停止…")

    def _on_batch_done(self, out: list):
        worker = self._worker
        cancelled = bool(getattr(worker, "cancelled", False))
        self._worker = None
        retry_idx = self._retry_indices
        self._retry_indices = None
        if retry_idx:
            merged = list(self.results)
            for k, idx in enumerate(retry_idx):
                if k < len(out) and 0 <= idx < len(merged):
                    merged[idx] = out[k]
            self.results = merged
        else:
            self.results = out
        self._set_busy(False)
        self._refresh()
        if cancelled:
            done_n = sum(1 for r in self.results if r.get("err") is None)
            self.win.toast.show_msg(f"已取消：保留已完成 {done_n} 项")
        else:
            self.win.toast.show_msg(f"分析完成：{len(self.results)} 个文件")

    def _on_batch_failed(self, msg: str):
        self._worker = None
        self._retry_indices = None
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
        self._sync_action_states()
        self._refresh_table()

    def _on_filter_changed(self, *args):
        self._refresh_table()

    def _refresh_table(self):
        """按搜索与筛选重建表格；双击行通过 UserRole 映射回 results 索引。"""
        if not hasattr(self, "table"):
            return
        rows = filter_batch_rows(self.results, self.search.text(), self.btn_only_review.isChecked(),
                                 self.btn_only_failed.isChecked())
        n = len(self.results)
        self.filter_info.setText(f"显示 {len(rows)} / {n} 条" if n else "")
        self.empty_hint.setVisible(n == 0)
        id_map = {id(r): i for i, r in enumerate(self.results)}
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        ood_rank = {"in": 0, "warn": 1, "out": 2}
        for r in rows:
            i = self.table.rowCount()
            self.table.insertRow(i)
            orig_idx = id_map.get(id(r), -1)
            if r.get("err"):
                vals = [r["source"], "—", "—", "读取失败", "—", "—", "—", "—", "—", "—", "—", r["err"]]
                colors = [None] * 12
                colors[3] = ROSE
                colors[11] = ROSE
                keys = [str(r["source"]).lower(), -1.0, -1.0, "读取失败", -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
                        str(r["err"]).lower()]
                tips = [r["source"], "", "", "读取失败", "", "", "", "", "", "", "", r["err"]]
            else:
                res = r["res"]
                pg = res.get("pred_pgap")
                pg_txt = "—" if pg is None or not np.isfinite(pg) else f"{pg:.4f}"
                ui = r.get("ci") or {}
                ood = r.get("ood") or {}
                lo, hi = ui.get("lo"), ui.get("hi")
                iv_txt = f"{lo:.4f}–{hi:.4f}" if lo is not None and hi is not None else "—"
                ood_txt = str(ood.get("label") or "—")
                vals = [r["source"], f"{res['pred_ensemble']:.4f}", f"{r['q'] * 100:.1f}%", r["verdict"], iv_txt,
                        ood_txt, f"{res['baseline']:.3f}", f"{res['pred_huber']:.4f}", f"{res['pred_gbr']:.4f}",
                        f"{res['pred_rf']:.4f}", pg_txt, r["note"]]
                rcol = LEVEL_COLORS.get(r.get("vkey", "ok"), GREEN)
                ocol = GREEN if ood.get("level") == "in" else (AMBER if ood.get("level") == "warn" else ROSE)
                colors = [None, CYAN, rcol, rcol, None, ocol, None, None, None, None, None, None]
                keys = [str(r["source"]).lower(), float(res["pred_ensemble"]), float(r["q"]), r["verdict"],
                        float(lo) if lo is not None else -1.0, ood_rank.get(str(ood.get("level")), -1),
                        float(res["baseline"]), float(res["pred_huber"]), float(res["pred_gbr"]),
                        float(res["pred_rf"]), float(pg) if pg is not None and np.isfinite(pg) else -1.0,
                        str(r["note"]).lower()]
                tips = [r["source"], "", "", "", ui.get("note", ""), ood.get("text", ""), "", "", "", "", "", r["note"]]
            for j, v in enumerate(vals):
                it = SortableItem(str(v), keys[j])
                if j == 0:
                    it.setData(Qt.UserRole, orig_idx)
                it.setToolTip(tips[j] or str(v))
                it.setTextAlignment(Qt.AlignCenter if 1 <= j <= 10 else (Qt.AlignVCenter | Qt.AlignLeft))
                it.setFont(font(10.2 if j == 11 else 11.4, 600 if j in (1, 3) else 500))
                if colors[j] is not None:
                    c = colors[j]
                    it.setForeground(QBrush(QColor(c.red(), c.green(), c.blue(), 245)))
                else:
                    it.setForeground(QBrush(QColor(255, 255, 255, 225)))
                self.table.setItem(i, j, it)
        self.table.setSortingEnabled(True)

    def _open_row(self, row: int, col: int):
        item = self.table.item(row, 0)
        if item is None:
            return
        idx = item.data(Qt.UserRole)
        if idx is None or not (0 <= int(idx) < len(self.results)):
            return
        rid = self.results[int(idx)].get("id")
        if rid:
            self.win.show_page(0)
            idx2 = self.win.predict_page.combo.findData(rid)
            if idx2 >= 0:
                self.win.predict_page.combo.setCurrentIndex(idx2)

    def retry_failed(self):
        if self._busy:
            return
        failed_idx = [i for i, r in enumerate(self.results) if r.get("err")]
        if not failed_idx:
            self.win.toast.show_msg("没有失败项需要重试")
            return
        items = [self.results[i]["item"] for i in failed_idx if self.results[i].get("item")]
        if len(items) != len(failed_idx):
            self.win.toast.show_msg("部分失败项缺少原始来源信息，无法重试")
            return
        self._start_items(items, retry_indices=failed_idx)

    def _export_rows(self, rows: list[dict], title: str, default_name: str, toast_prefix: str):
        if not rows:
            self.win.toast.show_msg("暂无可导出的批量结果")
            return
        path, _ = QFileDialog.getSaveFileName(self, title, str(Path.home() / default_name), "CSV (*.csv)")
        if not path:
            return
        pd.DataFrame(batch_export_records(rows)).to_csv(path, index=False, encoding="utf-8-sig")
        self.win.toast.show_msg(f"{toast_prefix}（{len(rows)} 条）：{Path(path).name}")

    def export_csv(self):
        self._export_rows(self.results, "导出批量汇总 CSV", "frictionlab_batch.csv", "已导出汇总 CSV")

    def export_subset(self):
        rows = [r for r in self.results
                if r.get("err") or (r.get("res") is not None and float(r.get("q", 0.0)) >= RISK_LOW)]
        self._export_rows(rows, "导出需复核/失败子集 CSV", "frictionlab_batch_review_or_failed.csv",
                          "已导出需复核/失败子集")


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

        # 真实运行状态条：推理后端 / 模型加载耗时 / 特征版本 / 关键工件哈希（启动时由引擎实测）
        eng = getattr(self.win, "engine", None)
        if hasattr(eng, "backend_status"):
            st = eng.backend_status()
        else:
            st = {"backend": "none", "label": "不可用（仅经典模型）", "n_models": 0, "available": False}
        load_s = getattr(eng, "load_elapsed_s", None)
        fv = getattr(eng, "feature_version", None) or "—"
        hashes = dict(getattr(eng, "artifact_hashes", {}) or {})
        short_names = [("ensemble_weights", "权重"), ("feature_meta", "特征"), ("rf_quality", "RF质量"),
                       ("pgap_pt", "PGAP-pt"), ("pgap_onnx", "PGAP-onnx")]
        hash_parts = [f"{name} {hashes[k]}" for k, name in short_names if k in hashes]
        hash_txt = " · ".join(hash_parts) if hash_parts else "—"
        hash_tip = "\n".join(f"{k}: {v}" for k, v in hashes.items()) or "无可用工件哈希"
        self.status_info = {"backend": st, "load_s": load_s, "feature_version": fv, "hashes": hashes}
        st_card = GlassCard(radius=18.0, strength=0.88)
        st_lay = QHBoxLayout(st_card)
        st_lay.setContentsMargins(16, 6, 16, 6)
        st_lay.setSpacing(20)

        def status_block(cap: str, val: str, col: QColor = INK, tip: str = ""):
            col_v = QVBoxLayout()
            col_v.setContentsMargins(0, 0, 0, 0)
            col_v.setSpacing(0)
            col_v.addWidget(label(cap, 9.6, INK4, 500))
            vlab = label(val, 11.4, col, 600)
            if tip:
                vlab.setToolTip(tip)
            col_v.addWidget(vlab)
            return col_v, vlab

        bcol, self.st_backend = status_block("推理后端", st["label"], GREEN if st.get("available") else AMBER,
                                             f"backend={st.get('backend')}，PGAP-Net 模型数={st.get('n_models')}")
        st_lay.addLayout(bcol)
        lcol, self.st_load = status_block("模型加载耗时", f"{load_s:.2f} s" if load_s is not None else "—", INK)
        st_lay.addLayout(lcol)
        fcol, self.st_feature = status_block("特征版本", str(fv), CYAN)
        st_lay.addLayout(fcol)
        st_lay.addStretch(1)
        hcol, self.st_hash = status_block("关键工件哈希（SHA256 前 12 位）", hash_txt, INK2, hash_tip)
        self.st_hash.setFont(font(10.0, 500, mono=True))
        self.st_hash.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        st_lay.addLayout(hcol)
        root.addWidget(st_card)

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
            ("3D 重建", "桌面 3D 视口随当前样例 / 上传 CSV 实时重建滑块位姿、接触轨迹、速度与摩擦力矢量（30 fps · 名义位移演示，非真实计量）。"),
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
        self.setAcceptDrops(True)
        self._bg_scaled: QPixmap | None = None
        self._bg_src = QPixmap(str(BACKDROP_PATH)) if BACKDROP_PATH.exists() else QPixmap()
        self._build_ui()
        self._fit_to_screen()
        self._resizer = EdgeResizeFilter(self)
        QApplication.instance().installEventFilter(self._resizer)

    def _fit_to_screen(self):
        scr = QApplication.primaryScreen()
        avail = scr.availableGeometry() if scr else QRect(0, 0, 1440, 900)
        if _FORCED_SIZE is not None:
            w, h = _FORCED_SIZE
        else:
            w = min(1440, max(1180, avail.width() - 48))
            h = min(900, max(740, avail.height() - 60))
        self.resize(w, h)
        self.move(avail.x() + max(0, (avail.width() - w) // 2), avail.y() + max(0, (avail.height() - h) // 2))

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

    # ---------- 拖拽导入
    def dragEnterEvent(self, e):
        md = e.mimeData()
        if md.hasUrls() and any(u.toLocalFile().lower().endswith(".csv") for u in md.urls()):
            e.acceptProposedAction()
        else:
            e.ignore()

    def dropEvent(self, e):
        paths = [u.toLocalFile() for u in e.mimeData().urls() if u.toLocalFile()]
        if self.handle_dropped_paths(paths):
            e.acceptProposedAction()
        else:
            e.ignore()

    def handle_dropped_paths(self, paths: list[str]) -> bool:
        """拖入 CSV：单个进入读数页，多个进入批量页；忙碌时明确提示而不是静默丢弃。"""
        csvs = [Path(p) for p in paths if str(p).lower().endswith(".csv")]
        if not csvs:
            self.toast.show_msg("仅支持拖入 .csv 文件")
            return False
        if len(csvs) == 1:
            if getattr(self.predict_page, "_busy", False):
                self.show_page(0)
                self.toast.show_msg("正在计算当前样例，请稍候再拖入文件")
                return False
            p = csvs[0]
            try:
                raw = read_sensor_csv_bytes(p.read_bytes(), source=p.name)
            except Exception as exc:
                self.show_page(0)
                self.toast.show_msg(f"读取失败：{exc}")
                return False
            self.show_page(0)
            started = self.predict_page.predict_uploaded(raw, p.name, float(self.predict_page.spin.value()))
            if started:
                self.toast.show_msg(f"已拖入 {p.name}，正在后台推理（界面不阻塞）…")
            return started
        if getattr(self.batch_page, "_busy", False):
            self.show_page(1)
            self.toast.show_msg("批量分析进行中，请等待完成或先取消")
            return False
        if len(csvs) > BATCH_MAX_FILES:
            self.toast.show_msg(f"单次最多分析 {BATCH_MAX_FILES} 个文件，已截取前 {BATCH_MAX_FILES} 个")
            csvs = csvs[:BATCH_MAX_FILES]
        self.show_page(1)
        self.batch_page._start_items([{"kind": "file", "path": str(p), "name": p.name} for p in csvs])
        return True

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

    def export_report(self):
        """导出可读小报告（HTML / Markdown），数据源同样是 snapshot_payload。"""
        payload = self.predict_page.snapshot_payload()
        if payload is None:
            self.toast.show_msg("当前没有可导出的读数")
            return
        sid = payload.get("sample_id") or "report"
        default = str(Path.home() / f"frictionlab_{sid}_report.html")
        path, selected = QFileDialog.getSaveFileName(
            self, "导出单次读数小报告", default, "HTML 报告 (*.html);;Markdown 报告 (*.md)")
        if not path:
            return
        p = Path(path)
        if p.suffix.lower() not in (".html", ".htm", ".md", ".markdown"):
            p = p.with_suffix(".md" if "Markdown" in (selected or "") else ".html")
        write_report(payload, p)
        self.toast.show_msg(f"已导出小报告：{p.name}")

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
                 raw_loader=None, parent=None, compute_contrib: bool = False):
        super().__init__(parent)
        self.engine = engine
        self.raw = raw
        self.raw_loader = raw_loader
        self.known_id = known_id
        self.known_baseline = known_baseline
        self.normal_force = float(normal_force)
        self.meta = meta or {}
        self.compute_contrib = bool(compute_contrib)

    def run(self):
        try:
            raw = self.raw
            if raw is None and self.raw_loader is not None:
                raw = self.raw_loader()
            res = self.engine.predict(raw, known_id=self.known_id, known_baseline=self.known_baseline,
                                      normal_force=self.normal_force, compute_contrib=self.compute_contrib)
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
        self.cancelled = False

    def _decision(self, res: dict, rid, source: str, ms: float, note: str, item: dict, bounds) -> dict:
        q = float(res["quality_prob"])
        verdict, vkey = verdict_of(q)
        ui = uncertainty_interval(res, q)
        ood = ood_check(res, known_id=rid, feature_bounds=bounds, baseline_estimated=(rid is None))
        return {"source": source, "id": rid, "res": res, "q": q, "verdict": verdict, "vkey": vkey,
                "ms": ms, "note": note, "err": None, "ci": ui, "ood": ood, "item": item}

    def run(self):
        out = []
        try:
            total = len(self.items)
            bounds = self.engine.feature_bounds() if hasattr(self.engine, "feature_bounds") else None
            for idx, it in enumerate(self.items):
                if self.isInterruptionRequested():
                    self.cancelled = True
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
                            out.append({"source": pth.name, "id": None, "err": f"读取失败：{exc}", "item": it})
                            continue
                        t0 = time.time()
                        res = self.engine.predict(raw, known_id=None, known_baseline=None,
                                                  normal_force=self.normal_force)
                        ms = (time.time() - t0) * 1000
                        out.append(self._decision(res, None, pth.name, ms, "上传文件，基线为启发式估计", it, bounds))
                    else:
                        rid = it["id"]
                        row = self.engine.ds_df.loc[self.engine.ds_df["id"] == rid].iloc[0]
                        source = f"样例 {rid} · {row['source_name']}"
                        raw = read_sensor_csv(DATA / "raw" / f"{rid}.csv")
                        t0 = time.time()
                        res = self.engine.predict(raw, known_id=rid, known_baseline=float(row["基线F_N"]),
                                                  normal_force=self.normal_force)
                        ms = (time.time() - t0) * 1000
                        mu_label = float(row["摩擦系数mu"])
                        err = float(res["pred_ensemble"]) - mu_label
                        note = (f"{row['实验族']} ｜ 标签 {mu_label:.4f} ｜ 误差 {err:+.4f}" if np.isfinite(mu_label)
                                else f"{row['实验族']} ｜ 标签 μ 无效（非数值），不计算误差")
                        out.append(self._decision(res, rid, source, ms, note, it, bounds))
                except Exception as exc:
                    out.append({"source": source, "id": item_id,
                                "err": f"分析失败：{type(exc).__name__}: {exc}", "item": it})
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
    global _FORCED_SIZE
    shots_dir = None
    if "--shots" in sys.argv:
        i = sys.argv.index("--shots")
        if i + 1 < len(sys.argv):
            shots_dir = Path(sys.argv[i + 1])
    if "--size" in sys.argv:
        i = sys.argv.index("--size")
        if i + 1 < len(sys.argv):
            try:
                w_txt, h_txt = sys.argv[i + 1].lower().replace("×", "x").split("x")
                _FORCED_SIZE = (int(w_txt), int(h_txt))
            except Exception:
                _FORCED_SIZE = None
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    # offscreen 截图环境使用整数缩放因子（1× / 2×），保证抓图尺寸确定；真实桌面保留 PassThrough 清晰缩放
    if hasattr(Qt, "HighDpiScaleFactorRoundingPolicy") and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen":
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

    geo: dict = {}

    def rel_rect(widget) -> list[float]:
        """相对窗口的归一化控件几何，用于报告/PPT 按控件位置裁剪，避免写死像素坐标。"""
        tl = widget.mapTo(win, widget.rect().topLeft())
        ww = max(1, win.width())
        hh = max(1, win.height())
        return [round(tl.x() / ww, 6), round(tl.y() / hh, 6),
                round(widget.width() / ww, 6), round(widget.height() / hh, 6)]

    def flush_geo():
        (out_dir / "shots_geometry.json").write_text(json.dumps(
            {"reference_size": [win.width(), win.height()], "shots": geo}, ensure_ascii=False, indent=2),
            encoding="utf-8")

    def grab(name):
        pm = win.grab()
        pm.save(str(out_dir / name), "PNG")
        print("[shot]", name, pm.width(), pm.height())
        if name == "desktop_01_predict.png":
            geo["01_智能读数.png"] = {
                "viewport": rel_rect(win.predict_page.motion3d),
                "wave": rel_rect(win.predict_page.wave),
            }
            flush_geo()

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
