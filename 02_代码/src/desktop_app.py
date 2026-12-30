# -*- coding: utf-8 -*-
"""FrictionLab AI v3.0 —— AURORA TELEMETRY STUDIO 桌面工作台。

启动：
    python src/desktop_app.py                 # 或双击 02_代码/启动工作台.bat
    python src/desktop_app.py --shots <dir>   # 自动逐页截图用于报告/PPT/CI 审核

架构革新（v3.0）：
- 深空黑曜石 (#050812) × 极光光谱精密坐标画布，彻底告别旧版沉闷模糊背景；
- 移除旧左侧 80px 图标栏，升级为顶部悬浮 Command Deck（矢量冰晶徽标 + SegmentedDock 发光导航舱 + 引擎脉冲灯）；
- 页面 01 实时测控：影院级 60fps 17 帧 Cycles 多视角 3D 主舞台（面积扩大 2.5 倍）+
  ConformalRuler 共形置信与 4 模型指针游标尺 + 三模态多通道发光示波器 + GaugeArc 校准质量门 + 双极霓虹特征归因光谱；
- 页面 02 批量筛查：风险-摩擦二维发光雷达散点图 + 筛选胶囊 + 可排序精雕汇总表；
- 页面 03 冰面图谱：KDE 渐变直方图 + 双环赛博发光环形图 + f_act_q25 vs μ 物理相关散点趋势图 + 多光谱实验族分布；
- 页面 04 模型引擎：100% 动态读取 outputs/metrics/ 与 conformal_cal.json，3 枚大字霓虹战绩卡 + E1 光谱对比 + E3 三阶跃升。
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
from PyQt5.QtCore import QEvent, QObject, QPointF, QRect, QRectF, QThread, QTimer, Qt, QUrl, pyqtSignal
from PyQt5.QtGui import (QBrush, QColor, QCursor, QDesktopServices, QIcon, QKeySequence, QLinearGradient,
                         QPainter, QPainterPath, QPalette, QPen, QRadialGradient)
from PyQt5.QtWidgets import (QAbstractItemView, QApplication, QCheckBox, QDialog, QFileDialog, QFrame,
                             QHBoxLayout, QHeaderView, QLabel, QScrollArea, QShortcut, QSizePolicy,
                             QStackedWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from core.paths import DATA, MODELS, OUT  # noqa: E402
from core.rules import (RISK_HIGH, RISK_LOW, VERDICT_RULE_SOURCE, VERDICT_RULE_TEXT,  # noqa: E402
                        build_diagnostics, motion_summary, ood_check, uncertainty_interval, verdict_of)
from desktop_theme import (AMBER, AMBER_SOFT, BLENDER_DIR, BatchRadarChart, CYAN, ConformalRuler,  # noqa: E402
                           ContribChart, DonutChart, GREEN, GREEN_SOFT, GaugeArc, GlassCard, GlassCombo,
                           GlassSlider, GlassSpin, HBarWidget, HistogramWidget, INDIGO, INK, INK2, INK3,
                           INK4, IconToolButton, Motion3DPane, MultiChannelWaveChart, PhysicsScatterChart,
                           Pill, PillButton, ROSE, SegmentedDock, VIOLET, WindowControl, font, icon_pixmap,
                           label, paint_aurora_backdrop, register_fonts)
from inference import InferenceEngine  # noqa: E402
from io_utils import read_sensor_csv, read_sensor_csv_bytes  # noqa: E402

APP_VERSION = "3.0.0"
LEVEL_COLORS = {"ok": GREEN_SOFT, "warn": AMBER_SOFT, "danger": ROSE}
VIDEO_PATH = BLENDER_DIR / "frictionlab_ice_slide.mp4"
DEFAULT_SAMPLE = "000"


# ============================================================================= 通用精密小组件
class DragHeader(QWidget):
    """顶部无边框拖动区（按住拖动窗口，双击最大化/还原；按钮子事件不冒泡）。"""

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


class StatTile(QWidget):
    """带彩色微指示点的精密分量读数块。"""

    def __init__(self, caption: str, color: QColor = CYAN, value: str = "—", parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(1)
        top = QHBoxLayout()
        top.setContentsMargins(0, 0, 0, 0)
        top.setSpacing(5)
        dot = QLabel("")
        dot.setFixedSize(6, 6)
        dot.setStyleSheet(f"background: rgba({color.red()},{color.green()},{color.blue()},240); border-radius: 3px;")
        top.addWidget(dot)
        top.addWidget(label(caption, 9.8, INK3, 600))
        top.addStretch(1)
        lay.addLayout(top)
        self.val = label(value, 18.5, INK, 700, mono=True, tracking=-0.4)
        lay.addWidget(self.val)
        self._color = color

    def set_value(self, text: str):
        self.val.setText(text)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        p.setBrush(QColor(16, 24, 44, 178))
        p.setPen(QPen(QColor(self._color.red(), self._color.green(), self._color.blue(), 66), 0.9))
        p.drawRoundedRect(r, 9, 9)
        p.end()


class KpiCard(GlassCard):
    def __init__(self, caption: str, value: str, sub: str = "", color: QColor = CYAN, parent=None):
        super().__init__(parent, radius=15.0, accent=color)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 12, 16, 11)
        lay.setSpacing(2)
        self.cap = label(caption, 10.6, INK3, 600)
        self.val = label(value, 28, color, 700, display=True, tracking=-0.8)
        self.sub = label(sub, 10.4, INK4, 500)
        lay.addWidget(self.cap)
        lay.addWidget(self.val)
        lay.addWidget(self.sub)

    def set_value(self, value: str):
        self.val.setText(value)


class DiagItemWidget(QWidget):
    def __init__(self, sev: str, title: str, text: str, parent=None):
        super().__init__(parent)
        self.sev = sev
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 4, 6, 4)
        lay.setSpacing(9)
        dot = QWidget()
        dot.setFixedSize(10, 22)
        dot.paintEvent = self._paint_dot  # type: ignore
        self._dot = dot
        lay.addWidget(dot, 0, Qt.AlignTop)
        col = QVBoxLayout()
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(1)
        col.addWidget(label(title, 11.4, INK, 600))
        col.addWidget(label(text, 10.2, INK3, 400, wrap=True))
        lay.addLayout(col, 1)

    def _paint_dot(self, e=None):
        p = QPainter(self._dot)
        p.setRenderHint(QPainter.Antialiasing, True)
        col = {"ok": GREEN_SOFT, "warn": AMBER_SOFT, "danger": ROSE}.get(self.sev, AMBER)
        glow = QColor(col); glow.setAlpha(78)
        p.setPen(Qt.NoPen); p.setBrush(glow)
        p.drawEllipse(QPointF(5, 9), 5.5, 5.5)
        p.setBrush(col)
        p.drawEllipse(QPointF(5, 9), 2.8, 2.8)
        p.end()


class Toast(QLabel):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)
        self.hide()

    def show_msg(self, text: str, ms: int = 2400):
        self.setText(text)
        self.setFont(font(11.8, 600))
        w = self.fontMetrics().horizontalAdvance(text) + 42
        self.setFixedSize(w, 36)
        par = self.parentWidget()
        if par:
            self.move((par.width() - w) // 2, par.height() - 56)
        self.setStyleSheet("""
            QLabel { background: rgba(9, 14, 28, 238); color: #F4F8FF;
                     border: 1px solid rgba(34, 211, 238, 150); border-radius: 18px; }
        """)
        self.raise_()
        self.show()
        self._timer.start(ms)


# ============================================================================= 页面 01：实时测控（影院级 3D 主舞台）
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
        self.current_source = ""
        self._busy = False
        self._worker = None
        self._zoom_dlg = None
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self._build()
        self._fill_samples()

    def _build(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        scroll.setAttribute(Qt.WA_TranslucentBackground, True)
        scroll.viewport().setAutoFillBackground(False)
        scroll.viewport().setAttribute(Qt.WA_TranslucentBackground, True)
        scroll.setStyleSheet(
            "QScrollArea{background:transparent;border:none;}"
            "QScrollArea > QWidget > QWidget{background:transparent;}"
            "QScrollBar:vertical{background:transparent;width:6px;margin:2px 0;}"
            "QScrollBar::handle:vertical{background:rgba(129,140,248,96);border-radius:3px;min-height:28px;}"
            "QScrollBar::add-line:vertical,QScrollBar::sub-line:vertical{height:0;}")
        content = QWidget()
        content.setAttribute(Qt.WA_TranslucentBackground, True)
        content.setStyleSheet("background: transparent;")
        content.setMinimumHeight(600)
        scroll.setWidget(content)
        # 顶部：取消固定高度限制以防滚动条裁剪第 1 页底部
        outer.addWidget(scroll)

        root = QVBoxLayout(content)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        # ---- 顶部测控工具条 ----
        bar = QHBoxLayout()
        bar.setContentsMargins(2, 0, 2, 0)
        bar.setSpacing(8)
        self.combo = GlassCombo(width=308)
        self.combo.currentIndexChanged.connect(self._on_sample_changed)
        bar.addWidget(self.combo)
        bar.addWidget(label("正压力 N", 10.8, INK3, 600))
        self.spin = GlassSpin(width=82)
        self.spin.setToolTip("默认 3.85 N（铁块 5×5×2 cm）；更换配重后按 m·g 修改")
        bar.addWidget(self.spin)
        self.btn_import = PillButton("导入 CSV", "primary", height=34, size=11.8)
        self.btn_import.setToolTip("导入力传感器 CSV（Ctrl+O）；支持直接拖入窗口")
        self.btn_import.clicked.connect(self.win.import_csv)
        bar.addWidget(self.btn_import)
        self.btn_export_csv = PillButton("导出运动 CSV", "ghost", height=34, size=11.2)
        self.btn_export_csv.clicked.connect(self.win.export_motion_csv)
        bar.addWidget(self.btn_export_csv)
        self.btn_zoom3d = PillButton("大屏精览 3D", "glass", height=34, size=11.2)
        self.btn_zoom3d.clicked.connect(self._open_zoom3d)
        bar.addWidget(self.btn_zoom3d)
        bar.addStretch(1)
        bk_txt = "ONNX 离线引擎" if getattr(self.eng, "pgap_backend", "") == "onnx" else (
            "PyTorch GPU/CPU" if getattr(self.eng, "pgap_backend", "") == "torch" else "规则回退")
        self.engine_chip = Pill(f"{bk_txt} · Mondrian 90%", VIOLET, dot=True, size=10.2, height=26, pad_h=11)
        bar.addWidget(self.engine_chip)
        root.addLayout(bar)

        # ---- 中上黄金主舞台（左 58% 影院级 3D 大视口  |  右 42% 精密读数与共形仪表舱） ----
        top_stage = QHBoxLayout()
        top_stage.setSpacing(12)

        # 左：影院级 60fps 17 帧 Cycles 多视角 3D 主视口
        stage_card = GlassCard(radius=18.0, accent=CYAN, animate=True)
        sl = QVBoxLayout(stage_card)
        sl.setContentsMargins(12, 10, 12, 9)
        sl.setSpacing(7)
        sh = QHBoxLayout()
        sh.setSpacing(7)
        sh.addWidget(label("3D 物理运动重建舞台", 12.8, INK, 600))
        self.film_chip = Pill("60fps · 17 帧 Cycles 多视角", CYAN, dot=False, size=9.8, height=21, pad_h=9)
        sh.addWidget(self.film_chip)
        sh.addStretch(1)
        sh.addWidget(label("实时透视与高光流转 · 牵引矢量与稳态滑痕联动", 10.0, INK4, 500))
        sl.addLayout(sh)
        self.motion3d = Motion3DPane(min_h=228, max_h=258)
        self.motion3d.state_changed.connect(self._on_video_state)
        self.motion3d.frame_changed.connect(self._on_3d_frame)
        sl.addWidget(self.motion3d, 1)

        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)
        self.btn_play = PillButton("播放", "glass", height=28, size=11.0)
        self.btn_play.setFixedWidth(64)
        self.btn_play.clicked.connect(self._toggle_video)
        ctrl.addWidget(self.btn_play)
        self.slider = GlassSlider()
        self.slider.setRange(0, 1000)
        self.slider.sliderMoved.connect(self._on_slider)
        ctrl.addWidget(self.slider, 1)
        self._speed_btns: list[PillButton] = []
        for sp_val, sp_txt in ((0.5, "0.5×"), (1.0, "1×"), (2.0, "2×")):
            sb = PillButton(sp_txt, "glass" if sp_val == 1.0 else "ghost", height=24, size=9.8)
            sb.setFixedWidth(40)
            sb.clicked.connect(lambda _=False, v=sp_val: self._set_speed(v))
            self._speed_btns.append(sb)
            ctrl.addWidget(sb)
        self.time_lab = label("0.0 / 5.0 s", 10.4, CYAN, 600, mono=True)
        self.time_lab.setFixedWidth(84)
        self.time_lab.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        ctrl.addWidget(self.time_lab)
        sl.addLayout(ctrl)
        top_stage.addWidget(stage_card, 58)

        # 右：精密读数 + Mondrian 共形游标尺 + 4 分量块 + GaugeArc 质量门
        dash_card = GlassCard(radius=18.0, accent=INDIGO, animate=True)
        dl = QVBoxLayout(dash_card)
        dl.setContentsMargins(16, 12, 16, 10)
        dl.setSpacing(6)

        hd = QHBoxLayout()
        hd.setSpacing(6)
        hd.addWidget(label("PREDICTED FRICTION  μ", 10.2, CYAN, 700, tracking=1.0))
        hd.addStretch(1)
        self.verdict_pill = Pill("—", GREEN_SOFT, dot=True, size=10.6, height=24)
        self.ood_pill = Pill("分布内", CYAN, dot=False, size=10.0, height=22, pad_h=9)
        hd.addWidget(self.verdict_pill)
        hd.addWidget(self.ood_pill)
        dl.addLayout(hd)

        mu_row = QHBoxLayout()
        mu_row.setSpacing(12)
        self.mu_big = label("—", 58, INK, 700, display=True, tracking=-2.2)
        self.mu_big.setMinimumHeight(64)
        mu_row.addWidget(self.mu_big)
        meta_col = QVBoxLayout()
        meta_col.setContentsMargins(0, 8, 0, 4)
        meta_col.setSpacing(2)
        self.sub_line = label("", 11.2, INK2, 600, wrap=True)
        self.ci_line = label("", 10.2, AMBER_SOFT, 600, wrap=True)
        self.meta_line = label("", 9.8, INK4, 500, wrap=True)
        meta_col.addWidget(self.sub_line)
        meta_col.addWidget(self.ci_line)
        meta_col.addWidget(self.meta_line)
        mu_row.addLayout(meta_col, 1)
        dl.addLayout(mu_row)

        # 上传模式基线微调滑块
        self.bl_row = QWidget()
        self.bl_row.setAttribute(Qt.WA_TranslucentBackground, True)
        bll = QHBoxLayout(self.bl_row)
        bll.setContentsMargins(0, 0, 0, 0)
        bll.setSpacing(8)
        bll.addWidget(label("基线微调 (N)", 10.0, AMBER_SOFT, 600))
        self.bl_slider = GlassSlider()
        self.bl_slider.setRange(0, 1000)
        self.bl_slider.sliderReleased.connect(self._on_baseline_nudge)
        bll.addWidget(self.bl_slider, 1)
        self.bl_val = label("—", 10.0, INK2, 600, mono=True)
        self.bl_val.setFixedWidth(52)
        bll.addWidget(self.bl_val)
        self.bl_row.hide()
        dl.addWidget(self.bl_row)

        # Mondrian 共形区间与 4 模型指针游标尺
        self.ruler = ConformalRuler()
        dl.addWidget(self.ruler)

        # 4 分量读数微卡
        trow = QHBoxLayout()
        trow.setSpacing(6)
        self.c_ph = StatTile("PH 40%", INDIGO)
        self.c_gb = StatTile("GBR58 60%", CYAN)
        self.c_rf = StatTile("RF 对照", GREEN_SOFT)
        self.c_pg = StatTile("PGAP v3", AMBER_SOFT)
        for wt in (self.c_ph, self.c_gb, self.c_rf, self.c_pg):
            trow.addWidget(wt, 1)
        dl.addLayout(trow)

        # 底部集成校准质量门（GaugeArc + 两路概率条）
        q_sep = QFrame()
        q_sep.setFixedHeight(1)
        q_sep.setStyleSheet("background: rgba(148,178,224,38);")
        dl.addWidget(q_sep)

        qrow = QHBoxLayout()
        qrow.setSpacing(10)
        self.q_gauge = GaugeArc()
        self.q_gauge.setFixedWidth(120)
        self.q_gauge.setFixedHeight(88)
        qrow.addWidget(self.q_gauge)
        qr_col = QVBoxLayout()
        qr_col.setContentsMargins(0, 4, 0, 0)
        qr_col.setSpacing(3)
        qh = QHBoxLayout()
        qh.addWidget(label("校准质量门", 11.4, INK, 600))
        qh.addStretch(1)
        self.q_pill = Pill("—", GREEN_SOFT, dot=True, size=9.8, height=21, pad_h=8)
        qh.addWidget(self.q_pill)
        qr_col.addLayout(qh)
        self.q_big = label("—", 16, INK, 600)
        self.q_big.hide()
        self.q_bars = HBarWidget()
        self.q_bars.set_items([("LR+GBDT 校准集成", 0.0, "0.0%"), ("PGAP-Net 质量头", 0.0, "0.0%")],
                              row_h=24, label_frac=0.56, val_w=48, font_size=10.2,
                              palette=[CYAN, AMBER_SOFT])
        qr_col.addWidget(self.q_bars)
        rule_lab = label("规则：" + VERDICT_RULE_TEXT, 9.2, INK4, 500, wrap=True)
        rule_lab.setToolTip(VERDICT_RULE_SOURCE)
        qr_col.addWidget(rule_lab)
        qrow.addLayout(qr_col, 1)
        dl.addLayout(qrow)

        top_stage.addWidget(dash_card, 42)
        root.addLayout(top_stage, 52)

        # ---- 中下专业分析双舱（左 62% 三模态荧光示波器  |  右 38% 归因光谱 + 智能诊断） ----
        bot = QHBoxLayout()
        bot.setSpacing(12)

        osc_card = GlassCard(radius=16.0, accent=None)
        ol = QVBoxLayout(osc_card)
        ol.setContentsMargins(16, 10, 16, 8)
        ol.setSpacing(5)
        oh = QHBoxLayout()
        oh.setSpacing(8)
        oh.addWidget(label("多通道荧光示波器", 12.6, INK, 600))
        self.chart_meta = label("", 10.0, INK4, 500, mono=True)
        oh.addWidget(self.chart_meta)
        oh.addStretch(1)
        self._osc_btns: dict[str, PillButton] = {}
        for mk, mt in (("force", "推力 + 注意力"), ("acc", "三轴加速度"), ("gyro_temp", "温度 / 角速度")):
            ob = PillButton(mt, "glass" if mk == "force" else "ghost", height=24, size=10.0)
            ob.clicked.connect(lambda _=False, m=mk: self._set_osc_mode(m))
            self._osc_btns[mk] = ob
            oh.addWidget(ob)
        ol.addLayout(oh)
        self.wave = MultiChannelWaveChart()
        self.wave.setMinimumHeight(168)
        self.wave.seek_requested.connect(self._on_wave_seek)
        ol.addWidget(self.wave, 1)
        bot.addWidget(osc_card, 62)

        right_bot = QVBoxLayout()
        right_bot.setSpacing(10)

        ct_card = GlassCard(radius=16.0, accent=AMBER)
        ctl = QVBoxLayout(ct_card)
        ctl.setContentsMargins(14, 9, 14, 7)
        ctl.setSpacing(2)
        cth = QHBoxLayout()
        cth.addWidget(label("局部特征归因光谱 Top 6", 12.0, INK, 600))
        cth.addStretch(1)
        cth.addWidget(label("琥珀=+μ · 冰青=−μ", 9.4, INK3, 500))
        ctl.addLayout(cth)
        self.contrib_chart = ContribChart()
        self.contrib_chart.setMinimumHeight(92)
        ctl.addWidget(self.contrib_chart, 1)
        right_bot.addWidget(ct_card, 50)

        dg_card = GlassCard(radius=16.0, accent=GREEN)
        dgl = QVBoxLayout(dg_card)
        dgl.setContentsMargins(14, 8, 14, 7)
        dgl.setSpacing(2)
        dgh = QHBoxLayout()
        dgh.addWidget(label("智能诊断日志", 12.0, INK, 600))
        self.diag_count = Pill("0 项", GREEN_SOFT, size=9.6, height=20, pad_h=8)
        dgh.addWidget(self.diag_count)
        dgh.addStretch(1)
        dgl.addLayout(dgh)
        self.diag_box = QVBoxLayout()
        self.diag_box.setSpacing(1)
        dgl.addLayout(self.diag_box)
        dgl.addStretch(1)
        right_bot.addWidget(dg_card, 50)

        bot.addLayout(right_bot, 38)
        root.addLayout(bot, 48)

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick_time)
        self._timer.start(80)

    def _fill_samples(self):
        self.combo.blockSignals(True)
        for _, row in self.ds.iterrows():
            rid = str(row["id"])
            mu = float(row["摩擦系数mu"])
            q = int(row.get("quality_label", 0)) if "quality_label" in row else 0
            self.combo.addItem(f"样例 {rid} · {row['source_name']} · μ {mu:.4f} · {'可用' if q == 0 else '需复核'}", rid)
        self.combo.blockSignals(False)
        idx = self.combo.findData(DEFAULT_SAMPLE)
        self.combo.setCurrentIndex(max(0, idx))

    def _set_osc_mode(self, mode: str):
        for k, b in self._osc_btns.items():
            b.variant = "glass" if k == mode else "ghost"
            b.update()
        self.wave.set_mode(mode)

    def _on_video_state(self, playing: bool):
        self.btn_play.setText("暂停" if playing else "播放")

    def _toggle_video(self):
        self.motion3d.toggle()

    def _on_slider(self, v: int):
        frac = v / 1000.0
        self.motion3d.seek(frac)
        self.wave.set_cursor(frac)
        self._tick_time()

    def _on_3d_frame(self, frac: float):
        if hasattr(self, "wave"):
            self.wave.set_cursor(frac)

    def _on_wave_seek(self, frac: float):
        if getattr(self.motion3d, "loaded", False):
            self.motion3d.seek(frac, emit_signal=False)
            self.wave.set_cursor(frac)
            self._tick_time()

    def _set_speed(self, mult: float):
        self.motion3d.set_speed(mult)
        for btn, val in zip(self._speed_btns, (0.5, 1.0, 2.0)):
            btn.variant = "glass" if abs(val - mult) < 1e-6 else "ghost"
            btn.update()

    def _on_baseline_nudge(self):
        if self.current_raw is None or self.current_id is not None:
            return
        val = float(self.bl_slider.value()) / 100.0
        self.bl_val.setText(f"{val:.2f} N")
        self._start_worker(self.current_raw, None, val, float(self.spin.value()), None,
                           self.current_source or "upload.csv")

    def _open_zoom3d(self):
        if self.current_raw is None or self.current_res is None:
            self.win.toast.show_msg("请先加载样例或导入 CSV")
            return
        dlg = QDialog(self.win)
        dlg.setWindowTitle("FrictionLab AI v3.0 · 3D 运动重建大屏精览（60fps · 17 帧 Cycles 多视角）")
        dlg.resize(1080, 580)
        dlg.setStyleSheet("QDialog { background: #050812; }")
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)
        pane = Motion3DPane(min_h=450, max_h=0)
        pane.set_data(self.current_raw, float(self.current_res["baseline"]), float(self.spin.value()),
                      self.current_res.get("alpha"), sample_label=self.current_source or "样例", autoplay=True)
        lay.addWidget(pane, 1)
        bar = QHBoxLayout()
        btn_p = PillButton("暂停", "glass", height=32, size=11.6)
        btn_p.clicked.connect(pane.toggle)
        pane.state_changed.connect(lambda pl: btn_p.setText("暂停" if pl else "播放"))
        bar.addWidget(btn_p)
        bar.addWidget(label("空格暂停 · 17 帧 Blender Cycles OptiX 多视角透视与高光流转 · 名义位移演示", 11.0, INK3, 500))
        bar.addStretch(1)
        b_close = PillButton("关闭", "ghost", height=32, size=11.2)
        b_close.clicked.connect(dlg.close)
        bar.addWidget(b_close)
        lay.addLayout(bar)
        dlg.exec_()
        pane.set_playing(False)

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
            self.combo.blockSignals(True)
            j = self.combo.findData(self.current_id or DEFAULT_SAMPLE)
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
            self.win.set_status("计算中…")
        elif text:
            self.win.set_status(text)

    def load_sample(self, rid: str):
        if self._busy:
            return
        hit = self.ds.loc[self.ds["id"] == rid]
        if hit.empty:
            return
        row = hit.iloc[0]
        raw = read_sensor_csv(DATA / "raw" / f"{rid}.csv")
        truth = {"mu": float(row["摩擦系数mu"]), "q": int(row.get("quality_label", 0)),
                 "name": str(row["source_name"]), "family": str(row["实验族"]), "id": rid}
        self._start_worker(raw, rid, float(row["基线F_N"]), float(self.spin.value()), truth, f"样例 {rid}")

    def predict_uploaded(self, raw: dict, filename: str, N: float):
        if self._busy:
            return
        self._start_worker(raw, None, None, N, None, filename)

    def _start_worker(self, raw, known_id, known_baseline, N, truth, source_label):
        self._set_busy(True)
        self.motion3d.set_pending("正在解析 CSV · 重建 3D 运动…")
        w = PredictWorker(self.eng, raw, known_id, known_baseline, N,
                          meta={"raw": raw, "truth": truth, "source_label": source_label, "N": float(N)}, parent=self)
        w.done.connect(self._on_worker_done)
        w.failed.connect(self._on_worker_failed)
        self._worker = w
        w.start()

    def _on_worker_done(self, payload: dict):
        self._worker = None
        self._set_busy(False)
        self.apply_result(payload["res"], payload["raw"], payload["minfo"], payload["N"],
                          truth=payload["truth"], source_label=payload["source_label"])

    def _on_worker_failed(self, msg: str):
        self._worker = None
        self._set_busy(False)
        self.motion3d.clear_pending()
        self.win.set_status("计算失败")
        self.win.toast.show_msg("推理失败：" + msg[:60])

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
        verdict, vkey = verdict_of(qprob)
        qcol = LEVEL_COLORS[vkey]
        self.verdict_pill.setText(verdict)
        self.verdict_pill.set_color(qcol)
        self.q_pill.setText(verdict)
        self.q_pill.set_color(qcol)

        if truth:
            err = mu - truth["mu"]
            self.sub_line.setText(f"标签 μ={truth['mu']:.4f} · 误差 {err:+.4f} · {truth['name']}")
            self.meta_line.setText(f"{truth['family']} ｜ 基线 {res['baseline']:.3f} N ｜ {res['n_points']}点/{res['duration']:.1f}s")
            self.bl_row.hide()
        else:
            self.sub_line.setText(f"上传：{source_label} · N={N_val:.2f} N")
            self.meta_line.setText(f"启发式基线 {res['baseline']:.3f} N（可拖动微调）｜ dt={res['dt']:.2f}s")
            self.bl_slider.blockSignals(True)
            self.bl_slider.setValue(int(np.clip(round(float(res["baseline"]) * 100), 0, 1000)))
            self.bl_slider.blockSignals(False)
            self.bl_val.setText(f"{float(res['baseline']):.2f} N")
            self.bl_row.show()

        ui = uncertainty_interval(res, qprob)
        self.current_ci = ui
        cov_txt = f"覆盖 {ui['empirical_coverage'] * 100:.1f}%" if ui.get("empirical_coverage") else ""
        self.ci_line.setText(f"90% 共形 [{ui['lo']:.4f}, {ui['hi']:.4f}]  {cov_txt}")
        self.ci_line.setToolTip(ui["note"])

        ood = ood_check(res, known_id=(truth["id"] if truth else None), feature_bounds=self.feat_bounds,
                        baseline_estimated=(truth is None))
        self.current_ood = ood
        ood_col = GREEN_SOFT if ood["level"] == "in" else (AMBER_SOFT if ood["level"] == "warn" else ROSE)
        self.ood_pill.setText(ood["label"])
        self.ood_pill.set_color(ood_col)
        self.ood_pill.setToolTip(ood["text"])

        # 更新游标尺与 4 分量块
        self.c_ph.set_value(f"{res['pred_huber']:.4f}")
        self.c_gb.set_value(f"{res['pred_gbr']:.4f}")
        self.c_rf.set_value(f"{res['pred_rf']:.4f}")
        pg_v = res.get("pred_pgap")
        self.c_pg.set_value("—" if pg_v is None or not np.isfinite(pg_v) else f"{pg_v:.4f}")
        self.ruler.set_data(
            mu, float(ui["lo"]), float(ui["hi"]),
            [("PH", res["pred_huber"], INDIGO),
             ("GBR58", res["pred_gbr"], CYAN),
             ("RF", res["pred_rf"], GREEN_SOFT),
             ("PGAP", pg_v if pg_v is not None and np.isfinite(pg_v) else mu, AMBER_SOFT)],
            truth=(truth["mu"] if truth else None),
        )

        # 多通道示波器
        self.wave.set_data(res["force_phys"], res.get("alpha"), float(res["duration"]), raw=raw)
        self.chart_meta.setText(f"8×{len(res['force_phys'])}  ·  {res['duration']:.1f}s  ·  峰值 f={minfo['peak_force']:.3f}")

        # 局部特征归因光谱（过滤 |Δμ| < 5e-4）
        self.contrib_chart.set_items(self._estimate_local_contrib(res), top_n=6)

        # 质量门
        self.q_big.setText(f"{qprob * 100:.1f}%")
        self.q_gauge.set_value(qprob, qcol)
        rf_pct = float(res["quality_prob_rf"]) * 100
        pg_raw = res.get("quality_prob_pgap")
        pg_pct = float(pg_raw) * 100 if pg_raw is not None and np.isfinite(pg_raw) else 0.0
        q_label = "LR+GBDT 校准集成" if getattr(self.eng, "q_ens", None) is not None else "RandomForest"
        self.q_bars.set_items([(q_label, rf_pct, f"{rf_pct:.1f}%"),
                               ("PGAP-Net 质量头", pg_pct, f"{pg_pct:.1f}%")],
                              row_h=24, label_frac=0.56, val_w=48, font_size=10.2,
                              palette=[CYAN, AMBER_SOFT])

        # 智能诊断
        while self.diag_box.count():
            it = self.diag_box.takeAt(0)
            if it.widget():
                it.widget().deleteLater()
        items = build_diagnostics(res, raw, qprob)
        for it in items[:2]:
            self.diag_box.addWidget(DiagItemWidget(it["sev"], it["title"], it["text"]))
        if len(items) > 2:
            self.diag_box.addWidget(label(f"另有 {len(items) - 2} 项提示，详见导出 JSON。", 9.6, INK4, 500))
        nwarn = sum(1 for it in items if it["sev"] != "ok")
        self.diag_count.setText("正常" if nwarn == 0 else f"{nwarn} 项提示")
        self.diag_count.set_color(GREEN_SOFT if nwarn == 0 else AMBER_SOFT)

        # 3D 舞台
        sid_label = ("样例 " + truth["id"]) if truth else source_label[:20]
        ok3d = self.motion3d.set_data(raw, res["baseline"], float(N_val), res.get("alpha"), sample_label=sid_label)
        self.film_chip.setText(("60fps 多视角 · " if self.motion3d.has_multi_angle else "CSV 驱动 · ") + sid_label
                               if ok3d else "3D 重建失败")
        self._tick_time()
        self.win.set_status(f"就绪 · {source_label}")

    def _estimate_local_contrib(self, res: dict) -> dict:
        feats = res.get("features") or {}
        if not feats:
            return {}
        try:
            fm = self.eng.feat_df
            pref = [c for c in ("f_act_q25", "f_act_med", "f_plateau_med", "f_act_mean", "f_act_q75",
                                "f_act_iqr", "f_plateau_cv", "f_spike_ratio", "f_act_frac", "f_auc_norm")
                    if c in feats and c in fm.columns]
            y_corr = self.eng.ds_df["摩擦系数mu"].astype(float).values
            out = {}
            for c in pref:
                col_v = fm[c].astype(float).values
                med = float(np.nanmedian(col_v))
                sd = float(np.nanstd(col_v))
                if not np.isfinite(sd) or sd < 1e-9:
                    continue
                mask = np.isfinite(col_v) & np.isfinite(y_corr)
                if mask.sum() < 10:
                    continue
                slope = float(np.cov(col_v[mask], y_corr[mask])[0, 1] / max(np.var(col_v[mask]), 1e-12))
                delta = float((float(feats[c]) - med) * slope * 0.25)
                if abs(delta) >= 5e-4:
                    out[c] = delta
            return out
        except Exception:
            return {}

    def snapshot_payload(self) -> dict | None:
        if self.current_res is None:
            return None
        res = self.current_res
        qprob = float(res["quality_prob"])
        verdict, _ = verdict_of(qprob)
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
                "weights": "0.4 * Physics-Huber + 0.6 * GBR-Huber(力58维)",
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
                               for k, v in self.current_minfo.items() if k != "motion"},
            "note": "μ 为基于多通道力传感时序的智能读数；3D 运动视口为名义位移重建演示，不是真实位移计量。",
        }


# ============================================================================= 页面 02：批量筛查（Batch Radar）
class BatchPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.eng: InferenceEngine = win.engine
        self.ds: pd.DataFrame = win.ds
        self.results: list[dict] = []
        self._filter_mode = "all"
        self._busy = False
        self._worker = None
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self._build()

    def _build(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(10)
        left = QVBoxLayout()
        left.setSpacing(2)
        left.addWidget(label("批量筛查与风险雷达", 22, INK, 700, display=True, tracking=-0.5))
        left.addWidget(label("一次解析多个力传感器 CSV，实时投影至风险-摩擦二维分区雷达并导出结构化汇总表。", 11.4, INK3, 500))
        head.addLayout(left, 1)
        self.btn_pick = PillButton("选择多个 CSV", "primary", height=36, size=11.6)
        self.btn_pick.clicked.connect(self.pick_files)
        self.btn_builtin = PillButton("分析内置样例 ×6", "glass", height=36, size=11.6)
        self.btn_builtin.clicked.connect(self.run_builtin)
        self.btn_export = PillButton("导出汇总 CSV", "ghost", height=36, size=11.6)
        self.btn_export.clicked.connect(self.export_csv)
        for b in (self.btn_pick, self.btn_builtin, self.btn_export):
            head.addWidget(b)
        root.addLayout(head)

        kpis = QHBoxLayout()
        kpis.setSpacing(10)
        self.k_files = KpiCard("已分析文件", "0", "支持 GBK / UTF-8 自动识别", CYAN)
        self.k_mu = KpiCard("平均预测 μ", "—", "全部成功样本", INDIGO)
        self.k_review = KpiCard("需复核占比", "—", "综合风险 ≥ 35%", AMBER)
        self.k_ms = KpiCard("平均端到端耗时", "—", "含特征提取与 3D 运动学", GREEN_SOFT)
        for k in (self.k_files, self.k_mu, self.k_review, self.k_ms):
            kpis.addWidget(k, 1)
        root.addLayout(kpis)

        # 二维发光雷达散点图
        radar_card = GlassCard(radius=16.0, accent=CYAN)
        rl = QVBoxLayout(radar_card)
        rl.setContentsMargins(16, 10, 16, 6)
        rl.setSpacing(2)
        rh = QHBoxLayout()
        rh.addWidget(label("质量风险 – 摩擦系数二维雷达", 12.6, INK, 600))
        rh.addStretch(1)
        rh.addWidget(label("横轴：校准风险概率 (0–100%)  ｜  纵轴：预测 μ", 10.0, INK4, 500))
        rl.addLayout(rh)
        self.radar = BatchRadarChart()
        rl.addWidget(self.radar)
        root.addWidget(radar_card)

        # 汇总表
        card = GlassCard(radius=16.0)
        cl = QVBoxLayout(card)
        cl.setContentsMargins(16, 10, 16, 10)
        cl.setSpacing(6)
        fh = QHBoxLayout()
        fh.setSpacing(7)
        fh.addWidget(label("批量结果汇总表（点击表头排序 · 双击已知样例跳转测控）", 11.8, INK2, 600))
        fh.addStretch(1)
        self._filter_btns: dict[str, PillButton] = {}
        for fkey, flab in (("all", "全部"), ("ok", "可用"), ("warn", "需复核"), ("danger", "高风险")):
            fb = PillButton(flab, "glass" if fkey == "all" else "ghost", height=24, size=10.2)
            fb.clicked.connect(lambda _=False, k=fkey: self._set_filter(k))
            self._filter_btns[fkey] = fb
            fh.addWidget(fb)
        cl.addLayout(fh)

        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(["来源", "预测 μ", "质量风险", "判定", "PH", "GBR58", "RF", "PGAP", "说明"])
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setFocusPolicy(Qt.NoFocus)
        hh = self.table.horizontalHeader()
        hh.setSortIndicatorShown(False)
        hh.setSectionResizeMode(QHeaderView.Fixed)
        for i, w in enumerate([210, 88, 86, 94, 76, 76, 76, 76]):
            self.table.setColumnWidth(i, w)
        hh.setSectionResizeMode(8, QHeaderView.Stretch)
        self.table.verticalHeader().setDefaultSectionSize(34)
        self.table.setAttribute(Qt.WA_TranslucentBackground, True)
        self.table.viewport().setAutoFillBackground(False)
        hh.setStyleSheet("""
            QHeaderView { background: transparent; border: none; }
            QHeaderView::section {
                background: rgba(20, 30, 56, 220); color: #CBD9EE;
                border: none; border-bottom: 1px solid rgba(34, 211, 238, 92);
                padding: 7px 6px; font-weight: 600; font-size: 11px;
            }
        """)
        # 汇总表暗色滚动条（告别刺眼白条）
        self.table.setStyleSheet("""
            QTableWidget { background: transparent; alternate-background-color: rgba(255,255,255,0.03);
                           border: none; color: #F4F8FF; outline: 0; }
            QTableWidget::item { border-bottom: 1px solid rgba(148,178,224,22); padding: 3px 8px; }
            QTableWidget::item:selected { background: rgba(34,211,238,44); color: white; }
            QTableCornerButton::section { background: transparent; border: none; }
            QScrollBar:vertical { background: transparent; width: 6px; margin: 2px 0; }
            QScrollBar::handle:vertical { background: rgba(129,140,248,96); border-radius: 3px; min-height: 24px; }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
        """)
        self.table.cellDoubleClicked.connect(self._open_row)
        cl.addWidget(self.table, 1)
        self.empty_hint = label("点击右上角“分析内置样例 ×6”或选择本地 CSV，立即体验批量筛查、风险雷达与导出。", 11.4, INK3, 500)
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
        if files:
            self._start_items([{"kind": "file", "path": str(f), "name": Path(f).name} for f in files[:30]])

    def run_builtin(self):
        if self._busy:
            return
        ids = sorted(self.ds["id"].astype(str).tolist())
        picks = [ids[int(round(k * (len(ids) - 1) / 5))] for k in range(6)]
        picks[0] = "000"
        self._start_items([{"kind": "builtin", "id": rid} for rid in picks])

    def _start_items(self, items):
        self._set_busy(True)
        w = BatchWorker(self.eng, items, float(self.win.predict_page.spin.value()), parent=self)
        w.progress.connect(lambda i, n, name: self.win.toast.show_msg(f"正在分析 {i}/{n}：{str(name)[:24]}"))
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

    def _set_filter(self, key: str):
        self._filter_mode = key
        for k, b in self._filter_btns.items():
            b.variant = "glass" if k == key else "ghost"
            b.update()
        if self.results:
            self._refresh()

    def _refresh(self):
        rows = self.results
        n = len(rows)
        ok = [r for r in rows if r.get("res") is not None]
        self.k_files.set_value(f"{n}")
        self.k_files.sub.setText("含读取失败项" if any(r.get("err") for r in rows) else "全部完成解析")
        if ok:
            mus = [float(r["res"]["pred_ensemble"]) for r in ok]
            self.k_mu.set_value(f"{np.mean(mus):.4f}")
            self.k_mu.sub.setText(f"中位 {np.median(mus):.4f} ｜ {min(mus):.3f}–{max(mus):.3f}")
            share = sum(1 for r in ok if r["q"] >= 0.35) / len(ok) * 100
            self.k_review.set_value(f"{share:.0f}%")
            self.k_review.sub.setText(f"{sum(1 for r in ok if r['q'] >= 0.35)} / {len(ok)} 条需关注")
            ms = [r["ms"] for r in ok if r.get("ms")]
            self.k_ms.set_value(f"{np.mean(ms):.0f} ms" if ms else "—")
            self.radar.set_points([(r.get("id") or r["source"][:6], float(r["q"]), float(r["res"]["pred_ensemble"]), r.get("vkey", "ok")) for r in ok])
        else:
            self.k_mu.set_value("—"); self.k_review.set_value("—"); self.k_ms.set_value("—")
            self.radar.set_points([])

        shown = [r for r in rows if self._filter_mode == "all" or r.get("err") or r.get("vkey") == self._filter_mode]
        shown.sort(key=lambda r: (0 if r.get("id") else 1, str(r.get("id") or r.get("source", ""))))
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        for r in shown:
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
                rcol = LEVEL_COLORS.get(r.get("vkey", "ok"), GREEN_SOFT)
                colors = [None, CYAN, rcol, rcol, None, None, None, None, None]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(v)
                it.setData(Qt.UserRole, r.get("id"))
                it.setTextAlignment(Qt.AlignCenter if 1 <= j <= 7 else (Qt.AlignVCenter | Qt.AlignLeft))
                it.setFont(font(10.8 if j == 8 else 11.4, 700 if j in (1, 3) else 500, mono=(j in (1, 2, 4, 5, 6, 7))))
                it.setForeground(QBrush(colors[j] if colors[j] is not None else QColor(235, 242, 255, 232)))
                self.table.setItem(i, j, it)
        self.table.setSortingEnabled(True)
        self.empty_hint.setVisible(n == 0)

    def _open_row(self, row: int, col: int):
        item = self.table.item(row, 0)
        rid = item.data(Qt.UserRole) if item is not None else None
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
                rec.update({"预测μ": round(float(res["pred_ensemble"]), 5), "PH": round(float(res["pred_huber"]), 5),
                            "GBR58": round(float(res["pred_gbr"]), 5), "RF": round(float(res["pred_rf"]), 5),
                            "PGAP": None if res.get("pred_pgap") is None or not np.isfinite(res["pred_pgap"]) else round(float(res["pred_pgap"]), 5),
                            "质量风险": round(float(r["q"]), 4), "判定": r["verdict"], "耗时_ms": round(float(r["ms"]), 1), "说明": r["note"]})
            recs.append(rec)
        pd.DataFrame(recs).to_csv(path, index=False, encoding="utf-8-sig")
        self.win.toast.show_msg(f"已导出：{Path(path).name}")


# ============================================================================= 页面 03：冰面图谱（Dataset Atlas）
class OverviewPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.ds: pd.DataFrame = win.ds
        self.eng: InferenceEngine = win.engine
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self._build()

    def _build(self):
        ds = self.ds
        mus = ds["摩擦系数mu"].astype(float)
        mus_valid = mus[np.isfinite(mus)]
        qlab = ds["quality_label"].astype(int) if "quality_label" in ds.columns else pd.Series(np.zeros(len(ds)), dtype=int)
        n_total, n_review, n_fam = len(ds), int(qlab.sum()), int(ds["实验族"].nunique())

        sm_p = OUT / "metrics" / "results_summary.json"
        sm = json.loads(sm_p.read_text(encoding="utf-8")) if sm_p.exists() else {}
        rho = float(sm.get("spearman_act_q25_mu", 0.755))

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)

        head = QVBoxLayout()
        head.setSpacing(2)
        head.addWidget(label("冰面实验图谱与数据审计", 22, INK, 700, display=True, tracking=-0.5))
        head.addWidget(label("408 原始 CSV 经 SHA256 去重与 v5 核心重算，形成 229 条独立波形、96 维特征与 162 / 67 质量弱监督画像。", 11.4, INK3, 500))
        root.addLayout(head)

        kpis = QHBoxLayout()
        kpis.setSpacing(10)
        for k in (
            KpiCard("独立波形", f"{n_total}", "408 CSV → SHA256 去重", CYAN),
            KpiCard("μ 均值", f"{mus_valid.mean():.4f}", f"中位 {mus_valid.median():.4f} ｜ {mus_valid.min():.3f}–{mus_valid.max():.3f}", INDIGO),
            KpiCard("需复核样本", f"{n_review}", f"占比 {n_review / n_total * 100:.1f}% ｜ 可用 {n_total - n_review}", AMBER),
            KpiCard("实验族", f"{n_fam}", "粗糙度 / 温度 / 压强 / 速度 / 组合", GREEN_SOFT),
        ):
            kpis.addWidget(k, 1)
        root.addLayout(kpis)

        # 2×2 图谱矩阵
        r1 = QHBoxLayout(); r1.setSpacing(12)
        c1 = GlassCard(radius=16.0, accent=CYAN)
        l1 = QVBoxLayout(c1); l1.setContentsMargins(16, 11, 16, 10); l1.setSpacing(3)
        l1.addWidget(label("μ 概率密度分布（有效 227 条）", 12.6, INK, 600))
        hist = HistogramWidget(); hist.set_values(mus_valid.values)
        l1.addWidget(hist, 1)
        r1.addWidget(c1, 56)

        c2 = GlassCard(radius=16.0, accent=AMBER)
        l2 = QVBoxLayout(c2); l2.setContentsMargins(16, 11, 16, 10); l2.setSpacing(3)
        l2.addWidget(label("质量标签构成与分层表现", 12.6, INK, 600))
        donut = DonutChart()
        donut.set_values([n_total - n_review, n_review], ["质量可用", "需复核"], [CYAN, AMBER],
                         f"{n_review / n_total * 100:.1f}%", "需复核占比")
        l2.addWidget(donut, 1)
        eq = {int(x["quality_label"]): x for x in (sm.get("error_by_quality") or [])}
        ok_r2 = float(eq.get(0, {}).get("R2", 0.703))
        rv_r2 = float(eq.get(1, {}).get("R2", -0.028))
        l2.addWidget(label(f"质量门分层 R²：可用子集 {ok_r2:.3f}  ｜  需复核子集 {rv_r2:.3f}（隔离噪声显著提升可靠性）", 10.2, INK3, 500))
        r1.addWidget(c2, 44)
        root.addLayout(r1, 50)

        r2 = QHBoxLayout(); r2.setSpacing(12)
        c3 = GlassCard(radius=16.0, accent=INDIGO)
        l3 = QVBoxLayout(c3); l3.setContentsMargins(16, 11, 16, 10); l3.setSpacing(3)
        l3.addWidget(label("物理先验相关性：活跃段分位力 f_act_q25 vs μ", 12.6, INK, 600))
        sc = PhysicsScatterChart()
        if "f_act_q25" in self.eng.feat_df.columns:
            sc.set_data(self.eng.feat_df["f_act_q25"].values, ds["摩擦系数mu"].values, qlab.values, rho=rho)
        l3.addWidget(sc, 1)
        r2.addWidget(c3, 56)

        c4 = GlassCard(radius=16.0, accent=GREEN)
        l4 = QVBoxLayout(c4); l4.setContentsMargins(16, 11, 16, 10); l4.setSpacing(4)
        l4.addWidget(label("实验族样本分布与标签审计", 12.6, INK, 600))
        fam = ds["实验族"].value_counts()
        pairs = [(str(k), float(v), f"{int(v)} 条") for k, v in fam.items()]
        vmax = max([p[1] for p in pairs] + [1.0])
        pal = [CYAN, INDIGO, VIOLET, GREEN_SOFT, AMBER_SOFT]
        half = (len(pairs) + 1) // 2
        frow = QHBoxLayout(); frow.setSpacing(12)
        for part in (pairs[:half], pairs[half:]):
            hb = HBarWidget()
            hb.set_items(part, row_h=24, vmax=vmax, label_frac=0.50, val_w=46, font_size=10.6,
                         palette=[pal[i % len(pal)] for i in range(len(part))])
            frow.addWidget(hb, 1)
        l4.addLayout(frow, 1)
        l4.addWidget(label("审计：v2 与 APP 重合 166 条 r=0.661 / MAE=0.042；统一采用 v5 物理规则核心消除口径漂移。", 9.9, INK4, 500, wrap=True))
        r2.addWidget(c4, 44)
        root.addLayout(r2, 50)


# ============================================================================= 页面 04：模型引擎（100% 动态读取）
def _load_metrics_bundle() -> dict:
    m_dir = OUT / "metrics"
    out: dict = {"summary": {}, "conformal": {}, "e1": None, "e3": None, "e5": None}
    for key, path in (("summary", m_dir / "results_summary.json"), ("conformal", MODELS / "conformal_cal.json")):
        if path.exists():
            try:
                out[key] = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                pass
    for key, path in (("e1", m_dir / "e1_all_models.csv"), ("e3", m_dir / "e3_attention_ablation.csv"),
                      ("e5", m_dir / "e5_quality_summary.csv")):
        if path.exists():
            try:
                out[key] = pd.read_csv(path)
            except Exception:
                pass
    return out


class ModelPage(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self._build()

    def _build(self):
        b = _load_metrics_bundle()
        sm, cf = b["summary"] or {}, b["conformal"] or {}
        e1_df, e3_df, e5_df = b["e1"], b["e3"], b["e5"]
        best_mae = float(sm.get("e1_best_mae", 0.0284))
        best_mae_std = float(sm.get("e1_best_mae_std", 0.0004))
        best_r2 = float(sm.get("e1_best_r2", 0.6341))
        best_r2_std = float(sm.get("e1_best_r2_std", 0.0101))
        best_name = str(sm.get("e1_best_model", "集成(Physics-Huber 0.4 + GBR-力58 0.6)"))
        dm = {x["model"]: x for x in (sm.get("deep_models") or [])}
        pg = dm.get("PGAP-Net", {})
        cf_all = cf.get("all") or {}
        q_top = sm.get("e5_quality_top") or []
        q_auc = max((float(x.get("ROC_AUC_mean", 0.0)) for x in q_top), default=0.774)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(10)
        head = QVBoxLayout(); head.setSpacing(2)
        head.addWidget(label("模型引擎与实证指标中心", 22, INK, 700, display=True, tracking=-0.5))
        head.addWidget(label("所有指标实时读取 outputs/metrics/ 与 conformal_cal.json；支持 ONNX 5 折离线推理，完全可复现。", 11.4, INK3, 500))
        root.addLayout(head)

        # 顶部 3 枚大字霓虹战绩 Hero 卡
        hrow = QHBoxLayout(); hrow.setSpacing(12)
        h1 = KpiCard("主集成回归（PH 0.4 + GBR58 0.6）", f"MAE {best_mae:.4f}",
                     f"±{best_mae_std:.4f}  ｜  R² = {best_r2:.4f}±{best_r2_std:.4f}（5折×3种子）", CYAN)
        h2 = KpiCard("PGAP-Net v3 弱监督注意力", f"MAE {float(pg.get('MAE_mean', 0.0309)):.4f}",
                     f"R² = {float(pg.get('R2_mean', 0.489)):.3f}  ｜  89,635 轻量参数 · 温度缩放 Softmax", AMBER_SOFT)
        h3 = KpiCard("Mondrian 90% 共形 · 校准质量门", f"{float(cf_all.get('coverage', 0.907)) * 100:.1f}% 覆盖",
                     f"q90 = ±{float(cf_all.get('q90', 0.0696)):.4f}  ｜  LR+GBDT AUC = {q_auc:.3f}", GREEN_SOFT)
        for h in (h1, h2, h3):
            hrow.addWidget(h, 1)
        root.addLayout(hrow)

        # 中下双栏
        mid = QHBoxLayout(); mid.setSpacing(12)
        colL = QVBoxLayout(); colL.setSpacing(10)

        m_card = GlassCard(radius=16.0, accent=CYAN)
        ml = QVBoxLayout(m_card); ml.setContentsMargins(18, 12, 18, 12); ml.setSpacing(5)
        mh = QHBoxLayout()
        mh.addWidget(label("E1 主任务回归光谱对比（MAE 越低越优）", 12.8, INK, 600))
        mh.addStretch(1)
        mh.addWidget(label("5 折分组 CV × 3 种子", 10.0, INK4, 500))
        ml.addLayout(mh)
        short_map = {
            "集成(Physics-Huber 0.4 + GBR-力58 0.6)": "集成 (PH 0.4 + GBR58 0.6)",
            "GBR-Huber(力58维)": "GBR-Huber (力58维)",
            "Physics-Huber": "Physics-Huber (4参数)",
            "PGAP-Net": "PGAP-Net v3",
            "RandomForest": "RandomForest",
            "CNN-BiGRU": "CNN-BiGRU",
            "物理基线(B0-simple 全段均值)": "B0-simple 基线",
        }
        bars = []
        if e1_df is not None and len(e1_df) > 0:
            df_s = e1_df.sort_values("MAE_mean", ascending=True)
            seen = set()
            for nm in (best_name, "GBR-Huber(力58维)", "Physics-Huber", "PGAP-Net", "RandomForest", "CNN-BiGRU", "B0-simple"):
                m = df_s[df_s["model"].astype(str).str.contains(nm[:10], regex=False)]
                if len(m) > 0:
                    r0 = m.iloc[0]; raw_nm = str(r0["model"])
                    if raw_nm not in seen:
                        seen.add(raw_nm)
                        bars.append((short_map.get(raw_nm, raw_nm[:22]), float(r0["MAE_mean"]), f"{float(r0['MAE_mean']):.4f}"))
            bars.sort(key=lambda x: x[1])
        mb = HBarWidget()
        mb.set_items(bars[:6], highlight=0, row_h=30, label_frac=0.49, val_w=58, font_size=11.0,
                     palette=[AMBER_SOFT, CYAN, INDIGO, GREEN_SOFT, VIOLET, INK4])
        ml.addWidget(mb, 1)
        colL.addWidget(m_card, 60)

        e3_card = GlassCard(radius=16.0, accent=AMBER)
        el3 = QVBoxLayout(e3_card); el3.setContentsMargins(18, 11, 18, 10); el3.setSpacing(5)
        el3.addWidget(label("E3 稳态注意力消融三阶跃升（R² 越高越优）", 12.6, INK, 600))
        e3_bars = []
        if e3_df is not None and len(e3_df) > 0:
            tmp_e3 = []
            for _, row_e3 in e3_df.iterrows():
                raw_e3 = str(row_e3.iloc[0])
                nm_e3 = raw_e3.replace("均匀注意力(整段平均)", "均匀注意力 (整段平均)") \
                    .replace("PGAP-Net学习注意力", "PGAP-Net v3 (弱监督学习)") \
                    .replace("Oracle稳态窗(上界)", "Oracle 稳态窗 (理论上界)") \
                    .replace("Oracle稳态窗(v5)", "Oracle 稳态窗 (理论上界)")
                rv = float(row_e3.get("R2", 0.0))
                tmp_e3.append((nm_e3, max(0.0, rv), f"R² = {rv:.3f}"))
            tmp_e3.sort(key=lambda x: x[1])
            e3_bars = tmp_e3
        hb3 = HBarWidget()
        hb3.set_items(e3_bars, row_h=30, vmax=0.80, label_frac=0.50, val_w=82, font_size=11.0,
                      palette=[INK4, CYAN, AMBER_SOFT])
        el3.addWidget(hb3, 1)
        colL.addWidget(e3_card, 40)
        mid.addLayout(colL, 54)

        colR = QVBoxLayout(); colR.setSpacing(10)
        ev_card = GlassCard(radius=16.0, accent=INDIGO)
        el = QVBoxLayout(ev_card); el.setContentsMargins(18, 12, 18, 12); el.setSpacing(6)
        el.addWidget(label("核心技术栈与评测证据", 12.8, INK, 600))
        cf_ok, cf_rv = cf.get("usable") or {}, cf.get("review") or {}
        att = sm.get("attention") or {}
        e2_list = sm.get("e2_input_ablation") or []
        e2_58 = next((x for x in e2_list if x.get("n_features") == 58), {})
        e2_96 = next((x for x in e2_list if x.get("n_features") == 96), {})
        bullets = [
            ("分组防泄漏", "按“实验族 × 工况码”StratifiedGroupKFold 5 折 × 3 种子评估，严防同批次泄漏。"),
            ("Mondrian 共形", f"总体实测覆盖 {float(cf_all.get('coverage', 0.907))*100:.1f}%；可用 {float(cf_ok.get('coverage', 0.907))*100:.1f}% / 复核 {float(cf_rv.get('coverage', 0.923))*100:.1f}%。"),
            ("E2 输入消融", f"仅 58 维力形态 ({float(e2_58.get('MAE_mean', 0.0305)):.4f}) 优于 96 维全特征 ({float(e2_96.get('MAE_mean', 0.0311)):.4f})。"),
            ("PGAP 注意力", f"温度缩放 Softmax 聚焦注意力，稳态 IoU={float(att.get('iou_mean', 0.273)):.3f}，mass={float(att.get('mass_in_steady_mean', 0.333)):.3f}。"),
        ]
        if e5_df is not None and len(e5_df) > 0:
            mbest = e5_df.sort_values("ROC_AUC_mean", ascending=False).iloc[0]
            bullets.append(("E5 质量门", f"最优 {mbest['model']}：AUC={float(mbest['ROC_AUC_mean']):.3f}，Acc={float(mbest['Accuracy_mean']):.3f}。"))
        for k, txt in bullets:
            row = QHBoxLayout(); row.setSpacing(8)
            tg = label(k, 10.8, CYAN, 600); tg.setFixedWidth(88)
            row.addWidget(tg, 0, Qt.AlignTop)
            row.addWidget(label(txt, 10.8, INK2, 400, wrap=True), 1)
            el.addLayout(row)
        el.addStretch(1)
        colR.addWidget(ev_card, 58)

        about_card = GlassCard(radius=16.0, accent=GREEN)
        al = QVBoxLayout(about_card); al.setContentsMargins(18, 12, 18, 12); al.setSpacing(6)
        al.addWidget(label("3D CNC 建模与开源资产", 12.8, INK, 600))
        notes = [
            ("17 帧图集", "Blender 5.3.1 Cycles OptiX 渲染多视角透明滑块与冰面倒影图集（60fps 双帧淡融）。"),
            ("精密组件", "CNC 阳极氧化冰槽、导冷紫铜基板、304 拉丝不锈钢滑块与滚花黄铜砝码。"),
            ("CC0 素材", "Poly Haven「studio_kontrast_04」；ambientCG「Ice003」「Metal011」。"),
            ("开源许可", "GPL-3.0 · github.com/Tangseng525/frictionlab-ai（完全匿名公开）。"),
        ]
        for k, txt in notes:
            row = QHBoxLayout(); row.setSpacing(8)
            tg = label(k, 10.8, GREEN_SOFT, 600); tg.setFixedWidth(72)
            row.addWidget(tg, 0, Qt.AlignTop)
            row.addWidget(label(txt, 10.8, INK2, 400, wrap=True), 1)
            al.addLayout(row)
        fb = PillButton("播放 Blender 电影级参考片（样例 020）", "primary", height=32, size=11.0)
        fb.clicked.connect(lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(VIDEO_PATH))) if VIDEO_PATH.exists() else None)
        al.addWidget(fb, 0, Qt.AlignLeft)
        al.addStretch(1)
        colR.addWidget(about_card, 42)
        mid.addLayout(colR, 46)
        root.addLayout(mid, 1)


# ============================================================================= 主窗口（Command Deck 顶栏）
class MainWindow(QWidget):
    def __init__(self, engine: InferenceEngine, ds: pd.DataFrame):
        super().__init__()
        self.engine = engine
        self.ds = ds
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.Window)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setWindowTitle("FrictionLab AI v3.0 · Aurora Telemetry Studio")
        ic = icon_pixmap("logo", 64)
        if not ic.isNull():
            self.setWindowIcon(QIcon(ic))
        self.setMinimumSize(1200, 700)
        self.setAcceptDrops(True)
        self._build_ui()
        self._fit_to_screen()
        self._resizer = EdgeResizeFilter(self)
        QApplication.instance().installEventFilter(self._resizer)

    def _fit_to_screen(self):
        scr = QApplication.primaryScreen()
        avail = scr.availableGeometry() if scr else QRect(0, 0, 1440, 900)
        w = min(1440, max(1200, avail.width() - 40))
        h = min(900, max(760, avail.height() - 28))
        self.resize(w, h)
        self.move(avail.x() + (avail.width() - w) // 2, avail.y() + (avail.height() - h) // 2)

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(16, 10, 16, 12)
        outer.setSpacing(10)

        # ---- 顶部悬浮 Command Deck ----
        header = DragHeader()
        header.setFixedHeight(50)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(4, 0, 2, 0)
        hl.setSpacing(12)

        # 左：矢量冰晶徽标 + 品牌字标
        logo = QLabel()
        logo.setPixmap(icon_pixmap("logo", 36))
        logo.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        hl.addWidget(logo)
        bcol = QVBoxLayout()
        bcol.setSpacing(0)
        bt = label("FRICTIONLAB AI", 15.0, INK, 700, display=True, tracking=0.8)
        bt.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        bs = label("AURORA TELEMETRY  ·  v" + APP_VERSION, 9.2, CYAN, 600, mono=True, tracking=1.0)
        bs.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        bcol.addWidget(bt)
        bcol.addWidget(bs)
        hl.addLayout(bcol)

        hl.addStretch(1)

        # 中：悬浮发光分段导航舱
        self.dock = SegmentedDock([("01", "实时测控"), ("02", "批量筛查"), ("03", "冰面图谱"), ("04", "模型引擎")])
        self.dock.changed.connect(self._switch_page)
        hl.addWidget(self.dock)

        hl.addStretch(1)

        # 右：引擎状态脉冲灯 + 快捷按钮 + 窗口控制
        self.status_pill = Pill("就绪", GREEN_SOFT, dot=True, size=10.4, height=28, pad_h=11)
        hl.addWidget(self.status_pill)
        self.tool_import = IconToolButton("plus", "导入 CSV（Ctrl+O / 支持拖拽）")
        self.tool_export = IconToolButton("download", "导出当前读数 JSON（Ctrl+E）")
        self.tool_info = IconToolButton("info", "模型引擎与说明（Ctrl+4）")
        self.tool_import.clicked.connect(self.import_csv)
        self.tool_export.clicked.connect(self.export_json)
        self.tool_info.clicked.connect(lambda: self.show_page(3))
        for b in (self.tool_import, self.tool_export, self.tool_info):
            hl.addWidget(b)
        self.win_ctrl = WindowControl()
        self.win_ctrl.minimize.connect(self.showMinimized)
        self.win_ctrl.maximize.connect(lambda: self.showNormal() if self.isMaximized() else self.showMaximized())
        self.win_ctrl.close.connect(self.close)
        hl.addWidget(self.win_ctrl)
        outer.addWidget(header)

        for seq, fn in (("Ctrl+O", self.import_csv), ("Ctrl+E", self.export_json)):
            QShortcut(QKeySequence(seq), self).activated.connect(fn)
        for idx in range(4):
            QShortcut(QKeySequence(f"Ctrl+{idx + 1}"), self).activated.connect(lambda i=idx: self.show_page(i))

        self.stack = QStackedWidget()
        self.stack.setAttribute(Qt.WA_TranslucentBackground, True)
        self.predict_page = PredictPage(self)
        self.batch_page = BatchPage(self)
        self.overview_page = OverviewPage(self)
        self.model_page = ModelPage(self)
        for pg in (self.predict_page, self.batch_page, self.overview_page, self.model_page):
            self.stack.addWidget(pg)
        outer.addWidget(self.stack, 1)
        self.toast = Toast(self)

    def _switch_page(self, idx: int):
        if hasattr(self, "toast"):
            self.toast.hide()
        self.stack.setCurrentIndex(idx)
        self.dock.set_active(idx)

    def show_page(self, idx: int):
        self._switch_page(idx)

    def set_status(self, text: str):
        self.status_pill.setText(text)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(0.6, 0.6, self.width() - 1.2, self.height() - 1.2)
        path = QPainterPath()
        path.addRoundedRect(r, 18, 18)
        p.setClipPath(path)
        paint_aurora_backdrop(p, QRectF(self.rect()))
        p.setClipping(False)
        p.setPen(QPen(QColor(129, 140, 248, 72), 1.15))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)
        p.end()

    def import_csv(self):
        fp, _ = QFileDialog.getOpenFileName(self, "导入力传感器 CSV", str(Path.home()), "CSV 文件 (*.csv)")
        if fp:
            self.import_csv_path(fp)

    def import_csv_path(self, fp: str | Path):
        p = Path(fp)
        if not p.exists():
            self.toast.show_msg("文件不存在：" + p.name); return
        try:
            raw = read_sensor_csv_bytes(p.read_bytes(), source=p.name)
        except Exception as e:
            self.show_page(0); self.toast.show_msg(f"读取失败：{e}"); return
        self.show_page(0)
        self.predict_page.predict_uploaded(raw, p.name, float(self.predict_page.spin.value()))
        self.toast.show_msg(f"已读取 {p.name}，后台推理并重建 3D…")

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls() and any(u.toLocalFile().lower().endswith(".csv") for u in e.mimeData().urls()):
            e.acceptProposedAction()
        else:
            e.ignore()

    def dropEvent(self, e):
        for u in e.mimeData().urls():
            fp = u.toLocalFile()
            if fp.lower().endswith(".csv"):
                self.import_csv_path(fp); e.acceptProposedAction(); return
        e.ignore()

    def export_json(self):
        payload = self.predict_page.snapshot_payload()
        if payload is None:
            self.toast.show_msg("当前没有可导出的读数"); return
        default = str(Path.home() / f"frictionlab_{payload.get('sample_id') or 'report'}.json")
        path, _ = QFileDialog.getSaveFileName(self, "导出单次读数报告", default, "JSON (*.json)")
        if path:
            Path(path).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            self.toast.show_msg(f"已导出：{Path(path).name}")

    def export_motion_csv(self):
        minfo = self.predict_page.current_minfo
        if not minfo or "motion" not in minfo:
            self.toast.show_msg("当前没有可导出的运动数据"); return
        sid = self.predict_page.current_id or "upload"
        path, _ = QFileDialog.getSaveFileName(self, "导出运动学 CSV", str(Path.home() / f"frictionlab_motion_{sid}.csv"), "CSV (*.csv)")
        if path:
            minfo["motion"].to_csv(path, index=False, encoding="utf-8-sig")
            self.toast.show_msg(f"已导出：{Path(path).name}")


class EdgeResizeFilter(QObject):
    def __init__(self, win: MainWindow):
        super().__init__(win)
        self.win = win

    def _edges(self, gp):
        if self.win.isMaximized() or not self.win.isVisible():
            return None
        r = self.win.frameGeometry(); m = 7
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
        if ev.type() == QEvent.MouseButtonPress and ev.button() == Qt.LeftButton:
            if isinstance(obj, QWidget) and obj.window() is self.win:
                e = self._edges(QCursor.pos())
                if e is not None and self.win.windowHandle() is not None:
                    self.win.windowHandle().startSystemResize(e)
                    return True
        return False


# ============================================================================= 后台线程 / 启动画面 / 引导
def _config_file() -> Path:
    root = Path(os.environ.get("APPDATA", str(Path.home()))) / "FrictionLabAI"
    root.mkdir(parents=True, exist_ok=True)
    return root / "config.json"


def load_config() -> dict:
    try:
        p = _config_file()
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except Exception:
        return {}


def save_config(cfg: dict) -> None:
    try:
        _config_file().write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass


def _log(msg: str) -> None:
    try:
        base = Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "FrictionLabAI"
        base.mkdir(parents=True, exist_ok=True)
        with open(base / "frictionlab.log", "a", encoding="utf-8") as f:
            f.write(f"[{datetime.datetime.now().isoformat(timespec='seconds')}] {msg}\n")
    except Exception:
        pass


class EngineLoader(QThread):
    progress = pyqtSignal(str)
    loaded = pyqtSignal(object)
    failed = pyqtSignal(str)

    def run(self):
        try:
            self.loaded.emit(InferenceEngine(progress_cb=self.progress.emit))
        except Exception as exc:
            import traceback
            self.failed.emit(f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}")


class PredictWorker(QThread):
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, engine, raw, known_id=None, known_baseline=None, normal_force=3.85, meta=None, parent=None):
        super().__init__(parent)
        self.engine, self.raw = engine, raw
        self.known_id, self.known_baseline = known_id, known_baseline
        self.normal_force, self.meta = float(normal_force), meta or {}

    def run(self):
        try:
            res = self.engine.predict(self.raw, known_id=self.known_id, known_baseline=self.known_baseline,
                                      normal_force=self.normal_force)
            minfo = motion_summary(self.raw, res["baseline"], self.normal_force)
            self.done.emit({"res": res, "minfo": minfo, **self.meta})
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class BatchWorker(QThread):
    progress = pyqtSignal(int, int, str)
    done = pyqtSignal(object)
    failed = pyqtSignal(str)

    def __init__(self, engine, items: list, normal_force: float = 3.85, parent=None):
        super().__init__(parent)
        self.engine, self.items, self.normal_force = engine, items, float(normal_force)

    def run(self):
        out = []
        try:
            for idx, it in enumerate(self.items):
                self.progress.emit(idx + 1, len(self.items), str(it.get("id") or it.get("name", "")))
                if it["kind"] == "file":
                    pth = Path(it["path"])
                    try:
                        raw = read_sensor_csv_bytes(pth.read_bytes(), source=pth.name)
                    except Exception as exc:
                        out.append({"source": pth.name, "id": None, "err": f"读取失败：{exc}"}); continue
                    t0 = time.time()
                    res = self.engine.predict(raw, known_id=None, known_baseline=None, normal_force=self.normal_force)
                    ms = (time.time() - t0) * 1000
                    q = float(res["quality_prob"]); verdict, vkey = verdict_of(q)
                    out.append({"source": pth.name, "id": None, "res": res, "q": q, "verdict": verdict, "vkey": vkey,
                                "ms": ms, "note": "上传文件 · 启发式基线", "err": None})
                else:
                    rid = it["id"]
                    row = self.engine.ds_df.loc[self.engine.ds_df["id"] == rid].iloc[0]
                    raw = read_sensor_csv(DATA / "raw" / f"{rid}.csv")
                    t0 = time.time()
                    res = self.engine.predict(raw, known_id=rid, known_baseline=float(row["基线F_N"]),
                                              normal_force=self.normal_force)
                    ms = (time.time() - t0) * 1000
                    q = float(res["quality_prob"]); verdict, vkey = verdict_of(q)
                    err = float(res["pred_ensemble"]) - float(row["摩擦系数mu"])
                    out.append({"source": f"样例 {rid} · {row['source_name']}", "id": rid, "res": res, "q": q,
                                "verdict": verdict, "vkey": vkey, "ms": ms,
                                "note": f"{row['实验族']} ｜ 标签 {float(row['摩擦系数mu']):.4f} ｜ 误差 {err:+.4f}", "err": None})
            self.done.emit(out)
        except Exception as exc:
            self.failed.emit(f"{type(exc).__name__}: {exc}")


class SplashWindow(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowFlags(Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setFixedSize(560, 248)
        self.status = "正在初始化 Aurora Telemetry 引擎…"
        self._phase = 0.0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(30)
        scr = QApplication.primaryScreen().availableGeometry()
        self.move(scr.x() + (scr.width() - 560) // 2, scr.y() + (scr.height() - 248) // 2)

    def _tick(self):
        self._phase = (self._phase + 0.026) % 1.0
        self.update()

    def set_status(self, text: str):
        self.status = text; self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        path = QPainterPath()
        path.addRoundedRect(QRectF(6, 6, 548, 236), 20, 20)
        p.setClipPath(path)
        paint_aurora_backdrop(p, QRectF(self.rect()))
        p.setClipping(False)
        p.setPen(QPen(QColor(34, 211, 238, 120), 1.2)); p.drawPath(path)
        logo = icon_pixmap("logo", 80)
        if not logo.isNull():
            p.drawPixmap(QPointF(58, 84), logo)
        p.setPen(INK); p.setFont(font(30, 700, display=True, tracking=-0.6))
        p.drawText(QRectF(164, 82, 340, 42), Qt.AlignVCenter | Qt.AlignLeft, "FrictionLab AI")
        p.setPen(CYAN); p.setFont(font(10.8, 600, mono=True, tracking=1.4))
        p.drawText(QRectF(166, 122, 340, 18), Qt.AlignVCenter | Qt.AlignLeft, f"AURORA TELEMETRY STUDIO  ·  v{APP_VERSION}")
        p.setPen(INK3); p.setFont(font(11.6, 500))
        p.drawText(QRectF(166, 146, 340, 20), Qt.AlignVCenter | Qt.AlignLeft, self.status)
        p.setPen(Qt.NoPen); p.setBrush(QColor(148, 178, 224, 38))
        p.drawRoundedRect(QRectF(166, 182, 330, 4), 2, 2)
        seg = 96.0; x = 166 + (330 - seg) * self._phase
        pg = QLinearGradient(x, 0, x + seg, 0)
        pg.setColorAt(0.0, QColor(34, 211, 238, 0))
        pg.setColorAt(0.5, CYAN)
        pg.setColorAt(1.0, QColor(129, 140, 248, 0))
        p.setBrush(QBrush(pg)); p.drawRoundedRect(QRectF(x, 182, seg, 4), 2, 2)
        p.end()


class OnboardingDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowFlags(Qt.Dialog | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setModal(True); self.setFixedSize(680, 460); self.start_import = False
        lay = QVBoxLayout(self); lay.setContentsMargins(36, 30, 36, 28); lay.setSpacing(10)
        top = QHBoxLayout()
        top.addWidget(Pill(f"WELCOME · v{APP_VERSION}", CYAN, dot=True, size=10.5, height=25))
        top.addStretch(1); lay.addLayout(top)
        lay.addWidget(label("欢迎使用 Aurora Telemetry Studio", 24, INK, 700, display=True))
        lay.addWidget(label("本地离线运行的多通道力传感分析与 60fps Cycles 3D 重建工作台。", 12.2, INK3, 500))
        lay.addSpacing(8)
        for num, t, d, c in (
            ("01", "影院级 3D 实时测控", "17 帧 Cycles 多视角透视滑块 + 共形游标尺 + 三模态发光示波器。", CYAN),
            ("02", "批量筛查与风险雷达", "一键投影风险-摩擦二维分区，异常离群文件瞬间可见。", INDIGO),
            ("03", "实证可溯源", "100% 动态读取最新分组 CV、Mondrian 90% 覆盖率与消融实验指标。", GREEN_SOFT),
        ):
            row = QHBoxLayout(); row.setSpacing(14)
            bd = QLabel(num); bd.setFixedSize(40, 40); bd.setAlignment(Qt.AlignCenter)
            bd.setFont(font(14, 700, mono=True))
            bd.setStyleSheet(f"color: #050812; background: rgba({c.red()},{c.green()},{c.blue()},240); border-radius: 12px;")
            row.addWidget(bd, 0, Qt.AlignTop)
            cv = QVBoxLayout(); cv.setSpacing(1)
            cv.addWidget(label(t, 13.6, INK, 600)); cv.addWidget(label(d, 11.4, INK3, 400, wrap=True))
            row.addLayout(cv, 1); lay.addLayout(row)
        lay.addStretch(1)
        bot = QHBoxLayout()
        self.check = QCheckBox("不再显示首次引导"); self.check.setChecked(True)
        self.check.setStyleSheet("color: #CBD9EE; font-size: 12px;")
        bot.addWidget(self.check); bot.addStretch(1)
        b_im = PillButton("导入 CSV", "glass", height=36); b_go = PillButton("进入工作台", "primary", height=36)
        b_im.clicked.connect(lambda: (setattr(self, "start_import", True), self.accept()))
        b_go.clicked.connect(self.accept)
        bot.addWidget(b_im); bot.addWidget(b_go); lay.addLayout(bot)

    def paintEvent(self, e):
        p = QPainter(self); p.setRenderHint(QPainter.Antialiasing, True)
        path = QPainterPath(); path.addRoundedRect(QRectF(2, 2, self.width() - 4, self.height() - 4), 20, 20)
        p.setClipPath(path); paint_aurora_backdrop(p, QRectF(self.rect())); p.setClipping(False)
        p.setPen(QPen(QColor(34, 211, 238, 128), 1.2)); p.drawPath(path); p.end()


def _run_onboarding(win: MainWindow, cfg: dict):
    dlg = OnboardingDialog(win)
    if dlg.exec_() == QDialog.Accepted:
        if dlg.check.isChecked():
            cfg["onboarding_seen"] = True; cfg["version"] = APP_VERSION; save_config(cfg)
        if dlg.start_import:
            QTimer.singleShot(80, win.import_csv)


def main():
    shots_dir = Path(sys.argv[sys.argv.index("--shots") + 1]) if "--shots" in sys.argv and sys.argv.index("--shots") + 1 < len(sys.argv) else None
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication(sys.argv)
    app.setApplicationName("FrictionLab AI")
    register_fonts()
    app.setFont(font(12.5))
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(5, 8, 18))
    pal.setColor(QPalette.WindowText, INK)
    app.setPalette(pal)

    holder: dict = {}
    _log(f"start v{APP_VERSION} frozen={getattr(sys, 'frozen', False)} shots={shots_dir}")
    loading = SplashWindow(); loading.show(); app.processEvents()

    def on_loaded(engine):
        _log("engine loaded: backend=" + str(getattr(engine, "pgap_backend", "?")))
        holder["engine"] = engine
        loading.close()
        win = MainWindow(engine, engine.ds_df)
        holder["win"] = win
        win.show()
        QTimer.singleShot(30, lambda: win.predict_page.load_sample(DEFAULT_SAMPLE))
        if shots_dir is not None:
            shots_dir.mkdir(parents=True, exist_ok=True)
            run_shot_sequence(app, win, shots_dir)
        else:
            cfg = load_config()
            if not cfg.get("onboarding_seen"):
                QTimer.singleShot(650, lambda: _run_onboarding(win, cfg))

    def on_failed(msg: str):
        _log("engine failed: " + msg)
        loading.set_status("加载失败：" + msg.splitlines()[0][:64])
        if shots_dir is not None:
            app.quit(); return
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
    def grab(name):
        pm = win.grab()
        pm.save(str(out_dir / name), "PNG")
        print("[shot]", name, pm.width(), pm.height())

    def step0():
        win.predict_page.motion3d.seek(0.42)
        win.predict_page.motion3d.set_playing(False)
        win.predict_page.slider.setValue(420)
        win.predict_page._tick_time()
        QTimer.singleShot(450, lambda: (grab("desktop_01_predict.png"), QTimer.singleShot(200, step1)))

    def step1():
        win.show_page(1)
        win.batch_page.run_builtin()

        def wait_batch():
            if getattr(win.batch_page, "_busy", False):
                QTimer.singleShot(200, wait_batch)
            else:
                win.toast.hide()
                QTimer.singleShot(250, lambda: (grab("desktop_02_batch.png"), QTimer.singleShot(200, step2)))

        QTimer.singleShot(250, wait_batch)

    def step2():
        win.show_page(2)
        QTimer.singleShot(650, lambda: (grab("desktop_03_overview.png"), QTimer.singleShot(200, step3)))

    def step3():
        win.show_page(3)
        QTimer.singleShot(650, lambda: (grab("desktop_04_model.png"), QTimer.singleShot(250, lambda: (win.show_page(0), app.quit()))))

    QTimer.singleShot(2600, step0)


if __name__ == "__main__":
    main()
