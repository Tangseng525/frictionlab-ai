# -*- coding: utf-8 -*-
"""FrictionLab AI v3.0 —— AURORA TELEMETRY STUDIO 精密科学仪器视觉系统。

视觉语言：深空黑曜石 (#050812) × 极光光谱 (冰川青 #22D3EE / 电光靛紫 #818CF8 /
熔岩琥珀金 #F59E0B / 翡翠绿 #10B981 / 珊瑚红 #FB7185)。

提供：
- 动态精密坐标点阵画布 + 四角极光氛围辉光；
- 锐利霓虹微光精密面板（GlassCard + 顶部彩色光谱光带 + 精密微角标）；
- 矢量几何冰晶徽标（logo_pixmap）与悬浮分段导航舱（SegmentedDock）；
- 震撼级科学仪器自绘组件：
  ConformalRuler（Mondrian 共形 90% 区间与 4 模型指针游标尺）
  MultiChannelWaveChart / WaveChart（推力+注意力 / 三轴加速度 / 温度+角速度 三模态荧光示波器）
  BatchRadarChart（质量风险-摩擦系数二维发光散点图）
  PhysicsScatterChart（f_act_q25 vs μ 物理相关散点与回归趋势图）
  GaugeArc（双层发光红黄绿分色刻弧）
  ContribChart（双极霓虹归因光谱）
  HistogramWidget（冰青→电光紫渐变柱 + 琥珀金 KDE 曲线）
  DonutChart（双环赛博发光渐变）
  HBarWidget（多色光谱水平条）
- 兼容现有单测与外部调用的 Motion3DPane、DragHeader、WindowControl、IconToolButton 等导出。
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
from PyQt5.QtCore import (QCoreApplication, QEasingCurve, QPointF, QRect, QRectF, QSize, Qt, QTimer,
                          QVariantAnimation, pyqtSignal)
from PyQt5.QtGui import (QBrush, QColor, QFont, QFontDatabase, QIcon, QLinearGradient, QPainter,
                         QPainterPath, QPen, QPixmap, QPolygonF, QRadialGradient)
from PyQt5.QtWidgets import (QApplication, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton,
                             QSizePolicy, QSlider, QWidget)

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from core.paths import ASSETS  # noqa: E402

ICON_DIR = ASSETS / "icons"
UI_DIR = ASSETS / "ui"
BLENDER_DIR = ASSETS / "blender"
FONT_DIR = ASSETS / "fonts" / "static"

# ----------------------------------------------------------------------------- Aurora Telemetry 光谱配色
BG_FALLBACK = QColor(5, 8, 18)          # #050812 深空黑曜石
PANEL_TOP = QColor(14, 21, 38, 224)
PANEL_BOT = QColor(8, 12, 24, 232)

INK = QColor(244, 248, 255)             # 纯冷白主文字
INK2 = QColor(203, 218, 238, 238)       # 清晰正文
INK3 = QColor(142, 166, 198, 214)       # 次要说明
INK4 = QColor(102, 126, 160, 192)       # 微弱辅助标签

CYAN = QColor(34, 211, 238)             # #22D3EE 冰川青
CYAN_DEEP = QColor(14, 165, 233)        # #0EA5E9
INDIGO = QColor(129, 140, 248)          # #818CF8 电光靛紫
VIOLET = QColor(167, 139, 250)          # #A78BFA 霓虹紫
AMBER = QColor(245, 158, 11)            # #F59E0B 熔岩琥珀金
AMBER_SOFT = QColor(252, 211, 77)       # #FCD34D 亮金
GREEN = QColor(16, 185, 129)            # #10B981 翡翠绿
GREEN_SOFT = QColor(52, 211, 153)       # #34D399
ROSE = QColor(251, 113, 133)            # #FB7185 珊瑚红
DARK_TEXT = QColor(5, 10, 22)


# ----------------------------------------------------------------------------- 字体
def register_fonts() -> None:
    if not FONT_DIR.exists():
        return
    for f in sorted(FONT_DIR.glob("*.ttf")):
        QFontDatabase.addApplicationFont(str(f))


def font(size: float, weight: int = 400, display: bool = False, mono: bool = False,
         tracking: float = 0.0) -> QFont:
    fams = (["JetBrains Mono", "Cascadia Mono", "Consolas"] if mono else
            ["Inter Tight", "Inter", "Microsoft YaHei UI", "Microsoft YaHei"] if display else
            ["Inter", "Microsoft YaHei UI", "Microsoft YaHei"])
    f = QFont()
    f.setFamilies(fams)
    f.setPixelSize(max(8, int(round(size))))
    try:
        f.setWeight(QFont.Weight(weight))
    except Exception:
        f.setWeight(QFont.Normal)
    if tracking:
        f.setLetterSpacing(QFont.AbsoluteSpacing, tracking)
    return f


def screen_dpr() -> float:
    try:
        app = QApplication.instance()
        if app is not None and app.primaryScreen() is not None:
            return max(1.0, float(app.primaryScreen().devicePixelRatio()))
    except Exception:
        pass
    return 1.0


def logo_pixmap(size: int = 40) -> QPixmap:
    """矢量自绘极光冰晶六边形激光徽标（锐利几何感，无 AI 渲染球体痕迹）。"""
    dpr = screen_dpr()
    px = max(16, int(round(size * dpr)))
    pm = QPixmap(px, px)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    cx, cy = px / 2.0, px / 2.0
    r = px * 0.44

    # 外六边形发光底座
    hex_p = QPainterPath()
    for i in range(6):
        ang = math.radians(-90 + i * 60)
        pt = QPointF(cx + r * math.cos(ang), cy + r * math.sin(ang))
        if i == 0:
            hex_p.moveTo(pt)
        else:
            hex_p.lineTo(pt)
    hex_p.closeSubpath()
    bg = QLinearGradient(0, 0, px, px)
    bg.setColorAt(0.0, QColor(12, 26, 48))
    bg.setColorAt(1.0, QColor(18, 16, 42))
    p.fillPath(hex_p, QBrush(bg))

    # 极光边框渐变
    stroke = QLinearGradient(0, 0, px, px)
    stroke.setColorAt(0.0, CYAN)
    stroke.setColorAt(0.55, INDIGO)
    stroke.setColorAt(1.0, AMBER)
    p.setPen(QPen(QBrush(stroke), max(1.6, px * 0.055)))
    p.drawPath(hex_p)

    # 内部冰晶斜切棱镜 + 测力矢量折线
    p.setPen(QPen(QColor(34, 211, 238, 220), max(1.4, px * 0.045), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    ir = r * 0.54
    p.drawLine(QPointF(cx - ir * 0.85, cy + ir * 0.25), QPointF(cx - ir * 0.25, cy - ir * 0.52))
    p.drawLine(QPointF(cx - ir * 0.25, cy - ir * 0.52), QPointF(cx + ir * 0.22, cy + ir * 0.10))
    p.setPen(QPen(AMBER_SOFT, max(1.6, px * 0.05), Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.drawLine(QPointF(cx + ir * 0.22, cy + ir * 0.10), QPointF(cx + ir * 0.85, cy - ir * 0.35))
    # 核心光点
    p.setPen(Qt.NoPen)
    p.setBrush(QColor(255, 255, 255, 250))
    p.drawEllipse(QPointF(cx + ir * 0.85, cy - ir * 0.35), px * 0.065, px * 0.065)
    p.end()
    pm.setDevicePixelRatio(dpr)
    return pm


def icon_pixmap(name: str, size: int = 32, small: bool = False) -> QPixmap:
    if name == "logo":
        return logo_pixmap(size)
    use_small = small or size <= 48
    suf = "_sm" if use_small and (ICON_DIR / f"{name}_sm.png").exists() else ""
    p = ICON_DIR / f"{name}{suf}.png"
    if not p.exists():
        return QPixmap()
    pm = QPixmap(str(p))
    dpr = screen_dpr()
    target = max(1, int(round(size * dpr)))
    scaled = pm.scaled(target, target, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    scaled.setDevicePixelRatio(dpr)
    return scaled


# ----------------------------------------------------------------------------- 深空黑曜石精密背景绘制
def paint_aurora_backdrop(p: QPainter, rect: QRectF) -> None:
    """深空黑曜石 #050812 + 四角极光辉光 + 28px 精密坐标点阵 + 顶部微弱光谱地平线。"""
    w, h = rect.width(), rect.height()
    p.fillRect(rect, BG_FALLBACK)

    # 四角极光氛围辉光
    glows = (
        (w * 0.12, h * 0.08, w * 0.44, QColor(34, 211, 238, 42)),    # 冰川青
        (w * 0.86, h * 0.12, w * 0.46, QColor(129, 140, 248, 44)),   # 电光靛紫
        (w * 0.78, h * 0.92, w * 0.40, QColor(245, 158, 11, 28)),    # 熔岩琥珀金
        (w * 0.18, h * 0.90, w * 0.36, QColor(16, 185, 129, 24)),    # 翡翠绿
    )
    for gx, gy, gr, gc in glows:
        rg = QRadialGradient(QPointF(gx, gy), gr)
        rg.setColorAt(0.0, gc)
        c_mid = QColor(gc); c_mid.setAlpha(int(gc.alpha() * 0.35))
        rg.setColorAt(0.5, c_mid)
        c_end = QColor(gc); c_end.setAlpha(0)
        rg.setColorAt(1.0, c_end)
        p.fillRect(rect, QBrush(rg))

    # 28px 精密坐标微点阵（极低对比度，营造实验室示波器质感）
    step = 28
    p.setPen(QPen(QColor(148, 182, 224, 22), 1.35))
    pts = []
    y = 18
    while y < h:
        x = 18
        while x < w:
            pts.append(QPointF(x, y))
            x += step
        y += step
    if pts:
        p.drawPoints(QPolygonF(pts))

    # 顶部光谱激光地平线
    lg = QLinearGradient(0, 0, w, 0)
    lg.setColorAt(0.0, QColor(34, 211, 238, 0))
    lg.setColorAt(0.28, QColor(34, 211, 238, 130))
    lg.setColorAt(0.55, QColor(129, 140, 248, 140))
    lg.setColorAt(0.82, QColor(245, 158, 11, 110))
    lg.setColorAt(1.0, QColor(245, 158, 11, 0))
    p.setPen(QPen(QBrush(lg), 1.4))
    p.drawLine(QPointF(0, 1.0), QPointF(w, 1.0))


# ----------------------------------------------------------------------------- 精密霓虹面板
def glass_path(rect: QRectF, radius: float = 16.0) -> QPainterPath:
    path = QPainterPath()
    path.addRoundedRect(rect.adjusted(0.6, 0.6, -0.6, -0.6), radius, radius)
    return path


def paint_glass_card(p: QPainter, rect: QRectF, radius: float = 16.0, strength: float = 1.0,
                     sheen: float | None = None, accent: QColor | None = None, warm: bool = False):
    """深空黑曜石锐利精密面板 + 可选顶部 2.5px 光谱光带 + 微切角科技角标。"""
    path = glass_path(rect, radius)
    p.save()
    p.setRenderHint(QPainter.Antialiasing, True)
    s = strength

    # 主底色（高对比黑曜石渐变，绝不糊成一片）
    g = QLinearGradient(rect.topLeft(), rect.bottomLeft())
    if warm:
        g.setColorAt(0.0, QColor(30, 22, 16, min(250, int(228 * s))))
        g.setColorAt(1.0, QColor(14, 12, 18, min(250, int(236 * s))))
    else:
        g.setColorAt(0.0, QColor(14, 21, 38, min(250, int(220 * s))))
        g.setColorAt(0.45, QColor(10, 16, 30, min(250, int(224 * s))))
        g.setColorAt(1.0, QColor(7, 11, 22, min(250, int(234 * s))))
    p.fillPath(path, QBrush(g))

    # 若指定 accent，则在顶部铺设柔和光谱晕染
    p.save()
    p.setClipPath(path)
    if accent is not None:
        ag = QRadialGradient(QPointF(rect.left() + rect.width() * 0.28, rect.top()), max(rect.width() * 0.65, 120.0))
        a0 = QColor(accent); a0.setAlpha(38)
        a1 = QColor(accent); a1.setAlpha(0)
        ag.setColorAt(0.0, a0)
        ag.setColorAt(1.0, a1)
        p.fillRect(rect, QBrush(ag))

    # 极细斜向镜面流光（若开启动画）
    if sheen is not None:
        band_w = rect.width() * 0.28
        cx = rect.left() + (rect.width() + band_w) * sheen - band_w
        sg = QLinearGradient(cx - band_w, rect.top(), cx + band_w, rect.bottom())
        sg.setColorAt(0.0, QColor(255, 255, 255, 0))
        sg.setColorAt(0.5, QColor(180, 228, 255, 16))
        sg.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.fillPath(path, QBrush(sg))

    # 顶部 2.5px 彩色光谱光带
    if accent is not None:
        bg = QLinearGradient(rect.left(), 0, rect.right(), 0)
        c0 = QColor(accent); c0.setAlpha(245)
        c1 = QColor(accent); c1.setAlpha(90)
        c2 = QColor(accent); c2.setAlpha(0)
        bg.setColorAt(0.0, c0)
        bg.setColorAt(0.52, c1)
        bg.setColorAt(1.0, c2)
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(bg))
        p.drawRect(QRectF(rect.left(), rect.top(), rect.width(), 2.5))
    else:
        hg = QLinearGradient(rect.left(), 0, rect.right(), 0)
        hg.setColorAt(0.0, QColor(255, 255, 255, 0))
        hg.setColorAt(0.35, QColor(180, 215, 255, 58))
        hg.setColorAt(0.75, QColor(129, 140, 248, 36))
        hg.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.setPen(QPen(QBrush(hg), 1.0))
        p.drawLine(QPointF(rect.left() + radius, rect.top() + 0.9),
                   QPointF(rect.right() - radius, rect.top() + 0.9))
    p.restore()

    # 精密边框描线
    border_c = QColor(accent.red(), accent.green(), accent.blue(), 86) if accent is not None else QColor(148, 178, 224, 46)
    p.setPen(QPen(border_c, 1.05))
    p.setBrush(Qt.NoBrush)
    p.drawPath(path)

    # 微型科技四角准星刻度（仅accent卡片绘制左上/右上）
    if accent is not None and rect.width() > 140 and rect.height() > 80:
        tk = QColor(accent); tk.setAlpha(185)
        p.setPen(QPen(tk, 1.4, Qt.SolidLine, Qt.RoundCap))
        tick_len = 9.0
        p.drawLine(QPointF(rect.right() - radius * 0.55 - tick_len, rect.bottom() - 1.2),
                   QPointF(rect.right() - radius * 0.55, rect.bottom() - 1.2))
    p.restore()


class GlassCard(QWidget):
    """带顶部彩色光谱光带的深空黑曜石精密面板。"""

    def __init__(self, parent=None, radius: float = 16.0, strength: float = 1.0, warm: bool = False,
                 animate: bool = False, accent: QColor | None = None, sheen: bool = False):
        super().__init__(parent)
        self._radius = radius
        self._strength = strength
        self._warm = warm
        self._accent = accent
        self._sheen = 0.25 if sheen else None
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_StyledBackground, False)
        if animate:
            self._anim = QVariantAnimation(self)
            self._anim.setStartValue(0.0)
            self._anim.setEndValue(1.0)
            self._anim.setDuration(1100)
            self._anim.setEasingCurve(QEasingCurve.OutCubic)
            self._anim.valueChanged.connect(self._on_sheen)
            QTimer.singleShot(800, self._anim.start)

    def _on_sheen(self, v):
        self._sheen = v * 1.4 - 0.2
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        paint_glass_card(p, QRectF(self.rect()), self._radius, self._strength, self._sheen, self._accent, self._warm)
        p.end()


# ----------------------------------------------------------------------------- 悬浮发光分段导航舱（Command Dock）
class SegmentedDock(QWidget):
    """顶栏悬浮发光分段导航舱：[ 01 实时测控 ] [ 02 批量筛查 ] [ 03 冰面图谱 ] [ 04 模型引擎 ]。"""

    changed = pyqtSignal(int)

    def __init__(self, items: list[tuple[str, str]], parent=None):
        super().__init__(parent)
        self.items = items  # [(num, label), ...]
        self.active = 0
        self._hover = -1
        self.setFixedHeight(40)
        self.setMinimumWidth(468)
        self.setCursor(Qt.PointingHandCursor)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)

    def set_active(self, idx: int):
        self.active = int(idx)
        self.update()

    def _rect_at(self, idx: int) -> QRectF:
        pad = 4.0
        n = max(len(self.items), 1)
        cw = (self.width() - pad * 2) / n
        return QRectF(pad + idx * cw, pad, cw, self.height() - pad * 2)

    def _idx_at(self, pos: QPointF) -> int:
        pad = 4.0
        n = max(len(self.items), 1)
        cw = (self.width() - pad * 2) / n
        idx = int((pos.x() - pad) // cw)
        return idx if 0 <= idx < n else -1

    def mouseMoveEvent(self, e):
        h = self._idx_at(e.pos())
        if h != self._hover:
            self._hover = h
            self.update()

    def leaveEvent(self, e):
        self._hover = -1
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            idx = self._idx_at(e.pos())
            if idx >= 0:
                self.active = idx
                self.update()
                self.changed.emit(idx)
                e.accept()
                return
        super().mousePressEvent(e)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        outer = QRectF(0.6, 0.6, self.width() - 1.2, self.height() - 1.2)
        p.setPen(QPen(QColor(148, 178, 224, 58), 1.0))
        p.setBrush(QColor(9, 14, 28, 222))
        p.drawRoundedRect(outer, 13, 13)

        for i, (num, title) in enumerate(self.items):
            r = self._rect_at(i).adjusted(1.5, 0.5, -1.5, -0.5)
            is_act = (i == self.active)
            is_hov = (i == self._hover)
            if is_act:
                gg = QLinearGradient(r.topLeft(), r.bottomRight())
                gg.setColorAt(0.0, QColor(34, 211, 238, 68))
                gg.setColorAt(1.0, QColor(129, 140, 248, 76))
                p.setPen(QPen(QColor(34, 211, 238, 148), 1.0))
                p.setBrush(QBrush(gg))
                p.drawRoundedRect(r, 9.5, 9.5)
                # 底部霓虹高亮条
                ng = QLinearGradient(r.left() + 14, 0, r.right() - 14, 0)
                ng.setColorAt(0.0, QColor(34, 211, 238, 0))
                ng.setColorAt(0.5, QColor(34, 211, 238, 245))
                ng.setColorAt(1.0, QColor(129, 140, 248, 0))
                p.setPen(QPen(QBrush(ng), 2.0, Qt.SolidLine, Qt.RoundCap))
                p.drawLine(QPointF(r.left() + 16, r.bottom() - 0.8), QPointF(r.right() - 16, r.bottom() - 0.8))
            elif is_hov:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(255, 255, 255, 16))
                p.drawRoundedRect(r, 9.5, 9.5)

            p.setFont(font(9.8, 700, mono=True))
            nw = p.fontMetrics().horizontalAdvance(num)
            p.setFont(font(12.2, 600 if is_act else 500))
            tw = p.fontMetrics().horizontalAdvance(title)
            sx = r.center().x() - (nw + 6 + tw) / 2.0
            p.setFont(font(9.8, 700, mono=True))
            p.setPen(CYAN if is_act else INK4)
            p.drawText(QRectF(sx, r.top(), nw + 2, r.height()), Qt.AlignVCenter | Qt.AlignLeft, num)
            p.setFont(font(12.2, 600 if is_act else 500))
            p.setPen(INK if is_act else (INK2 if is_hov else INK3))
            p.drawText(QRectF(sx + nw + 6, r.top(), tw + 4, r.height()), Qt.AlignVCenter | Qt.AlignLeft, title)
        p.end()


# ----------------------------------------------------------------------------- 基础按钮与控件
class PillButton(QPushButton):
    """精密按钮：variant = glass / primary / ghost / danger / accent。"""

    def __init__(self, text: str = "", variant: str = "glass", icon: str | QIcon | None = None,
                 parent=None, height: int = 34, size: float = 12.2, radius: float | None = None):
        super().__init__(text, parent)
        self.variant = variant
        self._height = height
        self._radius = radius if radius is not None else min(10.0, height / 2.0)
        self._has_icon = False
        if isinstance(icon, QIcon) and not icon.isNull():
            self._has_icon = True
            self.setIcon(icon)
            self.setIconSize(QSize(15, 15))
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(height)
        self.setFont(font(size, 600 if variant in ("primary", "accent") else 500))
        self.setAttribute(Qt.WA_Hover, True)
        self._hover = False
        self.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)

    def enterEvent(self, e):
        self._hover = True
        self.update()

    def leaveEvent(self, e):
        self._hover = False
        self.update()

    def sizeHint(self):
        fm = self.fontMetrics()
        w = fm.horizontalAdvance(self.text()) + 28
        if self._has_icon:
            w += 20
        return QSize(max(w, 52), self._height)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.6, 0.6, -0.6, -0.6)
        path = QPainterPath()
        path.addRoundedRect(r, self._radius, self._radius)
        down = self.isDown()
        if self.variant in ("primary", "accent"):
            g = QLinearGradient(r.topLeft(), r.bottomRight())
            if self._hover and not down:
                g.setColorAt(0.0, QColor(56, 224, 248))
                g.setColorAt(1.0, QColor(142, 152, 255))
            else:
                g.setColorAt(0.0, CYAN)
                g.setColorAt(1.0, INDIGO)
            p.fillPath(path, QBrush(g))
            p.setPen(QPen(QColor(255, 255, 255, 120), 0.9))
            p.drawPath(path)
            fg = DARK_TEXT
        elif self.variant == "danger":
            p.fillPath(path, QColor(244, 63, 94, 215 if self._hover else 170))
            p.setPen(QPen(QColor(255, 150, 170, 120), 0.9))
            p.drawPath(path)
            fg = INK
        elif self.variant == "ghost":
            p.fillPath(path, QColor(255, 255, 255, 22 if self._hover else 9))
            p.setPen(QPen(QColor(148, 178, 224, 92 if self._hover else 44), 0.95))
            p.drawPath(path)
            fg = INK if self._hover else INK2
        else:
            p.fillPath(path, QColor(34, 211, 238, 42 if self._hover else 24))
            p.setPen(QPen(QColor(34, 211, 238, 148 if self._hover else 92), 1.0))
            p.drawPath(path)
            fg = INK
        if not self.isEnabled():
            fg = QColor(fg); fg.setAlpha(105)
        p.setPen(fg)
        p.setFont(self.font())
        p.drawText(r, Qt.AlignCenter, self.text())
        p.end()


class IconToolButton(QPushButton):
    """顶部栏圆形矢量图标按钮（plus / download / info / gear）。"""

    def __init__(self, glyph: str = "plus", tip: str = "", parent=None, size: int = 34):
        super().__init__(parent)
        self.glyph = glyph
        self._hover = False
        self.setFixedSize(size, size)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(tip)
        self.setAttribute(Qt.WA_Hover, True)

    def enterEvent(self, e):
        self._hover = True
        self.update()

    def leaveEvent(self, e):
        self._hover = False
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.8, 0.8, -0.8, -0.8)
        p.setBrush(QColor(34, 211, 238, 44) if self._hover else QColor(14, 22, 42, 210))
        p.setPen(QPen(CYAN if self._hover else QColor(148, 178, 224, 68), 1.0))
        p.drawRoundedRect(r, 10, 10)
        cx, cy = r.center().x(), r.center().y()
        p.setPen(QPen(INK if self._hover else INK2, 1.7, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        if self.glyph == "plus":
            p.drawLine(QPointF(cx - 5.5, cy), QPointF(cx + 5.5, cy))
            p.drawLine(QPointF(cx, cy - 5.5), QPointF(cx, cy + 5.5))
        elif self.glyph == "download":
            p.drawLine(QPointF(cx, cy - 5.5), QPointF(cx, cy + 3.5))
            p.drawLine(QPointF(cx - 4, cy - 0.5), QPointF(cx, cy + 3.8))
            p.drawLine(QPointF(cx + 4, cy - 0.5), QPointF(cx, cy + 3.8))
            p.drawLine(QPointF(cx - 5.5, cy + 6.2), QPointF(cx + 5.5, cy + 6.2))
        elif self.glyph == "info":
            p.drawEllipse(QPointF(cx, cy - 4.2), 1.0, 1.0)
            p.drawLine(QPointF(cx, cy - 1.2), QPointF(cx, cy + 5.5))
        p.end()


class _WinBtn(QPushButton):
    def __init__(self, kind: str, parent=None):
        super().__init__(parent)
        self.kind = kind
        self._hover = False
        self.setFixedSize(32, 32)
        self.setCursor(Qt.PointingHandCursor)
        self.setAttribute(Qt.WA_Hover, True)

    def enterEvent(self, e):
        self._hover = True
        self.update()

    def leaveEvent(self, e):
        self._hover = False
        self.update()

    def mousePressEvent(self, e):
        e.accept()
        super().mousePressEvent(e)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(1, 1, -1, -1)
        if self._hover:
            c = QColor(244, 63, 94, 210) if self.kind == "close" else QColor(255, 255, 255, 24)
            p.setPen(Qt.NoPen)
            p.setBrush(c)
            p.drawRoundedRect(r, 8, 8)
        cx, cy = r.center().x(), r.center().y()
        p.setPen(QPen(INK if self._hover else INK3, 1.45, Qt.SolidLine, Qt.RoundCap))
        p.setBrush(Qt.NoBrush)
        if self.kind == "min":
            p.drawLine(QPointF(cx - 5, cy + 0.5), QPointF(cx + 5, cy + 0.5))
        elif self.kind == "max":
            p.drawRoundedRect(QRectF(cx - 4.5, cy - 4.5, 9, 9), 1.5, 1.5)
        else:
            p.drawLine(QPointF(cx - 4.5, cy - 4.5), QPointF(cx + 4.5, cy + 4.5))
            p.drawLine(QPointF(cx + 4.5, cy - 4.5), QPointF(cx - 4.5, cy + 4.5))
        p.end()


class WindowControl(QWidget):
    minimize = pyqtSignal()
    maximize = pyqtSignal()
    close = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.b_min = _WinBtn("min")
        self.b_max = _WinBtn("max")
        self.b_close = _WinBtn("close")
        self.b_min.clicked.connect(self.minimize.emit)
        self.b_max.clicked.connect(self.maximize.emit)
        self.b_close.clicked.connect(self.close.emit)
        for b in (self.b_min, self.b_max, self.b_close):
            lay.addWidget(b)


# ----------------------------------------------------------------------------- 标签 / 胶囊 / 输入控件
def label(text: str = "", size: float = 13.0, color: QColor = INK, weight: int = 400,
          display: bool = False, mono: bool = False, wrap: bool = False,
          tracking: float = 0.0) -> QLabel:
    w = QLabel(text)
    w.setFont(font(size, weight, display=display, mono=mono, tracking=tracking))
    w.setStyleSheet(f"color: rgba({color.red()},{color.green()},{color.blue()},{color.alpha()}); background: transparent;")
    w.setWordWrap(wrap)
    return w


class Pill(QWidget):
    """精密状态徽章（覆写 setText 自动重算宽度，杜绝任何裁切）。"""

    def __init__(self, text: str = "", color: QColor | None = None, dot: bool = False,
                 size: float = 10.6, height: int = 24, pad_h: int = 10, parent=None):
        super().__init__(parent)
        self._text = text
        self._color = color if color is not None else INK3
        self._has_custom_color = color is not None
        self._dot = dot
        self._size = size
        self._height = height
        self._pad_h = pad_h
        self.setFixedHeight(height)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self._recalc()

    def text(self) -> str:
        return self._text

    def setText(self, text: str):
        self._text = str(text)
        self._recalc()
        self.update()

    def set_color(self, color: QColor):
        self._color = color
        self._has_custom_color = True
        self.update()

    def _recalc(self):
        f = font(self._size, 600)
        from PyQt5.QtGui import QFontMetrics
        fm = QFontMetrics(f)
        tw = fm.horizontalAdvance(self._text)
        extra = 12 if self._dot else 0
        self.setFixedWidth(max(36, tw + self._pad_h * 2 + extra))

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.6, 0.6, -0.6, -0.6)
        c = self._color
        if self._has_custom_color:
            p.setBrush(QColor(c.red(), c.green(), c.blue(), 32))
            p.setPen(QPen(QColor(c.red(), c.green(), c.blue(), 118), 0.95))
        else:
            p.setBrush(QColor(255, 255, 255, 16))
            p.setPen(QPen(QColor(148, 178, 224, 62), 0.9))
        p.drawRoundedRect(r, r.height() / 2.0, r.height() / 2.0)
        tx = self._pad_h
        if self._dot:
            p.setPen(Qt.NoPen)
            glow = QColor(c); glow.setAlpha(72)
            p.setBrush(glow)
            p.drawEllipse(QPointF(tx + 3.0, r.center().y()), 5.0, 5.0)
            p.setBrush(c)
            p.drawEllipse(QPointF(tx + 3.0, r.center().y()), 2.7, 2.7)
            tx += 12
        p.setPen(c if self._has_custom_color else INK2)
        p.setFont(font(self._size, 600))
        p.drawText(QRectF(tx, 0, self.width() - tx - self._pad_h + 2, self.height()),
                   Qt.AlignVCenter | Qt.AlignLeft, self._text)
        p.end()


class GlassCombo(QComboBox):
    def __init__(self, width: int = 292, parent=None):
        super().__init__(parent)
        self.setFixedSize(width, 34)
        self.setFont(font(11.6, 500))
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet("""
            QComboBox {
                background: rgba(12, 20, 38, 226); color: #F4F8FF;
                border: 1px solid rgba(129, 140, 248, 92); border-radius: 9px;
                padding: 0 28px 0 12px;
            }
            QComboBox:hover { border-color: rgba(34, 211, 238, 168); background: rgba(16, 26, 48, 240); }
            QComboBox::drop-down { border: none; width: 24px; }
            QComboBox::down-arrow { width: 0px; height: 0px; border-left: 5px solid transparent;
                                     border-right: 5px solid transparent; border-top: 6px solid #22D3EE;
                                     margin-right: 8px; }
            QComboBox QAbstractItemView {
                background: #0B1222; color: #F4F8FF; border: 1px solid rgba(34, 211, 238, 120);
                border-radius: 8px; selection-background-color: rgba(34, 211, 238, 56);
                selection-color: #FFFFFF; padding: 4px; outline: 0;
            }
        """)


class GlassSpin(QDoubleSpinBox):
    def __init__(self, width: int = 86, parent=None):
        super().__init__(parent)
        self.setRange(0.1, 200.0)
        self.setSingleStep(0.1)
        self.setDecimals(2)
        self.setValue(3.85)
        self.setFixedSize(width, 34)
        self.setFont(font(12.0, 600, mono=True))
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("""
            QDoubleSpinBox {
                background: rgba(12, 20, 38, 226); color: #22D3EE;
                border: 1px solid rgba(129, 140, 248, 92); border-radius: 9px;
                padding: 0 6px;
            }
            QDoubleSpinBox:hover { border-color: rgba(34, 211, 238, 168); }
            QDoubleSpinBox::up-button, QDoubleSpinBox::down-button { width: 0px; border: none; }
        """)


class GlassSlider(QSlider):
    def __init__(self, parent=None):
        super().__init__(Qt.Horizontal, parent)
        self.setFixedHeight(22)
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet("""
            QSlider::groove:horizontal { height: 4px; background: rgba(148, 178, 224, 52); border-radius: 2px; }
            QSlider::sub-page:horizontal {
                height: 4px; border-radius: 2px;
                background: qlineargradient(x1:0,y1:0,x2:1,y2:0, stop:0 #22D3EE, stop:1 #818CF8);
            }
            QSlider::handle:horizontal {
                width: 14px; height: 14px; margin: -5px 0; border-radius: 7px;
                background: #FFFFFF; border: 2px solid #22D3EE;
            }
            QSlider::handle:horizontal:hover { background: #22D3EE; border-color: #FFFFFF; }
        """)


# ----------------------------------------------------------------------------- 新组件 1：Mondrian 共形区间与 4 模型游标尺
class ConformalRuler(QWidget):
    """激光刻度标尺：发光 Mondrian 90% 置信区间带 + 4 模型彩色指针 + 真实标签菱形。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(80)
        self.lo = 0.0
        self.hi = 0.14
        self.mu = 0.06
        self.truth = None
        self.models: list[tuple[str, float, QColor]] = []

    def set_data(self, mu: float, lo: float, hi: float,
                 models: list[tuple[str, float, QColor]], truth: float | None = None):
        self.mu = float(mu)
        self.lo = float(lo)
        self.hi = float(hi)
        self.models = [(n, float(v), c) for n, v, c in models if v is not None and np.isfinite(v)]
        self.truth = float(truth) if truth is not None and np.isfinite(truth) else None
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        x0, x1 = 14.0, w - 14.0
        bar_y = 30.0
        vals = [self.lo, self.hi, self.mu] + [v for _, v, _ in self.models]
        if self.truth is not None:
            vals.append(self.truth)
        vmin = max(0.0, min(vals) - 0.015)
        vmax = max(vals) + 0.015
        if vmax - vmin < 0.08:
            mid = (vmin + vmax) / 2.0
            vmin = max(0.0, mid - 0.04)
            vmax = vmin + 0.08

        def tx(v: float) -> float:
            return x0 + (v - vmin) / max(vmax - vmin, 1e-6) * (x1 - x0)

        # 顶部说明
        p.setFont(font(9.6, 600))
        p.setPen(INK3)
        p.drawText(QRectF(x0, 2, 220, 14), Qt.AlignVCenter | Qt.AlignLeft, "Mondrian 90% 共形置信带与模型共识")
        p.setFont(font(9.6, 600, mono=True))
        p.setPen(AMBER_SOFT)
        p.drawText(QRectF(x1 - 150, 2, 150, 14), Qt.AlignVCenter | Qt.AlignRight, f"[{self.lo:.3f}, {self.hi:.3f}]")

        # 轨道背景
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(148, 178, 224, 34))
        p.drawRoundedRect(QRectF(x0, bar_y, x1 - x0, 8), 4, 4)

        # Mondrian 区间发光带
        lx, hx = tx(self.lo), tx(self.hi)
        cg = QLinearGradient(lx, 0, hx, 0)
        cg.setColorAt(0.0, QColor(34, 211, 238, 128))
        cg.setColorAt(0.5, QColor(129, 140, 248, 168))
        cg.setColorAt(1.0, QColor(245, 158, 11, 138))
        p.setBrush(QBrush(cg))
        p.drawRoundedRect(QRectF(lx, bar_y - 1.5, max(6.0, hx - lx), 11), 5.5, 5.5)
        p.setPen(QPen(QColor(255, 255, 255, 90), 0.9))
        p.setBrush(Qt.NoBrush)
        p.drawRoundedRect(QRectF(lx, bar_y - 1.5, max(6.0, hx - lx), 11), 5.5, 5.5)

        # 刻度线与数值
        p.setFont(font(8.8, 500, mono=True))
        for k in range(5):
            frac = k / 4.0
            vx = x0 + frac * (x1 - x0)
            vv = vmin + frac * (vmax - vmin)
            p.setPen(QPen(QColor(148, 178, 224, 68), 1.0))
            p.drawLine(QPointF(vx, bar_y + 10), QPointF(vx, bar_y + 14))
            p.setPen(INK4)
            p.drawText(QRectF(vx - 24, bar_y + 15, 48, 12), Qt.AlignCenter, f"{vv:.3f}")

        # 4 模型彩色三角指针（轨道上方）
        for nm, val, col in self.models:
            mx = tx(val)
            tri = QPolygonF([
                QPointF(mx, bar_y - 1.5),
                QPointF(mx - 4.8, bar_y - 9.5),
                QPointF(mx + 4.8, bar_y - 9.5),
            ])
            p.setPen(QPen(QColor(5, 8, 18, 200), 0.8))
            p.setBrush(col)
            p.drawPolygon(tri)

        # 主集成竖针
        ex = tx(self.mu)
        p.setPen(QPen(QColor(34, 211, 238, 250), 2.2))
        p.drawLine(QPointF(ex, bar_y - 12), QPointF(ex, bar_y + 12))

        # 真实标签白色菱形（若已知）
        if self.truth is not None:
            rx = tx(self.truth)
            dm = QPolygonF([
                QPointF(rx, bar_y - 2.0),
                QPointF(rx + 6.0, bar_y + 4.0),
                QPointF(rx, bar_y + 10.0),
                QPointF(rx - 6.0, bar_y + 4.0),
            ])
            p.setPen(QPen(QColor(5, 8, 18, 220), 1.2))
            p.setBrush(QColor(255, 255, 255, 250))
            p.drawPolygon(dm)

        # 底部微型图例（与刻度数字留出清晰间距）
        ly = h - 12.0
        lx_cur = x0
        p.setFont(font(8.8, 600))
        for nm, val, col in self.models:
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            p.drawEllipse(QPointF(lx_cur + 3, ly + 4), 3.0, 3.0)
            p.setPen(INK3)
            tw = p.fontMetrics().horizontalAdvance(nm)
            p.drawText(QRectF(lx_cur + 9, ly - 1, tw + 2, 11), Qt.AlignVCenter | Qt.AlignLeft, nm)
            lx_cur += tw + 18
        if self.truth is not None:
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(255, 255, 255))
            p.drawRect(QRectF(lx_cur, ly + 1.5, 5.5, 5.5))
            p.setPen(INK2)
            p.drawText(QRectF(lx_cur + 9, ly - 1, 46, 11), Qt.AlignVCenter | Qt.AlignLeft, "标签 μ")
        p.end()


# ----------------------------------------------------------------------------- 新组件 2：多通道荧光示波器（兼容 WaveChart）
class MultiChannelWaveChart(QWidget):
    """三模态科学示波器：force（推力+PGAP注意力）/ acc（三轴加速度）/ gyro_temp（温度与角速度）。"""

    seek_requested = pyqtSignal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.mode = "force"
        self.force = np.zeros(2)
        self.attn = None
        self.t_max = 10.0
        self.channels: dict[str, np.ndarray] = {}
        self._cursor_frac: float | None = 0.0
        self._hover_frac: float | None = None
        self.setMouseTracking(True)
        self.setCursor(Qt.CrossCursor)
        self.setMinimumHeight(180)

    def set_mode(self, mode: str):
        self.mode = mode
        self.update()

    def set_data(self, force, attn=None, duration: float = 10.0, raw: dict | None = None):
        self.force = np.asarray(force, dtype=float)
        self.attn = np.asarray(attn, dtype=float) if attn is not None and len(attn) > 1 else None
        self.t_max = max(float(duration), 0.1)
        self.channels = {}
        if raw:
            for key in ("ax", "ay", "az", "gx", "gy", "gz", "T"):
                arr = raw.get(key)
                if arr is not None and len(arr) > 2:
                    a = np.asarray(arr, dtype=float)
                    if np.isfinite(a).sum() > 2:
                        self.channels[key] = np.nan_to_num(a, nan=float(np.nanmedian(a)))
        self.update()

    def set_cursor(self, frac: float | None):
        self._cursor_frac = None if frac is None else max(0.0, min(1.0, float(frac)))
        self.update()

    def _plot_rect(self) -> QRectF:
        return QRectF(42, 30, max(60, self.width() - 58), max(60, self.height() - 54))

    def _frac_from_x(self, x: float) -> float:
        r = self._plot_rect()
        return max(0.0, min(1.0, (x - r.left()) / max(r.width(), 1.0)))

    def mouseMoveEvent(self, e):
        r = self._plot_rect()
        if r.left() <= e.x() <= r.right() and r.top() <= e.y() <= r.bottom():
            self._hover_frac = self._frac_from_x(e.x())
        else:
            self._hover_frac = None
        self.update()

    def leaveEvent(self, e):
        self._hover_frac = None
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            r = self._plot_rect()
            if r.left() <= e.x() <= r.right() and r.top() <= e.y() <= r.bottom():
                fr = self._frac_from_x(e.x())
                self._cursor_frac = fr
                self.seek_requested.emit(fr)
                self.update()

    def _draw_series(self, p: QPainter, r: QRectF, vals: np.ndarray, col: QColor,
                     ymin: float, ymax: float, fill_alpha: int = 0, lw: float = 2.0):
        n = len(vals)
        if n < 2:
            return
        span = max(ymax - ymin, 1e-6)
        pts = [QPointF(r.left() + r.width() * i / (n - 1),
                       r.bottom() - (float(vals[i]) - ymin) / span * r.height()) for i in range(n)]
        line = QPainterPath(pts[0])
        for pt in pts[1:]:
            line.lineTo(pt)
        if fill_alpha > 0:
            fill = QPainterPath(line)
            fill.lineTo(QPointF(r.right(), r.bottom()))
            fill.lineTo(QPointF(r.left(), r.bottom()))
            fill.closeSubpath()
            fg = QLinearGradient(0, r.top(), 0, r.bottom())
            fg.setColorAt(0.0, QColor(col.red(), col.green(), col.blue(), fill_alpha))
            fg.setColorAt(1.0, QColor(col.red(), col.green(), col.blue(), 0))
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(fg))
            p.drawPath(fill)
        for gw, ga in ((6.5, 22), (3.4, 54), (lw, 244)):
            pen = QPen(QColor(col.red(), col.green(), col.blue(), ga), gw)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawPath(line)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = self._plot_rect()
        x0, y0, pw, ph = r.left(), r.top(), r.width(), r.height()
        x1, y1 = r.right(), r.bottom()

        # 暗曜示波网格
        p.setPen(QPen(QColor(148, 178, 224, 24), 0.9, Qt.DotLine))
        for k in range(5):
            yy = y0 + ph * k / 4.0
            p.drawLine(QPointF(x0, yy), QPointF(x1, yy))
        for k in range(7):
            xx = x0 + pw * k / 6.0
            p.drawLine(QPointF(xx, y0), QPointF(xx, y1))

        tip_lines = []
        if self.mode == "acc" and any(k in self.channels for k in ("ax", "ay", "az")):
            keys = [k for k in ("ax", "ay", "az") if k in self.channels]
            cols = {"ax": CYAN, "ay": INDIGO, "az": AMBER}
            all_v = np.concatenate([self.channels[k] for k in keys])
            ymin, ymax = float(np.min(all_v)), float(np.max(all_v))
            pad = max((ymax - ymin) * 0.12, 0.05)
            ymin -= pad; ymax += pad
            p.save(); p.setClipRect(r)
            for k in keys:
                self._draw_series(p, r, self.channels[k], cols[k], ymin, ymax, fill_alpha=0, lw=1.75)
            p.restore()
            self._draw_legend(p, x0, y0 - 20, [(k, cols[k]) for k in keys])
            self._draw_yaxis(p, x0, y0, y1, ymin, ymax, "{:.2f}")
            if self._hover_frac is not None:
                tip_lines.append(f"t={self.t_max * self._hover_frac:.1f}s")
                for k in keys:
                    arr = self.channels[k]
                    idx = min(len(arr) - 1, max(0, int(round(self._hover_frac * (len(arr) - 1)))))
                    tip_lines.append(f"{k}={arr[idx]:.3f}")
        elif self.mode == "gyro_temp" and any(k in self.channels for k in ("T", "gx", "gy", "gz")):
            if "T" in self.channels:
                tarr = self.channels["T"]
                ymin, ymax = float(np.min(tarr)), float(np.max(tarr))
                pad = max((ymax - ymin) * 0.18, 0.4)
                p.save(); p.setClipRect(r)
                self._draw_series(p, r, tarr, AMBER, ymin - pad, ymax + pad, fill_alpha=68, lw=2.0)
                p.restore()
                self._draw_yaxis(p, x0, y0, y1, ymin - pad, ymax + pad, "{:.1f}")
                leg = [("温度 T (°C)", AMBER)]
                if self._hover_frac is not None:
                    idx = min(len(tarr) - 1, int(round(self._hover_frac * (len(tarr) - 1))))
                    tip_lines.append(f"t={self.t_max * self._hover_frac:.1f}s  T={tarr[idx]:.1f}°C")
            else:
                leg = []
            if all(k in self.channels for k in ("gx", "gy", "gz")):
                gmag = np.sqrt(self.channels["gx"] ** 2 + self.channels["gy"] ** 2 + self.channels["gz"] ** 2)
                gmin, gmax = float(np.min(gmag)), float(np.max(gmag))
                p.save(); p.setClipRect(r)
                self._draw_series(p, r, gmag, VIOLET, gmin - 0.1, gmax + max((gmax - gmin) * 0.2, 0.5), fill_alpha=32, lw=1.6)
                p.restore()
                leg.append(("角速度 |ω|", VIOLET))
                if self._hover_frac is not None:
                    idx = min(len(gmag) - 1, int(round(self._hover_frac * (len(gmag) - 1))))
                    tip_lines.append(f"|ω|={gmag[idx]:.2f}")
            self._draw_legend(p, x0, y0 - 20, leg)
        else:
            # 默认：推力 + PGAP 注意力包络
            f = self.force if len(self.force) >= 2 else np.zeros(2)
            fmax = max(float(np.max(f)) * 1.16, 0.1)
            fmin = min(float(np.min(f)), 0.0)
            p.save(); p.setClipRect(r)
            if self.attn is not None and len(self.attn) >= 2:
                a_norm = self.attn / max(float(np.max(self.attn)), 1e-9)
                # 稳态高权区间琥珀底带
                thr = 0.35
                n = len(a_norm)
                in_run = False
                rx0 = x0
                for i in range(n):
                    xx = x0 + pw * i / (n - 1)
                    if a_norm[i] >= thr and not in_run:
                        rx0 = xx; in_run = True
                    elif (a_norm[i] < thr or i == n - 1) and in_run:
                        rx1 = xx if a_norm[i] < thr else x1
                        p.fillRect(QRectF(rx0, y0, max(2.0, rx1 - rx0), ph), QColor(245, 158, 11, 32))
                        p.setPen(QPen(QColor(245, 158, 11, 86), 0.9, Qt.DashLine))
                        p.drawLine(QPointF(rx0, y0), QPointF(rx0, y1))
                        p.drawLine(QPointF(rx1, y0), QPointF(rx1, y1))
                        in_run = False
                self._draw_series(p, r, a_norm, AMBER, 0.0, 1.12, fill_alpha=52, lw=1.45)
            self._draw_series(p, r, f, CYAN, fmin, fmax, fill_alpha=92, lw=2.1)
            p.restore()
            self._draw_yaxis(p, x0, y0, y1, fmin, fmax, "{:.2f}")
            self._draw_legend(p, x0, y0 - 20, [("归一化推力 f(t)", CYAN), ("PGAP 注意力 α(t)", AMBER), ("稳态高权区", QColor(245, 158, 11, 140))])
            if self._hover_frac is not None:
                idx = min(len(f) - 1, max(0, int(round(self._hover_frac * (len(f) - 1)))))
                at_s = ""
                if self.attn is not None and len(self.attn) >= 2:
                    ai = min(len(self.attn) - 1, int(round(self._hover_frac * (len(self.attn) - 1))))
                    at_s = f"  α={self.attn[ai]:.3f}"
                tip_lines.append(f"t={self.t_max * self._hover_frac:.1f}s  f={f[idx]:.3f}{at_s}")

        # 3D 联动垂直激光时间游标
        if self._cursor_frac is not None:
            cx = x0 + pw * self._cursor_frac
            p.setPen(QPen(QColor(34, 211, 238, 185), 1.4))
            p.drawLine(QPointF(cx, y0), QPointF(cx, y1))
            if self.mode == "force" and len(self.force) >= 2:
                idx = min(len(self.force) - 1, int(round(self._cursor_frac * (len(self.force) - 1))))
                fmax = max(float(np.max(self.force)) * 1.16, 0.1)
                fmin = min(float(np.min(self.force)), 0.0)
                cy = y1 - (float(self.force[idx]) - fmin) / max(fmax - fmin, 1e-6) * ph
                glow = QRadialGradient(QPointF(cx, cy), 10.0)
                glow.setColorAt(0.0, QColor(255, 255, 255, 245))
                glow.setColorAt(0.4, QColor(34, 211, 238, 180))
                glow.setColorAt(1.0, QColor(34, 211, 238, 0))
                p.setPen(Qt.NoPen)
                p.setBrush(QBrush(glow))
                p.drawEllipse(QPointF(cx, cy), 10.0, 10.0)
                p.setBrush(QColor(255, 255, 255))
                p.drawEllipse(QPointF(cx, cy), 2.8, 2.8)

        # 鼠标悬停十字准星与读数浮窗
        if self._hover_frac is not None and tip_lines:
            hx = x0 + pw * self._hover_frac
            p.setPen(QPen(QColor(255, 255, 255, 92), 1.0, Qt.DashLine))
            p.drawLine(QPointF(hx, y0), QPointF(hx, y1))
            txt = "  ".join(tip_lines)
            p.setFont(font(9.8, 600, mono=True))
            tw = p.fontMetrics().horizontalAdvance(txt) + 18
            tx = hx + 10 if hx + 10 + tw < x1 else hx - 10 - tw
            tr = QRectF(tx, y0 + 5, tw, 22)
            p.setPen(QPen(QColor(34, 211, 238, 140), 0.9))
            p.setBrush(QColor(6, 11, 24, 236))
            p.drawRoundedRect(tr, 6, 6)
            p.setPen(INK)
            p.drawText(tr, Qt.AlignCenter, txt)

        # x 轴刻度
        p.setFont(font(9.4, 500, mono=True))
        for k in range(5):
            fr = k / 4.0
            xk = x0 + pw * fr
            p.setPen(INK4)
            p.drawText(QRectF(xk - 26, y1 + 4, 52, 14), Qt.AlignCenter, f"{self.t_max * fr:.1f}s")
        p.setPen(INK4)
        p.setFont(font(9.2, 500))
        p.drawText(QRectF(x1 - 132, y0 - 22, 132, 16), Qt.AlignVCenter | Qt.AlignRight, "悬停查值 · 点击跳帧")
        p.end()

    def _draw_legend(self, p: QPainter, x: float, y: float, items: list[tuple[str, QColor]]):
        p.setFont(font(9.8, 500))
        cx = x
        for name, col in items:
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            p.drawRoundedRect(QRectF(cx, y + 6, 12, 3.2), 1.6, 1.6)
            p.setPen(INK2)
            tw = p.fontMetrics().horizontalAdvance(name)
            p.drawText(QRectF(cx + 16, y - 1, tw + 4, 16), Qt.AlignVCenter | Qt.AlignLeft, name)
            cx += tw + 30

    def _draw_yaxis(self, p: QPainter, x0: float, y0: float, y1: float, ymin: float, ymax: float, fmt: str):
        p.setFont(font(8.8, 500, mono=True))
        p.setPen(INK4)
        for k in (0, 2, 4):
            fr = k / 4.0
            yy = y1 - fr * (y1 - y0)
            vv = ymin + fr * (ymax - ymin)
            p.drawText(QRectF(0, yy - 7, x0 - 6, 14), Qt.AlignVCenter | Qt.AlignRight, fmt.format(vv))


WaveChart = MultiChannelWaveChart


# ----------------------------------------------------------------------------- 新组件 3：批量风险-摩擦二维发光散点图
class BatchRadarChart(QWidget):
    """横轴质量风险概率 0–100%（带 35%/65% 分区底带），纵轴预测 μ。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(168)
        self.points: list[tuple[str, float, float, str]] = []  # (label, qprob, mu, vkey)

    def set_points(self, pts: list[tuple[str, float, float, str]]):
        self.points = pts
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        x0, y0, x1, y1 = 48.0, 22.0, float(self.width()) - 22.0, float(self.height()) - 28.0
        pw, ph = max(80.0, x1 - x0), max(50.0, y1 - y0)

        # 三色风险分区背景带
        p.fillRect(QRectF(x0, y0, pw * 0.35, ph), QColor(16, 185, 129, 18))
        p.fillRect(QRectF(x0 + pw * 0.35, y0, pw * 0.30, ph), QColor(245, 158, 11, 18))
        p.fillRect(QRectF(x0 + pw * 0.65, y0, pw * 0.35, ph), QColor(251, 113, 133, 20))
        for thr, col, txt in ((0.35, GREEN, "可用 <35%"), (0.65, AMBER, "复核 35–65%"), (0.98, ROSE, "高风险 ≥65%")):
            if thr < 0.9:
                tx = x0 + pw * thr
                p.setPen(QPen(QColor(col.red(), col.green(), col.blue(), 110), 1.0, Qt.DashLine))
                p.drawLine(QPointF(tx, y0), QPointF(tx, y1))
        p.setFont(font(9.0, 600))
        p.setPen(GREEN_SOFT); p.drawText(QRectF(x0 + 6, y0 + 2, 80, 14), Qt.AlignLeft | Qt.AlignVCenter, "安全可用区")
        p.setPen(AMBER_SOFT); p.drawText(QRectF(x0 + pw * 0.35 + 6, y0 + 2, 80, 14), Qt.AlignLeft | Qt.AlignVCenter, "建议复核区")
        p.setPen(ROSE); p.drawText(QRectF(x0 + pw * 0.65 + 6, y0 + 2, 80, 14), Qt.AlignLeft | Qt.AlignVCenter, "高风险区")

        if not self.points:
            p.setPen(INK4)
            p.setFont(font(11.4, 500))
            p.drawText(QRectF(x0, y0, pw, ph), Qt.AlignCenter, "运行批量分析后，此处自动绘制 风险-摩擦 分布雷达")
            p.end()
            return

        mus = [pt[2] for pt in self.points]
        ymin = max(0.0, min(mus) - 0.02)
        ymax = max(mus) + 0.025
        if ymax - ymin < 0.06:
            ymax = ymin + 0.06

        # 水平虚线与纵轴
        p.setFont(font(8.8, 500, mono=True))
        for k in range(4):
            fr = k / 3.0
            yy = y1 - fr * ph
            p.setPen(QPen(QColor(148, 178, 224, 26), 0.8))
            p.drawLine(QPointF(x0, yy), QPointF(x1, yy))
            p.setPen(INK4)
            p.drawText(QRectF(0, yy - 7, x0 - 6, 14), Qt.AlignRight | Qt.AlignVCenter, f"{ymin + fr * (ymax - ymin):.3f}")
        for k in (0, 25, 50, 75, 100):
            xx = x0 + pw * k / 100.0
            p.setPen(INK4)
            p.drawText(QRectF(xx - 18, y1 + 5, 36, 14), Qt.AlignCenter, f"{k}%")

        # 绘制发光散点
        cmap = {"ok": GREEN_SOFT, "warn": AMBER_SOFT, "danger": ROSE}
        for lbl, qp, mu, vkey in self.points:
            cx = x0 + max(0.0, min(1.0, qp)) * pw
            cy = y1 - (mu - ymin) / max(ymax - ymin, 1e-6) * ph
            col = cmap.get(vkey, CYAN)
            gg = QRadialGradient(QPointF(cx, cy), 13.0)
            gg.setColorAt(0.0, QColor(col.red(), col.green(), col.blue(), 145))
            gg.setColorAt(1.0, QColor(col.red(), col.green(), col.blue(), 0))
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(gg))
            p.drawEllipse(QPointF(cx, cy), 13.0, 13.0)
            p.setBrush(col)
            p.setPen(QPen(QColor(255, 255, 255, 220), 1.0))
            p.drawEllipse(QPointF(cx, cy), 4.6, 4.6)
            p.setFont(font(9.0, 600, mono=True))
            p.setPen(INK)
            tx = cx + 8 if cx + 56 < x1 else cx - 50
            p.drawText(QRectF(tx, cy - 8, 46, 16), Qt.AlignVCenter | Qt.AlignLeft, lbl[:7])
        p.end()


# ----------------------------------------------------------------------------- 新组件 4：物理相关散点与回归趋势图
class PhysicsScatterChart(QWidget):
    """展示 f_act_q25 vs μ 真实散点（可用/复核分色 + 线性趋势线 + Spearman ρ）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(175)
        self.x = np.array([])
        self.y = np.array([])
        self.q = np.array([])
        self.rho = 0.755

    def set_data(self, x, y, q, rho: float = 0.755):
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.q = np.asarray(q, dtype=int)
        self.rho = float(rho)
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        if len(self.x) < 5:
            p.setPen(INK4); p.drawText(self.rect(), Qt.AlignCenter, "暂无散点数据"); p.end(); return
        x0, y0, x1, y1 = 44.0, 20.0, float(self.width()) - 18.0, float(self.height()) - 28.0
        pw, ph = max(60.0, x1 - x0), max(50.0, y1 - y0)
        xmin, xmax = float(np.nanmin(self.x)), float(np.nanmax(self.x))
        ymin, ymax = 0.0, max(float(np.nanmax(self.y)) * 1.06, 0.1)
        mask = np.isfinite(self.x) & np.isfinite(self.y)
        xv, yv, qv = self.x[mask], self.y[mask], self.q[mask]

        # 网格
        p.setFont(font(8.6, 500, mono=True))
        for k in range(5):
            fr = k / 4.0
            yy = y1 - fr * ph
            p.setPen(QPen(QColor(148, 178, 224, 24), 0.8, Qt.DotLine))
            p.drawLine(QPointF(x0, yy), QPointF(x1, yy))
            p.setPen(INK4)
            p.drawText(QRectF(0, yy - 7, x0 - 6, 14), Qt.AlignRight | Qt.AlignVCenter, f"{ymin + fr * (ymax - ymin):.2f}")
        for k in range(4):
            fr = k / 3.0
            xx = x0 + fr * pw
            p.setPen(INK4)
            p.drawText(QRectF(xx - 20, y1 + 4, 40, 14), Qt.AlignCenter, f"{xmin + fr * (xmax - xmin):.2f}")

        # 散点
        p.setPen(Qt.NoPen)
        for xi, yi, qi in zip(xv, yv, qv):
            cx = x0 + (xi - xmin) / max(xmax - xmin, 1e-6) * pw
            cy = y1 - (yi - ymin) / max(ymax - ymin, 1e-6) * ph
            col = QColor(251, 113, 133, 185) if qi == 1 else QColor(34, 211, 238, 175)
            p.setBrush(col)
            p.drawEllipse(QPointF(cx, cy), 3.1, 3.1)

        # 线性趋势线
        coef = np.polyfit(xv, yv, 1)
        xs = np.array([xmin, xmax])
        ys = np.polyval(coef, xs)
        p0 = QPointF(x0, y1 - (ys[0] - ymin) / max(ymax - ymin, 1e-6) * ph)
        p1 = QPointF(x1, y1 - (ys[1] - ymin) / max(ymax - ymin, 1e-6) * ph)
        p.save(); p.setClipRect(QRectF(x0, y0, pw, ph))
        p.setPen(QPen(AMBER_SOFT, 2.0, Qt.SolidLine))
        p.drawLine(p0, p1)
        p.restore()

        # ρ 徽标与图例
        badge = QRectF(x0 + 8, y0 + 2, 126, 20)
        p.setPen(QPen(QColor(245, 158, 11, 128), 0.9))
        p.setBrush(QColor(12, 18, 34, 224))
        p.drawRoundedRect(badge, 6, 6)
        p.setFont(font(9.2, 600, mono=True))
        p.setPen(AMBER_SOFT)
        p.drawText(badge, Qt.AlignCenter, f"Spearman ρ = {self.rho:.3f}")
        p.setFont(font(9.0, 500))
        p.setPen(Qt.NoPen); p.setBrush(CYAN); p.drawEllipse(QPointF(x1 - 102, y0 + 11), 3.2, 3.2)
        p.setPen(INK2); p.drawText(QRectF(x1 - 95, y0 + 3, 40, 16), Qt.AlignVCenter | Qt.AlignLeft, "可用")
        p.setPen(Qt.NoPen); p.setBrush(ROSE); p.drawEllipse(QPointF(x1 - 50, y0 + 11), 3.2, 3.2)
        p.setPen(INK2); p.drawText(QRectF(x1 - 43, y0 + 3, 42, 16), Qt.AlignVCenter | Qt.AlignLeft, "复核")
        p.end()


# ----------------------------------------------------------------------------- 半圆质量风险仪表弧
class GaugeArc(QWidget):
    """双层发光红黄绿分色刻弧，文字层级清爽无重叠。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(84)
        self.prob = 0.0
        self.color = GREEN

    def set_value(self, prob: float, color: QColor):
        self.prob = max(0.0, min(1.0, float(prob)))
        self.color = color
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        r = min(w * 0.43, h * 0.80)
        cx, cy = w / 2.0, h - 12.0
        rect = QRectF(cx - r, cy - r, 2 * r, 2 * r)
        pen_w = 9.0

        # 外圈分段底轨（绿 0-35% / 琥珀 35-65% / 珊瑚红 65-100%）
        out_r = rect.adjusted(-5.5, -5.5, 5.5, 5.5)
        for a0, span, cc in ((180, -63, GREEN), (117, -54, AMBER), (63, -63, ROSE)):
            p.setPen(QPen(QColor(cc.red(), cc.green(), cc.blue(), 82), 2.2, Qt.SolidLine, Qt.FlatCap))
            p.drawArc(out_r, int(a0 * 16), int(span * 16))

        # 主底轨
        p.setPen(QPen(QColor(148, 178, 224, 34), pen_w, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(rect, 180 * 16, -180 * 16)

        # 进度发光弧
        span = -180.0 * self.prob
        if abs(span) > 0.5:
            gc = QColor(self.color); gc.setAlpha(68)
            p.setPen(QPen(gc, pen_w + 6.0, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(rect, 180 * 16, int(span * 16))
            p.setPen(QPen(self.color, pen_w, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(rect, 180 * 16, int(span * 16))

        # 中心数字与副标签拉开明确距离
        p.setPen(INK)
        p.setFont(font(22, 700, display=True, tracking=-0.6))
        p.drawText(QRectF(cx - r, cy - r * 0.78, 2 * r, r * 0.48), Qt.AlignCenter, f"{self.prob * 100:.1f}%")
        p.setPen(INK3)
        p.setFont(font(9.2, 500))
        p.drawText(QRectF(cx - r, cy - 11, 2 * r, 14), Qt.AlignCenter, "综合风险")
        p.end()


# ----------------------------------------------------------------------------- 双极霓虹特征归因光谱
class ContribChart(QWidget):
    """Top 局部特征敏感度贡献（正贡献=熔岩琥珀，负贡献=冰川青，带末端发光圆点）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.items: list[tuple[str, float]] = []
        self.setMinimumHeight(88)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_items(self, contrib: dict, top_n: int = 6):
        pairs = sorted(contrib.items(), key=lambda kv: abs(float(kv[1])), reverse=True)[:top_n]
        self.items = [(str(k), float(v)) for k, v in pairs]
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        if not self.items:
            p.setPen(INK4)
            p.setFont(font(10.2, 500))
            p.drawText(self.rect(), Qt.AlignCenter, "所有核心特征均接近训练分布中位")
            p.end()
            return
        w, h = float(self.width()), float(self.height())
        label_w = min(118.0, w * 0.34)
        val_w = 56.0
        area_x = label_w + 6.0
        area_w = max(40.0, w - area_x - val_w - 8.0)
        mid_x = area_x + area_w / 2.0
        vmax = max(max(abs(v) for _, v in self.items), 1e-4)
        n = len(self.items)
        rh = min(21.0, (h - 6.0) / max(n, 1))
        top = (h - rh * n) / 2.0

        p.setPen(QPen(QColor(148, 178, 224, 62), 1.0))
        p.drawLine(QPointF(mid_x, top), QPointF(mid_x, top + rh * n))

        for i, (name, val) in enumerate(self.items):
            y = top + i * rh
            p.setPen(INK2)
            p.setFont(font(9.8, 500, mono=True))
            short = name if len(name) <= 14 else name[:13] + "…"
            p.drawText(QRectF(2, y, label_w, rh), Qt.AlignVCenter | Qt.AlignLeft, short)
            bw = max(4.0, (abs(val) / vmax) * (area_w * 0.44))
            col = AMBER if val >= 0 else CYAN
            bx = mid_x if val >= 0 else (mid_x - bw)
            end_x = (mid_x + bw) if val >= 0 else (mid_x - bw)
            bg = QLinearGradient(mid_x, 0, end_x, 0)
            c0 = QColor(col); c0.setAlpha(95)
            c1 = QColor(col); c1.setAlpha(240)
            bg.setColorAt(0.0, c0); bg.setColorAt(1.0, c1)
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(bg))
            p.drawRoundedRect(QRectF(bx, y + rh * 0.31, bw, max(4.5, rh * 0.38)), 2.5, 2.5)
            p.setBrush(QColor(255, 255, 255, 235))
            p.drawEllipse(QPointF(end_x, y + rh * 0.50), 2.4, 2.4)
            p.setPen(AMBER_SOFT if val >= 0 else CYAN)
            p.setFont(font(9.4, 600, mono=True))
            p.drawText(QRectF(area_x + area_w + 4, y, val_w, rh), Qt.AlignVCenter | Qt.AlignRight, f"{val:+.4f}")
        p.end()


# ----------------------------------------------------------------------------- 双环赛博发光环形图
class DonutChart(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(176)
        self.values = [162, 67]
        self.labels = ["质量可用", "需复核"]
        self.colors = [CYAN, AMBER]
        self.center_title = "29.3%"
        self.center_sub = "需复核占比"

    def set_values(self, values, labels, colors, center_title, center_sub):
        self.values, self.labels, self.colors = values, labels, colors
        self.center_title, self.center_sub = center_title, center_sub
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        d = min(h - 20, w * 0.46)
        cx, cy = 20 + d / 2.0, h / 2.0
        rect = QRectF(cx - d / 2.0, cy - d / 2.0, d, d)
        total = float(sum(self.values)) or 1.0
        pen_w = max(10.0, d * 0.125)
        p.setPen(QPen(QColor(129, 140, 248, 52), 1.2, Qt.DashLine))
        p.drawEllipse(rect.adjusted(-6, -6, 6, 6))
        arc_r = rect.adjusted(pen_w / 2 + 2, pen_w / 2 + 2, -pen_w / 2 - 2, -pen_w / 2 - 2)
        p.setPen(QPen(QColor(148, 178, 224, 28), pen_w, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(arc_r, 0, 360 * 16)
        start = 90.0
        for v, c in zip(self.values, self.colors):
            span = -360.0 * v / total
            glow = QColor(c); glow.setAlpha(62)
            p.setPen(QPen(glow, pen_w + 5.5, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(arc_r, int(start * 16), int(span * 16))
            p.setPen(QPen(c, pen_w, Qt.SolidLine, Qt.RoundCap))
            p.drawArc(arc_r, int(start * 16), int(span * 16))
            start += span
        p.setPen(INK)
        p.setFont(font(26, 700, display=True, tracking=-0.8))
        p.drawText(QRectF(cx - d / 2, cy - 22, d, 30), Qt.AlignCenter, self.center_title)
        p.setPen(INK3)
        p.setFont(font(10.0, 500))
        p.drawText(QRectF(cx - d / 2, cy + 12, d, 16), Qt.AlignCenter, self.center_sub)

        lx = cx + d / 2.0 + 26.0
        ly = cy - len(self.values) * 24.0
        for v, lab, c in zip(self.values, self.labels, self.colors):
            p.setPen(Qt.NoPen)
            p.setBrush(c)
            p.drawEllipse(QPointF(lx + 4, ly + 11), 4.2, 4.2)
            p.setPen(INK2)
            p.setFont(font(11.6, 600))
            p.drawText(QRectF(lx + 15, ly, 160, 20), Qt.AlignVCenter | Qt.AlignLeft, lab)
            p.setPen(INK)
            p.setFont(font(12.2, 700, mono=True))
            p.drawText(QRectF(lx + 15, ly + 19, 170, 20), Qt.AlignVCenter | Qt.AlignLeft,
                       f"{int(v)} 条 ({v / total * 100:.1f}%)")
            ly += 48.0
        p.end()


# ----------------------------------------------------------------------------- 直方图（冰青→电光紫渐变 + 琥珀金 KDE）
class HistogramWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.values = np.array([])
        self.setMinimumHeight(155)

    def set_values(self, vals):
        a = np.asarray(vals, dtype=float)
        self.values = a[np.isfinite(a)]
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        if len(self.values) < 4:
            p.end(); return
        x0, y0, x1, y1 = 18.0, 26.0, float(self.width()) - 18.0, float(self.height()) - 24.0
        pw, ph = max(40.0, x1 - x0), max(40.0, y1 - y0)
        vmin, vmax = float(np.min(self.values)), float(np.max(self.values))
        counts, edges = np.histogram(self.values, bins=18, range=(vmin, vmax))
        cmax = max(float(counts.max()), 1.0)
        bw = pw / len(counts)
        for i, c in enumerate(counts):
            t = i / max(len(counts) - 1, 1)
            bh = (c / cmax) * ph * 0.90
            bx = x0 + i * bw + bw * 0.14
            by = y1 - bh
            # 冰青 → 电光紫 柱体渐变
            r_c = int(34 + (129 - 34) * t)
            g_c = int(211 + (140 - 211) * t)
            b_c = int(238 + (248 - 238) * t)
            bg = QLinearGradient(0, by, 0, y1)
            bg.setColorAt(0.0, QColor(r_c, g_c, b_c, 228))
            bg.setColorAt(1.0, QColor(r_c, g_c, b_c, 42))
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(bg))
            p.drawRoundedRect(QRectF(bx, by, max(2.0, bw * 0.72), bh), 3.0, 3.0)

        # KDE 平滑曲线（琥珀金）
        xs = np.linspace(vmin, vmax, 96)
        bw_kde = max(float(np.std(self.values)) * (len(self.values) ** (-0.2)) * 0.85, 0.01)
        dens = np.mean(np.exp(-0.5 * ((xs[:, None] - self.values[None, :]) / bw_kde) ** 2), axis=1)
        dmax = max(float(dens.max()), 1e-6)
        path = QPainterPath()
        for i, (xv, dv) in enumerate(zip(xs, dens)):
            qx = x0 + (xv - vmin) / max(vmax - vmin, 1e-6) * pw
            qy = y1 - (dv / dmax) * ph * 0.88
            if i == 0:
                path.moveTo(qx, qy)
            else:
                path.lineTo(qx, qy)
        p.setPen(QPen(AMBER_SOFT, 2.0, Qt.SolidLine, Qt.RoundCap))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)

        # 均值/中位竖线
        mu, med = float(np.mean(self.values)), float(np.median(self.values))
        for val, col in ((mu, AMBER), (med, CYAN)):
            lx = x0 + (val - vmin) / max(vmax - vmin, 1e-6) * pw
            p.setPen(QPen(col, 1.2, Qt.DashLine))
            p.drawLine(QPointF(lx, y0), QPointF(lx, y1))

        # 顶部图例
        p.setFont(font(9.6, 600))
        p.setPen(AMBER_SOFT); p.drawText(QRectF(x1 - 210, 2, 70, 16), Qt.AlignRight, f"均值 {mu:.3f}")
        p.setPen(CYAN); p.drawText(QRectF(x1 - 135, 2, 68, 16), Qt.AlignRight, f"中位 {med:.3f}")
        p.setPen(INK3); p.drawText(QRectF(x1 - 64, 2, 64, 16), Qt.AlignRight, "— KDE")

        p.setFont(font(9.0, 500, mono=True))
        p.setPen(INK4)
        for k in range(5):
            fr = k / 4.0
            xx = x0 + pw * fr
            p.drawText(QRectF(xx - 20, y1 + 4, 40, 14), Qt.AlignCenter, f"{vmin + fr * (vmax - vmin):.2f}")
        p.end()


# ----------------------------------------------------------------------------- 多色光谱水平条形图
class HBarWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.items: list[tuple[str, float, str]] = []
        self.highlight: int | None = None
        self.row_h = 28
        self.color = CYAN
        self.palette: list[QColor] | None = None
        self.vmax: float | None = None
        self.label_frac = 0.48
        self.val_w = 60
        self.font_size = 11.2

    def set_items(self, items, highlight=None, row_h=28, color=CYAN, vmax=None,
                  label_frac=0.48, val_w=60, font_size=11.2, palette=None):
        self.items = list(items)
        self.highlight = highlight
        self.row_h = row_h
        self.color = color
        self.palette = palette
        self.vmax = vmax
        self.label_frac = label_frac
        self.val_w = val_w
        self.font_size = font_size
        self.setMinimumHeight(max(28, len(self.items) * row_h + 4))
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        if not self.items:
            p.end(); return
        w = float(self.width())
        label_w = max(84.0, w * self.label_frac)
        bar_x = label_w + 8.0
        bar_w = max(40.0, w - bar_x - self.val_w - 8.0)
        vmax = float(self.vmax) if self.vmax is not None else max([float(it[1]) for it in self.items] + [1e-6])
        vmax = max(vmax, 1e-6)
        bh = min(9.5, self.row_h * 0.34)
        for i, (nm, val, vtxt) in enumerate(self.items):
            y = i * self.row_h
            is_hi = (self.highlight is not None and i == self.highlight)
            p.setPen(INK if is_hi else INK2)
            p.setFont(font(self.font_size, 700 if is_hi else 500))
            p.drawText(QRectF(2, y, label_w, self.row_h), Qt.AlignVCenter | Qt.AlignLeft, str(nm))

            # 轨道
            ry = y + (self.row_h - bh) / 2.0
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(148, 178, 224, 28))
            p.drawRoundedRect(QRectF(bar_x, ry, bar_w, bh), bh / 2.0, bh / 2.0)

            fw = max(4.0, min(bar_w, (float(val) / vmax) * bar_w))
            if self.palette and i < len(self.palette):
                c0 = self.palette[i]
                g = QLinearGradient(bar_x, 0, bar_x + fw, 0)
                g.setColorAt(0.0, QColor(c0.red(), c0.green(), c0.blue(), 170))
                g.setColorAt(1.0, c0)
            elif is_hi:
                g = QLinearGradient(bar_x, 0, bar_x + fw, 0)
                g.setColorAt(0.0, AMBER)
                g.setColorAt(1.0, AMBER_SOFT)
            else:
                g = QLinearGradient(bar_x, 0, bar_x + fw, 0)
                g.setColorAt(0.0, CYAN_DEEP)
                g.setColorAt(1.0, self.color)
            p.setBrush(QBrush(g))
            p.drawRoundedRect(QRectF(bar_x, ry, fw, bh), bh / 2.0, bh / 2.0)

            p.setPen(AMBER_SOFT if is_hi else INK)
            p.setFont(font(self.font_size - 0.3, 700 if is_hi else 600, mono=True))
            p.drawText(QRectF(bar_x + bar_w + 6, y, self.val_w, self.row_h),
                       Qt.AlignVCenter | Qt.AlignRight, str(vtxt))
        p.end()


# ----------------------------------------------------------------------------- 向后兼容导出 Motion3DPane
from motion3d_pane import Motion3DPane  # noqa: E402, F401
