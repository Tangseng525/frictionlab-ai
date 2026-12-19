# -*- coding: utf-8 -*-
"""FrictionLab AI 桌面版 —— 液态玻璃（Liquid Glass）视觉系统与自绘组件。

设计参考：极地实验仪器 × 深色液态玻璃仪表盘：
- 全屏氛围背景（Blender 冰面渲染虚化图）+ 暗角渐变；
- 半透明玻璃卡片：白色竖向渐变 + 细描边 + 顶部高光 + 斜向镜面流光；
- Inter / Inter Tight 字体用于拉丁与数字，中文回退 Microsoft YaHei UI；
- 自绘图表（波浪信号图、直方图、环形图、水平条）与 OpenCV 帧解码的 3D 视频面板。
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PyQt5.QtCore import (QEvent, QObject, QPoint, QPointF, QPropertyAnimation, QRect, QRectF, QSize,
                          QTimer, QVariantAnimation, Qt, pyqtSignal, QEasingCurve)
from PyQt5.QtGui import (QBrush, QColor, QCursor, QFont, QFontDatabase, QImage, QLinearGradient,
                         QPainter, QPainterPath, QPen, QPixmap, QRadialGradient, QIcon)
from PyQt5.QtWidgets import (QComboBox, QDoubleSpinBox, QFrame, QHBoxLayout, QLabel, QPushButton,
                             QSizePolicy, QSlider, QVBoxLayout, QWidget, QSpacerItem)

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
ASSETS = ROOT / "assets"
ICON_DIR = ASSETS / "icons"
UI_DIR = ASSETS / "ui"
BLENDER_DIR = ASSETS / "blender"
FONT_DIR = ASSETS / "fonts" / "static"

# ----------------------------------------------------------------------------- 颜色
INK = QColor(255, 255, 255)
INK2 = QColor(255, 255, 255, 232)
INK3 = QColor(255, 255, 255, 194)
INK4 = QColor(255, 255, 255, 148)
CYAN = QColor(125, 231, 250)
CYAN_DEEP = QColor(34, 211, 238)
AMBER = QColor(251, 191, 36)
AMBER_SOFT = QColor(253, 210, 120)
GREEN = QColor(110, 231, 183)
ROSE = QColor(253, 164, 175)
DARK_TEXT = QColor(6, 30, 44)
BG_FALLBACK = QColor(4, 18, 27)


# ----------------------------------------------------------------------------- 字体
def register_fonts() -> None:
    if not FONT_DIR.exists():
        return
    for f in sorted(FONT_DIR.glob("*.ttf")):
        QFontDatabase.addApplicationFont(str(f))


def font(size: float, weight: int = 400, display: bool = False, mono: bool = False,
         tracking: float = 0.0) -> QFont:
    fams = (["JetBrains Mono", "Consolas"] if mono else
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


def icon_pixmap(name: str, size: int = 32, small: bool = False) -> QPixmap:
    """按设备像素比加载并缩放图标，保证高 DPI 屏幕下依旧锐利。"""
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


# ----------------------------------------------------------------------------- 玻璃绘制
def glass_path(rect: QRectF, radius: float = 24.0) -> QPainterPath:
    path = QPainterPath()
    path.addRoundedRect(rect.adjusted(0.6, 0.6, -0.6, -0.6), radius, radius)
    return path


def paint_glass_card(p: QPainter, rect: QRectF, radius: float = 24.0, strength: float = 1.0,
                     sheen: float | None = None, accent: QColor | None = None, warm: bool = False):
    """按参考稿的 liquid-glass 配方绘制一块玻璃面板。"""
    path = glass_path(rect, radius)
    p.save()
    p.setRenderHint(QPainter.Antialiasing, True)
    # 主体：白色竖向渐变（.20 → .258 → .252 → .232）
    g = QLinearGradient(rect.topLeft(), rect.bottomLeft())
    s = strength
    if warm:
        g.setColorAt(0.00, QColor(255, 236, 204, int(62 * s)))
        g.setColorAt(0.26, QColor(255, 228, 188, int(74 * s)))
        g.setColorAt(0.76, QColor(255, 222, 180, int(64 * s)))
        g.setColorAt(1.00, QColor(255, 232, 200, int(54 * s)))
    else:
        g.setColorAt(0.00, QColor(255, 255, 255, int(36 * s)))
        g.setColorAt(0.24, QColor(255, 255, 255, int(54 * s)))
        g.setColorAt(0.76, QColor(255, 255, 255, int(50 * s)))
        g.setColorAt(1.00, QColor(255, 255, 255, int(40 * s)))
    p.fillPath(path, QBrush(g))
    if accent is not None:
        ag = QLinearGradient(rect.topLeft(), rect.topRight())
        c0 = QColor(accent); c0.setAlpha(60)
        c1 = QColor(accent); c1.setAlpha(0)
        ag.setColorAt(0.0, c0)
        ag.setColorAt(0.6, c1)
        p.fillPath(path, QBrush(ag))
    # 斜向镜面流光
    if sheen is not None:
        p.save()
        p.setClipPath(path)
        band_w = rect.width() * 0.34
        cx = rect.left() + (rect.width() + band_w) * sheen - band_w
        sg = QLinearGradient(cx - band_w, rect.top(), cx + band_w, rect.bottom())
        sg.setColorAt(0.0, QColor(255, 255, 255, 0))
        sg.setColorAt(0.45, QColor(255, 255, 255, 10))
        sg.setColorAt(0.5, QColor(255, 255, 255, 40))
        sg.setColorAt(0.55, QColor(255, 255, 255, 10))
        sg.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(sg))
        p.drawPath(path)
        p.restore()
    # 细描边：顶部略亮、底部略暗
    bg = QLinearGradient(rect.topLeft(), rect.bottomLeft())
    bg.setColorAt(0.0, QColor(255, 255, 255, 128))
    bg.setColorAt(0.45, QColor(255, 255, 255, 54))
    bg.setColorAt(1.0, QColor(255, 255, 255, 66))
    p.setPen(QPen(QBrush(bg), 1.2))
    p.setBrush(Qt.NoBrush)
    p.drawPath(path)
    # 顶部内侧高光线
    p.setClipPath(path)
    hg = QLinearGradient(rect.left(), 0, rect.right(), 0)
    hg.setColorAt(0.0, QColor(255, 255, 255, 0))
    hg.setColorAt(0.28, QColor(255, 255, 255, 96))
    hg.setColorAt(0.55, QColor(255, 255, 255, 32))
    hg.setColorAt(1.0, QColor(255, 255, 255, 0))
    p.setPen(QPen(QBrush(hg), 1.3))
    p.drawLine(QPointF(rect.left() + radius * 0.9, rect.top() + 1.1),
               QPointF(rect.right() - radius * 0.9, rect.top() + 1.1))
    p.restore()
    p.restore()


class GlassCard(QWidget):
    """带布局能力的液态玻璃卡片；可选斜向流光动画。"""

    def __init__(self, parent=None, radius: float = 24.0, strength: float = 1.0, warm: bool = False,
                 animate: bool = False, accent: QColor | None = None, sheen: bool = True):
        super().__init__(parent)
        self._radius = radius
        self._strength = strength
        self._warm = warm
        self._accent = accent
        self._sheen = 0.22 if sheen else None
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WA_StyledBackground, False)
        if animate:
            self._anim = QVariantAnimation(self)
            self._anim.setStartValue(0.0)
            self._anim.setEndValue(1.0)
            self._anim.setDuration(1150)
            self._anim.setEasingCurve(QEasingCurve.OutCubic)
            self._anim.valueChanged.connect(self._on_sheen)
            QTimer.singleShot(900, self._anim.start)

    def _on_sheen(self, v):
        self._sheen = v * 1.4 - 0.2
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        paint_glass_card(p, QRectF(self.rect()), self._radius, self._strength, self._sheen, self._accent, self._warm)
        p.end()


# ----------------------------------------------------------------------------- 按钮
class PillButton(QPushButton):
    """胶囊玻璃按钮：variant = glass / primary / ghost / danger。"""

    def __init__(self, text: str = "", variant: str = "glass", icon: str | QIcon | None = None,
                 parent=None, height: int = 38, size: float = 13.0, radius: float | None = None):
        super().__init__(text, parent)
        self.variant = variant
        self._height = height
        self._radius = radius if radius is not None else height / 2
        self._size = size
        self._left_icon = None
        self._has_icon = False
        if isinstance(icon, QIcon) and not icon.isNull():
            self._has_icon = True
            self.setIcon(icon)
            self.setIconSize(QSize(16, 16))
        self.setCursor(Qt.PointingHandCursor)
        self.setFixedHeight(height)
        self.setFont(font(size, 500))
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
        w = fm.horizontalAdvance(self.text()) + 34
        if self._has_icon:
            w += 22
        return QSize(max(w, 64), self._height)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(r, self._radius, self._radius)
        down = self.isDown()
        if self.variant == "primary":
            alpha = 245 if self._hover else 228
            if down:
                alpha = 205
            p.fillPath(path, QColor(255, 255, 255, alpha))
            pen = QPen(QColor(255, 255, 255, 255), 1.0)
        elif self.variant == "danger":
            p.fillPath(path, QColor(244, 63, 94, 210 if self._hover else 160))
            pen = QPen(QColor(255, 255, 255, 60), 1.0)
        elif self.variant == "ghost":
            p.fillPath(path, QColor(255, 255, 255, 34 if self._hover else 14))
            pen = QPen(QColor(255, 255, 255, 54 if self._hover else 30), 1.0)
        else:
            p.fillPath(path, QColor(255, 255, 255, 64 if self._hover else 42))
            if down:
                p.fillPath(path, QColor(255, 255, 255, 84))
            pen = QPen(QColor(255, 255, 255, 104 if self._hover else 70), 1.0)
        if self.variant == "primary":
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)
        else:
            p.setPen(pen)
            p.setBrush(Qt.NoBrush)
            p.drawPath(path)
            # 顶部高光
            hg = QLinearGradient(r.left(), 0, r.right(), 0)
            hg.setColorAt(0, QColor(255, 255, 255, 0))
            hg.setColorAt(0.5, QColor(255, 255, 255, 90))
            hg.setColorAt(1, QColor(255, 255, 255, 0))
            p.setClipPath(path)
            p.setPen(QPen(QBrush(hg), 1.1))
            p.drawLine(QPointF(r.left() + self._radius, r.top() + 1),
                       QPointF(r.right() - self._radius, r.top() + 1))
            p.setClipping(False)
        color = DARK_TEXT if self.variant == "primary" else INK
        if not self.isEnabled():
            color = QColor(color); color.setAlpha(110)
        p.setPen(color)
        p.setFont(self.font())
        rect = r.toRect()
        if self._has_icon:
            rect = rect.adjusted(20, 0, -6, 0)
        p.drawText(rect, Qt.AlignCenter, self.text())
        p.end()


class WindowButton(QWidget):
    clicked = pyqtSignal()

    def __init__(self, kind: str, parent=None):
        super().__init__(parent)
        self.kind = kind
        self._hover = False
        self.setFixedSize(34, 34)
        self.setCursor(Qt.PointingHandCursor)

    def enterEvent(self, e):
        self._hover = True
        self.update()

    def leaveEvent(self, e):
        self._hover = False
        self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self.rect().contains(e.pos()):
            self.clicked.emit()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(2, 2, self.width() - 4, self.height() - 4)
        if self.kind == "close" and self._hover:
            p.setBrush(QColor(244, 63, 94, 220))
        else:
            p.setBrush(QColor(255, 255, 255, 46 if self._hover else 22))
        p.setPen(QPen(QColor(255, 255, 255, 80 if self._hover else 34), 1))
        p.drawEllipse(r)
        pen = QPen(QColor(255, 255, 255, 235), 1.5)
        pen.setCapStyle(Qt.RoundCap)
        p.setPen(pen)
        c = QPointF(self.width() / 2, self.height() / 2)
        if self.kind == "min":
            p.drawLine(QPointF(c.x() - 5, c.y() + 0.5), QPointF(c.x() + 5, c.y() + 0.5))
        elif self.kind == "max":
            p.drawRoundedRect(QRectF(c.x() - 4.5, c.y() - 4.5, 9, 9), 1.5, 1.5)
        else:
            p.drawLine(QPointF(c.x() - 4.5, c.y() - 4.5), QPointF(c.x() + 4.5, c.y() + 4.5))
            p.drawLine(QPointF(c.x() + 4.5, c.y() - 4.5), QPointF(c.x() - 4.5, c.y() + 4.5))
        p.end()


class IconToolButton(QWidget):
    """圆形玻璃工具按钮，自绘线性图标：plus / download / info / refresh。"""

    clicked = pyqtSignal()

    def __init__(self, kind: str, tip: str = "", parent=None, size: int = 40):
        super().__init__(parent)
        self.kind = kind
        self._hover = False
        self.setFixedSize(size, size)
        self.setCursor(Qt.PointingHandCursor)
        self.setToolTip(tip)

    def enterEvent(self, e):
        self._hover = True
        self.update()

    def leaveEvent(self, e):
        self._hover = False
        self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self.rect().contains(e.pos()):
            self.clicked.emit()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(1.5, 1.5, self.width() - 3, self.height() - 3)
        p.setBrush(QColor(255, 255, 255, 68 if self._hover else 38))
        p.setPen(QPen(QColor(255, 255, 255, 110 if self._hover else 62), 1.0))
        p.drawEllipse(r)
        pen = QPen(QColor(255, 255, 255, 238), 1.7)
        pen.setCapStyle(Qt.RoundCap)
        pen.setJoinStyle(Qt.RoundJoin)
        p.setPen(pen)
        c = QPointF(self.width() / 2, self.height() / 2)
        if self.kind == "plus":
            p.drawLine(QPointF(c.x() - 6, c.y()), QPointF(c.x() + 6, c.y()))
            p.drawLine(QPointF(c.x(), c.y() - 6), QPointF(c.x(), c.y() + 6))
        elif self.kind == "download":
            p.drawLine(QPointF(c.x(), c.y() - 6.5), QPointF(c.x(), c.y() + 3))
            p.drawLine(QPointF(c.x() - 4.5, c.y() - 1.5), QPointF(c.x(), c.y() + 3))
            p.drawLine(QPointF(c.x() + 4.5, c.y() - 1.5), QPointF(c.x(), c.y() + 3))
            p.drawLine(QPointF(c.x() - 6, c.y() + 6.5), QPointF(c.x() + 6, c.y() + 6.5))
        elif self.kind == "info":
            p.drawEllipse(QPointF(c.x(), c.y() - 4.5), 0.9, 0.9)
            p.drawLine(QPointF(c.x(), c.y() - 1.2), QPointF(c.x(), c.y() + 5.5))
            p.drawEllipse(c, 7.0, 7.0)
        elif self.kind == "refresh":
            p.drawArc(QRectF(c.x() - 6, c.y() - 6, 12, 12), 40 * 16, 280 * 16)
            p.drawLine(QPointF(c.x() + 1.5, c.y() - 7.2), QPointF(c.x() + 5.6, c.y() - 4.6))
            p.drawLine(QPointF(c.x() + 5.6, c.y() - 4.6), QPointF(c.x() + 6.4, c.y() - 0.6))
        p.end()


class WindowControl(QWidget):
    """玻璃胶囊内的最小化 / 最大化 / 关闭 三个窗口按钮。"""

    minimize = pyqtSignal()
    maximize = pyqtSignal()
    close = pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(8, 4, 8, 4)
        lay.setSpacing(2)
        self.b_min = WindowButton("min"); self.b_max = WindowButton("max"); self.b_close = WindowButton("close")
        for b in (self.b_min, self.b_max, self.b_close):
            lay.addWidget(b)
        self.b_min.clicked.connect(self.minimize)
        self.b_max.clicked.connect(self.maximize)
        self.b_close.clicked.connect(self.close)
        self.setFixedSize(3 * 34 + 16 + 4, 42)

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        path = QPainterPath()
        path.addRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 21, 21)
        p.fillPath(path, QColor(255, 255, 255, 30))
        p.setPen(QPen(QColor(255, 255, 255, 56), 1))
        p.drawPath(path)
        p.end()


class Pill(QLabel):
    """小型玻璃胶囊标签。"""

    def __init__(self, text: str, color: QColor | None = None, dot: bool = False, parent=None,
                 size: float = 11.5, bold: bool = True, pad_h: int = 12, height: int = 28):
        super().__init__(text, parent)
        self._color = color
        self._dot = dot
        self._pad_h = pad_h
        self._bold = bold
        self.setFont(font(size, 600))
        self.setFixedHeight(height)
        self._recalc()

    def _recalc(self):
        fm = self.fontMetrics()
        w = fm.horizontalAdvance(self.text()) + self._pad_h * 2 + (16 if self._dot else 0)
        self.setFixedWidth(max(w, 48))

    def set_color(self, color: QColor | None):
        self._color = color
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        r = QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        path = QPainterPath()
        path.addRoundedRect(r, r.height() / 2, r.height() / 2)
        base = self._color if self._color is not None else QColor(255, 255, 255)
        fill = QColor(base); fill.setAlpha(50 if self._color is not None else 40)
        p.fillPath(path, fill)
        border = QColor(base); border.setAlpha(130 if self._color is not None else 90)
        p.setPen(QPen(border, 1.0)); p.setBrush(Qt.NoBrush); p.drawPath(path)
        x = self._pad_h
        if self._dot:
            dc = base if self._color is not None else INK
            p.setPen(Qt.NoPen); p.setBrush(dc)
            p.drawEllipse(QPointF(x + 3.5, self.height() / 2), 3.2, 3.2)
            x += 15
        text_color = QColor(base if self._color is not None else INK)
        text_color.setAlpha(240)
        p.setPen(text_color)
        p.setFont(self.font())
        p.drawText(QRect(x - 2, 0, self.width() - x - self._pad_h + 2, self.height()), Qt.AlignVCenter | Qt.AlignLeft, self.text())
        p.end()


# ----------------------------------------------------------------------------- 表单控件
def _save_chevron():
    UI_DIR.mkdir(parents=True, exist_ok=True)
    path = UI_DIR / "chevron_down.png"
    if path.exists():
        return str(path)
    pm = QPixmap(24, 24); pm.fill(Qt.transparent)
    p = QPainter(pm); p.setRenderHint(QPainter.Antialiasing)
    pen = QPen(QColor(255, 255, 255, 230), 2.2); pen.setCapStyle(Qt.RoundCap); pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    p.drawPolyline(QPointF(6, 9.5), QPointF(12, 15), QPointF(18, 9.5))
    p.end()
    pm.save(str(path), "PNG")
    return str(path)


class GlassCombo(QComboBox):
    def __init__(self, parent=None, width: int | None = None, height: int = 38, size: float = 12.5):
        super().__init__(parent)
        chev = _save_chevron().replace("\\", "/")
        self.setFixedHeight(height)
        if width:
            self.setFixedWidth(width)
        self.setFont(font(size, 500))
        self.setCursor(Qt.PointingHandCursor)
        self.setMaxVisibleItems(14)
        self.setStyleSheet(f"""
            QComboBox {{
                background: rgba(255,255,255,0.13);
                border: 1px solid rgba(255,255,255,0.24);
                border-radius: {height//2}px;
                padding: 0 34px 0 15px;
                color: white;
            }}
            QComboBox:hover {{ background: rgba(255,255,255,0.20); border-color: rgba(255,255,255,0.36); }}
            QComboBox::drop-down {{ border: none; width: 30px; }}
            QComboBox::down-arrow {{ image: url("{chev}"); width: 12px; height: 12px; }}
            QComboBox QAbstractItemView {{
                background: #0B2438; color: #E9F5FF; border: 1px solid rgba(255,255,255,0.22);
                border-radius: 12px; outline: 0; padding: 6px; selection-background-color: rgba(103,232,249,0.26);
                selection-color: white;
            }}
            QComboBox QAbstractItemView::item {{ min-height: 30px; padding: 4px 8px; border-radius: 8px; }}
        """)
        view = self.view().window()
        view.setWindowFlags(Qt.Popup | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint)
        view.setAttribute(Qt.WA_TranslucentBackground, True)


class GlassSpin(QDoubleSpinBox):
    def __init__(self, parent=None, width: int = 112, height: int = 38, minimum=0.1, maximum=50.0,
                 value=3.85, step=0.05):
        super().__init__(parent)
        self.setDecimals(2)
        self.setRange(minimum, maximum)
        self.setSingleStep(step)
        self.setValue(value)
        self.setFixedHeight(height)
        self.setFixedWidth(width)
        self.setFont(font(12.5, 500))
        self.setButtonSymbols(QDoubleSpinBox.NoButtons)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet(f"""
            QDoubleSpinBox {{
                background: rgba(255,255,255,0.13);
                border: 1px solid rgba(255,255,255,0.24);
                border-radius: {height//2}px;
                padding: 0 10px;
                color: white;
                selection-background-color: rgba(103,232,249,0.35);
            }}
            QDoubleSpinBox:hover {{ background: rgba(255,255,255,0.20); }}
            QDoubleSpinBox:focus {{ border-color: rgba(125,231,250,0.7); }}
        """)


# ----------------------------------------------------------------------------- 标签工具
def label(text: str, size: float = 13, color: QColor = INK2, weight: int = 400, display: bool = False,
          tracking: float = 0.0, wrap: bool = False) -> QLabel:
    lb = QLabel(text)
    lb.setFont(font(size, weight, display=display, tracking=tracking))
    lb.setStyleSheet(f"color: rgba({color.red()},{color.green()},{color.blue()},{color.alpha()}); background: transparent;")
    lb.setAttribute(Qt.WA_TranslucentBackground, True)
    lb.setWordWrap(wrap)
    return lb


def hline(color_alpha: int = 36) -> QFrame:
    fr = QFrame()
    fr.setFixedHeight(1)
    fr.setStyleSheet(f"background: rgba(255,255,255,{color_alpha}); border: none;")
    return fr


# ----------------------------------------------------------------------------- 信号 / 注意力波浪图（自绘）
class WaveChart(QWidget):
    """自绘信号图：白色发光主曲线 + 青色渐变填充 + 琥珀稳态区间 + 左→右揭示动画。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(160)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.t = np.linspace(0, 1, 2)
        self.force = np.zeros(2)
        self.alpha = np.zeros(2)
        self.band = (0.3, 0.6)
        self.t_max = 1.0
        self._reveal = 0.0
        self._anim = QVariantAnimation(self)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.setDuration(1050)
        self._anim.setEasingCurve(QEasingCurve.OutCubic)
        self._anim.valueChanged.connect(self._on_reveal)

    def _on_reveal(self, v):
        self._reveal = float(v)
        self.update()

    def set_data(self, force, alpha, duration: float, band: tuple[float, float] | None = None, animate: bool = True):
        f = np.asarray(force, dtype=float).copy()
        f[~np.isfinite(f)] = 0.0
        a = np.asarray(alpha, dtype=float).copy() if alpha is not None else np.zeros_like(f)
        a[~np.isfinite(a)] = 0.0
        self.force = f
        self.alpha = a
        self.t_max = max(float(duration), 1e-3)
        self.t = np.linspace(0, 1, len(f)) if len(f) > 1 else np.array([0.0, 1.0])
        if band is None:
            band = self._find_band(a)
        self.band = band
        if animate:
            self._anim.stop()
            self._anim.start()
        else:
            self._reveal = 1.0
            self.update()

    @staticmethod
    def _find_band(alpha) -> tuple[float, float]:
        a = np.asarray(alpha, dtype=float)
        if a.size < 4 or float(np.nanmax(a)) <= 0:
            return (0.35, 0.65)
        thr = 0.45 * float(np.nanmax(a))
        idx = np.where(a >= thr)[0]
        if idx.size == 0:
            return (0.35, 0.65)
        return (float(idx.min()) / (a.size - 1), float(idx.max()) / (a.size - 1))

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        ml, mr, mt, mb = 14, 14, 30, 28
        x0, x1, y0, y1 = ml, w - mr, mt, h - mb
        pw, ph = max(1, x1 - x0), max(1, y1 - y0)

        # 背景网格
        p.setPen(QPen(QColor(255, 255, 255, 20), 1))
        for k in range(1, 4):
            yy = y0 + ph * k / 4
            p.drawLine(QPointF(x0, yy), QPointF(x1, yy))
        p.setPen(QPen(QColor(255, 255, 255, 34), 1))
        p.drawLine(QPointF(x0, y1), QPointF(x1, y1))

        # 稳态区间高亮
        b0, b1 = self.band
        bx0, bx1 = x0 + pw * max(0.0, min(1.0, b0)), x0 + pw * max(0.0, min(1.0, b1))
        if bx1 - bx0 > 4:
            pgrad = QLinearGradient(bx0, 0, bx1, 0)
            pgrad.setColorAt(0, QColor(251, 191, 36, 8))
            pgrad.setColorAt(0.5, QColor(251, 191, 36, 34))
            pgrad.setColorAt(1, QColor(251, 191, 36, 8))
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(pgrad))
            p.drawRoundedRect(QRectF(bx0, y0 + 2, bx1 - bx0, ph - 2), 10, 10)
            p.setPen(QPen(QColor(251, 191, 36, 90), 1, Qt.DashLine))
            p.drawLine(QPointF(bx0, y0 + 3), QPointF(bx0, y1))
            p.drawLine(QPointF(bx1, y0 + 3), QPointF(bx1, y1))
            # 稳态区间在图例中统一标注，避免与曲线/图例重叠

        if len(self.force) < 2:
            p.end()
            return
        f = self.force
        fmax = float(np.nanmax(f)) if len(f) else 0.0
        fmax = max(fmax, 1e-6)
        fn = np.clip(f / fmax, 0.0, 1.05)
        pts = [QPointF(x0 + pw * self.t[i], y1 - ph * (0.06 + 0.90 * fn[i])) for i in range(len(f))]

        line = QPainterPath()
        line.moveTo(pts[0])
        for pt in pts[1:]:
            line.lineTo(pt)
        # 填充区域
        fill = QPainterPath(line)
        fill.lineTo(QPointF(x0 + pw, y1))
        fill.lineTo(QPointF(x0, y1))
        fill.closeSubpath()

        p.save()
        p.setClipRect(QRectF(x0 - 2, 0, pw * max(0.0, min(1.0, self._reveal)) + 2, h))
        fg = QLinearGradient(0, y0, 0, y1)
        fg.setColorAt(0.0, QColor(125, 231, 250, 128))
        fg.setColorAt(0.55, QColor(103, 232, 249, 46))
        fg.setColorAt(1.0, QColor(103, 232, 249, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(fg))
        p.drawPath(fill)
        # 多次描边形成辉光
        for width, alpha in ((9.0, 18), (5.0, 34), (2.4, 235)):
            pen = QPen(QColor(232, 251, 255, alpha), width)
            pen.setCapStyle(Qt.RoundCap); pen.setJoinStyle(Qt.RoundJoin)
            p.setPen(pen); p.setBrush(Qt.NoBrush)
            p.drawPath(line)
        # 末端亮点
        if 0.02 < self._reveal:
            idx = min(int(round(self._reveal * (len(pts) - 1))), len(pts) - 1)
            tip = pts[idx]
            glow = QRadialGradient(tip, 14)
            glow.setColorAt(0, QColor(180, 245, 255, 210))
            glow.setColorAt(0.35, QColor(103, 232, 249, 110))
            glow.setColorAt(1, QColor(103, 232, 249, 0))
            p.setPen(Qt.NoPen); p.setBrush(QBrush(glow))
            p.drawEllipse(tip, 14, 14)
            p.setBrush(QColor(255, 255, 255, 250))
            p.drawEllipse(tip, 3.0, 3.0)
        p.restore()

        # x 轴时间刻度
        p.setPen(QColor(255, 255, 255, 150))
        p.setFont(font(10.5, 500))
        for k in range(5):
            frac = k / 4
            xk = x0 + pw * frac
            p.setPen(QPen(QColor(255, 255, 255, 70), 1))
            p.drawLine(QPointF(xk, y1), QPointF(xk, y1 + 4))
            p.setPen(QColor(255, 255, 255, 150))
            lab = f"{self.t_max * frac:.1f}s"
            p.drawText(QRectF(xk - 26, y1 + 6, 52, 16), Qt.AlignCenter, lab)
        # 左上角图例（三项：主曲线 / 注意力高权区 / 稳态区间带）
        p.setFont(font(10.8, 500))
        ly = y0 - 29
        p.setPen(Qt.NoPen); p.setBrush(QColor(232, 251, 255, 240))
        p.drawRoundedRect(QRectF(x0, ly + 8, 16, 3), 1.5, 1.5)
        p.setPen(QColor(255, 255, 255, 214))
        p.drawText(QRectF(x0 + 22, ly, 118, 18), Qt.AlignVCenter | Qt.AlignLeft, "归一化推力 f(t)")
        x2 = x0 + 136
        p.setPen(Qt.NoPen); p.setBrush(QColor(251, 191, 36, 235))
        p.drawRoundedRect(QRectF(x2, ly + 8, 12, 3), 1.5, 1.5)
        p.setPen(QColor(255, 255, 255, 214))
        p.drawText(QRectF(x2 + 17, ly, 140, 18), Qt.AlignVCenter | Qt.AlignLeft, "稳态注意力高权区")
        x3 = x2 + 146
        p.setPen(Qt.NoPen); p.setBrush(QColor(251, 191, 36, 70))
        p.drawRoundedRect(QRectF(x3, ly + 3, 12, 12), 3, 3)
        p.setPen(QColor(255, 255, 255, 214))
        p.drawText(QRectF(x3 + 17, ly, 118, 18), Qt.AlignVCenter | Qt.AlignLeft, "PGAP 稳态区间")
        p.end()


# ----------------------------------------------------------------------------- 环形图
class DonutChart(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(190)
        self.values = [162, 67]
        self.labels = ["质量可用", "需复核"]
        self.colors = [QColor(125, 231, 250), QColor(251, 191, 36)]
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
        d = min(h - 16, w * 0.52)
        cx, cy = 20 + d / 2, h / 2
        rect = QRectF(cx - d / 2, cy - d / 2, d, d)
        total = float(sum(self.values)) or 1.0
        pen_w = max(10.0, d * 0.12)
        # 轨道
        p.setPen(QPen(QColor(255, 255, 255, 28), pen_w, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(rect.adjusted(pen_w / 2 + 2, pen_w / 2 + 2, -pen_w / 2 - 2, -pen_w / 2 - 2), 0, 360 * 16)
        start = 90.0
        for v, c in zip(self.values, self.colors):
            span = -360.0 * v / total
            pen = QPen(c, pen_w, Qt.SolidLine, Qt.RoundCap)
            p.setPen(pen)
            p.drawArc(rect.adjusted(pen_w / 2 + 2, pen_w / 2 + 2, -pen_w / 2 - 2, -pen_w / 2 - 2),
                      int(start * 16), int(span * 16))
            start += span
        # 中心文字
        p.setPen(INK)
        p.setFont(font(int(max(20, d * 0.18)), 600, display=True, tracking=-0.5))
        p.drawText(QRectF(cx - d / 2, cy - d * 0.24, d, d * 0.34), Qt.AlignCenter, self.center_title)
        p.setPen(INK3)
        p.setFont(font(11, 500))
        p.drawText(QRectF(cx - d / 2, cy + d * 0.08, d, d * 0.22), Qt.AlignCenter, self.center_sub)
        # 图例
        lx = cx + d / 2 + 22
        p.setFont(font(12, 500))
        for i, (lab, v, c) in enumerate(zip(self.labels, self.values, self.colors)):
            yy = cy - 22 + i * 34
            p.setPen(Qt.NoPen); p.setBrush(c)
            p.drawRoundedRect(QRectF(lx, yy + 3, 9, 9), 3, 3)
            p.setPen(INK2)
            p.setFont(font(12, 500))
            p.drawText(QRectF(lx + 16, yy - 2, 110, 20), Qt.AlignVCenter | Qt.AlignLeft, lab)
            p.setPen(INK)
            p.setFont(font(15, 600, display=True))
            p.drawText(QRectF(lx + 16, yy + 15, 110, 22), Qt.AlignVCenter | Qt.AlignLeft, f"{v} 条")
        p.end()


# ----------------------------------------------------------------------------- 直方图
class HistogramWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(180)
        self.values = np.array([])
        self.bins = 22

    def set_values(self, values):
        v = np.asarray(values, dtype=float)
        v = v[np.isfinite(v)]
        self.values = v
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w, h = self.width(), self.height()
        ml, mr, mt, mb = 16, 16, 16, 30
        x0, x1, y0, y1 = ml, w - mr, mt, h - mb
        pw, ph = max(1, x1 - x0), max(1, y1 - y0)
        p.setPen(QPen(QColor(255, 255, 255, 22), 1))
        for k in range(1, 4):
            yy = y0 + ph * k / 4
            p.drawLine(QPointF(x0, yy), QPointF(x1, yy))
        p.setPen(QPen(QColor(255, 255, 255, 38), 1))
        p.drawLine(QPointF(x0, y1), QPointF(x1, y1))
        v = self.values
        if v.size < 3:
            p.end(); return
        lo = max(0.0, float(np.percentile(v, 0.5)) * 0.92)
        hi = float(np.percentile(v, 99.5)) * 1.04
        counts, edges = np.histogram(v, bins=self.bins, range=(lo, hi))
        cmax = max(int(counts.max()), 1)
        bw = pw / len(counts)
        for i, c in enumerate(counts):
            if c <= 0:
                continue
            bh = ph * 0.92 * (c / cmax) ** 0.85
            bx = x0 + i * bw
            bar = QRectF(bx + bw * 0.16, y1 - bh, bw * 0.68, bh)
            g = QLinearGradient(0, y1 - bh, 0, y1)
            g.setColorAt(0, QColor(180, 244, 255, 225))
            g.setColorAt(0.55, QColor(103, 232, 249, 150))
            g.setColorAt(1, QColor(103, 232, 249, 36))
            p.setPen(Qt.NoPen); p.setBrush(QBrush(g))
            p.drawRoundedRect(bar, min(4.0, bw * 0.3), min(4.0, bw * 0.3))
        # 均值 / 中位线
        mean_v, med_v = float(np.mean(v)), float(np.median(v))
        for val, col, lab in ((mean_v, QColor(251, 191, 36, 230), f"均值 {mean_v:.3f}"),
                              (med_v, QColor(255, 255, 255, 170), f"中位 {med_v:.3f}")):
            if lo <= val <= hi:
                xx = x0 + pw * (val - lo) / (hi - lo)
                pen = QPen(col, 1.3, Qt.DashLine); pen.setDashPattern([4, 3])
                p.setPen(pen)
                p.drawLine(QPointF(xx, y0), QPointF(xx, y1))
        # 图例放到右上
        p.setFont(font(10.6, 500))
        lx = x1 - 176
        p.setPen(QColor(251, 191, 36, 235))
        p.drawText(QRectF(lx, y0 - 6, 86, 16), Qt.AlignLeft | Qt.AlignVCenter, f"均值 {mean_v:.3f}")
        p.setPen(QColor(255, 255, 255, 190))
        p.drawText(QRectF(lx + 88, y0 - 6, 92, 16), Qt.AlignLeft | Qt.AlignVCenter, f"中位 {med_v:.3f}")
        # x 轴
        p.setFont(font(10.5, 500))
        for k in range(5):
            frac = k / 4
            val = lo + (hi - lo) * frac
            xx = x0 + pw * frac
            p.setPen(QPen(QColor(255, 255, 255, 70), 1))
            p.drawLine(QPointF(xx, y1), QPointF(xx, y1 + 4))
            p.setPen(QColor(255, 255, 255, 150))
            p.drawText(QRectF(xx - 24, y1 + 7, 48, 16), Qt.AlignCenter, f"{val:.2f}")
        p.end()


# ----------------------------------------------------------------------------- 水平条
class HBarWidget(QWidget):
    """水平条列表；items = [(label, value_for_bar, display_text), ...]。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.items: list[tuple[str, float, str]] = []
        self.highlight: int | None = None
        self.bar_color = QColor(125, 231, 250)
        self._row_h = 34
        self._vmax: float | None = None
        self._label_frac = 0.36
        self._val_w = 92
        self._font_size = 12.2

    def set_items(self, items, highlight=None, row_h=34, color=None, vmax=None, label_frac=0.36,
                  val_w=92, font_size=12.2):
        self.items = items
        self.highlight = highlight
        self._row_h = row_h
        if color is not None:
            self.bar_color = color
        self._vmax = vmax
        self._label_frac = label_frac
        self._val_w = val_w
        self._font_size = font_size
        self.setMinimumHeight(len(items) * row_h + 8)
        self.update()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        if not self.items:
            p.end(); return
        w, h = self.width(), self.height()
        label_w = min(190, int(w * self._label_frac))
        val_w = self._val_w
        track_x = label_w + 8
        track_w = max(24, w - track_x - val_w - 8)
        vmax = self._vmax if self._vmax else max([v for _, v, _ in self.items] + [1e-9])
        vmax = max(vmax, 1e-9)
        rh = self._row_h
        top = (h - rh * len(self.items)) / 2 + 2
        for i, (lab, val, txt) in enumerate(self.items):
            y = top + i * rh
            hl = (self.highlight is not None and i == self.highlight)
            if hl:
                p.setPen(Qt.NoPen)
                p.setBrush(QColor(255, 255, 255, 30))
                p.drawRoundedRect(QRectF(0, y, w, rh - 4), 10, 10)
            p.setPen(INK if hl else INK2)
            p.setFont(font(self._font_size, 600 if hl else 500))
            p.drawText(QRectF(10, y, label_w - 12, rh - 4), Qt.AlignVCenter | Qt.AlignLeft, lab)
            ty = y + (rh - 4) / 2 - 3.5
            p.setPen(Qt.NoPen); p.setBrush(QColor(255, 255, 255, 26))
            p.drawRoundedRect(QRectF(track_x, ty, track_w, 7), 3.5, 3.5)
            frac = max(0.02, min(1.0, val / vmax))
            bw = max(6.0, track_w * frac)
            g = QLinearGradient(track_x, 0, track_x + bw, 0)
            c0 = QColor(251, 191, 36) if hl else self.bar_color
            g.setColorAt(0, QColor(c0.red(), c0.green(), c0.blue(), 225))
            g.setColorAt(1, QColor(255, 255, 255, 235))
            p.setPen(Qt.NoPen); p.setBrush(QBrush(g))
            p.drawRoundedRect(QRectF(track_x, ty, bw, 7), 3.5, 3.5)
            p.setPen(INK if hl else INK2)
            p.setFont(font(self._font_size, 600 if hl else 500))
            p.drawText(QRectF(track_x + track_w + 6, y, val_w - 6, rh - 4), Qt.AlignVCenter | Qt.AlignRight, txt)
        p.end()


# ----------------------------------------------------------------------------- 3D 视频面板（OpenCV 解码）
class VideoPane(QWidget):
    """自绘 3D 影片面板：OpenCV 逐帧解码（避免平台编解码器依赖），支持播放/暂停/拖动。"""

    state_changed = pyqtSignal(bool)

    def __init__(self, video_path: Path | None, poster_path: Path | None, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(170)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(Qt.PointingHandCursor)
        self.cap = None
        self.n_frames = 0
        self.fps = 30.0
        self.frame_idx = 0
        self.playing = False
        self._qimg: QImage | None = None
        self.poster = QPixmap(str(poster_path)) if poster_path and Path(poster_path).exists() else QPixmap()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        if video_path and Path(video_path).exists():
            try:
                import cv2
                self.cap = cv2.VideoCapture(str(video_path))
                self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = float(self.cap.get(cv2.CAP_PROP_FPS)) or 30.0
                self.fps = max(12.0, min(60.0, fps))
                if self.n_frames > 0:
                    self._load_frame(0)
                    self._timer.setInterval(int(1000 / self.fps))
            except Exception:
                self.cap = None

    def _load_frame(self, idx: int):
        if self.cap is None or self.n_frames <= 0:
            return
        idx = max(0, min(self.n_frames - 1, idx))
        try:
            import cv2
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = self.cap.read()
            if ok and frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, _ = rgb.shape
                self._qimg = QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy()
                self.frame_idx = idx
        except Exception:
            pass

    def _tick(self):
        if self.cap is None or self.n_frames <= 0:
            return
        nxt = self.frame_idx + 1
        if nxt >= self.n_frames:
            nxt = 0
        self._load_frame(nxt)
        self.update()

    def toggle(self):
        if self.cap is None:
            return
        self.set_playing(not self.playing)

    def set_playing(self, playing: bool):
        if self.cap is None:
            playing = False
        self.playing = playing
        if playing:
            self._timer.start()
        else:
            self._timer.stop()
        self.state_changed.emit(self.playing)
        self.update()

    def seek(self, frac: float):
        if self.cap is None or self.n_frames <= 0:
            return
        idx = int(max(0.0, min(0.999, frac)) * (self.n_frames - 1))
        self._load_frame(idx)
        self.update()

    def position_frac(self) -> float:
        if self.n_frames <= 0:
            return 0.0
        return self.frame_idx / max(1, self.n_frames - 1)

    def duration_s(self) -> float:
        return self.n_frames / self.fps if self.n_frames > 0 else 0.0

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self.rect().contains(e.pos()):
            self.toggle()

    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        w, h = self.width(), self.height()
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(self.rect()), 16, 16)
        p.setClipPath(clip)
        p.fillRect(self.rect(), QColor(4, 16, 26))
        # 画面（cover 缩放）
        src = self._qimg if self._qimg is not None else None
        if src is not None:
            sc = max(w / src.width(), h / src.height())
            dw, dh = src.width() * sc, src.height() * sc
            p.drawImage(QRectF((w - dw) / 2, (h - dh) / 2, dw, dh), src)
        elif not self.poster.isNull():
            sc = max(w / self.poster.width(), h / self.poster.height())
            dw, dh = self.poster.width() * sc, self.poster.height() * sc
            p.drawPixmap(QRectF((w - dw) / 2, (h - dh) / 2, dw, dh), self.poster, QRectF(self.poster.rect()))
        # 上下渐变压暗
        gtop = QLinearGradient(0, 0, 0, 46)
        gtop.setColorAt(0, QColor(4, 16, 26, 150)); gtop.setColorAt(1, QColor(4, 16, 26, 0))
        p.fillRect(QRectF(0, 0, w, 46), QBrush(gtop))
        gbot = QLinearGradient(0, h - 58, 0, h)
        gbot.setColorAt(0, QColor(4, 16, 26, 0)); gbot.setColorAt(1, QColor(4, 16, 26, 170))
        p.fillRect(QRectF(0, h - 58, w, 58), QBrush(gbot))
        # 顶部标签
        p.setFont(font(10.5, 600))
        chip = QRectF(10, 10, 158, 24)
        p.setPen(Qt.NoPen); p.setBrush(QColor(4, 18, 30, 130))
        p.drawRoundedRect(chip, 12, 12)
        p.setPen(QColor(255, 255, 255, 230))
        p.drawText(chip, Qt.AlignCenter, "BLENDER CYCLES · 30 FPS")
        # 底部右侧说明
        txt = "名义位移重建 · 样例 020"
        fm = p.fontMetrics()
        cw = fm.horizontalAdvance(txt) + 22
        chip2 = QRectF(w - cw - 10, h - 32, cw, 22)
        p.setPen(Qt.NoPen); p.setBrush(QColor(4, 18, 30, 120))
        p.drawRoundedRect(chip2, 11, 11)
        p.setPen(QColor(255, 255, 255, 210))
        p.drawText(chip2, Qt.AlignCenter, txt)
        # 暂停时的中心播放按钮
        if not self.playing:
            c = QPointF(w / 2, h / 2)
            p.setPen(QPen(QColor(255, 255, 255, 110), 1.2))
            p.setBrush(QColor(8, 26, 40, 140))
            p.drawEllipse(c, 27, 27)
            tri = QPainterPath()
            tri.moveTo(c.x() - 7, c.y() - 11)
            tri.lineTo(c.x() + 12, c.y())
            tri.lineTo(c.x() - 7, c.y() + 11)
            tri.closeSubpath()
            p.setPen(Qt.NoPen); p.setBrush(QColor(255, 255, 255, 240))
            p.drawPath(tri)
        p.end()


class GlassSlider(QSlider):
    def __init__(self, parent=None):
        super().__init__(Qt.Horizontal, parent)
        self.setFixedHeight(22)
        self.setCursor(Qt.PointingHandCursor)
        self.setStyleSheet("""
            QSlider { background: transparent; }
            QSlider::groove:horizontal { height: 4px; background: rgba(255,255,255,0.20); border-radius: 2px; }
            QSlider::sub-page:horizontal { background: rgba(255,255,255,0.85); border-radius: 2px; }
            QSlider::handle:horizontal { width: 12px; height: 12px; margin: -4px 0; border-radius: 6px;
                                         background: white; border: 1px solid rgba(255,255,255,0.9); }
            QSlider::handle:horizontal:hover { background: #CFFAFE; }
        """)
