# -*- coding: utf-8 -*-
"""CSV 驱动的 60fps 多视角 3D 运动重建视口（v3.0）。

升级要点：
- 加载 Blender Cycles OptiX 渲染的 17 帧多视角透明金属滑块图集与对应冰面倒影图集，
  按当前 CSV 推进进度实时双帧交叉淡融，呈现真实 3D 透视变化与随位置流转的金属高光；
- 物理力学实时联动层：牵引环处动态发光拉力光束与推力矢量箭头、稳态区间高亮冰面滑痕、
  速度驱动的微细冰晶粒子溅射；
- 60 fps 丝滑播放，支持 0.5× / 1× / 2× 倍速调节，并发射 `frame_changed(frac)` 与波形图时间游标双向联动；
- 保持单帧 `viewport_slider.png` 向后兼容回退。
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import numpy as np
from PyQt5.QtCore import QPointF, QRectF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import (QBrush, QColor, QFont, QLinearGradient, QPainter, QPainterPath,
                         QPen, QPixmap, QPolygonF, QRadialGradient)
from PyQt5.QtWidgets import QSizePolicy, QWidget

SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from core.paths import ASSETS  # noqa: E402

BLENDER_DIR = ASSETS / "blender"
_FONT_FN = None


def _fallback_font(size: float, weight: int = 500, tracking: float = 0.0) -> QFont:
    f = QFont()
    f.setFamilies(["Inter", "Microsoft YaHei UI", "Microsoft YaHei"])
    f.setPixelSize(max(8, int(round(size))))
    try:
        f.setWeight(QFont.Weight(weight))
    except Exception:
        f.setWeight(QFont.Normal)
    if tracking:
        f.setLetterSpacing(QFont.AbsoluteSpacing, tracking)
    return f


def _font(size: float, weight: int = 500, tracking: float = 0.0) -> QFont:
    global _FONT_FN
    if _FONT_FN is None:
        try:
            from desktop_theme import font as theme_font
            _FONT_FN = theme_font
        except Exception:
            _FONT_FN = _fallback_font
    try:
        return _FONT_FN(size, weight, tracking=tracking)
    except Exception:
        return _fallback_font(size, weight, tracking)


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


class Motion3DPane(QWidget):
    """按当前 CSV 运动学实时驱动的 60fps 多视角 Blender Cycles 3D 冰面滑块视口。"""

    state_changed = pyqtSignal(bool)
    frame_changed = pyqtSignal(float)  # 0.0 .. 1.0，与波形图联动时间游标

    def __init__(self, parent=None, min_h: int = 200, max_h: int = 246):
        super().__init__(parent)
        self.setMinimumHeight(min_h)
        if max_h > 0:
            self.setMaximumHeight(max_h)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setToolTip("点击或空格播放/暂停 · ←/→ 微调时间 · 17 帧 Cycles 多视角真实透视 · 由当前 CSV 实时驱动")

        # ---------- Cycles 预渲染素材 ----------
        self.plate = QPixmap(str(BLENDER_DIR / "viewport_plate.jpg"))
        self.sprite = QPixmap(str(BLENDER_DIR / "viewport_slider.png"))
        self.refl = QPixmap(str(BLENDER_DIR / "viewport_reflection.png"))
        self.sprite_atlas = QPixmap()
        self.refl_atlas = QPixmap()
        self.atlas_frames: list[QPixmap] = []
        self.refl_frames: list[QPixmap] = []
        self.atlas_scale = 1.0
        self.atlas_ax = 0
        self.atlas_ay = 0
        self.atlas_cw = 0
        self.atlas_ch = 0
        self.atlas_meta_frames: list[dict] = []

        self.meta = None
        mp = BLENDER_DIR / "viewport_meta.json"
        if mp.exists():
            try:
                self.meta = json.loads(mp.read_text(encoding="utf-8"))
            except Exception:
                self.meta = None
        self.assets_ok = (self.meta is not None and not self.plate.isNull()
                          and not self.sprite.isNull() and not self.refl.isNull())
        if self.assets_ok:
            tr = self.meta["track"]
            self._tr_t = np.array([s["t"] for s in tr], dtype=float)
            self._tr_u = np.array([s["u"] for s in tr], dtype=float)
            self._tr_v = np.array([s["v"] for s in tr], dtype=float)
            self._tr_hu = np.array([s.get("hook_u", s["u"] + 0.04) for s in tr], dtype=float)
            self._tr_hv = np.array([s.get("hook_v", s["v"] - 0.025) for s in tr], dtype=float)
            self._tr_scale = np.array([s["scale"] for s in tr], dtype=float)
            self._tr_angle = np.array([s["angle_deg"] for s in tr], dtype=float)
            self._ref_u, self._ref_v = [float(x) for x in self.meta["ref_anchor"]]
            self._lift_vec = [float(x) for x in self.meta["lift_vec"]]
            self._lat_vec = [float(x) for x in self.meta["lateral_vec"]]
            self._glow_pts = {k: [float(v[0]), float(v[1])] for k, v in self.meta["glow_points"].items()}
            sp = self.meta["sprite"]
            self._sp_ax, self._sp_ay = int(sp["anchor_px"][0]), int(sp["anchor_px"][1])
            self._sp_w, self._sp_h = int(sp["size_px"][0]), int(sp["size_px"][1])
            self._sp_scale_plate = float(sp.get("scale_from_plate", 1.0))
            self._rf_ax = int(self.meta["reflection"]["anchor_px"][0])
            self._mW = float(self.meta["width"])
            self._mH = float(self.meta["height"])

            # 加载 17 帧多视角图集
            atlas = self.meta.get("atlas")
            if atlas:
                sp_path = BLENDER_DIR / atlas["file"]
                rf_path = BLENDER_DIR / atlas["reflection_file"]
                if sp_path.exists() and rf_path.exists():
                    self.sprite_atlas = QPixmap(str(sp_path))
                    self.refl_atlas = QPixmap(str(rf_path))
                    cnt = int(atlas["count"])
                    cw, ch = int(atlas["cell_size"][0]), int(atlas["cell_size"][1])
                    rh = int(atlas["refl_height"])
                    self.atlas_cw, self.atlas_ch = cw, ch
                    self.atlas_ax, self.atlas_ay = int(atlas["anchor_px"][0]), int(atlas["anchor_px"][1])
                    self.atlas_scale = float(atlas.get("scale_from_plate", 1.0))
                    self.atlas_meta_frames = list(atlas.get("frames", []))
                    if not self.sprite_atlas.isNull() and not self.refl_atlas.isNull():
                        for idx in range(cnt):
                            self.atlas_frames.append(self.sprite_atlas.copy(idx * cw, 0, cw, ch))
                            self.refl_frames.append(self.refl_atlas.copy(idx * cw, 0, cw, rh))
        else:
            self._mW, self._mH = 2000.0, 900.0
            self._sp_w, self._sp_h = 420, 260
            self._sp_scale_plate = 1.0
            self._ref_u, self._ref_v = 0.5, 0.526
            self._lift_vec = [0.0, -0.039]
            self._lat_vec = [0.0, -0.0084]
            self._glow_pts = {}
            self._sp_ax = self._sp_ay = 0
            self._rf_ax = 0

        self._plate_cache: QPixmap | None = None
        self._plate_key: tuple[int, int] = (-1, -1)

        # ---------- 数据与播放状态 ----------
        self.t = np.zeros(2)
        self.progress = np.zeros(2)
        self.lift = np.zeros(2)
        self.latw = np.zeros(2)
        self.latn = np.zeros(2)
        self.force = np.zeros(2)
        self.vel = np.zeros(2)
        self.alpha = None
        self.steady = None
        self.duration = 0.0
        self.sample_label = "等待数据"
        self.loaded = False
        self.n_frames = 300  # 60 fps × 5 s
        self.frame = 0.0
        self.playing = False
        self.fps = 60.0
        self.speed = 1.0
        self._clock = 0.0
        self._pressed = False
        self.pending_text: str | None = None
        self.error_text: str | None = None
        self.show_hud = True

        # ---------- 确定性冰晶粒子 ----------
        rnd = random.Random(2026)
        self._dust = [(rnd.random(), rnd.random(), rnd.uniform(0.55, 1.85),
                       rnd.uniform(0.0, 6.283), rnd.uniform(0.38, 1.0)) for _ in range(28)]
        self._spray = [(rnd.random(), rnd.uniform(-1.0, 1.0), rnd.uniform(0.35, 1.0),
                        rnd.uniform(0.0, 6.283)) for _ in range(18)]
        self._orbs = [(rnd.uniform(0.02, 0.98), rnd.uniform(0.03, 0.38), rnd.uniform(7.0, 20.0),
                       rnd.uniform(0.0, 6.283), rnd.choice(((96, 226, 255), (255, 204, 120), (200, 238, 255))))
                      for _ in range(6)]

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.setInterval(int(round(1000.0 / self.fps)))

    @property
    def has_multi_angle(self) -> bool:
        return len(self.atlas_frames) >= 2

    # ---------- 数据接口
    @staticmethod
    def _smooth(x: np.ndarray, k: int = 5) -> np.ndarray:
        if len(x) < 3:
            return x
        k = max(1, min(k, len(x)))
        pad = k // 2
        xp = np.pad(x, (pad, pad), mode="edge")
        return np.convolve(xp, np.ones(k) / k, mode="valid")[:len(x)]

    def set_pending(self, text: str = "正在解析 CSV · 重建 3D 运动…"):
        self.pending_text = text
        self.error_text = None
        self.update()

    def clear_pending(self):
        self.pending_text = None
        self.update()

    def set_speed(self, mult: float):
        self.speed = float(_clamp(mult, 0.25, 4.0))

    def set_data(self, raw: dict, baseline: float, normal_force: float = 3.85, alpha=None,
                 sample_label: str = "样例", autoplay: bool = True) -> bool:
        from motion3d import reconstruct_motion
        self.pending_text = None
        self.error_text = None
        try:
            m = reconstruct_motion(raw, float(baseline), normal_force=float(normal_force), n_frames=160)
        except Exception:
            self.loaded = False
            self.error_text = "无法重建 3D：CSV 有效采样点不足"
            self.update()
            return False
        t = np.asarray(m["t"], dtype=float)
        prog = np.asarray(m["progress"], dtype=float)
        pmin, pmax = float(np.nanmin(prog)), float(np.nanmax(prog))
        prog = np.clip((prog - pmin) / max(pmax - pmin, 1e-9), 0.0, 1.0)
        # 推进曲线三次平滑 + 严格单调（杜绝回退抖动，并加入柔和起步/收尾自然感）
        prog = self._smooth(prog, 9)
        prog = np.maximum.accumulate(prog)
        span = float(prog[-1] - prog[0])
        if span > 1e-9:
            prog = (prog - prog[0]) / span
        self.t = t
        self.progress = np.clip(prog, 0.0, 1.0)
        lift_raw = self._smooth(np.asarray(m["lift"], dtype=float), 7)
        self.lift = np.clip(lift_raw / 0.032, 0.0, 1.2)
        lat_raw = np.asarray(m["lateral"], dtype=float)
        lat_s = self._smooth(lat_raw - float(np.nanmedian(lat_raw)), 9)
        self.latn = np.clip(lat_s / 0.018, -1.0, 1.0)
        self.latw = np.clip(lat_s * 0.55, -0.014, 0.014)
        self.force = self._smooth(np.asarray(m["force_norm01"], dtype=float), 5)
        vel = m.get("vel_norm")
        self.vel = np.asarray(vel, dtype=float) if vel is not None and len(vel) == len(t) else np.gradient(self.progress)
        if alpha is not None and len(alpha) > 1:
            self.alpha = np.interp(np.linspace(0, 1, len(t)), np.linspace(0, 1, len(alpha)),
                                   np.asarray(alpha, dtype=float))
            amax = float(np.nanmax(self.alpha))
            self.steady = (self.alpha >= 0.35 * amax) if amax > 1e-9 else None
        else:
            self.alpha = None
            self.steady = None
        self.duration = float(t[-1] - t[0]) if len(t) > 1 else 0.0
        self.sample_label = sample_label
        self.loaded = True
        self.frame = 0.0
        self.set_playing(autoplay)
        self.frame_changed.emit(0.0)
        self.update()
        return True

    def set_playing(self, playing: bool):
        self.playing = bool(playing) and self.loaded
        if self.playing:
            self._timer.start()
        else:
            self._timer.stop()
        self.state_changed.emit(self.playing)
        self.update()

    def toggle(self):
        if self.loaded:
            self.set_playing(not self.playing)

    def seek(self, frac: float, emit_signal: bool = True):
        if not self.loaded:
            return
        f = float(np.clip(frac, 0.0, 1.0))
        self.frame = f * (self.n_frames - 1)
        if emit_signal:
            self.frame_changed.emit(f)
        self.update()

    def position_frac(self) -> float:
        if not self.loaded or self.n_frames <= 1:
            return 0.0
        return float(self.frame / (self.n_frames - 1))

    def _tick(self):
        if not self.loaded:
            return
        self.frame += self.speed
        if self.frame >= self.n_frames - 1:
            self.frame = 0.0
        self._clock += (1.0 / self.fps) * self.speed
        self.frame_changed.emit(self.position_frac())
        self.update()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._pressed = True
            e.accept()
        else:
            super().mousePressEvent(e)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton:
            if self._pressed and self.rect().contains(e.pos()):
                self.toggle()
            self._pressed = False
            e.accept()

    def leaveEvent(self, e):
        self._pressed = False
        super().leaveEvent(e)

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Space, Qt.Key_Return, Qt.Key_Enter):
            self.toggle()
            e.accept()
        elif e.key() == Qt.Key_Left:
            self.seek(self.position_frac() - 0.02)
            e.accept()
        elif e.key() == Qt.Key_Right:
            self.seek(self.position_frac() + 0.02)
            e.accept()
        else:
            super().keyPressEvent(e)

    # ---------- 工具
    def _at(self, arr: np.ndarray, u: float) -> float:
        n = len(arr)
        if n == 0:
            return 0.0
        x = _clamp(u, 0.0, 1.0) * (n - 1)
        i = int(math.floor(x))
        j = min(i + 1, n - 1)
        f = x - i
        return float(arr[i] * (1.0 - f) + arr[j] * f)

    def _track(self, tt: float) -> tuple[float, float, float, float, float, float]:
        t = _clamp(tt, 0.0, 1.0)
        return (
            float(np.interp(t, self._tr_t, self._tr_u)),
            float(np.interp(t, self._tr_t, self._tr_v)),
            float(np.interp(t, self._tr_t, self._tr_scale)),
            float(np.interp(t, self._tr_t, self._tr_angle)),
            float(np.interp(t, self._tr_t, self._tr_hu)),
            float(np.interp(t, self._tr_t, self._tr_hv)),
        )

    def _ensure_plate(self, pw: float, ph: float) -> None:
        dpr = max(1.0, float(self.devicePixelRatioF()))
        key = (int(round(pw * dpr)), int(round(ph * dpr)))
        if self._plate_cache is not None and self._plate_key == key:
            return
        pm = QPixmap(key[0], key[1])
        pm.fill(QColor(4, 14, 24))
        qp = QPainter(pm)
        qp.setRenderHint(QPainter.Antialiasing, True)
        qp.setRenderHint(QPainter.SmoothPixmapTransform, True)
        qp.drawPixmap(pm.rect(), self.plate, self.plate.rect())
        qp.end()
        pm.setDevicePixelRatio(dpr)
        self._plate_cache = pm
        self._plate_key = key

    def _draw_atlas_frame(self, p: QPainter, frames: list[QPixmap], idx: int, ax: int, ay: int,
                          x: float, y: float, draw_scale: float, opacity: float) -> None:
        if opacity <= 0.01:
            return
        p.save()
        p.setOpacity(opacity)
        p.translate(x, y)
        p.scale(draw_scale, draw_scale)
        p.translate(-ax, -ay)
        p.drawPixmap(0, 0, frames[idx])
        p.restore()

    # ---------- 主绘制
    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.SmoothPixmapTransform, True)
        w, h = float(self.width()), float(self.height())
        clip = QPainterPath()
        clip.addRoundedRect(QRectF(0, 0, w, h), 16, 16)
        p.setClipPath(clip)

        if not self.loaded:
            bg = QLinearGradient(0, 0, w, h)
            bg.setColorAt(0.0, QColor(5, 18, 32))
            bg.setColorAt(0.55, QColor(9, 38, 58))
            bg.setColorAt(1.0, QColor(6, 22, 38))
            p.fillRect(QRectF(0, 0, w, h), QBrush(bg))
            msg = self.pending_text or self.error_text or "等待当前 CSV 的运动学重建…"
            p.setPen(QColor(255, 196, 204, 235) if self.error_text else QColor(220, 244, 255, 210))
            p.setFont(_font(12.0, 500))
            p.drawText(QRectF(12, 0, w - 24, h), Qt.AlignCenter, msg)
            p.end()
            return

        if not self.assets_ok:
            self._paint_fallback(p, w, h)
            p.end()
            return

        u = _clamp(self.frame / max(self.n_frames - 1, 1), 0.0, 1.0)
        prog_raw = self._at(self.progress, u)
        # 安全行程映射 [0.10, 0.78]，确保起始滑块不贴边、终止挂钩与推力箭头稳留视口内
        prog = 0.10 + 0.68 * prog_raw
        lift01 = self._at(self.lift, u)
        vel = _clamp(self._at(self.vel, u), 0.0, 1.0)
        frc = self._at(self.force, u)
        fmax = max(float(np.nanmax(self.force)), 1e-6)
        frel = _clamp(frc / fmax, 0.0, 1.0)
        cur_t = self._at(self.t, u) - float(self.t[0]) if len(self.t) else 0.0
        tm = self._clock
        ws = max(0.76, h / 210.0)

        # ---------- 固定电影机位映射 ----------
        zoom = 1.04
        sc = max(w * zoom / self._mW, h * zoom / self._mH)
        pw, ph = self._mW * sc, self._mH * sc
        self._ensure_plate(pw, ph)
        plate_x, plate_y = (w - pw) / 2.0, (h - ph) / 2.0
        p.drawPixmap(QPointF(plate_x, plate_y), self._plate_cache)

        def cam(uu: float, vv: float) -> tuple[float, float]:
            return plate_x + uu * pw, plate_y + vv * ph

        # ---------- 冰面流光扫掠 + 环境光 ----------
        ice_top = plate_y + 0.34 * ph
        p.save()
        p.setClipRect(QRectF(0, ice_top, w, max(0.0, h - ice_top)))
        sweep_c = 0.5 + 0.45 * math.sin(tm * 0.40 + 0.6)
        sx0 = w * sweep_c
        band = QPainterPath()
        band.moveTo(sx0 - 0.11 * w, ice_top)
        band.lineTo(sx0 + 0.11 * w, ice_top)
        band.lineTo(sx0 + 0.17 * w + 24, h)
        band.lineTo(sx0 - 0.05 * w + 24, h)
        band.closeSubpath()
        sg = QLinearGradient(sx0 - 0.11 * w, 0, sx0 + 0.11 * w, 0)
        sg.setColorAt(0.0, QColor(255, 255, 255, 0))
        sg.setColorAt(0.45, QColor(186, 240, 255, 24))
        sg.setColorAt(0.53, QColor(255, 255, 255, 30))
        sg.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(sg))
        p.drawPath(band)
        p.restore()

        p.save()
        p.setCompositionMode(QPainter.CompositionMode_Plus)
        warm = QRadialGradient(QPointF(plate_x + 0.90 * pw, plate_y + 0.16 * ph), 0.42 * pw)
        wa = int(48 + 14 * math.sin(tm * 0.65 + 1.0))
        warm.setColorAt(0.0, QColor(255, 162, 72, wa))
        warm.setColorAt(0.45, QColor(255, 130, 40, wa // 3))
        warm.setColorAt(1.0, QColor(255, 120, 30, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(warm))
        p.drawRect(QRectF(0, 0, w, h))
        cool = QRadialGradient(QPointF(plate_x + 0.08 * pw, plate_y + 0.10 * ph), 0.36 * pw)
        cool.setColorAt(0.0, QColor(34, 190, 245, 42))
        cool.setColorAt(1.0, QColor(24, 120, 200, 0))
        p.setBrush(QBrush(cool))
        p.drawRect(QRectF(0, 0, w, h))
        for (bx0, by0, br, bph, bcol) in self._orbs:
            bx = plate_x + ((bx0 + 0.018 * math.sin(tm * 0.22 + bph)) % 1.0) * pw
            by = plate_y + (by0 + 0.012 * math.cos(tm * 0.18 + bph)) * ph
            rr = br * (h / 210.0)
            al = int(18 + 12 * (0.5 + 0.5 * math.sin(tm * 0.75 + bph)))
            og = QRadialGradient(QPointF(bx, by), rr * 1.65)
            og.setColorAt(0.0, QColor(bcol[0], bcol[1], bcol[2], al + 12))
            og.setColorAt(0.45, QColor(bcol[0], bcol[1], bcol[2], al // 2))
            og.setColorAt(1.0, QColor(bcol[0], bcol[1], bcol[2], 0))
            p.setBrush(QBrush(og))
            p.drawEllipse(QPointF(bx, by), rr * 1.65, rr * 1.65)
        p.restore()

        # ---------- 当前轨道位置 ----------
        tu, tv, tsc, tang, hu, hv = self._track(prog)
        ice_x, ice_y = cam(tu, tv)
        hook_x, hook_y = cam(hu, hv)
        in_steady = bool(self.steady is not None and self.steady[min(len(self.steady) - 1, int(round(u * (len(self.steady) - 1))))])

        # ---------- 动态冰面融水 / 稳态滑痕轨迹 ----------
        n_all = len(self.progress)
        idx_now = max(1, min(n_all - 1, int(round(u * (n_all - 1)))))
        step = max(1, idx_now // 56)
        idxs = list(range(0, idx_now + 1, step))
        if idxs[-1] != idx_now:
            idxs.append(idx_now)
        pts = []
        for j in idxs:
            pj = 0.10 + 0.68 * float(self.progress[j])
            sj = self._track(pj)
            qx, qy = cam(sj[0], sj[1])
            st = bool(self.steady is not None and self.steady[min(j, len(self.steady) - 1)])
            pts.append((QPointF(qx, qy), st))

        def draw_run(run: list, col: QColor) -> None:
            if len(run) < 2:
                return
            path = QPainterPath(run[0])
            for ptq in run[1:]:
                path.lineTo(ptq)
            p.setBrush(Qt.NoBrush)
            pen = QPen(QColor(2, 12, 22, 108), 6.2 * ws)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            p.setPen(pen)
            p.drawPath(path)
            for wd, al in ((9.5 * ws, 26), (4.6 * ws, 68), (1.9 * ws, 238)):
                pen = QPen(QColor(col.red(), col.green(), col.blue(), al), wd)
                pen.setCapStyle(Qt.RoundCap)
                pen.setJoinStyle(Qt.RoundJoin)
                p.setPen(pen)
                p.drawPath(path)

        if len(pts) >= 2:
            cur_st = pts[0][1]
            run = [pts[0][0]]
            for ptq, st in pts[1:]:
                if st != cur_st:
                    run.append(ptq)
                    draw_run(run, QColor(251, 191, 36) if cur_st else QColor(56, 212, 248))
                    run = [ptq]
                    cur_st = st
                else:
                    run.append(ptq)
            draw_run(run, QColor(251, 191, 36) if cur_st else QColor(56, 212, 248))

        # ---------- 冰面接触阴影 ----------
        if self.has_multi_angle:
            # atlas 缩略比例相对原视口：每帧精灵已包含自身透视尺寸，直接使用 sc / atlas_scale 保持 1:1 物理尺寸
            draw_scale = sc / max(self.atlas_scale, 1e-6)
            spw_logical = self.atlas_cw * draw_scale * 0.62
        else:
            draw_scale = (sc / max(self._sp_scale_plate, 1e-6)) * tsc
            spw_logical = self._sp_w * draw_scale
        # ---------- 滑行区间约束（让滑块左端/右端挂钩始终稳留在视口安全区内） ----------
        sh_r = 0.56 * spw_logical * (0.98 - 0.04 * min(lift01, 1.0))
        sh_a = int(142 * (1.0 - 0.14 * min(lift01, 1.0)))
        p.save()
        p.translate(ice_x + 0.03 * sh_r, ice_y + 0.015 * sh_r)
        p.scale(1.0, 0.24)
        sg2 = QRadialGradient(QPointF(0, 0), max(sh_r, 1.0))
        sg2.setColorAt(0.0, QColor(1, 8, 16, sh_a))
        sg2.setColorAt(0.55, QColor(1, 8, 16, int(sh_a * 0.52)))
        sg2.setColorAt(1.0, QColor(1, 8, 16, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(sg2))
        p.drawEllipse(QPointF(0, 0), sh_r, sh_r)
        p.restore()

        # ---------- 冰面倒影 + Cycles 多视角金属滑块（双帧交叉淡融） ----------
        refl_op = 0.90 * (1.0 - 0.10 * min(lift01, 1.0))
        if self.has_multi_angle:
            n_sp = len(self.atlas_frames)
            fpos = prog * (n_sp - 1)
            i0 = int(math.floor(fpos))
            i1 = min(i0 + 1, n_sp - 1)
            frac = fpos - i0
            # 先画倒影再画滑块
            if refl_op > 0.03:
                self._draw_atlas_frame(p, self.refl_frames, i0, self.atlas_ax, 0, ice_x, ice_y, draw_scale, refl_op * (1.0 - frac))
                if i1 != i0 and frac > 0.01:
                    self._draw_atlas_frame(p, self.refl_frames, i1, self.atlas_ax, 0, ice_x, ice_y, draw_scale, refl_op * frac)
            self._draw_atlas_frame(p, self.atlas_frames, i0, self.atlas_ax, self.atlas_ay, ice_x, ice_y, draw_scale, 1.0)
            if i1 != i0 and frac > 0.01:
                self._draw_atlas_frame(p, self.atlas_frames, i1, self.atlas_ax, self.atlas_ay, ice_x, ice_y, draw_scale, frac)
            # 精确光点插值
            if len(self.atlas_meta_frames) == n_sp:
                m0, m1 = self.atlas_meta_frames[i0], self.atlas_meta_frames[i1]
                gp_now = {
                    k: [m0[k][0] * (1.0 - frac) + m1[k][0] * frac, m0[k][1] * (1.0 - frac) + m1[k][1] * frac]
                    for k in ("front_led", "top_slot", "port_core")
                    if k in m0 and k in m1
                }
            else:
                gp_now = {}
        else:
            if refl_op > 0.03:
                p.save()
                p.setOpacity(refl_op)
                p.translate(ice_x, ice_y)
                p.scale(draw_scale, draw_scale)
                p.translate(-self._rf_ax, 0.0)
                p.drawPixmap(0, 0, self.refl)
                p.restore()
            p.save()
            p.translate(ice_x, ice_y)
            p.scale(draw_scale, draw_scale)
            p.translate(-self._sp_ax, -self._sp_ay)
            p.drawPixmap(0, 0, self.sprite)
            p.restore()
            gp_now = {
                k: [self._ref_u + (v[0] - self._ref_u) * tsc, self._ref_v + (v[1] - self._ref_v) * tsc]
                for k, v in self._glow_pts.items()
            }

        # ---------- 实时牵引拉力光束与动态推力矢量箭头 ----------
        if frel > 0.04:
            arrow_len = (18.0 + 62.0 * frel) * ws
            end_x = min(w - 14.0, hook_x + arrow_len)
            end_y = hook_y
            a_col = QColor(251, 191, 36) if (in_steady or frel > 0.68) else QColor(56, 224, 250)
            p.save()
            p.setCompositionMode(QPainter.CompositionMode_Plus)
            # 牵引光束发光外晕
            for wd, al in ((9.0 * ws, 36), (4.2 * ws, 92), (1.8 * ws, 235)):
                pen = QPen(QColor(a_col.red(), a_col.green(), a_col.blue(), al), wd)
                pen.setCapStyle(Qt.RoundCap)
                p.setPen(pen)
                p.drawLine(QPointF(hook_x, hook_y), QPointF(end_x, end_y))
            # 箭头尖端
            ah = 7.5 * ws
            tri = QPolygonF([
                QPointF(end_x + 2.0 * ws, end_y),
                QPointF(end_x - ah, end_y - ah * 0.58),
                QPointF(end_x - ah, end_y + ah * 0.58),
            ])
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(a_col.red(), a_col.green(), a_col.blue(), 238))
            p.drawPolygon(tri)
            # 挂钩锚点脉冲光核
            hg = QRadialGradient(QPointF(hook_x, hook_y), 11.0 * ws)
            hg.setColorAt(0.0, QColor(255, 255, 255, 210))
            hg.setColorAt(0.35, QColor(a_col.red(), a_col.green(), a_col.blue(), 140))
            hg.setColorAt(1.0, QColor(a_col.red(), a_col.green(), a_col.blue(), 0))
            p.setBrush(QBrush(hg))
            p.drawEllipse(QPointF(hook_x, hook_y), 11.0 * ws, 11.0 * ws)
            p.restore()

        # ---------- 速度驱动的冰晶粒子尾迹溅射 ----------
        if vel > 0.08:
            p.save()
            p.setCompositionMode(QPainter.CompositionMode_Plus)
            p.setPen(Qt.NoPen)
            for (phase0, spread, sz, phz) in self._spray:
                life = (tm * (1.2 + 1.4 * vel) + phase0) % 1.0
                sx = ice_x - (16.0 + life * (44.0 + 42.0 * vel)) * ws
                sy = ice_y - math.sin(life * math.pi) * (7.0 + 9.0 * vel) * ws + spread * 4.0 * ws * life
                al = int((1.0 - life) * (95 + 115 * vel))
                rr = max(0.8, sz * 1.9 * ws * (1.0 - 0.55 * life))
                col = (255, 224, 150) if in_steady else (172, 238, 255)
                p.setBrush(QColor(col[0], col[1], col[2], max(0, min(210, al))))
                p.drawEllipse(QPointF(sx, sy), rr, rr)
            p.restore()

        # ---------- LED 辉光脉动 ----------
        p.save()
        p.setCompositionMode(QPainter.CompositionMode_Plus)
        pulse = 0.72 + 0.28 * math.sin(tm * 3.2 + u * 5.0)
        fboost = 0.55 + 0.45 * frel
        for name, r_px, alpha, col in (
            ("front_led", 44.0 * ws, 120, (125, 234, 255)),
            ("top_slot", 20.0 * ws, 86, (160, 240, 255)),
            ("port_core", 18.0 * ws, 96, (255, 238, 195) if in_steady else (150, 236, 255)),
        ):
            gp = gp_now.get(name)
            if gp is None:
                continue
            gx, gy = cam(gp[0], gp[1])
            gg = QRadialGradient(QPointF(gx, gy), r_px)
            al = int(alpha * pulse * fboost)
            gg.setColorAt(0.0, QColor(col[0], col[1], col[2], al))
            gg.setColorAt(0.38, QColor(col[0], col[1], col[2], int(al * 0.40)))
            gg.setColorAt(1.0, QColor(col[0], col[1], col[2], 0))
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(gg))
            p.drawEllipse(QPointF(gx, gy), r_px, r_px)
        p.restore()

        # ---------- 前景氛围微尘 ----------
        p.save()
        p.setCompositionMode(QPainter.CompositionMode_Plus)
        p.setPen(Qt.NoPen)
        for (dx0, dy0, sz, phz, spd) in self._dust:
            px = (dx0 - 0.012 * tm * spd * (0.4 + vel)) % 1.0
            py = (dy0 + 0.008 * tm * spd) % 1.0
            qx, qy = plate_x + px * pw, plate_y + py * ph + math.sin(tm * 0.9 + phz) * 1.2
            rr = max(0.7, sz * 0.95 * ws)
            al = int((22 + 38 * (0.5 + 0.5 * math.sin(tm * 1.5 + phz))) * (0.35 + 0.55 * min(sz, 1.6) / 1.6))
            p.setBrush(QColor(195, 240, 255, min(115, al)))
            p.drawEllipse(QPointF(qx, qy), rr, rr)
        p.restore()

        # ---------- HUD 覆盖层 ----------
        if self.show_hud:
            top_scrim = QLinearGradient(0, 0, 0, 0.30 * h)
            top_scrim.setColorAt(0.0, QColor(2, 10, 20, 118))
            top_scrim.setColorAt(1.0, QColor(2, 10, 20, 0))
            p.fillRect(QRectF(0, 0, w, 0.30 * h), QBrush(top_scrim))
            bot_scrim = QLinearGradient(0, 0.72 * h, 0, h)
            bot_scrim.setColorAt(0.0, QColor(2, 10, 20, 0))
            bot_scrim.setColorAt(1.0, QColor(2, 10, 20, 134))
            p.fillRect(QRectF(0, 0.72 * h, w, 0.28 * h), QBrush(bot_scrim))

            def chip(rect: QRectF, fill_a: int = 120) -> None:
                p.setPen(QPen(QColor(255, 255, 255, 42), 0.8))
                p.setBrush(QColor(4, 16, 28, fill_a))
                p.drawRoundedRect(rect, rect.height() / 2.0, rect.height() / 2.0)

            p.setFont(_font(9.2, 600))
            badge_txt = "LIVE · 60FPS" if self.has_multi_angle else "LIVE · 3D"
            tw_b = p.fontMetrics().horizontalAdvance(badge_txt)
            cw1 = tw_b + 34
            chip1 = QRectF(10, 9, cw1, 22)
            chip(chip1)
            dot_col = QColor(251, 191, 36) if in_steady else QColor(52, 211, 153)
            dot_col.setAlpha(int(180 + 70 * (0.5 + 0.5 * math.sin(tm * 3.8))))
            p.setPen(Qt.NoPen)
            p.setBrush(dot_col)
            p.drawEllipse(QPointF(21, 20), 3.0, 3.0)
            p.setPen(QColor(255, 255, 255, 240))
            p.drawText(QRectF(29, 9, tw_b + 8, 22), Qt.AlignVCenter | Qt.AlignLeft, badge_txt)

            state_tag = "稳态段 · " if in_steady else ""
            txt2 = f"{state_tag}{self.sample_label} · {cur_t:.1f}/{self.duration:.1f}s"
            cw2 = min(w - cw1 - 28, p.fontMetrics().horizontalAdvance(txt2) + 20)
            chip2 = QRectF(w - cw2 - 10, 9, cw2, 22)
            chip(chip2)
            p.setPen(QColor(253, 224, 140, 242) if in_steady else QColor(255, 255, 255, 228))
            p.drawText(chip2.adjusted(8, 0, -8, 0), Qt.AlignCenter, txt2)

            p.setFont(_font(9.5, 500))
            txt3 = "名义位移重建 · 非真实位移计量"
            cw3 = p.fontMetrics().horizontalAdvance(txt3) + 18
            chip3 = QRectF(w - cw3 - 10, h - 29, cw3, 20)
            chip(chip3, 108)
            p.setPen(QColor(255, 255, 255, 206))
            p.drawText(chip3, Qt.AlignCenter, txt3)

            txt4 = f"推力 f = {frc:.3f}  ·  v = {vel:.2f}"
            cw4 = p.fontMetrics().horizontalAdvance(txt4) + 18
            chip4 = QRectF(10, h - 29, cw4, 20)
            chip(chip4, 108)
            p.setPen(QColor(253, 215, 130, 242) if in_steady else QColor(125, 231, 250, 242))
            p.drawText(chip4, Qt.AlignCenter, txt4)

        # 底部进度条
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255, 28))
        p.drawRoundedRect(QRectF(10, h - 5.5, w - 20, 2.2), 1.1, 1.1)
        if u > 0.004:
            pg = QLinearGradient(10, 0, 10 + (w - 20) * u, 0)
            pg.setColorAt(0.0, QColor(56, 218, 250, 215))
            pg.setColorAt(1.0, QColor(251, 191, 36, 245))
            p.setBrush(QBrush(pg))
            p.drawRoundedRect(QRectF(10, h - 5.5, (w - 20) * u, 2.2), 1.1, 1.1)

        if not self.playing:
            c = QPointF(w / 2.0, h / 2.0)
            p.setPen(QPen(QColor(255, 255, 255, 150), 1.3))
            p.setBrush(QColor(4, 18, 32, 156))
            p.drawEllipse(c, 24, 24)
            tri = QPainterPath()
            tri.moveTo(c.x() - 6.0, c.y() - 9.5)
            tri.lineTo(c.x() + 10.5, c.y())
            tri.lineTo(c.x() - 6.0, c.y() + 9.5)
            tri.closeSubpath()
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(255, 255, 255, 246))
            p.drawPath(tri)

        if self.pending_text:
            tw = min(w - 24.0, 224.0)
            pr = QRectF((w - tw) / 2.0, h / 2.0 - 15.0, tw, 30.0)
            p.setPen(QPen(QColor(125, 231, 250, 80), 1.0))
            p.setBrush(QColor(4, 18, 30, 192))
            p.drawRoundedRect(pr, 15.0, 15.0)
            p.setPen(QColor(214, 244, 252, 244))
            p.setFont(_font(10.4, 600))
            p.drawText(pr, Qt.AlignCenter, self.pending_text)

        p.setClipping(False)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(125, 231, 250, 58) if in_steady is False else QColor(251, 191, 36, 78), 1.0))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 16, 16)
        p.end()

    def _paint_fallback(self, p: QPainter, w: float, h: float) -> None:
        g = QLinearGradient(0, 0, w, h)
        g.setColorAt(0.0, QColor(6, 24, 40))
        g.setColorAt(0.55, QColor(22, 84, 118))
        g.setColorAt(1.0, QColor(10, 34, 52))
        p.fillRect(QRectF(0, 0, w, h), QBrush(g))
        u = _clamp(self.frame / max(self.n_frames - 1, 1), 0.0, 1.0)
        prog_raw = self._at(self.progress, u)
        # 安全行程映射 [0.10, 0.78]，确保起始滑块不贴边、终止挂钩与推力箭头稳留视口内
        prog = 0.10 + 0.68 * prog_raw
        x = w * (0.14 + 0.72 * prog)
        y = h * 0.60
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(251, 191, 36, 210))
        p.drawRoundedRect(QRectF(10, h - 38, w - 20, 3), 1.5, 1.5)
        p.setBrush(QColor(240, 247, 255, 235))
        p.drawRoundedRect(QRectF(x - 34, y - 22, 68, 34), 8, 8)
        p.setPen(QColor(255, 255, 255, 220))
        p.setFont(_font(10.5, 600))
        p.drawText(QRectF(0, 10, w, 24), Qt.AlignCenter, self.sample_label)
