# -*- coding: utf-8 -*-
"""CSV 驱动的实时 3D 运动重建视口。

与固定演示视频不同：每一帧的滑块位姿、稳态轨迹与推力都来自当前 CSV 的
`motion3d.reconstruct_motion` 结果。视觉层使用 Blender Cycles 渲染的
冰面背景板 + 透明滑块精灵 + 冰面倒影（素材来自 Poly Haven HDRI 与
ambientCG Ice003 / Metal011 PBR 贴图），再叠加实时接触阴影、LED 辉光、
冷/暖轮廓光、冰尘粒子与流光扫掠；推进曲线平滑且强制单调，固定机位下
滑块贴冰面沿轨道直线稳定滑行（微动不驱动可见位移）。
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
    """按当前 CSV 的运动学重建结果实时绘制的 3D 冰面滑块场景（30 fps）。"""

    state_changed = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(176)
        self.setMaximumHeight(204)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setCursor(Qt.PointingHandCursor)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setToolTip("点击或空格播放/暂停 · ←/→ 微调时间 · 由当前 CSV 的运动学重建实时驱动")

        # ---------- Cycles 预渲染素材 ----------
        self.plate = QPixmap(str(BLENDER_DIR / "viewport_plate.jpg"))
        self.sprite = QPixmap(str(BLENDER_DIR / "viewport_slider.png"))
        self.refl = QPixmap(str(BLENDER_DIR / "viewport_reflection.png"))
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
            self._tr_scale = np.array([s["scale"] for s in tr], dtype=float)
            self._tr_angle = np.array([s["angle_deg"] for s in tr], dtype=float)
            self._ref_u, self._ref_v = [float(x) for x in self.meta["ref_anchor"]]
            self._lift_vec = [float(x) for x in self.meta["lift_vec"]]
            self._lat_vec = [float(x) for x in self.meta["lateral_vec"]]
            self._glow_pts = {k: [float(v[0]), float(v[1])] for k, v in self.meta["glow_points"].items()}
            sp = self.meta["sprite"]
            self._sp_ax, self._sp_ay = int(sp["anchor_px"][0]), int(sp["anchor_px"][1])
            self._sp_w, self._sp_h = int(sp["size_px"][0]), int(sp["size_px"][1])
            self._rf_ax = int(self.meta["reflection"]["anchor_px"][0])
            self._mW = float(self.meta["width"])
            self._mH = float(self.meta["height"])
        else:
            self._mW, self._mH = 2000.0, 900.0
            self._sp_w, self._sp_h = 466, 297
            self._ref_u, self._ref_v = 0.5, 0.526
            self._lift_vec = [0.0, -0.039]
            self._lat_vec = [0.0, -0.0084]
            self._glow_pts = {}
            self._sp_ax = self._sp_ay = 0
            self._rf_ax = 0

        self._plate_cache: QPixmap | None = None
        self._plate_key: tuple[int, int] = (-1, -1)
        self._plate_logical = (0.0, 0.0)

        # ---------- 数据状态 ----------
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
        self.n_frames = 160
        self.frame = 0.0
        self.playing = False
        self.fps = 30.0
        self._clock = 0.0
        self._pressed = False
        self.pending_text: str | None = None
        self.error_text: str | None = None

        # ---------- 确定性氛围粒子 ----------
        rnd = random.Random(2026)
        self._dust = [(rnd.random(), rnd.random(), rnd.uniform(0.55, 1.9),
                       rnd.uniform(0.0, 6.283), rnd.uniform(0.4, 1.0)) for _ in range(30)]
        self._orbs = [(rnd.uniform(0.02, 0.98), rnd.uniform(0.03, 0.42), rnd.uniform(8.0, 22.0),
                       rnd.uniform(0.0, 6.283), rnd.choice(((120, 232, 255), (255, 214, 140), (214, 240, 255))))
                      for _ in range(6)]

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.setInterval(int(1000 / self.fps))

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
        """推理/重建进行中：在视口上显示轻量加载提示。"""
        self.pending_text = text
        self.error_text = None
        self.update()

    def clear_pending(self):
        self.pending_text = None
        self.update()

    def set_data(self, raw: dict, baseline: float, normal_force: float = 3.85, alpha=None,
                 sample_label: str = "样例") -> bool:
        from motion3d import reconstruct_motion
        self.pending_text = None
        self.error_text = None
        try:
            m = reconstruct_motion(raw, float(baseline), normal_force=float(normal_force), n_frames=self.n_frames)
        except Exception:
            self.loaded = False
            self.error_text = "无法重建 3D：CSV 有效采样点不足"
            self.update()
            return False
        t = np.asarray(m["t"], dtype=float)
        prog = np.asarray(m["progress"], dtype=float)
        pmin, pmax = float(np.nanmin(prog)), float(np.nanmax(prog))
        prog = np.clip((prog - pmin) / max(pmax - pmin, 1e-9), 0.0, 1.0)
        self.t = t
        # 推进曲线稳定化：平滑 + 强制单调，避免力波动造成的回退与来回抖动（直线滑行）
        prog = self._smooth(prog, 9)
        prog = np.maximum.accumulate(prog)
        span = float(prog[-1] - prog[0])
        if span > 1e-9:
            prog = (prog - prog[0]) / span
        self.progress = np.clip(prog, 0.0, 1.0)
        # 名义微动仅保留极小幅度用于阴影/倒影呼吸；视口中锁定沿轨道直线滑行
        lift_raw = self._smooth(np.asarray(m["lift"], dtype=float), 7)
        self.lift = np.clip(lift_raw / 0.032, 0.0, 1.2)
        lat_raw = np.asarray(m["lateral"], dtype=float)
        lat_centered = lat_raw - float(np.nanmedian(lat_raw))
        lat_s = self._smooth(lat_centered, 9)
        self.latn = np.clip(lat_s / 0.018, -1.0, 1.0)
        self.latw = np.clip(lat_s * 0.6, -0.015, 0.015)
        self.force = self._smooth(np.asarray(m["force_norm01"], dtype=float), 5)
        vel = m.get("vel_norm")
        self.vel = np.asarray(vel, dtype=float) if vel is not None and len(vel) == len(t) else np.gradient(self.progress)
        if alpha is not None and len(alpha) > 1:
            self.alpha = np.interp(np.linspace(0, 1, len(t)), np.linspace(0, 1, len(alpha)),
                                   np.asarray(alpha, dtype=float))
            amax = float(np.nanmax(self.alpha))
            self.steady = (self.alpha >= 0.45 * amax) if amax > 1e-9 else None
        else:
            self.alpha = None
            self.steady = None
        self.duration = float(t[-1] - t[0]) if len(t) > 1 else 0.0
        self.sample_label = sample_label
        self.loaded = True
        self.frame = 0.0
        self.set_playing(True)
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

    def seek(self, frac: float):
        if not self.loaded:
            return
        self.frame = float(np.clip(frac, 0.0, 1.0)) * (self.n_frames - 1)
        self.update()

    def position_frac(self) -> float:
        if not self.loaded or self.n_frames <= 1:
            return 0.0
        return float(self.frame / (self.n_frames - 1))

    def _tick(self):
        if not self.loaded:
            return
        self.frame += 1.0
        if self.frame >= self.n_frames - 1:
            self.frame = 0.0
        self._clock += 1.0 / self.fps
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

    def _track(self, tt: float) -> tuple[float, float, float, float]:
        t = _clamp(tt, 0.0, 1.0)
        return (float(np.interp(t, self._tr_t, self._tr_u)),
                float(np.interp(t, self._tr_t, self._tr_v)),
                float(np.interp(t, self._tr_t, self._tr_scale)),
                float(np.interp(t, self._tr_t, self._tr_angle)))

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
        self._plate_logical = (pw, ph)

    # ---------- 绘制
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
            bg.setColorAt(0.0, QColor(6, 22, 36))
            bg.setColorAt(0.55, QColor(10, 42, 62))
            bg.setColorAt(1.0, QColor(8, 26, 42))
            p.fillRect(QRectF(0, 0, w, h), QBrush(bg))
            msg = self.pending_text or self.error_text or "等待当前 CSV 的运动学重建…"
            p.setPen(QColor(255, 196, 204, 235) if self.error_text else QColor(255, 255, 255, 200))
            p.setFont(_font(12.0, 500))
            p.drawText(QRectF(12, 0, w - 24, h), Qt.AlignCenter, msg)
            p.end()
            return

        if not self.assets_ok:
            self._paint_fallback(p, w, h)
            p.end()
            return

        u = _clamp(self.frame / max(self.n_frames - 1, 1), 0.0, 1.0)
        prog = self._at(self.progress, u)
        lift01 = self._at(self.lift, u)
        latw = self._at(self.latw, u)
        vel = self._at(self.vel, u)
        frc = self._at(self.force, u)
        fmax = max(float(np.nanmax(self.force)), 1e-6)
        frel = _clamp(frc / fmax, 0.0, 1.0)
        cur_t = self._at(self.t, u) - float(self.t[0]) if len(self.t) else 0.0
        tm = self._clock
        ws = max(0.72, h / 205.0)

        # ---------- 相机映射（固定机位，避免背景漂移造成“漂浮”错觉） ----------
        zoom = 1.045
        sc = max(w * zoom / self._mW, h * zoom / self._mH)
        pw, ph = self._mW * sc, self._mH * sc
        self._ensure_plate(pw, ph)
        ox, oy = (w - pw) / 2.0, (h - ph) / 2.0
        plate_x, plate_y = ox, oy
        p.drawPixmap(QPointF(plate_x, plate_y), self._plate_cache)

        def cam(uu: float, vv: float) -> tuple[float, float]:
            return plate_x + uu * pw, plate_y + vv * ph

        # ---------- 环境光：顶部冷暖辉光 + 冰面流光扫掠 ----------
        ice_top = plate_y + 0.335 * ph
        p.save()
        p.setClipRect(QRectF(0, ice_top, w, max(0.0, h - ice_top)))
        sweep_c = 0.5 + 0.46 * math.sin(tm * 0.42 + 0.6)
        sx0 = w * sweep_c
        band = QPainterPath()
        band.moveTo(sx0 - 0.11 * w, ice_top)
        band.lineTo(sx0 + 0.11 * w, ice_top)
        band.lineTo(sx0 + 0.17 * w + 26, h)
        band.lineTo(sx0 - 0.05 * w + 26, h)
        band.closeSubpath()
        sg = QLinearGradient(sx0 - 0.11 * w, 0, sx0 + 0.11 * w, 0)
        sg.setColorAt(0.0, QColor(255, 255, 255, 0))
        sg.setColorAt(0.42, QColor(200, 244, 255, 26))
        sg.setColorAt(0.52, QColor(255, 255, 255, 34))
        sg.setColorAt(0.68, QColor(190, 238, 255, 16))
        sg.setColorAt(1.0, QColor(255, 255, 255, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(sg))
        p.drawPath(band)
        p.restore()

        p.save()
        p.setCompositionMode(QPainter.CompositionMode_Plus)
        warm = QRadialGradient(QPointF(plate_x + 0.90 * pw, plate_y + 0.18 * ph), 0.42 * pw)
        wa = int(46 + 16 * math.sin(tm * 0.7 + 1.0))
        warm.setColorAt(0.0, QColor(255, 152, 64, wa))
        warm.setColorAt(0.42, QColor(255, 130, 40, wa // 3))
        warm.setColorAt(1.0, QColor(255, 120, 30, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(warm))
        p.drawRect(QRectF(0, 0, w, h))
        cool = QRadialGradient(QPointF(plate_x + 0.08 * pw, plate_y + 0.10 * ph), 0.36 * pw)
        cool.setColorAt(0.0, QColor(36, 170, 235, 42))
        cool.setColorAt(1.0, QColor(24, 120, 200, 0))
        p.setBrush(QBrush(cool))
        p.drawRect(QRectF(0, 0, w, h))
        # 远处柔和光斑（缓慢漂移，呼应 Blender 景深散景）
        for (bx0, by0, br, bph, bcol) in self._orbs:
            bx = plate_x + ((bx0 + 0.02 * math.sin(tm * 0.22 + bph)) % 1.0) * pw
            by = plate_y + (by0 + 0.015 * math.cos(tm * 0.18 + bph)) * ph
            rr = br * (h / 205.0)
            al = int(20 + 14 * (0.5 + 0.5 * math.sin(tm * 0.8 + bph)))
            og = QRadialGradient(QPointF(bx, by), rr * 1.7)
            og.setColorAt(0.0, QColor(bcol[0], bcol[1], bcol[2], al + 14))
            og.setColorAt(0.45, QColor(bcol[0], bcol[1], bcol[2], al // 2))
            og.setColorAt(1.0, QColor(bcol[0], bcol[1], bcol[2], 0))
            p.setBrush(QBrush(og))
            p.drawEllipse(QPointF(bx, by), rr * 1.7, rr * 1.7)
        p.restore()

        # ---------- 当前位姿（贴冰面、沿轨道直线滑行，不做抬升与摆动） ----------
        tu, tv, tsc, tang = self._track(prog)
        bx0, by0 = cam(tu, tv)
        lk = latw / 0.10
        ice_x = bx0 + self._lat_vec[0] * lk * pw
        ice_y = by0 + self._lat_vec[1] * lk * ph
        # 不把 lift 映射为可见抬升：滑块始终贴合冰面，仅让阴影/倒影做极轻微呼吸
        sl_x, sl_y = ice_x, ice_y
        ang0 = float(self._tr_angle[len(self._tr_angle) // 2])
        rot = float(np.clip(tang - ang0, -0.6, 0.6))
        k = sc * tsc

        # ---------- 稳态轨迹（按 CSV 注意力着色，限制在当前位置之前） ----------
        n_all = len(self.progress)
        idx_now = max(1, min(n_all - 1, int(round(u * (n_all - 1)))))
        step = max(1, idx_now // 48)
        idxs = list(range(0, idx_now + 1, step))
        if idxs[-1] != idx_now:
            idxs.append(idx_now)
        pts = []
        for j in idxs:
            pj = float(self.progress[j])
            lj = float(self.latw[j])
            sj = self._track(pj)
            qx, qy = cam(sj[0], sj[1])
            qx += self._lat_vec[0] * (lj / 0.10) * pw
            qy += self._lat_vec[1] * (lj / 0.10) * ph
            is_steady = bool(self.steady is not None and self.steady[min(j, len(self.steady) - 1)])
            pts.append((QPointF(qx, qy), is_steady))

        def draw_run(run: list, col: QColor) -> None:
            if len(run) < 2:
                return
            path = QPainterPath(run[0])
            for ptq in run[1:]:
                path.lineTo(ptq)
            # 暗色底衬保证在亮冰面上仍清晰
            p.setBrush(Qt.NoBrush)
            under = QColor(2, 14, 24, 96)
            pen = QPen(under, 5.6 * ws)
            pen.setCapStyle(Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            p.setPen(pen)
            p.drawPath(path)
            for wd, al in ((8.0 * ws, 28), (4.0 * ws, 66), (1.7 * ws, 232)):
                pen = QPen(QColor(col.red(), col.green(), col.blue(), al), wd)
                pen.setCapStyle(Qt.RoundCap)
                pen.setJoinStyle(Qt.RoundJoin)
                p.setPen(pen)
                p.drawPath(path)

        if len(pts) >= 2:
            cur_steady = pts[0][1]
            run = [pts[0][0]]
            for ptq, st in pts[1:]:
                if st != cur_steady:
                    run.append(ptq)
                    draw_run(run, QColor(251, 191, 36) if cur_steady else QColor(125, 231, 250))
                    run = [ptq]
                    cur_steady = st
                else:
                    run.append(ptq)
            draw_run(run, QColor(251, 191, 36) if cur_steady else QColor(125, 231, 250))
            # 轨迹头部光点
            head = pts[-1][0]
            head_col = (255, 214, 120) if pts[-1][1] else (140, 236, 255)
            p.save()
            p.setCompositionMode(QPainter.CompositionMode_Plus)
            pulse = 0.72 + 0.28 * math.sin(tm * 4.0 + u * 7.0)
            hg = QRadialGradient(head, 12.0 * ws)
            hg.setColorAt(0.0, QColor(head_col[0], head_col[1], head_col[2], int(170 * pulse)))
            hg.setColorAt(0.4, QColor(head_col[0], head_col[1], head_col[2], int(70 * pulse)))
            hg.setColorAt(1.0, QColor(head_col[0], head_col[1], head_col[2], 0))
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(hg))
            p.drawEllipse(head, 12.0 * ws, 12.0 * ws)
            p.restore()

        # ---------- 冰面接触阴影 ----------
        spw_logical = self._sp_w * k
        sh_r = 0.63 * spw_logical * (0.97 - 0.05 * min(lift01, 1.0))
        sh_a = int(132 * (1.0 - 0.15 * min(lift01, 1.0)))
        p.save()
        p.translate(ice_x + 0.04 * sh_r, ice_y + 0.015 * sh_r)
        p.rotate(rot)
        p.scale(1.0, 0.25)
        sg2 = QRadialGradient(QPointF(0, 0), max(sh_r, 1.0))
        sg2.setColorAt(0.0, QColor(2, 10, 18, sh_a))
        sg2.setColorAt(0.55, QColor(2, 10, 18, int(sh_a * 0.50)))
        sg2.setColorAt(1.0, QColor(2, 10, 18, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(QBrush(sg2))
        p.drawEllipse(QPointF(0, 0), sh_r, sh_r)
        p.restore()

        # ---------- 冰面倒影（随抬起高度衰减） ----------
        refl_op = 0.92 * (1.0 - 0.12 * min(lift01, 1.0))
        if refl_op > 0.03:
            p.save()
            p.setOpacity(refl_op)
            p.translate(ice_x, ice_y)
            p.rotate(rot)
            p.scale(k, k)
            p.translate(-self._rf_ax, 0.0)
            p.drawPixmap(0, 0, self.refl)
            p.restore()

        # ---------- Cycles 金属滑块 ----------
        p.save()
        p.translate(sl_x, sl_y)
        p.rotate(rot)
        p.scale(k, k)
        p.translate(-self._sp_ax, -self._sp_ay)
        p.drawPixmap(0, 0, self.sprite)
        p.restore()

        # ---------- LED 辉光（随推力与时间脉动） ----------
        p.save()
        p.setCompositionMode(QPainter.CompositionMode_Plus)
        cos_r, sin_r = math.cos(math.radians(rot)), math.sin(math.radians(rot))
        pulse = 0.70 + 0.30 * math.sin(tm * 3.1 + u * 5.0)
        fboost = 0.55 + 0.45 * frel
        for name, radius_frac, alpha in (("front_led", 0.46, 128), ("top_slot", 0.22, 92), ("port_core", 0.20, 96)):
            gp = self._glow_pts.get(name)
            if gp is None:
                continue
            lx = (gp[0] - self._ref_u) * self._mW * k
            ly = (gp[1] - self._ref_v) * self._mH * k
            gx = sl_x + lx * cos_r - ly * sin_r
            gy = sl_y + lx * sin_r + ly * cos_r
            rr = max(6.0, radius_frac * spw_logical)
            gg = QRadialGradient(QPointF(gx, gy), rr)
            al = int(alpha * pulse * fboost)
            col = (150, 240, 255) if name == "front_led" else (255, 246, 214)
            gg.setColorAt(0.0, QColor(col[0], col[1], col[2], al))
            gg.setColorAt(0.35, QColor(col[0], col[1], col[2], int(al * 0.42)))
            gg.setColorAt(1.0, QColor(col[0], col[1], col[2], 0))
            p.setPen(Qt.NoPen)
            p.setBrush(QBrush(gg))
            p.drawEllipse(QPointF(gx, gy), rr, rr)
        # 滑块接触面的冷色反光
        rg3 = QRadialGradient(QPointF(sl_x, sl_y + 0.08 * self._sp_h * k), 0.36 * spw_logical)
        al3 = int((58 + 26 * pulse) * fboost)
        rg3.setColorAt(0.0, QColor(170, 240, 255, al3))
        rg3.setColorAt(1.0, QColor(120, 230, 255, 0))
        p.setBrush(QBrush(rg3))
        p.setPen(Qt.NoPen)
        p.drawEllipse(QPointF(sl_x, sl_y + 0.08 * self._sp_h * k), 0.36 * spw_logical, 0.18 * spw_logical)
        p.restore()

        # ---------- 悬浮冰尘（前景氛围，缓慢漂移） ----------
        p.save()
        p.setCompositionMode(QPainter.CompositionMode_Plus)
        p.setPen(Qt.NoPen)
        for (dx0, dy0, sz, phz, spd) in self._dust:
            px = (dx0 - 0.013 * tm * spd * (0.5 + vel)) % 1.0
            py = (dy0 + 0.010 * tm * spd) % 1.0
            qx = plate_x + px * pw
            qy = plate_y + py * ph + math.sin(tm * 0.9 + phz) * 1.4
            rr = max(0.7, sz * 1.05 * ws)
            al = int((26 + 46 * (0.5 + 0.5 * math.sin(tm * 1.5 + phz))) * (0.35 + 0.55 * min(sz, 1.6) / 1.6))
            if sz > 1.35:
                dg = QRadialGradient(QPointF(qx, qy), rr * 3.2)
                dg.setColorAt(0.0, QColor(185, 236, 255, min(110, al + 30)))
                dg.setColorAt(1.0, QColor(150, 220, 255, 0))
                p.setBrush(QBrush(dg))
                p.drawEllipse(QPointF(qx, qy), rr * 3.2, rr * 3.2)
            else:
                p.setBrush(QColor(200, 240, 255, min(120, al)))
                p.drawEllipse(QPointF(qx, qy), rr, rr)
        p.restore()

        # ---------- HUD 覆盖层 ----------
        top_scrim = QLinearGradient(0, 0, 0, 0.34 * h)
        top_scrim.setColorAt(0.0, QColor(3, 12, 22, 118))
        top_scrim.setColorAt(1.0, QColor(3, 12, 22, 0))
        p.fillRect(QRectF(0, 0, w, 0.34 * h), QBrush(top_scrim))
        bot_scrim = QLinearGradient(0, 0.72 * h, 0, h)
        bot_scrim.setColorAt(0.0, QColor(3, 12, 22, 0))
        bot_scrim.setColorAt(1.0, QColor(3, 12, 22, 126))
        p.fillRect(QRectF(0, 0.72 * h, w, 0.28 * h), QBrush(bot_scrim))

        def chip(rect: QRectF, fill_a: int = 112) -> None:
            p.setPen(QPen(QColor(255, 255, 255, 36), 0.8))
            p.setBrush(QColor(4, 18, 30, fill_a))
            p.drawRoundedRect(rect, rect.height() / 2.0, rect.height() / 2.0)

        p.setFont(_font(10.0, 600))
        chip1 = QRectF(10, 9, 158, 23)
        chip(chip1)
        dot_a = int(170 + 70 * (0.5 + 0.5 * math.sin(tm * 3.4)))
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(110, 231, 183, dot_a))
        p.drawEllipse(QPointF(21, 20.5), 3.0, 3.0)
        p.setPen(QColor(255, 255, 255, 238))
        p.drawText(QRectF(29, 9, 136, 23), Qt.AlignVCenter | Qt.AlignLeft, "LIVE · CSV 驱动 3D 重建")

        txt2 = f"{self.sample_label} · {cur_t:.1f}/{self.duration:.1f}s"
        fm = p.fontMetrics()
        cw2 = min(w - chip1.width() - 28, fm.horizontalAdvance(txt2) + 20)
        chip2 = QRectF(w - cw2 - 10, 9, cw2, 23)
        chip(chip2)
        p.setPen(QColor(255, 255, 255, 226))
        p.drawText(chip2.adjusted(8, 0, -8, 0), Qt.AlignCenter, txt2)

        p.setFont(_font(9.6, 500))
        txt3 = "名义位移重建 · 非真实位移计量"
        cw3 = p.fontMetrics().horizontalAdvance(txt3) + 18
        chip3 = QRectF(w - cw3 - 10, h - 29, cw3, 20)
        chip(chip3, 104)
        p.setPen(QColor(255, 255, 255, 204))
        p.drawText(chip3, Qt.AlignCenter, txt3)

        txt4 = f"归一化推力 f = {frc:.3f}"
        cw4 = p.fontMetrics().horizontalAdvance(txt4) + 18
        chip4 = QRectF(10, h - 29, cw4, 20)
        chip(chip4, 104)
        p.setPen(QColor(253, 215, 130, 238))
        p.drawText(chip4, Qt.AlignCenter, txt4)

        # 底部 2px 进度细线
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(255, 255, 255, 26))
        p.drawRoundedRect(QRectF(10, h - 5.5, w - 20, 2.0), 1.0, 1.0)
        if u > 0.005:
            pg = QLinearGradient(10, 0, 10 + (w - 20) * u, 0)
            pg.setColorAt(0.0, QColor(125, 231, 250, 190))
            pg.setColorAt(1.0, QColor(253, 210, 120, 235))
            p.setBrush(QBrush(pg))
            p.drawRoundedRect(QRectF(10, h - 5.5, (w - 20) * u, 2.0), 1.0, 1.0)

        # 暂停时的中心玻璃播放键
        if not self.playing:
            c = QPointF(w / 2.0, h / 2.0)
            p.setPen(QPen(QColor(255, 255, 255, 140), 1.2))
            p.setBrush(QColor(6, 22, 36, 150))
            p.drawEllipse(c, 24, 24)
            tri = QPainterPath()
            tri.moveTo(c.x() - 6.0, c.y() - 9.5)
            tri.lineTo(c.x() + 10.5, c.y())
            tri.lineTo(c.x() - 6.0, c.y() + 9.5)
            tri.closeSubpath()
            p.setPen(Qt.NoPen)
            p.setBrush(QColor(255, 255, 255, 242))
            p.drawPath(tri)

        # 重建中的居中提示（保留上一帧画面作为背景，避免白屏跳动）
        if self.pending_text:
            tw = min(w - 24.0, 214.0)
            pr = QRectF((w - tw) / 2.0, h / 2.0 - 15.0, tw, 30.0)
            p.setPen(QPen(QColor(255, 255, 255, 48), 0.9))
            p.setBrush(QColor(4, 18, 30, 184))
            p.drawRoundedRect(pr, 15.0, 15.0)
            p.setPen(QColor(214, 244, 252, 240))
            p.setFont(_font(10.4, 600))
            p.drawText(pr, Qt.AlignCenter, self.pending_text)

        # 卡片描边高光
        p.setClipping(False)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(255, 255, 255, 54), 1.0))
        p.drawRoundedRect(QRectF(0.5, 0.5, w - 1.0, h - 1.0), 16, 16)
        p.end()

    def _paint_fallback(self, p: QPainter, w: float, h: float) -> None:
        """素材缺失时的程序化兜底画面（保持 CSV 驱动的运动）。"""
        g = QLinearGradient(0, 0, w, h)
        g.setColorAt(0.0, QColor(6, 24, 40))
        g.setColorAt(0.55, QColor(22, 84, 118))
        g.setColorAt(1.0, QColor(10, 34, 52))
        p.fillRect(QRectF(0, 0, w, h), QBrush(g))
        u = _clamp(self.frame / max(self.n_frames - 1, 1), 0.0, 1.0)
        prog = self._at(self.progress, u)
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
