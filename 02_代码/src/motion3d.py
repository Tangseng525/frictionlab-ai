# -*- coding: utf-8 -*-
"""根据单次测量的力/加速度/角速度/时间序列重建 3D 运动仿真场景。

说明：力传感器数据本身不包含编码器位移，因此三维场景中的“名义位移”由
物理归一化牵引力对时间的累积积分归一化得到（力越大、持续越久，滑块推进越远），
竖向微振动与横向摆动由去均值后的加速度/角速度驱动；该方法用于直观展示
一次牵引过程中的受力—运动阶段，不替代真实位移计量。
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
import plotly.graph_objects as go


def _smooth(x: np.ndarray, k: int = 5) -> np.ndarray:
    if len(x) < 3:
        return x.copy()
    k = max(1, min(k, len(x)))
    kernel = np.ones(k) / k
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    return np.convolve(xp, kernel, mode="valid")[:len(x)]


def _norm01(x: np.ndarray) -> np.ndarray:
    lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
    if not np.isfinite(hi - lo) or hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def _box_vertices(cx, cy, cz, lx, ly, lz):
    hx, hy, hz = lx / 2, ly / 2, lz / 2
    return np.array([
        [cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz],
        [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz],
        [cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz],
        [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz],
    ])


_BOX_I = [0, 0, 4, 4, 0, 0, 3, 3, 0, 0, 1, 1]
_BOX_J = [1, 2, 5, 6, 1, 5, 2, 6, 3, 7, 2, 6]
_BOX_K = [2, 3, 6, 7, 5, 4, 6, 7, 7, 4, 6, 5]


def _safe_channel(raw: Dict[str, np.ndarray], key: str, n: int) -> np.ndarray:
    arr = raw.get(key)
    if arr is None:
        return np.zeros(n, dtype=float)
    arr = np.asarray(arr, dtype=float)
    if len(arr) != n:
        return np.zeros(n, dtype=float)
    idx = np.arange(n)
    good = np.isfinite(arr)
    if good.sum() == 0:
        return np.zeros(n, dtype=float)
    if good.sum() < n:
        arr = np.interp(idx, idx[good], arr[good])
    return arr


def reconstruct_motion(raw: Dict[str, np.ndarray], baseline: float, normal_force: float = 3.85,
                       n_frames: int = 36, duration_scale: float = 1.0) -> Dict:
    t_raw = np.asarray(raw["t"], dtype=float)
    F_raw = np.asarray(raw["F"], dtype=float)
    good = np.isfinite(t_raw) & np.isfinite(F_raw)
    t_raw, F_raw = t_raw[good], F_raw[good]
    if len(t_raw) < 4:
        raise ValueError("有效采样点不足，无法重建运动仿真")
    # 统一到 128 点均匀时间网格
    n_grid = 128
    t = np.linspace(t_raw[0], t_raw[-1], n_grid)
    order = np.argsort(t_raw)
    t_raw, F_raw = t_raw[order], F_raw[order]
    # 原始通道插值到公共网格
    ch_raw = {"F": F_raw}
    idx_raw = np.arange(len(t_raw))
    for key in ("ax", "ay", "az", "gx", "gy", "gz", "T"):
        arr = _safe_channel(raw, key, len(good))[good][order]
        ch_raw[key] = np.interp(idx_raw, np.linspace(0, len(t_raw) - 1, len(t_raw)), arr) if len(arr) == len(t_raw) else np.zeros(len(t_raw))
    # 这里按时间坐标插值到 t 网格
    ch = {}
    for key, arr in ch_raw.items():
        idx_t = np.linspace(0, len(t_raw) - 1, len(t_raw))
        ch[key] = np.interp(np.linspace(0, len(t_raw) - 1, n_grid), idx_t, arr)
    F = ch["F"]
    # 符号：选择偏离基线更大的方向为牵引正方向
    dev = F - baseline
    sign = 1.0 if abs(float(np.nanmax(dev))) >= abs(float(np.nanmin(dev))) else -1.0
    f_norm = sign * dev / float(normal_force)          # 物理归一化力，量纲同 μ
    active = np.clip(_smooth(f_norm, 5), 0.0, None)     # 仅正向牵引驱动推进
    if np.nanmax(active) < 1e-4:
        active = np.clip(_smooth(np.abs(f_norm), 5), 0.0, None)
    # 名义位移：牵引力累积归一化
    dt_grid = np.diff(t)
    disp = np.concatenate([[0.0], np.cumsum(0.5 * (active[1:] + active[:-1]) * dt_grid)])
    if disp[-1] <= 1e-12:
        progress = np.linspace(0, 1, n_grid)
    else:
        progress = disp / disp[-1]
    # 竖向微振动与横向摆动（去均值、平滑、归一化）
    a_mag = np.sqrt(ch["ax"] ** 2 + ch["ay"] ** 2 + ch["az"] ** 2)
    a_mag = _smooth(a_mag - np.median(a_mag), 7)
    lift = _norm01(np.abs(a_mag)) * 0.032
    gyz = _smooth(ch["gz"] - np.median(ch["gz"]), 7)
    ay0 = _smooth(ch["ay"] - np.median(ch["ay"]), 7)
    lateral = 0.014 * (_norm01(gyz) * 2 - 1) + 0.012 * (_norm01(ay0) * 2 - 1)
    # 相对推进速度（progress 对时间导数，归一化）
    vel = np.gradient(progress, t)
    vel_norm = _norm01(vel)
    # 帧索引：从起点到终点等间隔取 n_frames 帧
    frame_idx = np.unique(np.linspace(0, n_grid - 1, n_frames).round().astype(int))
    # 归一化牵引力用于箭头长度
    force_norm01 = _norm01(active)
    return {
        "t": t, "F": F, "f_norm": f_norm, "active": active, "progress": progress,
        "disp": disp, "lift": lift, "lateral": lateral, "vel_norm": vel_norm,
        "force_norm01": force_norm01, "frame_idx": frame_idx, "baseline": float(baseline),
        "normal_force": float(normal_force), "sign": sign,
    }


def build_motion_figure(raw: Dict[str, np.ndarray], baseline: float, normal_force: float = 3.85,
                        pred_mu: float | None = None, file_label: str = "") -> tuple[go.Figure, Dict]:
    m = reconstruct_motion(raw, baseline, normal_force)
    t = m["t"]; progress = m["progress"]; lift = m["lift"]; lateral = m["lateral"]
    active = m["active"]; force_norm01 = m["force_norm01"]; frame_idx = m["frame_idx"]
    n_grid = len(t)
    t0, t1 = float(t[0]), float(t[-1])
    duration = max(t1 - t0, 1e-6)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0

    # 名义位移（0 → 1.0，滑块中心留出边距）
    xs = 0.08 + 0.84 * progress
    ys = lateral
    zs = 0.055 + lift

    fig = go.Figure()
    # 冰面轨道（浅蓝色半透明长方体）
    track_verts = _box_vertices(0.5, 0.0, -0.035, 1.08, 0.46, 0.07)
    fig.add_trace(go.Mesh3d(
        x=track_verts[:, 0], y=track_verts[:, 1], z=track_verts[:, 2],
        i=_BOX_I, j=_BOX_J, k=_BOX_K, color="#0E7490", opacity=0.30, flatshading=True,
        hoverinfo="skip", showlegend=False, name="冰面轨道",
    ))
    # 冰面网格线
    for xv in np.linspace(0.05, 0.95, 7):
        fig.add_trace(go.Scatter3d(
            x=[xv, xv], y=[-0.22, 0.22], z=[0.003, 0.003], mode="lines",
            line=dict(color="#1E5F7A", width=1.2), hoverinfo="skip", showlegend=False,
        ))
    for yv in (-0.22, 0.0, 0.22):
        fig.add_trace(go.Scatter3d(
            x=[0.05, 0.95], y=[yv, yv], z=[0.003, 0.003], mode="lines",
            line=dict(color="#1E5F7A", width=1.2), hoverinfo="skip", showlegend=False,
        ))
    # 起点/终点刻线
    fig.add_trace(go.Scatter3d(x=[0.08, 0.08], y=[-0.23, 0.23], z=[0.008, 0.008], mode="lines",
                               line=dict(color="#22D3EE", width=4), hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter3d(x=[0.92, 0.92], y=[-0.23, 0.23], z=[0.008, 0.008], mode="lines",
                               line=dict(color="#22D3EE", width=2.5), hoverinfo="skip", showlegend=False))

    # 初始显示最终帧（完整轨迹），便于静态查看
    k0 = len(frame_idx) - 1
    i0 = int(frame_idx[k0])
    blk0 = _box_vertices(xs[i0], ys[i0], zs[i0], 0.105, 0.13, 0.075)
    block = go.Mesh3d(
        x=blk0[:, 0], y=blk0[:, 1], z=blk0[:, 2], i=_BOX_I, j=_BOX_J, k=_BOX_K,
        color="#E2E8F0", opacity=1.0, flatshading=False, name="金属滑块",
        hovertemplate="金属滑块<br>名义推进 %{x:.2f}<extra></extra>",
    )
    fig.add_trace(block)
    block_idx = len(fig.data) - 1
    trail = go.Scatter3d(
        x=xs[:i0 + 1], y=ys[:i0 + 1], z=np.full(i0 + 1, 0.012), mode="lines",
        line=dict(color="#22D3EE", width=6), name="接触轨迹", hoverinfo="skip",
    )
    fig.add_trace(trail)
    trail_idx = len(fig.data) - 1
    arrow_end_x = xs[i0] + 0.08 + 0.16 * force_norm01[i0]
    arrow = go.Scatter3d(
        x=[xs[i0], arrow_end_x], y=[ys[i0], ys[i0]], z=[zs[i0] + 0.055, zs[i0] + 0.055],
        mode="lines+markers", line=dict(color="#F59E0B", width=7),
        marker=dict(size=5, color="#F59E0B", symbol="diamond"),
        name="瞬时牵引力方向", hoverinfo="skip",
    )
    fig.add_trace(arrow)
    arrow_idx = len(fig.data) - 1

    # 动画帧
    frames = []
    for k in frame_idx:
        ik = int(k)
        vk = _box_vertices(xs[ik], ys[ik], zs[ik], 0.105, 0.13, 0.075)
        fx_end = xs[ik] + 0.08 + 0.16 * force_norm01[ik]
        frames.append(go.Frame(
            name=f"{t[ik]:.2f}",
            data=[
                go.Mesh3d(x=vk[:, 0], y=vk[:, 1], z=vk[:, 2], i=_BOX_I, j=_BOX_J, k=_BOX_K, color="#E2E8F0", opacity=1.0, name="金属滑块"),
                go.Scatter3d(x=xs[:ik + 1], y=ys[:ik + 1], z=np.full(ik + 1, 0.012), mode="lines", line=dict(color="#22D3EE", width=6), name="接触轨迹"),
                go.Scatter3d(x=[xs[ik], fx_end], y=[ys[ik], ys[ik]], z=[zs[ik] + 0.055, zs[ik] + 0.055],
                             mode="lines+markers", line=dict(color="#F59E0B", width=7), marker=dict(size=5, color="#F59E0B", symbol="diamond"), name="瞬时牵引力方向"),
            ],
            traces=[block_idx, trail_idx, arrow_idx],
        ))
    fig.frames = frames

    fig.update_layout(
        height=540,
        margin=dict(l=6, r=6, t=10, b=6),
        paper_bgcolor="#071E2F",
        plot_bgcolor="#071E2F",
        font=dict(family="Bahnschrift, Microsoft YaHei, Segoe UI, sans-serif", size=11, color="#C9E3F2"),
        scene=dict(
            aspectmode="manual", aspectratio=dict(x=2.25, y=0.95, z=0.62),
            camera=dict(eye=dict(x=1.55, y=-1.45, z=0.95), center=dict(x=0.0, y=0.0, z=0.02), up=dict(x=0, y=0, z=1)),
            xaxis=dict(range=[-0.04, 1.04], showgrid=False, zeroline=False, showticklabels=True,
                       tickvals=[0.08, 0.5, 0.92], ticktext=["起点", "中段", "终点"],
                       title="", showbackground=False, tickfont=dict(size=10, color="#7FA6BE")),
            yaxis=dict(range=[-0.34, 0.34], showgrid=False, zeroline=False, showticklabels=False,
                       showbackground=False, title=""),
            zaxis=dict(range=[-0.12, 0.42], showgrid=False, zeroline=False, showticklabels=False,
                       showbackground=False, title=""),
            bgcolor="#071E2F",
        ),
        updatemenus=[dict(
            type="buttons", direction="right", showactive=False, x=0.015, y=0.98, xanchor="left", yanchor="top",
            pad=dict(r=4, t=4), bgcolor="rgba(11,44,71,0.92)", bordercolor="#1E5F7A",
            font=dict(size=11, color="#E2F1FA", family="Microsoft YaHei"),
            buttons=[
                dict(label="▶ 播放运动仿真", method="animate",
                     args=[None, dict(frame=dict(duration=95, redraw=True), fromcurrent=False, transition=dict(duration=0))]),
                dict(label="Ⅱ 暂停", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))]),
                dict(label="完整轨迹", method="animate",
                     args=[[frames[-1].name], dict(frame=dict(duration=0, redraw=True), mode="immediate", transition=dict(duration=0))]),
            ],
        )],
        legend=dict(orientation="h", x=0.02, y=0.02, xanchor="left", yanchor="bottom",
                    font=dict(size=10, color="#C9E3F2"), bgcolor="rgba(7,30,47,0.75)"),
        hovermode="closest",
        annotations=[dict(
            x=0.015, y=0.075, xref="paper", yref="paper", showarrow=False, xanchor="left",
            text=f"{file_label + ' ｜ ' if file_label else ''}时长 {duration:.1f} s · 峰值牵引 μ≈{float(np.nanmax(m['f_norm'])):.3f}"
                 + (f" · 集成读数 μ={pred_mu:.4f}" if pred_mu is not None else ""),
            font=dict(size=10.5, color="#C9E3F2", family="Microsoft YaHei"),
            bgcolor="rgba(7,30,47,0.82)", bordercolor="#1E5F7A", borderwidth=0.8, borderpad=4,
        )],
    )
    summary = {
        "n_points": int(len(t)), "dt": dt, "duration": duration,
        "peak_force": float(np.nanmax(m["f_norm"])), "mean_active_force": float(np.nanmean(active[active > 1e-6])) if np.any(active > 1e-6) else 0.0,
        "active_ratio": float(np.mean(active > max(0.02, 0.2 * float(np.nanmax(active))))) if np.nanmax(active) > 0 else 0.0,
        "max_lift": float(np.nanmax(lift)), "n_frames": len(frame_idx),
        "motion": pd.DataFrame({
            "时间_s": t, "原始力_N": m["F"], "物理归一化力_f": m["f_norm"],
            "名义推进_0到1": progress, "名义位移_mm（按1m轨道示例）": progress * 1000.0,
            "相对速度_0到1": m["vel_norm"], "竖向微动_mm": lift * 1000.0, "横向微动_mm": lateral * 1000.0,
        }),
    }
    return fig, summary
