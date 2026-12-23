# -*- coding: utf-8 -*-
"""信号预处理、基线估计与质量弱监督标签（训练/推理共用，纯搬迁不改口径）。

基线口径说明：
- ``robust_baseline``：训练数据在缺少 v5 ``基线F_N`` 时的自动兜底，取整段信号中
  最平稳的 0.6 s 窗中位数；只用于训练特征提取，避免引入目标 μ 信息。
- ``estimate_baseline_upload``：上传新 CSV 时的启发式基线，优先起始静息段、其次
  末端静息段，最后退回低方差窗；与训练 v5 基线来源不同，界面会明确标注“基线估计”。

质量弱监督标签阈值统一集中在下方 ``QUALITY_*`` 常量，报告与训练脚本均从这里引用。
"""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

WIN_LEN = 192  # 全记录时间归一化重采样点数（典型 20 s 记录 ≈ 10 Hz）
FS = 10.0
DEFAULT_NORMAL_FORCE = 3.85

# 质量弱监督标签规则（集中常量；data_build 与报告生成共用）
QUALITY_DEFECT_KEYS = ("CV偏高", "尖峰偏多", "稀疏采样", "样本不足", "无稳态段",
                       "超出合理范围", "无效", "失败")
QUALITY_CV_THR = 0.30
QUALITY_SPIKE_THR = 0.03
QUALITY_N_STEADY_THR = 5


def _window_stds(F: np.ndarray, win: int) -> np.ndarray:
    """所有长度为 win 的滑窗样本标准差（ddof=1），用滑窗视图一次算完。"""
    if win <= 1 or len(F) < win:
        return np.zeros(max(len(F) - win + 1, 0), dtype=np.float64)
    return np.std(sliding_window_view(F, win), axis=1, ddof=1)


def robust_baseline(F: np.ndarray, dt: float) -> Tuple[float, float]:
    """训练数据自动基线兜底：找最平稳的 0.6 s 窗，返回 (baseline, noise_sigma)。

    仅在标签缺少有效 v5 ``基线F_N`` 时使用；有 v5 基线时优先用 v5 口径。
    """
    n = len(F)
    win = max(3, int(round(0.6 / max(dt, 1e-6))))
    win = min(win, n)
    sds = _window_stds(F, win)
    if len(sds):
        best_i = int(np.argmin(sds))
        best_std = float(sds[best_i])
    else:
        best_i, best_std = 0, 0.0
    seg = F[best_i:best_i + win]
    b = float(np.median(seg))
    mad = float(np.median(np.abs(seg - b)))
    noise = 1.4826 * mad
    if noise <= 1e-9:
        noise = best_std if best_std > 0 else 1e-4
    return b, noise


def estimate_baseline_upload(F: np.ndarray, dt: float) -> float:
    """上传新文件时的基线启发式：起始静息 → 末端静息 → 低方差窗。

    与训练 v5 基线的差异：这里没有 v5 测量管线给出的 ``基线F_N``，只能从曲线
    两端静息段或最小方差窗估计，因此上传文件会标注“基线由启发式估计，仅供演示”。
    """
    n = len(F)
    wn = max(3, int(round(0.6 / max(dt, 1e-6))))
    wn = min(wn, max(3, n // 2))
    wn = min(wn, n)
    sds = _window_stds(F, wn)
    if len(sds):
        sd0, sd1, noise = float(sds[0]), float(sds[-1]), float(np.min(sds))
    else:
        sd0 = sd1 = noise = 0.0
    quiet_lim = max(3.0 * noise, 0.08)
    if sd0 <= quiet_lim:
        return float(np.median(F[:wn]))
    if sd1 <= quiet_lim:
        return float(np.median(F[-wn:]))
    bi = int(np.argmin(sds)) if len(sds) else 0
    return float(np.mean(F[bi:bi + wn]))


def interp_grid(vals: np.ndarray, t: np.ndarray, grid: np.ndarray, edge: str = "zero") -> np.ndarray:
    ok = np.isfinite(vals)
    if ok.sum() == 0:
        return np.zeros_like(grid, dtype=np.float32)
    v = vals[ok]
    tt = t[ok]
    if edge == "nearest":
        return np.interp(grid, tt, v).astype(np.float32)
    return np.interp(grid, tt, v, left=0.0, right=0.0).astype(np.float32)


def process_one(raw: Dict[str, np.ndarray], label: pd.Series, fft_version: str = "v1") -> tuple:
    """单条记录：基线/符号归一化、全记录时间归一化重采样、稳态掩码、特征。

    采用“整条记录 → 固定长度重采样”而非按起点裁剪：一条记录可能包含多次牵引，
    整记录重采样可覆盖任意位置的稳态平台，避免事件起点误判导致平台落在窗外。
    fft_version 默认 v1（主特征集）；v2 仅用于并行频段对比实验。
    """
    t = raw["t"].astype(np.float64)
    F = raw["F"].astype(np.float64)
    dt = float(np.median(np.diff(t)))
    N = float(label.get("正压力N", DEFAULT_NORMAL_FORCE))
    if not np.isfinite(N) or N <= 0:
        N = DEFAULT_NORMAL_FORCE
    b_auto, noise = robust_baseline(F, dt)
    noise = max(float(noise), 1e-4)  # 噪声下限，避免除零/极端 SNR
    # 优先使用 v5 测量管线给出的基线（仅作信号预处理参数，不使用目标 μ 信息）
    b = float(label.get("基线F_N", b_auto))
    if not np.isfinite(b):
        b = b_auto
    dev = F - b
    peak_idx = int(np.argmax(np.abs(dev)))
    sign = 1.0 if dev[peak_idx] >= 0 else -1.0
    y = sign * dev  # 扣基线并统一为正向拉力，单位 N

    dur = float(t[-1] - t[0])
    grid = t[0] + np.linspace(0.0, dur, WIN_LEN)
    fs_eff = (WIN_LEN - 1) / max(dur, 1e-9)
    valid = np.ones(WIN_LEN, dtype=np.float32)

    window = {
        "force": interp_grid(y / N, t, grid, edge="zero"),
        "ax": interp_grid(raw["ax"], t, grid, edge="zero"),
        "ay": interp_grid(raw["ay"], t, grid, edge="zero"),
        "az": interp_grid(raw["az"], t, grid, edge="zero"),
        "gx": interp_grid(raw["gx"], t, grid, edge="zero"),
        "gy": interp_grid(raw["gy"], t, grid, edge="zero"),
        "gz": interp_grid(raw["gz"], t, grid, edge="zero"),
        "temp": interp_grid(raw["T"], t, grid, edge="nearest"),
    }
    ch_mask = np.array([
        float(np.isfinite(raw["F"]).any()),
        float(np.isfinite(raw["ax"]).any()), float(np.isfinite(raw["ay"]).any()), float(np.isfinite(raw["az"]).any()),
        float(np.isfinite(raw["gx"]).any()), float(np.isfinite(raw["gy"]).any()), float(np.isfinite(raw["gz"]).any()),
        float(np.isfinite(raw["T"]).any()),
    ], dtype=np.float32)

    # 仅用于评估的稳态区间掩码（不进入模型输入）
    steady = np.zeros(WIN_LEN, dtype=np.uint8)
    s0, s1 = label.get("稳态起点_s", np.nan), label.get("稳态终点_s", np.nan)
    if np.isfinite(s0) and np.isfinite(s1) and s1 > s0:
        steady[((grid >= s0 - 1e-9) & (grid <= s1 + 1e-9))] = 1

    # 惯性力质量常数优先取标签/元数据中的 质量kg，缺失或非法由 features 回退默认值
    mass_raw = label.get("质量kg", np.nan)
    mass_kg = float(mass_raw) if mass_raw is not None and np.isfinite(float(mass_raw)) and float(mass_raw) > 0 else None
    rec = {"raw": raw, "y": y, "N": N, "baseline": b, "noise": noise, "dt": dt,
           "window": window, "fs_eff": fs_eff}
    if mass_kg is not None:
        rec["mass_kg"] = mass_kg
    from features import extract_features
    feats = extract_features(rec, fft_version=fft_version)

    scalars = {
        "dt": dt,
        "n_points": int(len(t)),
        "duration_s": dur,
        "baseline_N": b,
        "noise_N": noise,
        "peak_time_s": float(t[peak_idx]),
        "fs_eff": float(fs_eff),
        "valid_frac": float(valid.mean()),
        "steady_overlap": float(steady.sum() * (dur / max(WIN_LEN - 1, 1)) / max(s1 - s0, 1e-9)) if (np.isfinite(s0) and np.isfinite(s1) and s1 > s0) else 0.0,
        "steady_mask_points": int(steady.sum()),
    }
    return window, ch_mask, valid, steady, feats, scalars


def derive_quality(df: pd.DataFrame, cv_thr: float = QUALITY_CV_THR,
                   spike_thr: float = QUALITY_SPIKE_THR,
                   n_steady_thr: int = QUALITY_N_STEADY_THR) -> pd.DataFrame:
    """基于 v5 测量结果构造“可用/需复核”弱监督标签（阈值集中常量，默认口径不变）。"""
    flag = df["质量标记"].fillna("").astype(str)
    defect = flag.apply(lambda s: any(k in s for k in QUALITY_DEFECT_KEYS))
    mu_valid = pd.to_numeric(df["摩擦系数mu"], errors="coerce").notna()
    in_range = pd.to_numeric(df["mu在范围内"], errors="coerce").fillna(0) == 1
    cv = pd.to_numeric(df["CV原始"], errors="coerce").fillna(0.0)
    spike = pd.to_numeric(df["尖峰比例"], errors="coerce").fillna(0.0)
    nsteady = pd.to_numeric(df["稳态样本数"], errors="coerce").fillna(0)
    relaxed = pd.to_numeric(df["宽松稳态"], errors="coerce").fillna(0) == 1
    reasons = []
    for i in range(len(df)):
        rs = []
        if not mu_valid.iloc[i]:
            rs.append("mu无效")
        if not in_range.iloc[i]:
            rs.append("mu超范围")
        if defect.iloc[i]:
            rs.append("缺陷:" + flag.iloc[i])
        if bool(relaxed.iloc[i]):
            rs.append("宽松稳态")
        if cv.iloc[i] > cv_thr:
            rs.append("CV偏高")
        if spike.iloc[i] > spike_thr:
            rs.append("尖峰偏多")
        if nsteady.iloc[i] < n_steady_thr:
            rs.append("稳态点少")
        reasons.append(";".join(rs))
    df = df.copy()
    df["quality_label"] = (pd.Series(reasons) != "").astype(int)  # 1 = 需复核
    df["quality_reason"] = reasons
    return df
