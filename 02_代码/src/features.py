# -*- coding: utf-8 -*-
"""从原始多通道时序与重采样窗口中提取可解释特征（96 维，口径版本见 FEATURE_VERSION）。"""
from __future__ import annotations

from typing import Dict

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# 特征口径版本：特征列变化时必须递增，推理端据此校验特征表/模型工件一致性
FEATURE_VERSION = "f96-v5.1"
# 并行实验分支 v2（仅替换 6 列 FFT 频段口径；主特征集仍为 FEATURE_VERSION）
FEATURE_VERSION_V2 = "f96-v5.2-fft-norm"
# 惯性力估计的质量常数：优先取标签/元数据中的 质量kg，缺失时回退到此值
DEFAULT_MASS_KG = 0.3926


def _safe(v: float, default: float = 0.0) -> float:
    return float(v) if np.isfinite(v) else float(default)


def _rolling_median(x: np.ndarray, win: int) -> np.ndarray:
    """滑动中位数（与逐步截断窗口口径一致，内部用滑窗视图向量化，仅两端少量点循环）。"""
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    win = max(1, min(win, n))
    half = win // 2
    wlen = 2 * half + 1
    out = np.empty(n, dtype=np.float64)
    if wlen > n:
        for i in range(n):
            lo = max(0, i - half)
            hi = min(n, i + half + 1)
            out[i] = np.median(x[lo:hi])
        return out
    # 内部点：窗口长度恒为 2*half+1，与逐点实现完全一致
    view = sliding_window_view(x, wlen)
    out[half:n - half] = np.median(view, axis=1)
    # 两端截断窗口（最多 half 个点）
    for i in range(half):
        out[i] = np.median(x[0:i + half + 1])
    for i in range(n - half, n):
        out[i] = np.median(x[i - half:n])
    return out


def _sliding_best_plateau(y: np.ndarray, t: np.ndarray, dt: float, noise: float) -> tuple:
    """无监督滑动窗：在满足“明显高于噪声”的窗中选 CV 最小者，返回 (mean, cv, pos, len_s)。"""
    n = len(y)
    win = max(3, int(round(1.5 / max(dt, 1e-6))))
    if n <= win:
        m = float(np.mean(y))
        s = float(np.std(y, ddof=1)) if n > 1 else 0.0
        cv = s / (abs(m) + 1e-9)
        return m, cv, 0.5, float(t[-1] - t[0])
    c1 = np.concatenate(([0.0], np.cumsum(y)))
    c2 = np.concatenate(([0.0], np.cumsum(y * y)))
    best = (float(np.mean(y)), float("inf"), 0.5, float(t[-1] - t[0]))
    ymax = float(np.max(y))
    thr = max(3.0 * noise, 0.05 * ymax)
    dur = max(t[-1] - t[0], 1e-6)
    for i in range(0, n - win + 1):
        seg_sum = c1[i + win] - c1[i]
        seg_sq = c2[i + win] - c2[i]
        m = seg_sum / win
        if m <= thr:
            continue
        var = max(seg_sq / win - m * m, 0.0)
        cv = np.sqrt(var) / (abs(m) + 1e-9)
        if cv < best[1]:
            center_t = t[i + win // 2]
            best = (float(m), float(cv), float((center_t - t[0]) / dur), float(win * dt))
    return best


def _fft_features(w: np.ndarray, fs: float = 10.0) -> Dict[str, float]:
    n = len(w)
    x = w - np.mean(w)
    if np.allclose(x, 0):
        return {k: 0.0 for k in ("fft_low_ratio", "fft_mid_ratio", "fft_high_ratio",
                                 "fft_centroid", "fft_entropy", "fft_dom_freq")}
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    total = float(np.sum(spec)) + 1e-12
    low = float(np.sum(spec[(freqs >= 0) & (freqs < 1.0)])) / total
    mid = float(np.sum(spec[(freqs >= 1.0) & (freqs < 3.0)])) / total
    high = float(np.sum(spec[freqs >= 3.0])) / total
    centroid = float(np.sum(freqs * spec) / total)
    p = spec / total
    p = p[p > 1e-12]
    entropy = float(-np.sum(p * np.log(p)) / np.log(len(spec) + 1e-12))
    dom = float(freqs[int(np.argmax(spec[1:]) + 1)]) if len(spec) > 1 else 0.0
    return {
        "fft_low_ratio": low,
        "fft_mid_ratio": mid,
        "fft_high_ratio": high,
        "fft_centroid": centroid,
        "fft_entropy": entropy,
        "fft_dom_freq": dom,
    }


def _fft_features_v2(w: np.ndarray) -> Dict[str, float]:
    """v2 频域特征：按重采样后的归一化频率（cycles/sample，Nyquist=0.5）切分频段。

    v1 用固定 1Hz/3Hz 阈值，但 192 点时间归一化重采样在长记录上 Nyquist 远低于 3Hz；
    v2 以 Nyquist 比例划分低/中/高频（1/3、2/3 Nyquist），保证任意记录时长下三频段都有定义。
    质心与主频同样以 cycles/sample 归一化频率表示。
    """
    n = len(w)
    x = w - np.mean(w)
    keys = ("fft_low_ratio", "fft_mid_ratio", "fft_high_ratio", "fft_centroid", "fft_entropy", "fft_dom_freq")
    if np.allclose(x, 0):
        return {k: 0.0 for k in keys}
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(n, d=1.0)          # cycles/sample，范围 [0, 0.5]
    total = float(np.sum(spec)) + 1e-12
    f_lo, f_hi = 0.5 / 3.0, 0.5 * 2.0 / 3.0     # 1/3 与 2/3 Nyquist
    low = float(np.sum(spec[(freqs >= 0) & (freqs < f_lo)])) / total
    mid = float(np.sum(spec[(freqs >= f_lo) & (freqs < f_hi)])) / total
    high = float(np.sum(spec[freqs >= f_hi])) / total
    centroid = float(np.sum(freqs * spec) / total)
    p = spec / total
    p = p[p > 1e-12]
    entropy = float(-np.sum(p * np.log(p)) / np.log(len(spec) + 1e-12))
    dom = float(freqs[int(np.argmax(spec[1:]) + 1)]) if len(spec) > 1 else 0.0
    return {
        "fft_low_ratio": low,
        "fft_mid_ratio": mid,
        "fft_high_ratio": high,
        "fft_centroid": centroid,
        "fft_entropy": entropy,
        "fft_dom_freq": dom,
    }


def extract_features(rec: dict, fft_version: str = "v1") -> Dict[str, float]:
    """输入原始序列字典与预处理元数据，输出特征字典。

    rec 需包含: raw(F,ax,ay,az,gx,gy,gz,T,t), y(signed baseline-subtracted force),
    N, baseline, noise, dt, window(dict: force, ax, ay, az, gx, gy, gz, temp).
    """
    raw = rec["raw"]
    t = raw["t"]
    y = rec["y"]
    N = rec["N"]
    noise = max(float(rec["noise"]), 1e-9)
    dt = float(rec["dt"])
    n = len(t)
    dur = max(float(t[-1] - t[0]), 1e-9)
    f = {}

    # ---- 元信息与通道可用性 ----
    f["meta_n"] = float(n)
    f["meta_dt"] = dt
    f["meta_duration"] = dur
    f["meta_N"] = float(N)
    f["chan_acc"] = float(np.isfinite(raw["ax"]).any() or np.isfinite(raw["ay"]).any() or np.isfinite(raw["az"]).any())
    f["chan_gyro"] = float(np.isfinite(raw["gx"]).any() or np.isfinite(raw["gy"]).any() or np.isfinite(raw["gz"]).any())
    f["chan_temp"] = float(np.isfinite(raw["T"]).any())
    f["sig_baseline"] = float(rec["baseline"])
    f["sig_noise"] = float(rec["noise"])

    # ---- 力信号形态（只使用静息基线与符号归一化后的 y）----
    ymax = float(np.max(y)) if n else 0.0
    mu_raw = y / N
    f["sig_peak_force"] = ymax
    f["sig_peak_mu"] = ymax / N
    f["sig_snr"] = ymax / noise
    for q in (5, 10, 25, 50, 75, 90, 95):
        f[f"f_q{q}"] = float(np.percentile(mu_raw, q))
    f["f_mean"] = float(np.mean(mu_raw))
    f["f_std"] = float(np.std(mu_raw, ddof=1)) if n > 1 else 0.0
    f["f_min"] = float(np.min(mu_raw))
    f["f_max"] = float(np.max(mu_raw))
    q25, q75 = np.percentile(mu_raw, [25, 75])
    f["f_iqr"] = float(q75 - q25)
    f["f_range"] = float(np.max(mu_raw) - np.min(mu_raw))
    m1 = float(np.mean(mu_raw))
    s1 = float(np.std(mu_raw, ddof=1)) if n > 1 else 0.0
    if s1 > 1e-12:
        z = (mu_raw - m1) / s1
        f["f_skew"] = float(np.mean(z ** 3))
        f["f_kurt"] = float(np.mean(z ** 4) - 3.0)
    else:
        f["f_skew"] = 0.0
        f["f_kurt"] = 0.0
    f["f_cv"] = s1 / (abs(m1) + 1e-9)
    k = max(1, int(round(0.1 * n)))
    f["f_rel_drift"] = float(abs(np.mean(mu_raw[-k:]) - np.mean(mu_raw[:k])) / (abs(m1) + 1e-9))
    if n > 2:
        tt = t - np.mean(t)
        f["f_slope"] = float(np.sum(tt * (mu_raw - m1)) / (np.sum(tt * tt) + 1e-12))
    else:
        f["f_slope"] = 0.0
    d = np.diff(mu_raw)
    f["f_diff_abs_mean"] = float(np.mean(np.abs(d))) if len(d) else 0.0
    f["f_diff_abs_p90"] = float(np.percentile(np.abs(d), 90)) if len(d) else 0.0
    f["f_diff_std"] = float(np.std(d, ddof=1)) if len(d) > 1 else 0.0
    f["f_zero_cross_rate"] = float(np.sum(np.diff(np.signbit(y)) != 0) / max(len(d), 1))
    if n > 2 and s1 > 1e-12:
        f["f_autocorr1"] = float(np.corrcoef(mu_raw[:-1], mu_raw[1:])[0, 1])
        if not np.isfinite(f["f_autocorr1"]):
            f["f_autocorr1"] = 0.0
    else:
        f["f_autocorr1"] = 0.0
    f["f_frac_gt_50"] = float(np.mean(y > 0.5 * ymax)) if ymax > 0 else 0.0
    f["f_frac_gt_20"] = float(np.mean(y > 0.2 * ymax)) if ymax > 0 else 0.0
    active = y[y > 0.15 * ymax] if ymax > 0 else y
    f["f_plateau_ratio"] = float(np.median(active) / (ymax + 1e-9)) if len(active) else 0.0
    # Hampel 尖峰比例（用滚动中值残差，窗口约 0.5 s）
    win_med = max(3, int(round(0.5 / max(dt, 1e-6))))
    if win_med % 2 == 0:
        win_med += 1
    med = _rolling_median(y, win_med)
    resid = np.abs(y - med)
    mad = float(np.median(resid))
    thr_spk = max(6.0 * 1.4826 * mad, 0.02 * N, 1e-6)
    f["f_spike_ratio"] = float(np.mean(resid > thr_spk))
    # 无监督平台估计
    pm, pcv, ppos, plen = _sliding_best_plateau(y, t, dt, noise)
    f["f_plateau_mu"] = float(pm / N)
    f["f_plateau_cv"] = float(pcv) if np.isfinite(pcv) else 9.99
    f["f_plateau_pos"] = float(ppos)
    f["f_plateau_len"] = float(plen)

    # 活跃段（明显高于静息噪声）的分布特征：动摩擦平台通常位于活跃段低分位
    thr_act = max(0.03 * N, 0.1 * ymax)
    act = y[y > thr_act]
    if len(act) >= 1:
        act_mu = act / N
        f["f_act_q10"] = float(np.percentile(act_mu, 10))
        f["f_act_q25"] = float(np.percentile(act_mu, 25))
        f["f_act_q50"] = float(np.percentile(act_mu, 50))
        f["f_act_q75"] = float(np.percentile(act_mu, 75))
        f["f_act_mean"] = float(np.mean(act_mu))
        f["f_act_std"] = float(np.std(act_mu, ddof=1)) if len(act_mu) > 1 else 0.0
        f["f_act_cv"] = f["f_act_std"] / (abs(f["f_act_mean"]) + 1e-9)
        f["f_act_frac"] = float(len(act) / max(n, 1))
        f["f_act_q25_over_q75"] = f["f_act_q25"] / (abs(f["f_act_q75"]) + 1e-9)
    else:
        for k in ("f_act_q10", "f_act_q25", "f_act_q50", "f_act_q75", "f_act_mean",
                  "f_act_std", "f_act_cv", "f_act_frac", "f_act_q25_over_q75"):
            f[k] = 0.0

    # ---- 重采样事件窗上的形态与频域特征 ----
    w = rec["window"]
    wf = np.asarray(w["force"], dtype=np.float64)  # 已除以 N，约等于瞬时 μ
    f["w_mean"] = float(np.mean(wf))
    f["w_std"] = float(np.std(wf, ddof=1)) if len(wf) > 1 else 0.0
    f["w_max"] = float(np.max(wf))
    f["w_cv"] = f["w_std"] / (abs(f["w_mean"]) + 1e-9)
    f["w_energy"] = float(np.mean(wf ** 2))
    f["w_peak_pos"] = float(np.argmax(wf) / max(len(wf) - 1, 1))
    f["w_frac_active"] = float(np.mean(wf > 0.1 * max(float(np.max(wf)), 1e-9)))
    if fft_version == "v2":
        f.update(_fft_features_v2(wf))
    else:
        f.update(_fft_features(wf, fs=float(rec.get("fs_eff", 10.0))))

    # ---- 惯性通道 ----
    a_corrs = []
    for key, ak in (("ax", "ax"), ("ay", "ay"), ("az", "az")):
        v = raw[ak]
        ok = np.isfinite(v)
        if ok.sum() > 3:
            vv = v[ok]
            f[f"acc_{key}_mean"] = float(np.mean(vv))
            f[f"acc_{key}_rms"] = float(np.sqrt(np.mean(vv ** 2)))
            f[f"acc_{key}_maxabs"] = float(np.max(np.abs(vv)))
            yy = y[ok]
            if np.std(vv) > 1e-12 and np.std(yy) > 1e-12:
                c = float(np.corrcoef(yy, vv)[0, 1])
            else:
                c = 0.0
            f[f"acc_{key}_corr"] = c if np.isfinite(c) else 0.0
            a_corrs.append(abs(f[f"acc_{key}_corr"]))
        else:
            f[f"acc_{key}_mean"] = 0.0
            f[f"acc_{key}_rms"] = 0.0
            f[f"acc_{key}_maxabs"] = 0.0
            f[f"acc_{key}_corr"] = 0.0
            a_corrs.append(0.0)
    f["acc_corr_max"] = float(max(a_corrs))
    f["acc_rms_max"] = float(max(f["acc_ax_rms"], f["acc_ay_rms"], f["acc_az_rms"]))
    # 质量常数优先取标签/元数据（process_one 写入 rec["mass_kg"]），缺失或非法时回退 0.3926 kg
    try:
        m_mass = float(rec.get("mass_kg", DEFAULT_MASS_KG))
    except (TypeError, ValueError):
        m_mass = DEFAULT_MASS_KG
    if not np.isfinite(m_mass) or m_mass <= 0:
        m_mass = DEFAULT_MASS_KG
    f["inertia_force_est"] = float(m_mass * f["acc_rms_max"])
    for key in ("gx", "gy", "gz"):
        v = raw[key]
        ok = np.isfinite(v)
        if ok.sum() > 3:
            vv = v[ok]
            f[f"gyro_{key}_rms"] = float(np.sqrt(np.mean(vv ** 2)))
            f[f"gyro_{key}_maxabs"] = float(np.max(np.abs(vv)))
        else:
            f[f"gyro_{key}_rms"] = 0.0
            f[f"gyro_{key}_maxabs"] = 0.0
    f["gyro_rms_max"] = float(max(f["gyro_gx_rms"], f["gyro_gy_rms"], f["gyro_gz_rms"]))
    f["gyro_maxabs"] = float(max(f["gyro_gx_maxabs"], f["gyro_gy_maxabs"], f["gyro_gz_maxabs"]))
    # 事件窗内的加速度/角速度能量
    f["w_acc_rms_max"] = float(max(np.sqrt(np.mean(np.asarray(w[k], dtype=np.float64) ** 2)) for k in ("ax", "ay", "az")))
    f["w_gyro_rms_max"] = float(max(np.sqrt(np.mean(np.asarray(w[k], dtype=np.float64) ** 2)) for k in ("gx", "gy", "gz")))

    # ---- 温度 ----
    T = raw["T"]
    ok = np.isfinite(T)
    if ok.sum() > 1:
        tt = T[ok]
        f["temp_mean"] = float(np.mean(tt))
        f["temp_start"] = float(tt[0])
        f["temp_end"] = float(tt[-1])
        f["temp_drift"] = float(tt[-1] - tt[0])
        f["temp_std"] = float(np.std(tt, ddof=1))
        tx = t[ok]
        if len(tx) > 2 and np.std(tx) > 1e-12:
            f["temp_slope"] = float(np.polyfit(tx - tx.mean(), tt, 1)[0])
        else:
            f["temp_slope"] = 0.0
    else:
        for name in ("temp_mean", "temp_start", "temp_end", "temp_drift", "temp_std", "temp_slope"):
            f[name] = 0.0
    return {k: _safe(v) for k, v in f.items()}


def extract_features_v2(rec: dict) -> Dict[str, float]:
    """并行实验分支：仅 FFT 频段改用归一化频率口径，其余 90 维与主特征完全一致。"""
    return extract_features(rec, fft_version="v2")
