# -*- coding: utf-8 -*-
"""FrictionLab AI 共享业务规则（单一实现来源）。

包含：
- 质量风险阈值与判定（verdict_of）
- 自动诊断规则（build_diagnostics）
- 名义位移/微动重建摘要（motion_summary）
- 不确定性区间（uncertainty_interval）与分布外提示（ood_check）

桌面端、旧版 Streamlit 演示与单元测试均从本模块导入，避免多处实现不同步。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------- 阈值（带来源与用途说明）
RISK_LOW = 0.35   # < 35%：质量可用
RISK_HIGH = 0.65  # >= 65%：高风险；其间为“建议复核”
ATTENTION_STEADY_FRAC = 0.45  # PGAP 注意力稳态区间阈值：alpha >= 0.45 * max(alpha)
VERDICT_RULE_TEXT = "风险 <35% 可用 ｜ 35–65% 建议复核 ｜ ≥65% 高风险"
VERDICT_RULE_SOURCE = (
    "阈值来自 5 折分组 CV 下质量分类器（Logistic / RandomForest / PGAP 质量头）的 F1 与误报复核代价折中，"
    "使高召回优先覆盖需复核样本；详见报告 §4.6 与 outputs/metrics/e5_quality_summary.csv。"
)

DEFAULT_ENSEMBLE_WEIGHTS = {"physics_huber": 0.6, "gbr_huber": 0.4}


def load_ensemble_weights(path: Optional[Path] = None) -> Dict[str, float]:
    """读取集成权重 JSON；缺失或损坏时回退到默认 0.6 / 0.4。"""
    p = Path(path) if path is not None else None
    if p is None:
        try:
            from core.paths import MODELS
            p = MODELS / "ensemble_weights.json"
        except Exception:
            p = None
    if p is not None and p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            w = data.get("weights", data) if isinstance(data, dict) else {}
            ph = float(w["physics_huber"])
            gb = float(w["gbr_huber"])
            if np.isfinite(ph) and np.isfinite(gb):
                return {"physics_huber": ph, "gbr_huber": gb}
        except Exception:
            pass
    return dict(DEFAULT_ENSEMBLE_WEIGHTS)

# 最优集成模型在 5 折分组 CV 的 OOF 残差尺度（常量回退值；优先读取 interpret.py 生成的校准 JSON）
OOF_RMSE_ALL = 0.04273
OOF_RMSE_USABLE = 0.03942   # 质量可用子集（162 条）
OOF_RMSE_REVIEW = 0.05005   # 需复核子集（65 条）
OOF_N_ALL, OOF_N_USABLE, OOF_N_REVIEW = 227, 162, 65


def _default_uncertainty_calibration() -> Dict:
    return {
        "rmse_all": OOF_RMSE_ALL, "rmse_usable": OOF_RMSE_USABLE, "rmse_review": OOF_RMSE_REVIEW,
        "n_all": OOF_N_ALL, "n_usable": OOF_N_USABLE, "n_review": OOF_N_REVIEW,
        "coverage": {}, "source": "constants",
    }


def load_uncertainty_calibration(path: Optional[Path] = None) -> Dict:
    """读取 E6 输出的区间校准 JSON；缺失/损坏时回退到常量口径。"""
    if path is None:
        try:
            from core.paths import OUT
            path = OUT / "metrics" / "uncertainty_calibration.json"
        except Exception:
            path = None
    cal = _default_uncertainty_calibration()
    if path is None:
        return cal
    p = Path(path)
    if not p.exists():
        return cal
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return cal
        for key in ("rmse_all", "rmse_usable", "rmse_review"):
            if key in data:
                v = float(data[key])
                if np.isfinite(v) and v > 0:
                    cal[key] = v
        for key in ("n_all", "n_usable", "n_review"):
            if key in data:
                cal[key] = int(data[key])
        cov = data.get("coverage")
        if isinstance(cov, dict):
            cal["coverage"] = cov
        cal["source"] = str(p)
        for key in ("residual_quantiles", "abs_residual_quantiles", "seed", "generated_by", "raw_rmse_all",
                    "raw_rmse_usable", "raw_rmse_review"):
            if key in data:
                cal[key] = data[key]
        return cal
    except Exception:
        return cal


def verdict_of(q: float) -> Tuple[str, str]:
    """按质量风险概率返回 (判定文本, 等级键)。等级键：ok / warn / danger。"""
    q = float(q)
    if q < RISK_LOW:
        return "质量可用", "ok"
    if q < RISK_HIGH:
        return "建议复核", "warn"
    return "高风险", "danger"


def uncertainty_interval(res: Dict, qprob: Optional[float] = None,
                         calibration_path: Optional[Path] = None) -> Dict:
    """近似 90% 波动区间（启发式，非严格共形预测）。

    sigma_hat^2 = RMSE_oof(q)^2 + 0.5 * Var(Physics-Huber, GBR-Huber, RandomForest)
    其中 RMSE_oof(q) 在质量可用 / 需复核分组残差之间按风险概率线性插值；
    分组 RMSE 优先读取 outputs/metrics/uncertainty_calibration.json，缺失时回退常量。
    """
    mu = float(res["pred_ensemble"])
    q = float(res.get("quality_prob", 0.0)) if qprob is None else float(qprob)
    cal = load_uncertainty_calibration(calibration_path)
    rmse_usable = float(cal["rmse_usable"])
    rmse_review = float(cal["rmse_review"])
    t = float(np.clip((q - RISK_LOW) / max(RISK_HIGH - RISK_LOW, 1e-9), 0.0, 1.0))
    base = rmse_usable + (rmse_review - rmse_usable) * t
    comps = [res.get("pred_huber"), res.get("pred_gbr"), res.get("pred_rf")]
    comps = [float(x) for x in comps if x is not None and np.isfinite(x)]
    spread = float(np.std(comps, ddof=1)) if len(comps) > 1 else 0.0
    sigma = float(np.sqrt(base ** 2 + 0.5 * spread ** 2))
    z = 1.645
    lo = max(0.0, mu - z * sigma)
    hi = mu + z * sigma
    cov = cal.get("coverage") if isinstance(cal.get("coverage"), dict) else {}
    cov_overall = cov.get("overall")
    note = "近似 90% 波动区间：由分组 OOF 残差与分量模型分歧启发式合成，非严格共形预测。"
    if cov_overall is not None:
        note += f" 覆盖率实测 {float(cov_overall) * 100:.1f}%（名义 90%）。"
    return {
        "level": 0.90,
        "mu": mu,
        "sigma": sigma,
        "lo": lo,
        "hi": hi,
        "component_std": spread,
        "rmse_used": base,
        "calibration_source": cal.get("source", "constants"),
        "coverage_measured": None if cov_overall is None else float(cov_overall),
        "note": note,
    }


def ood_check(res: Dict, known_id: Optional[str] = None, feature_bounds: Optional[Tuple[pd.Series, pd.Series]] = None,
              baseline_estimated: bool = False) -> Dict:
    """分布外（OOD）提示。

    - 上传文件（不在训练集）或基线由启发式估计 -> 至少为警告；上传文件直接标为“分布外风险”。
    - 进一步统计 96 维特征中超出训练集 P1–P99 范围的比例。
    """
    flags: List[str] = []
    if known_id is None:
        flags.append("上传文件：不在训练集内，μ 区间与质量概率的可靠性下降")
    if baseline_estimated:
        flags.append("基线为启发式估计（与 v5 基线分布可能不一致）")
    frac = 0.0
    n_feat = 0
    if feature_bounds is not None:
        lo, hi = feature_bounds
        fdict = res.get("features", {})
        for c in lo.index:
            if c not in fdict:
                continue
            v = float(fdict[c])
            if not np.isfinite(v):
                continue
            n_feat += 1
            if v < float(lo[c]) or v > float(hi[c]):
                frac += 1
        frac = frac / max(n_feat, 1)
        if frac > 0.10:
            flags.append(f"{frac * 100:.0f}% 特征超出训练分布 P1–P99")
    if not flags:
        return {"level": "in", "label": "分布内", "flags": [], "out_frac": frac,
                "text": "特征位于训练分布范围内（已知样例）"}
    level = "out" if (known_id is None or frac > 0.15) else "warn"
    label = "分布外风险" if level == "out" else "轻微偏移"
    return {"level": level, "label": label, "flags": flags, "out_frac": frac, "text": "；".join(flags)}


def attention_steady_stats(alpha, duration: float) -> Dict:
    """由注意力权重计算稳态区间起止时间与注意力落在稳态区的质量占比。

    阈值与稳态带同源（ATTENTION_STEADY_FRAC * max(alpha)）；无 alpha 或全零时返回不可用标记。
    """
    if alpha is None:
        return {"available": False, "start_s": None, "end_s": None, "mass_frac": None}
    a = np.asarray(alpha, dtype=float)
    a = np.where(np.isfinite(a), a, 0.0)
    if a.size < 2:
        return {"available": False, "start_s": None, "end_s": None, "mass_frac": None}
    amax = float(np.max(a))
    total = float(np.sum(a))
    if amax <= 1e-9 or total <= 1e-12:
        return {"available": False, "start_s": None, "end_s": None, "mass_frac": None}
    mask = a >= ATTENTION_STEADY_FRAC * amax
    idx = np.where(mask)[0]
    if idx.size == 0:
        return {"available": False, "start_s": None, "end_s": None, "mass_frac": None}
    t = np.linspace(0.0, max(float(duration), 0.0), a.size)
    return {
        "available": True,
        "start_s": float(t[int(idx.min())]),
        "end_s": float(t[int(idx.max())]),
        "mass_frac": float(np.sum(a[mask]) / total),
    }


def attention_iou(alpha: np.ndarray, steady_mask: np.ndarray) -> float:
    """注意力高权区域（alpha > 均值）与稳态掩码的 IoU；无有效稳态或注意力时返回 0。"""
    a = np.asarray(alpha, dtype=float)
    sm = np.asarray(steady_mask, dtype=bool)
    if a.size == 0 or sm.size == 0 or sm.sum() == 0 or float(np.nansum(a)) <= 0:
        return 0.0
    pred_mask = a > float(np.nanmean(a))
    inter = int(np.logical_and(pred_mask, sm).sum())
    union = int(np.logical_or(pred_mask, sm).sum())
    return float(inter / max(union, 1))


def motion_summary(raw: Dict, baseline: float, normal_force: float = 3.85) -> Dict:
    """与 motion3d.build_motion_figure 相同口径的名义位移重建摘要（不构建 Plotly 图）。

    返回字段区分原始采样与重建网格：
    - raw_n_points / raw_dt：原始 CSV 的有效采样点数与中位采样间隔；
    - grid_n_points / grid_dt：reconstruct_motion 重采样后的 128 点网格及其间隔；
    - _motion：重建数组，供 3D 视口复用，避免界面线程重复计算（导出时不序列化）。
    """
    from motion3d import reconstruct_motion  # 延迟导入：无 plotly 的打包环境也可用
    m = reconstruct_motion(raw, baseline, normal_force=normal_force, n_frames=36)
    t = np.asarray(m["t"], dtype=float)
    t_raw = np.asarray(raw["t"], dtype=float)
    t_raw = np.sort(t_raw[np.isfinite(t_raw)])
    raw_dt = float(np.median(np.diff(t_raw))) if len(t_raw) > 1 else 0.0
    active = np.asarray(m["active"], dtype=float)
    lift = np.asarray(m["lift"], dtype=float)
    lateral = np.asarray(m["lateral"], dtype=float)
    progress = np.asarray(m["progress"], dtype=float)
    grid_dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    duration = float(t[-1] - t[0]) if len(t) else 0.0
    return {
        "raw_n_points": int(len(t_raw)), "raw_dt": raw_dt,
        "grid_n_points": int(len(t)), "grid_dt": grid_dt, "duration": duration,
        "peak_force": float(np.nanmax(m["f_norm"])),
        "mean_active_force": float(np.nanmean(active[active > 1e-6])) if np.any(active > 1e-6) else 0.0,
        "active_ratio": float(np.mean(active > max(0.02, 0.2 * float(np.nanmax(active))))) if np.nanmax(active) > 0 else 0.0,
        "max_lift": float(np.nanmax(lift)), "n_frames": 36,
        "motion": pd.DataFrame({
            "时间_s": t, "原始力_N": m["F"], "物理归一化力_f": m["f_norm"],
            "名义推进_0到1": progress, "名义位移_mm（按1m轨道示例）": progress * 1000.0,
            "相对速度_0到1": m["vel_norm"], "竖向微动_mm": lift * 1000.0, "横向微动_mm": lateral * 1000.0,
        }),
        "_motion": m,
    }


def build_diagnostics(res: Dict, raw: Dict, qprob: float) -> List[Dict]:
    """可解释规则引擎：输出 [{sev, title, text}, ...]，sev ∈ ok / warn / danger。"""
    f = res.get("features", {})
    items: List[Dict] = []

    def add(sev: str, title: str, text: str):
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
        add("warn", "分量模型存在分歧",
            f"Physics-Huber / GBR / RF 读数 {min(comp):.4f}–{max(comp):.4f}，建议结合原始曲线复核稳态区间。")
    if qprob >= RISK_HIGH:
        add("danger", "质量风险较高", f"质量风险概率 {qprob * 100:.1f}%，建议重新测量或人工核对稳态平台后再采用。")
    elif qprob >= RISK_LOW:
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
        add("ok", "未发现明显质量风险",
            "采样间隔、平台稳定性、尖峰比例与温度通道均在合理范围，可按当前集成读数采用，并通过重复测量确认一致性。")
    return items
