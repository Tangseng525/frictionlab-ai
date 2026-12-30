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

from typing import Dict, List, Optional, Tuple
import json

import numpy as np
import pandas as pd

from core.paths import MODELS

# ----------------------------------------------------------------------------- 阈值（带来源与用途说明）
RISK_LOW = 0.35   # < 35%：质量可用
RISK_HIGH = 0.65  # >= 65%：高风险；其间为“建议复核”
VERDICT_RULE_TEXT = "风险 <35% 可用 ｜ 35–65% 建议复核 ｜ ≥65% 高风险"
VERDICT_RULE_SOURCE = (
    "阈值来自 5 折分组 CV 下校准质量分类集成（LR+GBDT）的 F1 与误报复核代价折中，"
    "详见报告 §4.6 与 outputs/metrics/e5_quality_summary.csv。"
)

# 回退常量：优先从 outputs/models/conformal_cal.json 动态读取最新共形校准参数
OOF_RMSE_ALL = 0.04248
OOF_RMSE_USABLE = 0.03910
OOF_RMSE_REVIEW = 0.04990
OOF_N_ALL, OOF_N_USABLE, OOF_N_REVIEW = 227, 162, 65
_CONF_CACHE: Optional[Dict] = None


def _load_conformal() -> Optional[Dict]:
    global _CONF_CACHE
    if _CONF_CACHE is None:
        p = MODELS / "conformal_cal.json"
        if p.exists():
            try:
                _CONF_CACHE = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                _CONF_CACHE = {}
        else:
            _CONF_CACHE = {}
    return _CONF_CACHE if _CONF_CACHE else None


def verdict_of(q: float) -> Tuple[str, str]:
    """按质量风险概率返回 (判定文本, 等级键)。等级键：ok / warn / danger。"""
    q = float(q)
    if q < RISK_LOW:
        return "质量可用", "ok"
    if q < RISK_HIGH:
        return "建议复核", "warn"
    return "高风险", "danger"


def uncertainty_interval(res: Dict, qprob: Optional[float] = None) -> Dict:
    """90% 预测区间：优先使用分组 Mondrian 共形预测（5 折 OOF 有限样本分位数校准）。"""
    mu = float(res["pred_ensemble"])
    q = float(res.get("quality_prob", 0.0)) if qprob is None else float(qprob)
    comps = [res.get("pred_huber"), res.get("pred_gbr"), res.get("pred_rf")]
    comps = [float(x) for x in comps if x is not None and np.isfinite(x)]
    spread = float(np.std(comps, ddof=1)) if len(comps) > 1 else 0.0
    cal = _load_conformal()
    if cal and "usable" in cal and "review" in cal:
        t = float(np.clip((q - RISK_LOW) / max(RISK_HIGH - RISK_LOW, 1e-9), 0.0, 1.0))
        q_ok = float(cal["usable"]["q90"])
        q_rev = float(cal["review"]["q90"])
        half = q_ok + (q_rev - q_ok) * t
        rmse_used = float(cal["usable"]["rmse"] + (cal["review"]["rmse"] - cal["usable"]["rmse"]) * t)
        cov = float(cal["all"]["coverage"])
        sigma = float(np.sqrt((half / 1.645) ** 2 + 0.15 * spread ** 2))
        lo = max(0.0, mu - half)
        hi = mu + half
        return {
            "level": 0.90,
            "method": "Mondrian Conformal (OOF)",
            "mu": mu,
            "sigma": sigma,
            "half_width": half,
            "empirical_coverage": cov,
            "lo": lo,
            "hi": hi,
            "component_std": spread,
            "rmse_used": rmse_used,
            "note": f"90% Mondrian 共形预测区间（5 折分组 OOF 实测覆盖率 {cov * 100:.1f}%，按质量分层校准）。",
        }
    t = float(np.clip((q - RISK_LOW) / max(RISK_HIGH - RISK_LOW, 1e-9), 0.0, 1.0))
    base = OOF_RMSE_USABLE + (OOF_RMSE_REVIEW - OOF_RMSE_USABLE) * t
    sigma = float(np.sqrt(base ** 2 + 0.5 * spread ** 2))
    half = 1.645 * sigma
    return {
        "level": 0.90,
        "method": "Heuristic OOF-RMSE",
        "mu": mu,
        "sigma": sigma,
        "half_width": half,
        "empirical_coverage": None,
        "lo": max(0.0, mu - half),
        "hi": mu + half,
        "component_std": spread,
        "rmse_used": base,
        "note": "近似 90% 波动区间：由分组 OOF 残差与分量模型分歧启发式合成。",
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


def motion_summary(raw: Dict, baseline: float, normal_force: float = 3.85) -> Dict:
    """与 motion3d.build_motion_figure 相同口径的名义位移重建摘要（不构建 Plotly 图）。"""
    from motion3d import reconstruct_motion  # 延迟导入：无 plotly 的打包环境也可用
    m = reconstruct_motion(raw, baseline, normal_force=normal_force, n_frames=36)
    t = np.asarray(m["t"], dtype=float)
    active = np.asarray(m["active"], dtype=float)
    lift = np.asarray(m["lift"], dtype=float)
    lateral = np.asarray(m["lateral"], dtype=float)
    progress = np.asarray(m["progress"], dtype=float)
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
    duration = float(t[-1] - t[0]) if len(t) else 0.0
    return {
        "n_points": int(len(t)), "dt": dt, "duration": duration,
        "peak_force": float(np.nanmax(m["f_norm"])),
        "mean_active_force": float(np.nanmean(active[active > 1e-6])) if np.any(active > 1e-6) else 0.0,
        "active_ratio": float(np.mean(active > max(0.02, 0.2 * float(np.nanmax(active))))) if np.nanmax(active) > 0 else 0.0,
        "max_lift": float(np.nanmax(lift)), "n_frames": 36,
        "motion": pd.DataFrame({
            "时间_s": t, "原始力_N": m["F"], "物理归一化力_f": m["f_norm"],
            "名义推进_0到1": progress, "名义位移_mm（按1m轨道示例）": progress * 1000.0,
            "相对速度_0到1": m["vel_norm"], "竖向微动_mm": lift * 1000.0, "横向微动_mm": lateral * 1000.0,
        }),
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
