# -*- coding: utf-8 -*-
"""指标展示字典：从 outputs 汇总产物一次性组装 UI / 报告 / PPT 所需数字。

读取来源（缺失时优雅降级，不抛异常，字段返回 None / [] / {}）：
- outputs/audit/data_audit.json
- outputs/metrics/results_summary.json
- outputs/metrics/classic_summary.json
- outputs/metrics/e1_all_models.csv
- outputs/metrics/e5_quality_summary.csv
- 可选：outputs/metrics/e3_attention_ablation.csv（E3 注意力消融，UI/PPT 需要）
- 可选：outputs/metrics/e5_deep_quality_summary.csv（QualityCNN 3 种子汇总）
- 可选：outputs/metrics/demo_example.json（样例 000 单次读数，报告/PPT/界面共用）
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from core.paths import DATA, OUT

# PPT 总页数：唯一来源（build_ppt.header 页码使用）
PPT_TOTAL_PAGES = 16


def _read_json(path: Path) -> Dict[str, Any]:
    try:
        if not path.exists():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _read_csv(path: Path) -> Optional[pd.DataFrame]:
    try:
        if not path.exists():
            return None
        return pd.read_csv(path, encoding="utf-8-sig")
    except Exception:
        return None


def _num(v: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        if v is None:
            return default
        f = float(v)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _float_dict(d: Dict[str, Any]) -> Dict[str, Optional[float]]:
    return {str(k): _num(v) for k, v in (d or {}).items()}


def fmt(v: Any, nd: int = 4, default: str = "—") -> str:
    """统一十进制格式化；缺失/NaN 返回占位符而不是抛异常。"""
    f = _num(v)
    if f is None:
        return default
    return f"{f:.{nd}f}"


def _e1_section(summary: Dict[str, Any], classic: Dict[str, Any],
                e1_df: Optional[pd.DataFrame]) -> Dict[str, Any]:
    models: List[Dict[str, Any]] = []
    if e1_df is not None:
        for _, r in e1_df.iterrows():
            models.append({
                "model": str(r.get("model", "")),
                "mae": _num(r.get("MAE_mean")),
                "mae_std": _num(r.get("MAE_std")),
                "r2": _num(r.get("R2_mean")),
                "r2_std": _num(r.get("R2_std")),
                "family": str(r.get("family", "")),
            })

    def _find_model(name_part: str) -> Dict[str, Any]:
        # 先精确匹配，避免 "Physics-Huber"/"GBR-Huber" 误命中名称更长的集成模型行
        for m in models:
            if m["model"].strip().lower() == name_part.strip().lower():
                return m
        for m in models:
            if m["model"].strip().lower().startswith(name_part.strip().lower()):
                return m
        return {}

    best_model = summary.get("e1_best_model") or classic.get("best_reg_model") or (
        models[0]["model"] if models else None)
    best_mae = _num(summary.get("e1_best_mae"), _num(classic.get("e1_best_mae")))
    best_r2 = _num(summary.get("e1_best_r2"), _num(classic.get("e1_best_r2")))
    top_models = models
    if not top_models and summary.get("e1_top5"):
        top_models = [{"model": str(x.get("model", "")), "mae": _num(x.get("MAE_mean")),
                       "mae_std": None, "r2": _num(x.get("R2_mean")), "r2_std": None, "family": ""}
                      for x in summary.get("e1_top5", []) if isinstance(x, dict)]
    if best_mae is None and top_models:
        best_mae = top_models[0].get("mae")
    if best_r2 is None and top_models:
        best_r2 = top_models[0].get("r2")

    deep_models: List[Dict[str, Any]] = []
    for x in summary.get("deep_models", []) or []:
        if isinstance(x, dict):
            deep_models.append({"model": str(x.get("model", "")), "mae": _num(x.get("MAE_mean")),
                                "r2": _num(x.get("R2_mean"))})
    # 端到端深度模型最优（排除 PGAP-Net 注意力物理模型）
    end_to_end = [x for x in deep_models if "pgap" not in x["model"].lower() and x.get("mae") is not None]
    deep_best = min(end_to_end, key=lambda x: x["mae"]) if end_to_end else {}
    pgap = next((x for x in deep_models if "pgap" in x["model"].lower()), {})

    b0_mae = _num(classic.get("b0_simple_mae"))
    b0_r2 = _num(classic.get("b0_simple_r2"))
    improvement = ((1.0 - best_mae / b0_mae) * 100.0) if (best_mae is not None and b0_mae) else None
    return {
        "best_model": best_model,
        "best_mae": best_mae,
        "best_mae_std": _num(summary.get("e1_best_mae_std")),
        "best_r2": best_r2,
        "best_r2_std": _num(summary.get("e1_best_r2_std")),
        "models": models,
        "top5": summary.get("e1_top5", []) or top_models[:5],
        "physics_huber": _find_model("Physics-Huber"),
        "gbr_huber": _find_model("GBR-Huber"),
        "random_forest": _find_model("RandomForest"),
        "deep_models": deep_models,
        "deep_best": deep_best,
        "pgap_net": pgap,
        "b0_simple": {"mae": b0_mae, "r2": b0_r2},
        "improvement_vs_b0_pct": improvement,
        "n_models": len(models),
    }


def _e2_section(summary: Dict[str, Any]) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for x in summary.get("e2_input_ablation", []) or []:
        if not isinstance(x, dict):
            continue
        rows.append({
            "subset": str(x.get("subset", "")),
            "n_features": _num(x.get("n_features")),
            "mae": _num(x.get("MAE_mean")),
            "mae_std": _num(x.get("MAE_std")),
            "r2": _num(x.get("R2_mean")),
            "r2_std": _num(x.get("R2_std")),
            "rmse": _num(x.get("RMSE_mean")),
        })

    def _pick(match: str) -> Dict[str, Any]:
        for r in rows:
            if match in r["subset"]:
                return r
        return {}
    return {
        "rows": rows,
        "force_only": _pick("仅力信号"),
        "force_inertia": _pick("力+惯性"),
        "force_context": _pick("力+工况"),
        "all": _pick("全部"),
        "context_only": _pick("仅工况"),
    }


def _e3_section(e3_df: Optional[pd.DataFrame]) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    if e3_df is not None:
        for _, r in e3_df.iterrows():
            rows.append({"attention": str(r.get("attention", "")),
                         "mae": _num(r.get("MAE")), "rmse": _num(r.get("RMSE")),
                         "r2": _num(r.get("R2")), "corr": _num(r.get("corr"))})

    def _pick(match: str) -> Dict[str, Any]:
        for r in rows:
            if match in r["attention"]:
                return r
        return {}
    return {
        "rows": rows,
        "uniform": _pick("均匀"),
        "learned": _pick("PGAP"),
        "oracle": _pick("Oracle"),
    }


def _e4_section(summary: Dict[str, Any]) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    for x in summary.get("e4_protocol", []) or []:
        if isinstance(x, dict):
            rows.append({"protocol": str(x.get("protocol", "")),
                         "mae": _num(x.get("MAE_mean")), "mae_std": _num(x.get("MAE_std")),
                         "rmse": _num(x.get("RMSE_mean")), "r2": _num(x.get("R2_mean")),
                         "r2_std": _num(x.get("R2_std"))})
    lofo: Dict[str, Dict[str, Optional[float]]] = {}
    for r in rows:
        if r["protocol"].startswith("留一族外推:"):
            fam = r["protocol"].split(":", 1)[1]
            lofo[fam] = {"mae": r["mae"], "r2": r["r2"]}

    def _pick(match: str) -> Dict[str, Any]:
        for r in rows:
            if match in r["protocol"]:
                return r
        return {}
    return {"rows": rows, "grouped": _pick("分组"), "random": _pick("随机"), "lofo": lofo}


def _e5_section(summary: Dict[str, Any], e5_df: Optional[pd.DataFrame],
                classic: Dict[str, Any], e5d_df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    rows: List[Dict[str, Any]] = []
    if e5_df is not None:
        for _, r in e5_df.iterrows():
            rows.append({
                "model": str(r.get("model", "")),
                "accuracy": _num(r.get("Accuracy_mean")),
                "f1_pos": _num(r.get("F1_pos_mean")),
                "f1_macro": _num(r.get("F1_macro_mean")),
                "precision": _num(r.get("Precision_mean")),
                "recall": _num(r.get("Recall_mean")),
                "roc_auc": _num(r.get("ROC_AUC_mean")),
                "pr_auc": _num(r.get("PR_AUC_mean")),
            })
    if not rows:
        for x in summary.get("e5_quality_top", []) or []:
            if isinstance(x, dict):
                rows.append({
                    "model": str(x.get("model", "")),
                    "accuracy": _num(x.get("Accuracy_mean")),
                    "f1_pos": _num(x.get("F1_pos_mean")),
                    "f1_macro": _num(x.get("F1_macro_mean")),
                    "precision": None, "recall": None,
                    "roc_auc": _num(x.get("ROC_AUC_mean")),
                    "pr_auc": _num(x.get("PR_AUC_mean")),
                })

    def _argmax(key: str) -> Dict[str, Any]:
        valid = [r for r in rows if r.get(key) is not None]
        return max(valid, key=lambda r: r[key]) if valid else {}

    def _ranked(key: str) -> List[Dict[str, Any]]:
        return sorted([r for r in rows if r.get(key) is not None], key=lambda r: r[key], reverse=True)

    best_f1 = _argmax("f1_pos")
    auc_ranked = _ranked("roc_auc")
    best_auc = auc_ranked[0] if auc_ranked else {}
    runner_auc = auc_ranked[1] if len(auc_ranked) > 1 else {}
    unsup = next((r for r in rows if "isolation" in r["model"].lower() or "无监督" in r["model"]), {})
    supervised_aucs = [r["roc_auc"] for r in rows
                       if r.get("roc_auc") is not None and "isolation" not in r["model"].lower()
                       and "无监督" not in r["model"]]
    deep_q = {}
    if e5d_df is not None and len(e5d_df):
        r = e5d_df.iloc[0]
        deep_q = {
            "model": str(r.get("model", "QualityCNN")),
            "accuracy": _num(r.get("Accuracy_mean")),
            "f1_pos": _num(r.get("F1_pos_mean")),
            "f1_pos_std": _num(r.get("F1_pos_std")),
            "roc_auc": _num(r.get("ROC_AUC_mean")),
            "roc_auc_std": _num(r.get("ROC_AUC_std")),
            "pr_auc": _num(r.get("PR_AUC_mean")),
        }
    return {
        "rows": rows,
        "deep_quality": deep_q,
        "best_f1": {"model": best_f1.get("model"), "value": best_f1.get("f1_pos")},
        "best_auc": {"model": best_auc.get("model"), "value": best_auc.get("roc_auc")},
        "best_auc_runner_up": {"model": runner_auc.get("model"), "value": runner_auc.get("roc_auc")},
        "unsupervised": {"model": unsup.get("model"), "roc_auc": unsup.get("roc_auc")},
        "supervised_auc_min": min(supervised_aucs) if supervised_aucs else None,
        "supervised_auc_max": max(supervised_aucs) if supervised_aucs else None,
        "classic": {
            "best_quality_model": classic.get("best_quality_model"),
            "quality_f1_pos": _num(classic.get("quality_f1_pos")),
            "quality_roc_auc": _num(classic.get("quality_roc_auc")),
        },
    }


def load_metrics_view(out_dir: Path | str | None = None) -> Dict[str, Any]:
    """读取并组装展示指标字典；任一文件缺失/损坏均降级为空值，不抛异常。"""
    out = Path(out_dir) if out_dir is not None else OUT
    audit_p = out / "audit" / "data_audit.json"
    summary_p = out / "metrics" / "results_summary.json"
    classic_p = out / "metrics" / "classic_summary.json"
    e1_p = out / "metrics" / "e1_all_models.csv"
    e5_p = out / "metrics" / "e5_quality_summary.csv"
    e3_p = out / "metrics" / "e3_attention_ablation.csv"
    cal_p = out / "metrics" / "uncertainty_calibration.json"
    e5d_p = out / "metrics" / "e5_deep_quality_summary.csv"
    demo_p = out / "metrics" / "demo_example.json"
    feat_meta_p = DATA / "feature_meta.json"

    audit = _read_json(audit_p)
    summary = _read_json(summary_p)
    classic = _read_json(classic_p)
    e1_df = _read_csv(e1_p)
    e5_df = _read_csv(e5_p)
    e3_df = _read_csv(e3_p)
    cal = _read_json(cal_p)
    e5d_df = _read_csv(e5d_p)
    demo_raw = _read_json(demo_p)
    feat_meta = _read_json(feat_meta_p)

    missing = [str(p.relative_to(out)) for p in (audit_p, summary_p, classic_p, e1_p, e5_p) if not p.exists()]
    if not e3_p.exists():
        missing.append(str(e3_p.relative_to(out)))

    dsum = summary.get("data", {}) if isinstance(summary.get("data"), dict) else {}
    q_counts = audit.get("quality_label_counts", {}) if isinstance(audit.get("quality_label_counts"), dict) else {}
    raw_files = _num(audit.get("raw_files_scanned"), _num(dsum.get("raw_files")))
    unique_waveforms = _num(audit.get("unique_waveforms_sha256"), _num(dsum.get("unique_waveforms")))
    unique_records = _num(audit.get("unique_records_before_hash"))
    mu_valid = _num(audit.get("mu_valid_count"), _num(dsum.get("mu_valid")))
    quality_ok = _num(q_counts.get("0"))
    quality_review = _num(q_counts.get("1"), _num(dsum.get("quality_review")))
    if quality_ok is None and unique_waveforms is not None and quality_review is not None:
        quality_ok = unique_waveforms - quality_review
    review_ratio = (quality_review / unique_waveforms) if (quality_review is not None and unique_waveforms) else None
    exact_dup = (raw_files - unique_records) if (raw_files is not None and unique_records is not None) else None
    hash_dup = (unique_records - unique_waveforms) if (unique_records is not None and unique_waveforms is not None) else None
    mu_stats = _float_dict(audit.get("mu_stats", {}))
    family_counts = audit.get("family_counts", {}) if isinstance(audit.get("family_counts"), dict) else {}
    dt_counts = audit.get("dt_counts", {}) if isinstance(audit.get("dt_counts"), dict) else {}

    fcols = [str(c) for c in (feat_meta.get("columns") or [])]
    inertia = [c for c in fcols if c.startswith(("acc_", "gyro_", "inertia_")) or c in ("w_acc_rms_max", "w_gyro_rms_max")]
    context = [c for c in fcols if c.startswith(("meta_", "chan_", "temp_"))]
    force = [c for c in fcols if c not in inertia and c not in context]
    feature_groups = ([len(force), len(inertia), len(context)] if fcols else [58, 25, 13])

    data = {
        "raw_files": raw_files,
        "unique_waveforms": unique_waveforms,
        "unique_records": unique_records,
        "exact_duplicate_rows": exact_dup,
        "hash_duplicates": hash_dup,
        "mu_valid": mu_valid,
        "quality_ok": quality_ok,
        "quality_review": quality_review,
        "review_ratio": review_ratio,
        "features": _num(dsum.get("features")),
        "feature_groups": feature_groups,
        "feature_version": str(feat_meta.get("feature_version") or ""),
        "families": len(family_counts) if family_counts else None,
        "family_counts": family_counts,
        "dt_counts": dt_counts,
        "mu": {
            "count": _num(mu_stats.get("count"), mu_valid),
            "mean": _num(mu_stats.get("mean")),
            "std": _num(mu_stats.get("std")),
            "min": _num(mu_stats.get("min")),
            "q25": _num(mu_stats.get("25%")),
            "median": _num(mu_stats.get("50%")),
            "q75": _num(mu_stats.get("75%")),
            "max": _num(mu_stats.get("max")),
        },
        "steady_overlap_positive": _num(audit.get("steady_overlap_positive")),
    }

    la = summary.get("label_audit", {}) if isinstance(summary.get("label_audit"), dict) else {}
    label_audit = {
        "v2_unique_rows": _num(la.get("v2_unique_rows")),
        "v2_OK": _num(la.get("v2_OK")),
        "app_valid": _num(la.get("app_valid")),
        "overlap": _num(la.get("overlap")),
        "pearson_r": _num(la.get("pearson_r")),
        "mae": _num(la.get("mae")),
        "median_abs_diff": _num(la.get("median_abs_diff")),
    }

    att_raw = summary.get("attention", {}) if isinstance(summary.get("attention"), dict) else {}
    attention = {
        "n": _num(att_raw.get("n")),
        "iou_mean": _num(att_raw.get("iou_mean")),
        "iou_std": _num(att_raw.get("iou_std")),
        "mass_in_steady": _num(att_raw.get("mass_in_steady_mean")),
        "center_diff": _num(att_raw.get("center_diff_mean")),
        "spearman_act_q25_mu": _num(summary.get("spearman_act_q25_mu")),
    }

    err_q: List[Dict[str, Any]] = []
    for x in summary.get("error_by_quality", []) or []:
        if isinstance(x, dict):
            err_q.append({"quality_label": _num(x.get("quality_label")),
                          "n": _num(x.get("n")), "mae": _num(x.get("MAE")),
                          "rmse": _num(x.get("RMSE")), "r2": _num(x.get("R2"))})
    err_fam: List[Dict[str, Any]] = []
    for x in summary.get("error_by_family", []) or []:
        if isinstance(x, dict):
            err_fam.append({"family": str(x.get("实验族", x.get("family", ""))),
                            "n": _num(x.get("n")), "mae": _num(x.get("MAE")),
                            "rmse": _num(x.get("RMSE")), "r2": _num(x.get("R2")),
                            "bias": _num(x.get("bias"))})

    cov_raw = cal.get("coverage", {}) if isinstance(cal.get("coverage"), dict) else {}
    uncertainty = {
        "n_all": _num(cal.get("n_all")), "n_usable": _num(cal.get("n_usable")),
        "n_review": _num(cal.get("n_review")),
        "rmse_all": _num(cal.get("rmse_all")), "rmse_usable": _num(cal.get("rmse_usable")),
        "rmse_review": _num(cal.get("rmse_review")),
        "coverage_overall": _num(cov_raw.get("overall")),
        "coverage_usable": _num(cov_raw.get("usable")),
        "coverage_review": _num(cov_raw.get("review")),
        "mean_width": _num(cov_raw.get("mean_width")),
        "nominal": _num(cov_raw.get("nominal"), 0.90),
        "deviation_pp": _num(cov_raw.get("deviation_pp")),
        "coverage_conclusion": cal.get("coverage_conclusion") or summary.get("uncertainty_calibration", {}).get("coverage_conclusion"),
        "coverage_rows": summary.get("interval_coverage", []) or [],
        "coverage_measured": cal.get("coverage") is not None and bool(cov_raw),
    }

    view = {
        "available": not missing,
        "missing_files": missing,
        "ppt_pages": PPT_TOTAL_PAGES,
        "data": data,
        "label_audit": label_audit,
        "e1": _e1_section(summary, classic, e1_df),
        "e2": _e2_section(summary),
        "e3": _e3_section(e3_df),
        "e4": _e4_section(summary),
        "e5": _e5_section(summary, e5_df, classic, e5d_df),
        "attention": attention,
        "error_by_quality": err_q,
        "error_by_family": err_fam,
        "uncertainty": uncertainty,
        "demo": demo_raw,
    }
    return view
