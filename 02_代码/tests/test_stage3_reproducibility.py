# -*- coding: utf-8 -*-
"""第三阶段回归：E3 生成脚本、真实 OOF、区间校准、特征性能等价、多种子与 FFT v2 对比。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DATA = ROOT / "data"
OUT = ROOT / "outputs"
MET = OUT / "metrics"
PRED = OUT / "predictions"

# 性能优化前记录的固化输入哈希：优化不得改变 features.csv 与 windows.npz
FEATURES_SHA256 = "ed2cdc406359741bbaaac0e50933857a150b16db0c41c9229a8a7ca1455d7a46"
WINDOWS_SHA256 = "574085e268d62a089d2effea5e4fb053f5a77f17c1b14da43a0f8ff003454bd7"
SEEDS = [42, 2025, 2026]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_e3_attention_ablation_matches_report_and_records_meta():
    e3 = pd.read_csv(MET / "e3_attention_ablation.csv", encoding="utf-8-sig")
    assert {"attention", "MAE", "RMSE", "R2", "corr"} <= set(e3.columns)
    assert {"seed", "n"} <= set(e3.columns)
    assert len(e3) == 3 and set(e3["n"]) == {227} and set(e3["seed"]) == {42}
    rows = e3.set_index("attention")
    exp = {
        # 均匀注意力与 Oracle 与原报告表格逐位一致；PGAP 行因第三阶段重训 seed=42 深度模型而更新
        # （旧报告值 0.0352946 / 0.306624 可由重训前 attention_pgap.npz 精确复现，差异原因见 docs/EVALUATION.md）
        "均匀注意力(整段平均)": (0.05090497573288778, 0.0701128376375028, 0.020312181452824096, 0.5861400872878899),
        "Oracle稳态窗(v5)": (0.010440046678825143, 0.039677634969316075, 0.686249682133558, 0.879458452077226),
        "PGAP-Net学习注意力": (0.03273345022759596, 0.053482124007387874, 0.4299539869668274, 0.7023740151044321),
    }
    for name, vals in exp.items():
        assert name in rows.index
        got = tuple(float(rows.loc[name, k]) for k in ("MAE", "RMSE", "R2", "corr"))
        assert np.allclose(got, vals, atol=1e-9, rtol=0), (name, got, vals)


def test_real_oof_regression_row_count_and_single_validation_fold():
    ds = pd.read_csv(DATA / "dataset.csv", encoding="utf-8-sig", dtype={"id": str})
    y = pd.to_numeric(ds["摩擦系数mu"], errors="coerce")
    valid_ids = set(ds.loc[y.notna(), "id"])
    assert len(valid_ids) == 227
    files = []
    for seed in SEEDS:
        files += [PRED / f"oof_e1_classic_seed{seed}.csv", PRED / f"oof_e1_deep_seed{seed}.csv",
                  PRED / f"oof_e1_pgap_seed{seed}.csv"]
    for f in files:
        assert f.exists(), f"missing {f.name}"
        d = pd.read_csv(f, encoding="utf-8-sig", dtype={"id": str})
        assert len(d) == len(valid_ids), f"{f.name} 行数 {len(d)} != 有效样本数 {len(valid_ids)}"
        assert set(d["id"]) == valid_ids and d["id"].is_unique, f.name
        assert "fold" in d.columns and d["fold"].between(0, 4).all(), f.name
        assert int(d["fold"].nunique()) == 5 and (d["fold"].value_counts() > 0).all(), f.name
        pred_cols = [c for c in d.columns if c.startswith(("pred", "prob"))]
        assert pred_cols, f.name
        vals = d[pred_cols].to_numpy(dtype=float)
        if "prob" in pred_cols[0]:
            assert np.isfinite(vals).all() and (vals >= 0).all() and (vals <= 1).all(), f.name
        else:
            assert np.isfinite(vals).all(), f.name


def test_real_oof_quality_row_count_and_single_validation_fold():
    ds = pd.read_csv(DATA / "dataset.csv", encoding="utf-8-sig", dtype={"id": str})
    all_ids = set(ds["id"].astype(str))
    assert len(all_ids) == 229
    for seed in SEEDS:
        for fname in (f"oof_e5_quality_seed{seed}.csv", f"oof_e5_qualitycnn_seed{seed}.csv"):
            f = PRED / fname
            assert f.exists(), f"missing {fname}"
            d = pd.read_csv(f, encoding="utf-8-sig", dtype={"id": str})
            assert len(d) == len(all_ids), f"{fname} 行数 {len(d)} != 样本数 {len(all_ids)}"
            assert set(d["id"]) == all_ids and d["id"].is_unique, fname
            assert d["fold"].between(0, 4).all() and d["fold"].nunique() == 5, fname
            prob_cols = [c for c in d.columns if "prob" in c]
            assert prob_cols, fname
            vals = d[prob_cols].to_numpy(dtype=float)
            assert np.isfinite(vals).all() and (vals >= 0).all() and (vals <= 1).all(), fname


def test_metric_by_seed_rename_and_compat_alias():
    for stem in ("e1_regression", "e5_quality", "e1_pgap"):
        new = MET / f"{stem}_by_seed.csv"
        old = MET / f"{stem}_oof.csv"
        assert new.exists() and old.exists(), stem
        d_new = pd.read_csv(new, encoding="utf-8-sig")
        d_old = pd.read_csv(old, encoding="utf-8-sig")
        assert "seed" in d_new.columns and d_new.equals(d_old), stem


def test_uncertainty_calibration_json_and_rules_priority(tmp_path, monkeypatch):
    from core import rules
    cal_p = MET / "uncertainty_calibration.json"
    assert cal_p.exists()
    cal = json.loads(cal_p.read_text(encoding="utf-8"))
    assert cal["n_all"] == 227 and cal["n_usable"] == 162 and cal["n_review"] == 65
    assert cal["rmse_all"] == rules.OOF_RMSE_ALL
    assert cal["rmse_usable"] == rules.OOF_RMSE_USABLE
    assert cal["rmse_review"] == rules.OOF_RMSE_REVIEW
    assert "residual_quantiles" in cal and "abs_residual_quantiles" in cal
    for g in ("all", "usable", "review"):
        assert cal["n_" + g] > 0 and "q50" in cal["residual_quantiles"][g]

    # 优先读取 JSON：自定义校准值应改变 sigma；缺失路径回退常量
    res = {"pred_ensemble": 0.09, "pred_huber": 0.09, "pred_gbr": 0.09, "pred_rf": 0.09, "quality_prob": 0.2}
    ci_default = rules.uncertainty_interval(res)
    assert "覆盖率实测" in ci_default["note"]
    assert ci_default["coverage_measured"] is not None
    custom = tmp_path / "cal.json"
    custom.write_text(json.dumps({"rmse_all": 0.1, "rmse_usable": 0.08, "rmse_review": 0.12,
                                  "n_all": 10, "n_usable": 6, "n_review": 4}), encoding="utf-8")
    ci_custom = rules.uncertainty_interval(res, calibration_path=custom)
    assert ci_custom["rmse_used"] == pytest.approx(0.08)
    assert ci_custom["sigma"] > ci_default["sigma"]
    ci_fallback = rules.uncertainty_interval(res, calibration_path=tmp_path / "missing.json")
    assert ci_fallback["rmse_used"] == pytest.approx(rules.OOF_RMSE_USABLE)


def test_e6_interval_coverage_and_width_reported():
    cov = pd.read_csv(MET / "e6_interval_coverage.csv", encoding="utf-8-sig")
    assert {"group", "n", "nominal_coverage", "empirical_coverage", "mean_width", "median_width"} <= set(cov.columns)
    ov = cov[cov["group"] == "overall"].iloc[0]
    assert int(ov["n"]) == 227 and ov["nominal_coverage"] == 0.90
    assert 0.0 <= float(ov["empirical_coverage"]) <= 1.0
    assert float(ov["mean_width"]) > 0 and float(ov["median_width"]) > 0
    cal = json.loads((MET / "uncertainty_calibration.json").read_text(encoding="utf-8"))
    assert cal["coverage"]["overall"] == pytest.approx(float(ov["empirical_coverage"]))
    assert "覆盖率实测" in cal["coverage_conclusion"] or "覆盖率" in cal["coverage_conclusion"]

    from core.metrics_view import load_metrics_view
    view = load_metrics_view(OUT)
    assert view["uncertainty"]["coverage_measured"] is True
    assert view["uncertainty"]["coverage_overall"] == pytest.approx(float(ov["empirical_coverage"]))
    assert view["uncertainty"]["mean_width"] == pytest.approx(float(ov["mean_width"]))


def test_features_optimized_equivalent_and_saved_artifacts_unchanged():
    assert _sha256(DATA / "features.csv") == FEATURES_SHA256
    assert _sha256(DATA / "windows.npz") == WINDOWS_SHA256
    from core.preprocess import process_one
    from io_utils import read_sensor_csv
    ds = pd.read_csv(DATA / "dataset.csv", encoding="utf-8-sig", dtype={"id": str})
    feat = pd.read_csv(DATA / "features.csv", encoding="utf-8-sig", dtype={"id": str})
    w = np.load(DATA / "windows.npz", allow_pickle=True)
    cols = [c for c in feat.columns if c != "id"]
    max_diff = 0.0
    for i, row in ds.iterrows():
        raw = read_sensor_csv(DATA / "raw" / f"{row['id']}.csv")
        win, _, _, _, feats, _ = process_one(raw, row)
        got = np.array([feats[c] for c in cols], dtype=float)
        ref = feat.iloc[i][cols].to_numpy(dtype=float)
        max_diff = max(max_diff, float(np.max(np.abs(got - ref))))
        for k in ("force", "ax", "ay", "az", "gx", "gy", "gz", "temp"):
            assert np.array_equal(win[k], w[k][i]), f"{row['id']} {k}"
    assert max_diff < 1e-9, f"特征逐列最大差异 {max_diff} 超过 1e-9"


def test_mass_metadata_preferred_with_fallback():
    from core.preprocess import process_one
    from features import DEFAULT_MASS_KG, _safe
    from io_utils import read_sensor_csv
    ds = pd.read_csv(DATA / "dataset.csv", encoding="utf-8-sig", dtype={"id": str})
    row = ds.iloc[0]
    raw = read_sensor_csv(DATA / "raw" / f"{row['id']}.csv")
    _, _, _, _, feats, _ = process_one(raw, row)
    assert feats["inertia_force_est"] / max(feats["acc_rms_max"], 1e-12) == pytest.approx(DEFAULT_MASS_KG)
    row2 = row.copy()
    row2["质量kg"] = 1.25
    _, _, _, _, feats2, _ = process_one(raw, row2)
    assert feats2["inertia_force_est"] / max(feats2["acc_rms_max"], 1e-12) == pytest.approx(1.25)
    assert _safe(np.nan, 3.0) == 3.0


def test_deep_multiseed_summaries_and_pgap_protocol():
    e1_bs = pd.read_csv(MET / "e1_deep_by_seed.csv", encoding="utf-8-sig")
    for model in ("1D-CNN", "BiGRU", "CNN-BiGRU", "PGAP-Net"):
        sub = e1_bs[e1_bs["model"] == model]
        assert sorted(sub["seed"].unique().tolist()) == SEEDS, model
    assert pd.read_csv(MET / "e1_deep_folds.csv", encoding="utf-8-sig")["seed"].nunique() == 3
    summ = pd.read_csv(MET / "e1_deep_summary.csv", encoding="utf-8-sig")
    for model in ("1D-CNN", "BiGRU", "CNN-BiGRU", "PGAP-Net"):
        sub = e1_bs[e1_bs["model"] == model]
        row = summ[summ["model"] == model].iloc[0]
        assert row["MAE_mean"] == pytest.approx(sub["MAE"].mean())
        assert row["MAE_std"] == pytest.approx(sub["MAE"].std(ddof=1))
        assert row["R2_std"] == pytest.approx(sub["R2"].std(ddof=1))
    e5d = pd.read_csv(MET / "e5_deep_quality.csv", encoding="utf-8-sig")
    pooled = e5d[e5d["fold"] == -1]
    assert sorted(pooled["seed"].unique().tolist()) == SEEDS
    e5s = pd.read_csv(MET / "e5_deep_quality_summary.csv", encoding="utf-8-sig")
    assert e5s["ROC_AUC_std"].notna().all()
    ck = json.loads((OUT / "models" / "pgap_checkpoints.json").read_text(encoding="utf-8"))
    assert ck["training_protocol"] == "inner_early_stopping" and len(ck["checkpoints"]) == 5


def test_fft_v2_comparison_and_main_features_kept():
    comp = pd.read_csv(MET / "e7_fft_v2_comparison.csv", encoding="utf-8-sig")
    assert {"task", "model", "feature_set", "feature_version", "n_seeds", "n_samples"} <= set(comp.columns)
    assert set(comp["feature_set"]) == {"v1_main", "v2_fft_norm"}
    piv = comp.pivot_table(index=["task", "model"], columns="feature_set", values="MAE_mean", aggfunc="first")
    assert piv["v1_main"].notna().all() and piv["v2_fft_norm"].notna().all()
    assert set(comp["n_seeds"]) == {3}
    dec = json.loads((MET / "e7_fft_v2_decision.json").read_text(encoding="utf-8"))
    assert isinstance(dec["recommend_switch"], bool) and dec["decision"]
    # 主特征集未被替换
    from features import FEATURE_VERSION
    meta = json.loads((DATA / "feature_meta.json").read_text(encoding="utf-8"))
    assert FEATURE_VERSION == "f96-v5.1" and meta["feature_version"] == FEATURE_VERSION
    assert _sha256(DATA / "features.csv") == FEATURES_SHA256
    v2_meta = json.loads((OUT / "experiments" / "feature_meta_v2.json").read_text(encoding="utf-8"))
    assert v2_meta["base_feature_version"] == FEATURE_VERSION
    assert v2_meta["columns"] == meta["columns"]
