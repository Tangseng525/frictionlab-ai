# -*- coding: utf-8 -*-
"""第二阶段回归：指标字典降级、预处理抽层一致性、特征版本校验。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"


def test_metrics_view_assembles_real_outputs():
    from core.metrics_view import load_metrics_view
    M = load_metrics_view()
    assert M["available"] is True and M["missing_files"] == []
    D = M["data"]
    assert D["raw_files"] == 408 and D["unique_waveforms"] == 229
    assert D["mu_valid"] == 227 and D["quality_ok"] == 162 and D["quality_review"] == 67
    assert D["features"] == 96 and D["families"] == 10
    assert M["label_audit"]["overlap"] == 166
    assert abs(M["attention"]["spearman_act_q25_mu"] - 0.755) < 1e-3
    assert abs(M["e1"]["best_mae"] - 0.0291) < 5e-4
    assert M["e5"]["best_f1"]["model"] == "LogisticRegression"
    assert M["e5"]["best_auc"]["model"] == "RandomForest"
    assert abs(M["e5"]["best_auc"]["value"] - 0.749) < 1e-3
    assert M["ppt_pages"] == 16


def test_metrics_view_missing_files_degrade(tmp_path):
    from core.metrics_view import fmt, load_metrics_view
    M = load_metrics_view(tmp_path)
    assert M["available"] is False and len(M["missing_files"]) >= 5
    assert M["data"]["raw_files"] is None and M["data"]["quality_ok"] is None
    assert M["e1"]["best_mae"] is None and M["e5"]["best_f1"]["model"] is None
    assert M["e2"]["rows"] == [] and M["e3"]["rows"] == [] and M["e4"]["rows"] == []
    assert fmt(None, 4) == "—"
    assert fmt(float("nan"), 3) == "—"


def test_preprocess_moved_matches_saved_artifacts():
    from core.preprocess import (QUALITY_CV_THR, QUALITY_N_STEADY_THR, QUALITY_SPIKE_THR,
                                 process_one)
    from io_utils import read_sensor_csv
    assert (QUALITY_CV_THR, QUALITY_SPIKE_THR, QUALITY_N_STEADY_THR) == (0.30, 0.03, 5)
    ds = pd.read_csv(DATA / "dataset.csv", encoding="utf-8-sig", dtype={"id": str})
    row = ds.iloc[0]
    raw = read_sensor_csv(DATA / "raw" / f"{row['id']}.csv")
    win, chm, val, steady, feats, scal = process_one(raw, row)
    assert scal["baseline_N"] == pytest.approx(float(row["baseline_N"]), rel=0, abs=1e-12)
    assert chm.shape == (8,) and val.shape == (192,) and steady.shape == (192,)
    w = np.load(DATA / "windows.npz", allow_pickle=True)
    for k in ("force", "ax", "ay", "az", "gx", "gy", "gz", "temp"):
        assert np.array_equal(win[k], w[k][0]), k
    feat_df = pd.read_csv(DATA / "features.csv", encoding="utf-8-sig", dtype={"id": str})
    saved = feat_df.iloc[0].drop(labels=["id"]).to_numpy(dtype=float)
    got = np.array([feats[c] for c in feat_df.columns if c != "id"], dtype=float)
    assert np.allclose(saved, got, rtol=1e-12, atol=1e-12)


def test_feature_meta_and_inference_validation(engine):
    from features import FEATURE_VERSION
    meta = json.loads((DATA / "feature_meta.json").read_text(encoding="utf-8"))
    assert meta["feature_version"] == FEATURE_VERSION
    assert meta["columns"] == engine.feature_cols
    assert meta["n_features"] == len(engine.feature_cols) == 96
    assert engine.feature_meta.get("columns") == engine.feature_cols
    with pytest.raises(ValueError):
        engine._validate_model_schema("bad_cols", {"features": ["__not_a_feature__"]})
    with pytest.raises(ValueError):
        engine._validate_model_schema("bad_ver", {"features": engine.feature_cols[:2],
                                                  "feature_version": "outdated-v0"})
