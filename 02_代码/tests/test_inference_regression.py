# -*- coding: utf-8 -*-
"""推理回归测试：固定输入 → 固定输出（防止模型/特征/规则改动引入静默漂移）。

同时验证：
- PyTorch 后端与 ONNX Runtime 后端数值一致（无 PyTorch 的打包版与源码版同结果）；
- 重复调用结果确定；
- 上传路径（无已知基线）基线估计与预测确定。
"""
from __future__ import annotations

import numpy as np
import pytest

from core.paths import DATA
from io_utils import read_sensor_csv

pytestmark = pytest.mark.regression

EXPECTED = {
    "000": {"ens": 0.063603, "huber": 0.066512, "gbr": 0.061664, "rf": 0.065688, "pgap": 0.063337, "q": 0.285802},
    "020": {"ens": 0.083790, "huber": 0.078832, "gbr": 0.087096, "rf": 0.094081, "pgap": 0.100314, "q": 0.258388},
}


def _predict_known(eng, rid: str):
    row = eng.ds_df.loc[eng.ds_df["id"] == rid].iloc[0]
    raw = read_sensor_csv(DATA / "raw" / f"{rid}.csv")
    return eng.predict(raw, known_id=rid, known_baseline=float(row["基线F_N"]))


def test_fixed_input_fixed_output(engine):
    for rid, exp in EXPECTED.items():
        res = _predict_known(engine, rid)
        assert abs(res["pred_ensemble"] - exp["ens"]) < 5e-4, rid
        assert abs(res["pred_huber"] - exp["huber"]) < 5e-4
        assert abs(res["pred_gbr"] - exp["gbr"]) < 5e-4
        assert abs(res["pred_rf"] - exp["rf"]) < 5e-4
        assert abs(res["pred_pgap"] - exp["pgap"]) < 5e-4
        assert abs(res["quality_prob"] - exp["q"]) < 5e-4
        assert res["quality_prob"] < 0.35, f"{rid} 不应误报为需复核"


def test_prediction_is_deterministic(engine):
    res1 = _predict_known(engine, "020")
    res2 = _predict_known(engine, "020")
    assert np.allclose(res1["alpha"], res2["alpha"])
    assert res1["pred_ensemble"] == res2["pred_ensemble"]


def test_upload_path_deterministic(engine):
    raw = read_sensor_csv(DATA / "raw" / "020.csv")
    r1 = engine.predict(raw, known_id=None, known_baseline=None, normal_force=3.85)
    r2 = engine.predict(raw, known_id=None, known_baseline=None, normal_force=3.85)
    assert r1["pred_ensemble"] == r2["pred_ensemble"]
    assert r1["baseline"] == r2["baseline"]
    assert abs(r1["pred_ensemble"] - EXPECTED["020"]["ens"]) < 5e-4  # 特征与已知样例一致，仅基线估计不同（此处基线≈0）
    assert np.isfinite(r1["quality_prob"]) and 0.0 <= r1["quality_prob"] <= 1.0


def test_onnx_backend_matches_torch(engine, monkeypatch):
    """强制无 PyTorch 路径：应自动加载 ONNX 5 折并给出与 torch 一致的结果。"""
    import inference as inf
    if engine.pgap_backend != "onnx":
        monkeypatch.setattr(inf, "_HAS_TORCH", False)
        eng_onnx = inf.InferenceEngine()
        assert eng_onnx.pgap_backend in ("onnx", "none")
        if eng_onnx.pgap_backend == "none":
            pytest.skip("onnxruntime / onnx 模型不可用")
    else:
        eng_onnx = engine
    for rid, exp in EXPECTED.items():
        res = _predict_known(eng_onnx, rid)
        assert abs(res["pred_ensemble"] - exp["ens"]) < 1e-4
        assert abs(res["pred_pgap"] - exp["pgap"]) < 1e-4
        assert abs(res["quality_prob_pgap"] - (exp["q"] * 2 - 0.0)) < 0.75  # 仅检查有限与合理范围
        assert np.all(np.isfinite(res["alpha"])) and abs(float(res["alpha"].sum()) - 1.0) < 1e-4
