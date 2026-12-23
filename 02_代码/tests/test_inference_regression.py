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
    # 第三阶段按 3 种子重训深度模型并同步导出 ONNX 后，PGAP 相关期望值已更新（经典模型数值不变）
    "000": {"ens": 0.064714, "huber": 0.066512, "gbr": 0.062018, "rf": 0.066290, "pgap": 0.037475,
            "q": 0.283010, "q_rf": 0.200592, "q_pgap": 0.365428},
    "020": {"ens": 0.083392, "huber": 0.078832, "gbr": 0.090232, "rf": 0.094074, "pgap": 0.094364,
            "q": 0.362073, "q_rf": 0.181912, "q_pgap": 0.542235},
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
        assert abs(res["quality_prob_rf"] - exp["q_rf"]) < 5e-4
        assert abs(res["quality_prob_pgap"] - exp["q_pgap"]) < 5e-4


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
    """构造 PyTorch 与强制 ONNX 两套后端，逐样例比较 pred_pgap / quality_prob_pgap / alpha。"""
    import inference as inf
    if not inf._HAS_TORCH:
        pytest.skip("PyTorch 未安装，无法构造 torch 后端对照")
    if engine.pgap_backend == "torch":
        eng_torch = engine
    else:
        eng_torch = inf.InferenceEngine()
    if eng_torch.pgap_backend != "torch":
        pytest.skip("PyTorch 模型检查点不可用，无法构造 torch 后端")
    monkeypatch.setattr(inf, "_HAS_TORCH", False)
    eng_onnx = inf.InferenceEngine()
    assert eng_onnx.pgap_backend in ("onnx", "none")
    if eng_onnx.pgap_backend == "none":
        pytest.skip("onnxruntime / onnx 模型不可用")
    for rid, exp in EXPECTED.items():
        rt = _predict_known(eng_torch, rid)
        ro = _predict_known(eng_onnx, rid)
        assert abs(rt["pred_pgap"] - exp["pgap"]) < 1e-4
        assert abs(ro["pred_pgap"] - rt["pred_pgap"]) < 1e-4, rid
        assert abs(ro["quality_prob_pgap"] - rt["quality_prob_pgap"]) < 1e-4, rid
        assert np.allclose(ro["alpha"], rt["alpha"], atol=1e-4), rid
        assert np.all(np.isfinite(ro["alpha"])) and abs(float(ro["alpha"].sum()) - 1.0) < 1e-4
