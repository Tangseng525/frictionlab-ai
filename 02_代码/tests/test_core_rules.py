# -*- coding: utf-8 -*-
"""core.rules 业务规则单元测试：质量阈值、不确定性、OOD 与自动诊断。"""
from __future__ import annotations

import numpy as np
import pytest

from core.paths import DATA
from core.rules import (RISK_HIGH, RISK_LOW, build_diagnostics, motion_summary, ood_check,
                        uncertainty_interval, verdict_of)
from io_utils import read_sensor_csv


def test_verdict_threshold_boundaries_single_source():
    assert RISK_LOW == 0.35 and RISK_HIGH == 0.65
    assert verdict_of(0.0) == ("质量可用", "ok")
    assert verdict_of(0.3499) == ("质量可用", "ok")
    assert verdict_of(0.35) == ("建议复核", "warn")
    assert verdict_of(0.6499) == ("建议复核", "warn")
    assert verdict_of(0.65) == ("高风险", "danger")
    assert verdict_of(1.0) == ("高风险", "danger")


def test_uncertainty_interval_sane():
    res = {"pred_ensemble": 0.09, "pred_huber": 0.085, "pred_gbr": 0.095, "pred_rf": 0.10, "quality_prob": 0.2}
    ci = uncertainty_interval(res)
    assert ci["level"] == 0.90
    assert 0.0 <= ci["lo"] <= ci["mu"] <= ci["hi"]
    assert ci["sigma"] > 0.03  # 由分组 OOF 残差主导
    assert "共形" in ci["note"] and "覆盖率" in ci["note"]
    assert ci.get("half_width", 0.0) > 0.0
    assert ci.get("empirical_coverage", 0.0) >= 0.85
    assert "Conformal" in ci.get("method", "")
    ci_lowq = uncertainty_interval(res, qprob=0.05)
    ci_highq = uncertainty_interval(res, qprob=0.95)
    assert ci_highq["sigma"] >= ci_lowq["sigma"]


def test_ensemble_weights_json_valid():
    import json
    from core.paths import MODELS
    wpath = MODELS / "ensemble_weights.json"
    assert wpath.exists()
    data = json.loads(wpath.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    weights = data.get("weights", data)
    assert isinstance(weights, dict) and len(weights) >= 2
    assert abs(sum(float(v) for v in weights.values()) - 1.0) < 1e-6


def test_ood_check_known_vs_upload():
    res = {"features": {"meta_dt": 0.1, "f_act_q25": 0.1}}
    r_in = ood_check(res, known_id="000", baseline_estimated=False)
    assert r_in["level"] == "in" and r_in["label"] == "分布内"
    r_up = ood_check({"features": {"meta_dt": 0.1, "f_act_q25": 999.0}}, known_id=None, baseline_estimated=True)
    assert r_up["level"] == "out" and any("上传文件" in f for f in r_up["flags"])
    # 特征越界比例 > 10% 时触发提示
    import pandas as pd
    lo = pd.Series({"a": 0.0, "b": 0.0, "c": 0.0, "d": 0.0})
    hi = pd.Series({"a": 1.0, "b": 1.0, "c": 1.0, "d": 1.0})
    r_out = ood_check({"features": {"a": 5.0, "b": 5.0, "c": 0.5, "d": 0.5}}, known_id="000",
                      feature_bounds=(lo, hi), baseline_estimated=False)
    assert r_out["level"] == "out" and "特征超出训练分布" in r_out["text"]


def test_diagnostics_clean_sample():
    raw = {"T": np.array([20.0, 20.1, 20.2])}
    res = {"dt": 0.1, "duration": 12.0,
           "features": {"meta_dt": 0.1, "f_spike_ratio": 0.0, "f_plateau_cv": 0.10, "f_act_frac": 0.30},
           "pred_huber": 0.10, "pred_gbr": 0.10, "pred_rf": 0.10,
           "force_phys": np.concatenate([np.zeros(20), np.ones(40), np.zeros(20)])}
    items = build_diagnostics(res, raw, 0.10)
    assert len(items) >= 1
    assert items[0]["sev"] == "ok" and "未发现明显质量风险" in items[0]["title"]


def test_diagnostics_flags_bad_signal():
    raw = {"T": None}
    res = {"dt": 0.5, "duration": 2.0, "features": {"meta_dt": 0.5, "f_act_frac": 0.9, "f_spike_ratio": 0.2,
                                                     "f_plateau_cv": 0.5, "f_act_q25": 0.2},
           "pred_huber": 0.10, "pred_gbr": 0.05, "pred_rf": 0.07,
           "force_phys": np.concatenate([np.ones(12), np.zeros(24), np.ones(12), np.zeros(80)])}
    items = build_diagnostics(res, raw, 0.8)
    titles = {it["title"] for it in items}
    assert {"采样间隔偏大", "尖峰比例偏高", "稳态平台波动较大", "静息段不足", "记录时长偏短", "温度通道缺失",
            "分量模型存在分歧", "质量风险较高", "检测到多段牵引事件"} <= titles


def test_motion_summary_from_csv():
    raw = read_sensor_csv(DATA / "raw" / "020.csv")
    ms = motion_summary(raw, 0.0)
    assert ms["n_points"] == 128 and ms["dt"] > 0 and ms["duration"] > 5
    assert 0 < ms["peak_force"] < 1.0
    assert len(ms["motion"]) == 128
    assert {"时间_s", "原始力_N", "物理归一化力_f", "名义推进_0到1"} <= set(ms["motion"].columns)
