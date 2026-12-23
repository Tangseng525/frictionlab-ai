# -*- coding: utf-8 -*-
"""第一阶段存量改造回归：批量失败隔离、导出 N 一致性、质量阈值单一来源。"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


@pytest.fixture(scope="module")
def qapp():
    from PyQt5.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    yield app


def _expected_verdict_text(qprob: float) -> str:
    from core.rules import RISK_HIGH, RISK_LOW
    return "质量可用" if qprob < RISK_LOW else ("建议复核" if qprob < RISK_HIGH else "高风险")


def test_ensemble_weights_artifact_is_plain_json():
    from core.paths import MODELS
    from core.rules import load_ensemble_weights
    data = json.loads((MODELS / "ensemble_weights.json").read_text(encoding="utf-8"))
    assert data == {"weights": {"physics_huber": 0.6, "gbr_huber": 0.4}}
    assert load_ensemble_weights() == {"physics_huber": 0.6, "gbr_huber": 0.4}


def test_wavechart_without_alpha_hides_steady_band(qapp):
    from desktop_theme import WaveChart
    w = WaveChart()
    w.resize(320, 140)
    w.set_data(np.linspace(0, 1, 32), None, 5.0, animate=False)
    assert w.has_alpha is False and w.band is None
    pm = w.grab()
    assert not pm.isNull()
    w.close()


def test_no_quality_threshold_literals_outside_rules():
    """质量阈值只能来自 core/rules.py，禁止在其他模块写死 0.35 / 0.65 比较。"""
    rules = (SRC / "core" / "rules.py").resolve()
    pat_fwd = re.compile(r"(?:qprob|qp|quality_prob|\bq\b)\s*(?:<=?|>=?|==|!=)\s*0?\.(?:35|65)\b")
    pat_rev = re.compile(r"0?\.(?:35|65)\b\s*(?:<=?|>=?|==|!=)\s*(?:qprob|qp|quality_prob|\bq\b)")
    pat_pct = re.compile(r"(?<![\d.])(?:35|65)%(?!\d)")
    hits = []
    for p in sorted(SRC.rglob("*.py")):
        if p.resolve() == rules:
            continue
        for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if pat_fwd.search(line) or pat_rev.search(line) or pat_pct.search(line):
                hits.append(f"{p.relative_to(ROOT)}:{lineno}: {line.strip()}")
    assert not hits, "质量阈值应引用 core.rules 中的 RISK_LOW / RISK_HIGH / verdict_of：\n" + "\n".join(hits)


def test_batch_worker_isolates_bad_csv(qapp, engine, tmp_path):
    """批量中一个坏 CSV + 一个正常 CSV：坏项单独记录错误，正常项继续完成。"""
    from desktop_app import BatchWorker
    from core.paths import DATA

    bad = tmp_path / "bad.csv"
    bad.write_text("这不是力传感器 CSV\n只有一行\n", encoding="utf-8")
    good = tmp_path / "good.csv"
    good.write_bytes((DATA / "raw" / "000.csv").read_bytes())
    items = [
        {"kind": "file", "path": str(bad), "name": "bad.csv"},
        {"kind": "file", "path": str(good), "name": "good.csv"},
    ]
    w = BatchWorker(engine, items, 3.85)
    got = {}
    w.done.connect(lambda out: got.setdefault("out", out))
    w.run()
    out = got.get("out", [])
    assert len(out) == 2
    assert out[0]["source"] == "bad.csv" and out[0]["err"] and out[0].get("res") is None
    assert out[1]["source"] == "good.csv" and out[1]["err"] is None and out[1]["res"] is not None
    assert out[1]["verdict"] == _expected_verdict_text(float(out[1]["q"]))


def test_batch_worker_isolates_predict_exception(qapp, engine):
    """单个样本推理抛异常时也要继续跑完后续样本。"""
    from desktop_app import BatchWorker

    class FlakyEngine:
        def __init__(self, eng):
            self._eng = eng
            self.ds_df = eng.ds_df
            self.calls = 0

        def predict(self, *args, **kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("模拟单文件推理异常")
            return self._eng.predict(*args, **kwargs)

    w = BatchWorker(FlakyEngine(engine), [{"kind": "builtin", "id": "000"}, {"kind": "builtin", "id": "000"}], 3.85)
    got = {}
    w.done.connect(lambda out: got.setdefault("out", out))
    w.run()
    out = got.get("out", [])
    assert len(out) == 2
    assert out[0]["err"] and "模拟单文件推理异常" in out[0]["err"] and out[0].get("res") is None
    assert out[1]["err"] is None and out[1]["res"] is not None


def test_snapshot_uses_prediction_normal_force(qapp, engine):
    """导出 JSON 的 normal_force_N 必须保存预测当次 N，而不是当前 spin 值。"""
    from desktop_app import PredictPage
    from core.paths import DATA
    from core.rules import motion_summary
    from io_utils import read_sensor_csv

    class Toast:
        def show_msg(self, *args, **kwargs):
            pass

    class FakeWin:
        def __init__(self):
            self.engine = engine
            self.ds = engine.ds_df
            self.toast = Toast()

        def set_status(self, *args, **kwargs):
            pass

        def import_csv(self):
            pass

        def export_motion_csv(self):
            pass

    page = PredictPage(FakeWin())
    page.motion3d.set_data = lambda *args, **kwargs: None

    rid = "000"
    row = engine.ds_df.loc[engine.ds_df["id"] == rid].iloc[0]
    raw = read_sensor_csv(DATA / "raw" / f"{rid}.csv")
    pred_N = 3.85
    res = engine.predict(raw, known_id=rid, known_baseline=float(row["基线F_N"]), normal_force=pred_N)
    minfo = motion_summary(raw, res["baseline"], pred_N)
    truth = {"mu": float(row["摩擦系数mu"]), "q": int(row["quality_label"]),
             "name": str(row["source_name"]), "family": str(row["实验族"]), "id": rid}
    page.spin.setValue(4.5)  # 模拟预测后用户改动正压力
    page.apply_result(res, raw, minfo, pred_N, truth=truth, source_label="样例 000", sample_id=rid)
    snap = page.snapshot_payload()
    assert snap is not None
    assert snap["normal_force_N"] == pytest.approx(pred_N)
    assert snap["label"]["mu"] == pytest.approx(truth["mu"])
    assert "motion" not in snap["motion_summary"] and "_motion" not in snap["motion_summary"]
    assert "grid_n_points" in snap["motion_summary"] and "raw_dt" in snap["motion_summary"]
    page.close()


def test_invalid_mu_sample_display(qapp, engine):
    """样例 009 / 217 的 μ 为 NaN：下拉项与结果区不得出现 μ nan / 误差 +nan。"""
    from desktop_app import PredictPage
    from core.paths import DATA
    from core.rules import motion_summary
    from io_utils import read_sensor_csv

    class Toast:
        def show_msg(self, *args, **kwargs):
            pass

    class FakeWin:
        def __init__(self):
            self.engine = engine
            self.ds = engine.ds_df
            self.toast = Toast()

        def set_status(self, *args, **kwargs):
            pass

        def import_csv(self):
            pass

        def export_motion_csv(self):
            pass

    page = PredictPage(FakeWin())
    page.motion3d.set_data = lambda *args, **kwargs: None
    idx = page.combo.findData("009")
    assert idx >= 0
    text = page.combo.itemText(idx)
    assert "μ 无效 · 需复核" in text and "nan" not in text.lower()

    rid = "009"
    row = engine.ds_df.loc[engine.ds_df["id"] == rid].iloc[0]
    raw = read_sensor_csv(DATA / "raw" / f"{rid}.csv")
    res = engine.predict(raw, known_id=rid, known_baseline=float(row["基线F_N"]), normal_force=3.85)
    minfo = motion_summary(raw, res["baseline"], 3.85)
    page.spin.setValue(3.85)
    page.apply_result(res, raw, minfo, 3.85, truth=None, source_label="样例 009", sample_id=rid,
                      truth_reason="v5 标签 μ 无效（非数值），不计算误差")
    assert "nan" not in page.sub_line.text().lower()
    assert "nan" not in page.meta_line.text().lower()
    assert page.current_label is None
    snap = page.snapshot_payload()
    assert snap is not None and snap["label"] is None and np.isfinite(snap["prediction"]["mu_ensemble"])

    # 无 PGAP 后端时质量头不得显示误导性的 0.0%
    res_no_pgap = dict(res)
    res_no_pgap["quality_prob_pgap"] = float("nan")
    res_no_pgap["alpha"] = None
    page.apply_result(res_no_pgap, raw, minfo, 3.85, truth=None, source_label="样例 009", sample_id=rid,
                      truth_reason="v5 标签 μ 无效（非数值），不计算误差")
    assert page.q_bars.items[1][2] == "—"
    page.close()
