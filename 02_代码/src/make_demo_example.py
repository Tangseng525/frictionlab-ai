# -*- coding: utf-8 -*-
"""生成界面/报告/PPT 共用的样例 000 单次读数指标产物。

输出：outputs/metrics/demo_example.json
数值全部由 InferenceEngine 对 data/raw/000.csv 实时推理得到，供报告、PPT 与
一致性校验脚本共同引用，避免多份硬编码的演示数字漂移。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from core.paths import DATA, OUT  # noqa: E402
from core.rules import attention_steady_stats, uncertainty_interval, verdict_of  # noqa: E402
from inference import InferenceEngine  # noqa: E402
from io_utils import read_sensor_csv  # noqa: E402

SAMPLE_ID = "000"
NORMAL_FORCE = 3.85


def build_demo() -> dict:
    eng = InferenceEngine()
    row = eng.ds_df.loc[eng.ds_df["id"] == SAMPLE_ID].iloc[0]
    raw = read_sensor_csv(DATA / "raw" / f"{SAMPLE_ID}.csv")
    baseline = float(row["基线F_N"])
    res = eng.predict(raw, known_id=SAMPLE_ID, known_baseline=baseline, normal_force=NORMAL_FORCE)
    qprob = float(res["quality_prob"])
    verdict, vkey = verdict_of(qprob)
    st = attention_steady_stats(res.get("alpha"), float(res["duration"]))
    ui = uncertainty_interval(res, qprob)
    return {
        "sample_id": SAMPLE_ID,
        "source_name": str(row.get("source_name", "03.csv")),
        "family": str(row.get("实验族", "")),
        "normal_force_N": NORMAL_FORCE,
        "label_mu": float(row["摩擦系数mu"]),
        "label_quality": int(row["quality_label"]),
        "prediction": {
            "mu_ensemble": float(res["pred_ensemble"]),
            "physics_huber": float(res["pred_huber"]),
            "gbr_huber": float(res["pred_gbr"]),
            "random_forest": float(res["pred_rf"]),
            "pgap_net": None if res.get("pred_pgap") is None else float(res["pred_pgap"]),
        },
        "quality": {
            "risk_probability": qprob,
            "risk_rf": float(res["quality_prob_rf"]),
            "risk_pgap": None if res.get("quality_prob_pgap") is None else float(res["quality_prob_pgap"]),
            "verdict": verdict,
            "verdict_key": vkey,
        },
        "uncertainty": {
            "lo": float(ui["lo"]), "hi": float(ui["hi"]), "sigma": float(ui["component_std"]),
        },
        "steady": st,
        "backend": eng.backend_status().get("backend"),
        "feature_version": eng.feature_version,
    }


def main() -> None:
    demo = build_demo()
    out = OUT / "metrics" / "demo_example.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(demo, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[saved]", out)


if __name__ == "__main__":
    main()
