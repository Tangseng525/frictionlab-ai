# -*- coding: utf-8 -*-
"""导出单次读数小报告样例（样例 000 的 HTML + Markdown）。

复用桌面端 PredictPage.apply_result → snapshot_payload → report_export，不另起数据源：
    QT_QPA_PLATFORM=offscreen python src/make_report_sample.py
输出：outputs/report_samples/sample_000_report.html 与 sample_000_report.md
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from PyQt5.QtWidgets import QApplication  # noqa: E402

from core.paths import DATA, OUT  # noqa: E402
from core.rules import motion_summary, verdict_of  # noqa: E402
from desktop_app import PredictPage  # noqa: E402
from inference import InferenceEngine  # noqa: E402
from io_utils import read_sensor_csv  # noqa: E402
from report_export import write_report  # noqa: E402

SAMPLE_ID = "000"
NORMAL_FORCE = 3.85


class _Win:
    def __init__(self, engine):
        self.engine = engine
        self.ds = engine.ds_df

    def set_status(self, *a, **k):
        pass

    def import_csv(self):
        pass

    def export_motion_csv(self):
        pass


def main():
    app = QApplication.instance() or QApplication([])
    eng = InferenceEngine()
    row = eng.ds_df.loc[eng.ds_df["id"] == SAMPLE_ID].iloc[0]
    raw = read_sensor_csv(DATA / "raw" / f"{SAMPLE_ID}.csv")
    baseline = float(row["基线F_N"])
    res = eng.predict(raw, known_id=SAMPLE_ID, known_baseline=baseline, normal_force=NORMAL_FORCE,
                      compute_contrib=True)
    minfo = motion_summary(raw, res["baseline"], NORMAL_FORCE)
    verdict, _ = verdict_of(float(res["quality_prob"]))
    truth = {
        "mu": float(row["摩擦系数mu"]), "q": int(row["quality_label"]), "verdict": verdict,
        "name": str(row.get("source_name", "03.csv")), "family": str(row.get("实验族", "")), "id": SAMPLE_ID,
    }
    page = PredictPage(_Win(eng))
    page.motion3d.set_data = lambda *a, **k: None
    page._want_contrib = True
    page.btn_sens.setChecked(True)
    page.apply_result(res, raw, minfo, NORMAL_FORCE, truth=truth,
                      source_label=f"样例 {SAMPLE_ID} · {truth['name']}", sample_id=SAMPLE_ID)
    snap = page.snapshot_payload()
    out_dir = OUT / "report_samples"
    out_dir.mkdir(parents=True, exist_ok=True)
    for suffix in (".html", ".md"):
        p = write_report(snap, out_dir / f"sample_{SAMPLE_ID}_report{suffix}")
        print("[saved]", p)
    page.close()


if __name__ == "__main__":
    main()
