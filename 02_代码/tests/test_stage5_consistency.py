# -*- coding: utf-8 -*-
"""第五阶段收尾验收：全链路一致性、PPT 版式、报告编译审计与小报告样例。"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def test_metrics_view_exact_e1_model_match():
    """E1 展示字典必须精确匹配单模型行，不能被名称更长的集成行误命中。"""
    from core.metrics_view import load_metrics_view

    view = load_metrics_view()
    e1 = pd.read_csv(ROOT / "outputs" / "metrics" / "e1_all_models.csv").set_index("model")
    ph = view["e1"]["physics_huber"]
    gb = view["e1"]["gbr_huber"]
    rf = view["e1"]["random_forest"]
    assert ph["model"] == "Physics-Huber" and gb["model"] == "GBR-Huber" and rf["model"] == "RandomForest"
    assert abs(ph["mae"] - e1.loc["Physics-Huber", "MAE_mean"]) < 1e-12
    assert abs(gb["mae"] - e1.loc["GBR-Huber", "MAE_mean"]) < 1e-12
    assert abs(rf["mae"] - e1.loc["RandomForest", "MAE_mean"]) < 1e-12


def test_ppt_layout_checker_zero_issues():
    from check_ppt_layout import check_ppt

    res = check_ppt(REPO / "04_PPT" / "FrictionLabAI_汇报PPT.pptx")
    assert res["issues"] == [], res["issues"]
    assert res["slides"] == 16
    assert len(res["page_numbers"]) == 14  # 封面与结束页不编页码，其余 14 页一致
    assert set(res["fonts_used"]) <= {"Microsoft YaHei", "Bahnschrift", "Consolas"}
    assert res["title_runs_27pt"] == 14


def test_report_pdf_audit_pages_missing_chars_and_overfull():
    """报告 PDF 36 页，日志无缺字/Overfull/未定义引用，且无过期表述。"""
    pdf = REPO / "03_报告" / "FrictionLabAI_大作业报告.pdf"
    log = (REPO / "03_报告" / "latex" / "main.log").read_text(encoding="utf-8", errors="ignore")
    assert pdf.exists() and pdf.stat().st_size > 1_000_000
    m = re.search(r"Output written on main\.pdf \((\d+) pages?", log)
    assert m and int(m.group(1)) == 36
    assert not re.findall(r"Missing character:.*", log)
    assert not re.findall(r"Overfull \\hbox \([0-9.]+pt too wide\)", log)
    assert "Reference `" not in log and "undefined" not in log.lower()
    tex = (REPO / "03_报告" / "latex" / "main.tex").read_text(encoding="utf-8")
    for stale in ["ExtraTrees 最优", "13 项测试", "13项测试", "25.4%", "表 19"]:
        assert stale not in tex


def test_consistency_script_all_green():
    r = subprocess.run([sys.executable, str(SRC / "verify_consistency.py")],
                       cwd=str(ROOT), capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "ALL OK" in r.stdout and "failed=0" in r.stdout


def test_sample_report_uses_demo_artifact():
    demo = json.loads((ROOT / "outputs" / "metrics" / "demo_example.json").read_text(encoding="utf-8"))
    risk = f"{demo['quality']['risk_probability'] * 100:.1f}%"
    for fn in ("sample_000_report.html", "sample_000_report.md"):
        p = ROOT / "outputs" / "report_samples" / fn
        assert p.exists() and p.stat().st_size > 1500
        txt = p.read_text(encoding="utf-8")
        assert f"{demo['prediction']['mu_ensemble']:.4f}" in txt
        assert f"{demo['label_mu']:.4f}" in txt
        assert risk in txt and "Top 特征敏感度" in txt
        assert "FrictionLab AI" in txt
