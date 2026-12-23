# -*- coding: utf-8 -*-
"""全链路一致性校验：指标 CSV/JSON ↔ 桌面端展示字典 ↔ LaTeX 报告 ↔ 汇报 PPT。

校验内容：
1. 指标产物（outputs/metrics、outputs/audit、outputs/models）与 core.metrics_view 展示字典逐项一致；
2. LaTeX 生成的 main.tex 关键表格逐行与指标产物一致，报告 PDF 无过期表述且编译日志无缺字/超框/未定义引用；
3. PPT 16 页文本中的关键数值全部能在指标产物中找到对应来源，且不含过期演示数字；
4. PPT 版式检查（越界 / 文本重叠 / 文本溢出 / 字体与页码统一）与截图几何/素材清单存在性；
5. 小报告样例（sample_000_report.html/.md）与 demo_example.json 一致。

用法：
    python src/verify_consistency.py            # 失败返回非零码
"""
from __future__ import annotations

import importlib.metadata as md
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
from pptx import Presentation

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
REPO = ROOT.parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from check_ppt_layout import check_ppt  # noqa: E402
from core.metrics_view import load_metrics_view  # noqa: E402
from core.rules import RISK_HIGH, RISK_LOW, load_ensemble_weights  # noqa: E402

MET = ROOT / "outputs" / "metrics"
AUD = ROOT / "outputs" / "audit"
SHOT = REPO / "06_截图"
REPORT_DIR = REPO / "03_报告"
REPORT_TEX = REPORT_DIR / "latex" / "main.tex"
REPORT_LOG = REPORT_DIR / "latex" / "main.log"
REPORT_PDF = REPORT_DIR / "FrictionLabAI_大作业报告.pdf"
PPT_FILE = REPO / "04_PPT" / "FrictionLabAI_汇报PPT.pptx"
SAMPLE_DIR = ROOT / "outputs" / "report_samples"

FAILS: list[str] = []
PASSED = 0


def check(cond: bool, msg: str, source: str = ""):
    global PASSED
    if cond:
        PASSED += 1
    else:
        FAILS.append(f"{msg}" + (f"  [{source}]" if source else ""))


def close(a, b, tol=1e-9) -> bool:
    try:
        if a is None or b is None:
            return False
        return abs(float(a) - float(b)) <= tol
    except Exception:
        return False


def fmt(v, nd: int) -> str:
    return f"{float(v):.{nd}f}"


def esc_latex(v) -> str:
    s = str(v)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("$", r"\$"), ("{", r"\{"), ("}", r"\}")]:
        s = s.replace(a, b)
    return s


def clean_latex(s: str) -> str:
    s = re.sub(r"\\(?:textbf|texttt|mathrm|text|textit|operatorname)\{([^{}]*)\}", r"\1", s)
    for a, b in [("$", ""), (r"\pm", "±"), (r"\%", "%"), (r"\times", "×"), (r"\_", "_"),
                 (r"\le", "<="), (r"\ge", ">="), (r"\rightarrow", "→"), (r"\,", " "), (r"\ ", " ")]:
        s = s.replace(a, b)
    s = s.replace("\n", " ")
    return re.sub(r"\s+", " ", s).strip()


def parse_latex_tables(tex: str) -> dict[str, list[list[str]]]:
    out: dict[str, list[list[str]]] = {}
    for m in re.finditer(r"\\label\{(tab:[^}]+)\}", tex):
        label = m.group(1)
        after = tex[m.end():]
        mid = after.find(r"\midrule")
        bot = after.find(r"\bottomrule")
        if mid < 0 or bot < 0 or bot <= mid:
            continue
        body = after[mid + len(r"\midrule"):bot]
        rows = []
        for raw in body.split(r"\\"):
            raw = raw.strip()
            if not raw or raw.startswith(r"\bottomrule"):
                continue
            cells = [clean_latex(c) for c in raw.split("&")]
            if any(cells):
                rows.append(cells)
        out[label] = rows
    return out


def pdf_text(path: Path) -> str:
    if not shutil.which("pdftotext"):
        return ""
    try:
        return subprocess.run(["pdftotext", str(path), "-"], capture_output=True, text=True, timeout=60).stdout
    except Exception:
        return ""


def ppt_slide_texts(path: Path) -> list[str]:
    prs = Presentation(str(path))
    texts = []
    for slide in prs.slides:
        parts = []
        for shape in slide.shapes:
            if getattr(shape, "has_table", False):
                for row in shape.table.rows:
                    for cell in row.cells:
                        parts.append(cell.text)
            elif getattr(shape, "has_text_frame", False):
                parts.append(shape.text_frame.text)
        texts.append("\n".join(parts))
    return texts


def load_sources():
    src = {}
    for name in ["results_summary.json", "classic_summary.json", "uncertainty_calibration.json",
                 "e7_fft_v2_decision.json", "demo_example.json"]:
        p = MET / name
        src[name] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    p = AUD / "data_audit.json"
    src["audit"] = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    for name in ["e1_all_models.csv", "e1_regression_summary.csv", "e1_regression_by_seed.csv",
                 "e2_input_ablation_summary.csv", "e3_attention_ablation.csv",
                 "e4_protocol_summary.csv", "e4_protocol_folds.csv", "e5_quality_summary.csv",
                 "e5_deep_quality_summary.csv", "e6_error_by_quality.csv", "e6_error_by_family.csv",
                 "e6_interval_coverage.csv"]:
        p = MET / name
        src[name] = pd.read_csv(p) if p.exists() else pd.DataFrame()
    return src


def verify_metrics_view(src: dict, M: dict):
    """① 指标 CSV/JSON ↔ 桌面端展示字典。"""
    s = src["results_summary.json"]
    a = src["audit"]
    D = M.get("data", {})
    fmeta = json.loads((ROOT / "data" / "feature_meta.json").read_text(encoding="utf-8"))
    qc = a.get("quality_label_counts", {})
    pairs = [
        ("raw_files", D.get("raw_files"), a.get("raw_files_scanned"), "data_audit.json"),
        ("unique_records", D.get("unique_records"), a.get("unique_records_before_hash"), "data_audit.json"),
        ("unique_waveforms", D.get("unique_waveforms"), a.get("unique_waveforms_sha256"), "data_audit.json"),
        ("exact_duplicate_rows", D.get("exact_duplicate_rows"),
         float(a.get("raw_files_scanned", 0)) - float(a.get("unique_records_before_hash", 0)), "data_audit.json"),
        ("mu_valid", D.get("mu_valid"), a.get("mu_valid_count"), "data_audit.json"),
        ("quality_ok", D.get("quality_ok"), qc.get("0", qc.get(0)), "data_audit.json"),
        ("quality_review", D.get("quality_review"), qc.get("1", qc.get(1)), "data_audit.json"),
        ("features", D.get("features"), fmeta.get("n_features", len(fmeta.get("columns", []))), "feature_meta.json"),
    ]
    for name, got, exp, source in pairs:
        check(close(got, exp, 0.0), f"metrics_view.data.{name}={got!r} 与 {exp!r} 不一致", source)
    check(D.get("quality_ok", 0) + D.get("quality_review", 0) == D.get("unique_waveforms"),
          "质量可用 + 需复核 != 唯一波形数", "data_audit.json")
    check(D.get("feature_groups") == [58, 25, 13] and sum(D.get("feature_groups", [])) == D.get("features"),
          f"feature_groups={D.get('feature_groups')} 与特征维度 {D.get('features')} 不一致", "feature_meta.json")
    check(len(a.get("family_counts", {})) == D.get("families"), "实验族数量与展示字典不一致", "data_audit.json")

    # E1
    e1 = src["e1_all_models.csv"].copy()
    E1 = M["e1"]
    check(len(e1) == E1.get("n_models"), f"E1 模型数 {E1.get('n_models')} != CSV {len(e1)}", "e1_all_models.csv")
    best = e1.loc[e1["MAE_mean"].idxmin()]
    for k, col in [("best_mae", "MAE_mean"), ("best_mae_std", "MAE_std"), ("best_r2", "R2_mean"), ("best_r2_std", "R2_std")]:
        check(close(E1.get(k), best[col], 1e-12), f"E1.{k}={E1.get(k)} != CSV {best[col]}", "e1_all_models.csv")
    check(E1.get("best_model") == best["model"], f"E1.best_model={E1.get('best_model')} != {best['model']}", "e1_all_models.csv")
    for key, mname in [("physics_huber", "Physics-Huber"), ("gbr_huber", "GBR-Huber"), ("random_forest", "RandomForest")]:
        row = e1[e1["model"] == mname]
        if len(row):
            check(close(E1[key]["mae"], row.iloc[0]["MAE_mean"], 1e-12)
                  and close(E1[key]["r2"], row.iloc[0]["R2_mean"], 1e-12),
                  f"E1.{key} 与 CSV 行不一致", "e1_all_models.csv")
    deep = e1[e1["family"].astype(str).str.contains("深度")
              & ~e1["model"].astype(str).str.contains("PGAP", case=False, regex=False)].sort_values("MAE_mean")
    if len(deep):
        check(close((E1.get("deep_best") or {}).get("mae"), deep.iloc[0]["MAE_mean"], 1e-12),
              "E1.deep_best.mae 与深度模型最优行不一致", "e1_all_models.csv")
    b0 = e1[e1["model"].str.contains("B0-simple", regex=False)].iloc[0]
    check(close((E1.get("b0_simple") or {}).get("mae"), b0["MAE_mean"], 1e-12),
          "E1.b0_simple.mae 与 CSV 不一致", "e1_all_models.csv")

    # E2
    e2 = src["e2_input_ablation_summary.csv"]
    E2 = M["e2"]
    mapping = {"force_only": "仅力信号特征", "force_inertia": "力+惯性", "force_context": "力+工况上下文",
               "all": "全部", "context_only": "仅工况上下文"}
    for key, needle in mapping.items():
        rows = e2[e2["subset"].astype(str).str.contains(needle, regex=False)]
        if len(rows) and E2.get(key):
            r = rows.iloc[0]
            check(close(E2[key].get("mae"), r["MAE_mean"], 1e-12) and close(E2[key].get("r2"), r["R2_mean"], 1e-12)
                  and close(E2[key].get("n_features"), r["n_features"], 0.0),
                  f"E2.{key} 与 {needle} 行不一致", "e2_input_ablation_summary.csv")

    # E3
    e3 = src["e3_attention_ablation.csv"]
    E3 = M["e3"]
    for key, needle in [("uniform", "均匀"), ("learned", "学习"), ("oracle", "Oracle")]:
        rows = e3[e3["attention"].astype(str).str.contains(needle, regex=False)]
        if len(rows) and E3.get(key):
            r = rows.iloc[0]
            check(close(E3[key].get("r2"), r["R2"], 1e-12) and close(E3[key].get("mae"), r["MAE"], 1e-12),
                  f"E3.{key} 与 CSV 不一致", "e3_attention_ablation.csv")

    # E4
    e4p = src["e4_protocol_summary.csv"]
    E4 = M["e4"]
    for key, needle in [("random", "随机KFold"), ("grouped", "分组")]:
        rows = e4p[e4p["protocol"].astype(str).str.contains(needle, regex=False)]
        if len(rows) and E4.get(key):
            r = rows.iloc[0]
            check(close(E4[key].get("mae"), r["MAE_mean"], 1e-12) and close(E4[key].get("r2"), r["R2_mean"], 1e-12),
                  f"E4.{key} 与 CSV 不一致", "e4_protocol_summary.csv")
    lofo_calc = e4p[e4p["protocol"].astype(str).str.startswith("留一族")].copy()
    lofo_calc["family"] = lofo_calc["protocol"].str.replace("留一族外推:", "", regex=False)
    for _, r in lofo_calc.iterrows():
        got = (E4.get("lofo") or {}).get(r["family"])
        if got is not None:
            check(close(got.get("r2"), r["R2_mean"], 1e-12) and close(got.get("mae"), r["MAE_mean"], 1e-12),
                  f"E4.lofo[{r['family']}] 与 CSV 不一致", "e4_protocol_summary.csv")

    # E5
    e5 = src["e5_quality_summary.csv"]
    E5 = M["e5"]
    check(len(e5) == len(E5.get("rows", [])), f"E5 行数 {len(E5.get('rows', []))} != CSV {len(e5)}", "e5_quality_summary.csv")
    for key, col in [("best_f1", "F1_pos_mean"), ("best_auc", "ROC_AUC_mean")]:
        r = e5.loc[e5[col].idxmax()]
        check(close((E5.get(key) or {}).get("value"), r[col], 1e-12)
              and (E5.get(key) or {}).get("model") == r["model"],
              f"E5.{key} 与 CSV 最大值不一致", "e5_quality_summary.csv")
    unsup = e5[e5["model"].str.contains("Isolation", case=False, regex=False)].iloc[0]
    check(close((E5.get("unsupervised") or {}).get("roc_auc"), unsup["ROC_AUC_mean"], 1e-12),
          "E5.unsupervised.roc_auc 与 CSV 不一致", "e5_quality_summary.csv")
    qd = src["e5_deep_quality_summary.csv"]
    if len(qd):
        dq = E5.get("deep_quality") or {}
        check(close(dq.get("roc_auc"), qd.iloc[0]["ROC_AUC_mean"], 1e-12)
              and close(dq.get("f1_pos"), qd.iloc[0]["F1_pos_mean"], 1e-12),
              "E5.deep_quality 与 e5_deep_quality_summary.csv 不一致", "e5_deep_quality_summary.csv")

    # 注意力 / 误差分层 / 区间覆盖率 / 权重 / demo
    att = M.get("attention", {})
    s_att = s.get("attention", {})
    for k1, k2 in [("iou_mean", "iou_mean"), ("iou_std", "iou_std"),
                   ("mass_in_steady", "mass_in_steady_mean"), ("center_diff", "center_diff_mean")]:
        check(close(att.get(k1), s_att.get(k2), 1e-12), f"attention.{k1} 与 results_summary 不一致", "results_summary.json")
    eq_csv = src["e6_error_by_quality.csv"]
    for item in M.get("error_by_quality", []):
        lab = int(item["quality_label"])
        row = eq_csv[eq_csv["quality_label"].astype(int) == lab]
        if len(row):
            check(close(item["mae"], row.iloc[0]["MAE"], 1e-12) and close(item["r2"], row.iloc[0]["R2"], 1e-12),
                  f"error_by_quality[{lab}] 与 CSV 不一致", "e6_error_by_quality.csv")
    u = M.get("uncertainty", {})
    cov = src["e6_interval_coverage.csv"]
    ro = cov[cov["group"] == "overall"]
    if len(ro):
        check(close(u.get("coverage_overall"), ro.iloc[0]["empirical_coverage"], 1e-12)
              and close(u.get("mean_width"), ro.iloc[0]["mean_width"], 1e-12),
              "uncertainty coverage/width 与 e6_interval_coverage.csv 不一致", "e6_interval_coverage.csv")
    w = load_ensemble_weights()
    check(close(w.get("physics_huber"), 0.6) and close(w.get("gbr_huber"), 0.4),
          f"ensemble_weights={w} 与预期 0.6/0.4 不符", "ensemble_weights.json")
    demo = src["demo_example.json"]
    check(M.get("demo") == demo, "metrics_view.demo 与 demo_example.json 不一致", "demo_example.json")


def verify_report(src: dict, M: dict, tex: str):
    """② LaTeX 报告表格与指标产物一致，且无过期表述/编译告警。"""
    check(REPORT_TEX.exists() and REPORT_PDF.exists(), "缺少报告 main.tex 或 PDF", str(REPORT_PDF))
    tables = parse_latex_tables(tex)
    E1, E2, E3, E4, E5 = M["e1"], M["e2"], M["e3"], M["e4"], M["e5"]
    U = M["uncertainty"]
    D = M["data"]

    # tab:e1
    e1 = src["e1_all_models.csv"].sort_values("MAE_mean").reset_index(drop=True)
    rows = tables.get("tab:e1", [])
    check(len(rows) == len(e1), f"报告 tab:e1 行数 {len(rows)} != {len(e1)}", str(REPORT_TEX))
    for i, r in enumerate(e1.itertuples(), start=0):
        if i >= len(rows):
            break
        cells = rows[i]
        txt = " | ".join(cells)
        check(fmt(r.MAE_mean, 4) in txt and fmt(r.MAE_std, 4) in txt and fmt(r.R2_mean, 3) in txt and fmt(r.R2_std, 3) in txt,
              f"报告 tab:e1 第 {i+1} 行（{r.model}）数值与 e1_all_models.csv 不一致: {txt}", "e1_all_models.csv")

    # tab:targets
    rows = tables.get("tab:targets", [])
    tgt = {r[0]: r for r in rows}
    if rows:
        check(fmt(E1["best_mae"], 4) in tgt.get("T1 MAE", [""] * 4)[2], "报告 tab:targets T1 MAE 不一致", "results_summary.json")
        check(fmt(E1["best_r2"], 3) in tgt.get("T1 $R^2$", tgt.get("T1 R^2", [""] * 4))[2], "报告 tab:targets T1 R2 不一致", "results_summary.json")
        check(fmt(E5["best_f1"]["value"], 3) in [r for r in rows if r[0].startswith("T2 正类")][0][2],
              "报告 tab:targets T2 F1 不一致", "e5_quality_summary.csv")
        check(fmt(E5["best_auc"]["value"], 3) in [r for r in rows if r[0].startswith("T2 ROC")][0][2],
              "报告 tab:targets T2 ROC-AUC 不一致", "e5_quality_summary.csv")
        check(fmt(M["attention"]["iou_mean"], 3) in [r for r in rows if r[0].startswith("T3")][0][2],
              "报告 tab:targets T3 IoU 不一致", "results_summary.json")

    # tab:e2
    rows = tables.get("tab:e2", [])
    e2 = src["e2_input_ablation_summary.csv"]
    for i, r in enumerate(e2.itertuples(), start=0):
        if i < len(rows):
            txt = " | ".join(rows[i])
            check(str(int(r.n_features)) in rows[i][1] and fmt(r.MAE_mean, 4) in txt and fmt(r.MAE_std, 4) in txt
                  and fmt(r.R2_mean, 3) in txt and fmt(r.R2_std, 3) in txt,
                  f"报告 tab:e2 第 {i+1} 行与 e2_input_ablation_summary.csv 不一致: {txt}", "e2_input_ablation_summary.csv")

    # tab:e3（表格顺序：均匀 / 学习 / Oracle）
    rows = tables.get("tab:e3", [])
    e3 = src["e3_attention_ablation.csv"]
    order = [("均匀", 0), ("学习", 1), ("Oracle", 2)]
    for needle, idx in order:
        sub = e3[e3["attention"].astype(str).str.contains(needle, regex=False)]
        if idx < len(rows) and len(sub):
            r = sub.iloc[0]
            txt = " | ".join(rows[idx])
            check(fmt(r["MAE"], 4) in txt and fmt(r["RMSE"], 4) in txt and fmt(r["R2"], 3) in txt,
                  f"报告 tab:e3 {needle} 行与 e3_attention_ablation.csv 不一致: {txt}", "e3_attention_ablation.csv")

    # tab:e4protocol
    rows = tables.get("tab:e4protocol", [])
    e4p = src["e4_protocol_summary.csv"]
    row_map = {r[0]: r for r in rows}
    for r in e4p.itertuples():
        key = clean_latex(esc_latex(r.protocol))
        cells = row_map.get(key) or row_map.get(str(r.protocol))
        if cells is None:
            check(False, f"报告 tab:e4protocol 缺少协议行 {r.protocol}", "e4_protocol_summary.csv")
            continue
        txt = " | ".join(cells)
        check(fmt(r.MAE_mean, 4) in txt and fmt(r.R2_mean, 3) in txt,
              f"报告 tab:e4protocol 行 {r.protocol} 与 CSV 不一致: {txt}", "e4_protocol_summary.csv")

    # tab:e4lofo
    rows = tables.get("tab:e4lofo", [])
    lofo = e4p[e4p["protocol"].astype(str).str.startswith("留一族")].copy()
    lofo["family"] = lofo["protocol"].str.replace("留一族外推:", "", regex=False)
    fam_n = src["audit"].get("family_counts", {})
    if rows:
        check(len(rows) == len(lofo), f"报告 tab:e4lofo 行数 {len(rows)} != {len(lofo)}", "e4_protocol_summary.csv")
        for row in rows:
            fam = row[0]
            m = lofo[lofo["family"] == fam]
            if not len(m):
                check(False, f"报告 tab:e4lofo 实验族 {fam} 在 CSV 中不存在", "e4_protocol_summary.csv")
                continue
            r = m.iloc[0]
            txt = " | ".join(row)
            check(str(int(fam_n.get(fam, 0))) in row[1] and fmt(r.MAE_mean, 4) in txt and fmt(r.R2_mean, 3) in txt,
                  f"报告 tab:e4lofo 行 {fam} 与 CSV 不一致: {txt}", "e4_protocol_summary.csv")

    # tab:e5（5 个监督/无监督模型 + QualityCNN 3 种子）
    rows = tables.get("tab:e5", [])
    e5 = src["e5_quality_summary.csv"].sort_values("F1_pos_mean", ascending=False).reset_index(drop=True)
    qd = src["e5_deep_quality_summary.csv"]
    check(len(rows) == len(e5) + (1 if len(qd) else 0),
          f"报告 tab:e5 行数 {len(rows)} != 预期 {len(e5) + (1 if len(qd) else 0)}", "e5_quality_summary.csv")
    for i, r in enumerate(e5.itertuples(), start=0):
        if i >= len(rows):
            break
        txt = " | ".join(rows[i])
        vals = [fmt(r.Accuracy_mean, 3), fmt(r.F1_pos_mean, 3), fmt(r.F1_macro_mean, 3),
                fmt(r.ROC_AUC_mean, 3), fmt(r.PR_AUC_mean, 3)]
        check(r.model in rows[i][0] and all(v in txt for v in vals),
              f"报告 tab:e5 第 {i+1} 行（{r.model}）与 CSV 不一致: {txt}", "e5_quality_summary.csv")
    if len(qd) and len(rows) > len(e5):
        r = qd.iloc[0]
        txt = " | ".join(rows[-1])
        check(fmt(r["F1_pos_mean"], 3) in txt and fmt(r["ROC_AUC_mean"], 3) in txt and fmt(r["F1_pos_std"], 3) in txt,
              f"报告 tab:e5 QualityCNN 行与 e5_deep_quality_summary.csv 不一致: {txt}", "e5_deep_quality_summary.csv")

    # tab:errquality / tab:errfamily / tab:uncertainty
    rows = tables.get("tab:errquality", [])
    eq = src["e6_error_by_quality.csv"]
    if len(rows) == len(eq):
        for i, r in enumerate(eq.itertuples(), start=0):
            txt = " | ".join(rows[i])
            check(fmt(r.MAE, 4) in txt and fmt(r.R2, 3) in txt and str(int(r.n)) in rows[i][1],
                  f"报告 tab:errquality 第 {i+1} 行与 CSV 不一致: {txt}", "e6_error_by_quality.csv")
    else:
        check(False, f"报告 tab:errquality 行数 {len(rows)} != {len(eq)}", "e6_error_by_quality.csv")

    rows = tables.get("tab:errfamily", [])
    ef = src["e6_error_by_family.csv"]
    if rows:
        check(len(rows) == len(ef), f"报告 tab:errfamily 行数 {len(rows)} != {len(ef)}", "e6_error_by_family.csv")
        efm = ef.set_index("实验族")
        for row in rows:
            fam = row[0]
            if fam not in efm.index:
                check(False, f"报告 tab:errfamily 实验族 {fam} 不在 CSV 中", "e6_error_by_family.csv")
                continue
            r = efm.loc[fam]
            txt = " | ".join(row)
            check(str(int(r["n"])) in row[1] and fmt(r["MAE"], 4) in txt,
                  f"报告 tab:errfamily 行 {fam} 与 CSV 不一致: {txt}", "e6_error_by_family.csv")

    rows = tables.get("tab:uncertainty", [])
    cov = src["e6_interval_coverage.csv"]
    check(len(rows) == len(cov), f"报告 tab:uncertainty 行数 {len(rows)} != {len(cov)}", "e6_interval_coverage.csv")
    for i, r in enumerate(cov.itertuples(index=False), start=0):
        if i < len(rows):
            d = r._asdict()
            txt = " | ".join(rows[i])
            check(fmt(d["empirical_coverage"] * 100, 1) in txt and fmt(d["mean_width"], 4) in txt,
                  f"报告 tab:uncertainty 第 {i+1} 行与 CSV 不一致: {txt}", "e6_interval_coverage.csv")
    check(fmt(U["coverage_overall"] * 100, 1) in tex and "覆盖率实测" in tex,
          "报告正文缺少覆盖率实测标注", "report_template.tex")

    # tab:dataset
    rows = tables.get("tab:dataset", [])
    ds_txt = " | ".join(" | ".join(r) for r in rows)
    if rows:
        fg = D["feature_groups"]
        check(str(int(D["raw_files"])) in ds_txt and f"{int(D['unique_records'])} / {int(D['unique_waveforms'])}" in ds_txt
              and f"{int(D['mu_valid'])} / {int(D['quality_ok'])} / {int(D['quality_review'])}" in ds_txt
              and str(int(D["features"])) in ds_txt
              and f"{fg[0]} + " in ds_txt and f"{fg[1]} + " in ds_txt and f"{fg[2]}" in ds_txt,
              f"报告 tab:dataset 数值与 data_audit.json 不一致: {ds_txt[:160]}", "data_audit.json")

    # 过期表述 / 遗留占位符
    stale = ["ExtraTrees 最优", "13 项测试", "13项测试", "25.4%", "36 页", "MAE 为 —", "R^2 为 —", "R² 为 —"]
    for st in stale:
        check(st not in tex, f"报告 main.tex 出现过期/缺失表述: {st!r}", str(REPORT_TEX))
    check("%%" not in tex, "报告 main.tex 仍有未替换占位符 %%" + "%%", str(REPORT_TEX))
    try:
        cur_torch = md.version("torch")
        check(cur_torch in tex, f"报告未记录当前环境 torch 版本 {cur_torch}", str(REPORT_TEX))
    except Exception:
        cur_torch = None

    # 引用与编译日志
    labels = re.findall(r"\\label\{((?:fig|tab):[^}]+)\}", tex)
    refs = set(re.findall(r"\\ref\{((?:fig|tab):[^}]+)\}", tex))
    check(len(labels) == len(set(labels)), "报告 main.tex 存在重复图表标签", str(REPORT_TEX))
    check(not (refs - set(labels)), f"报告存在未定义引用: {sorted(refs - set(labels))}", str(REPORT_TEX))
    for need in ["tab:dataset", "tab:targets", "tab:e1", "tab:e2", "tab:e3", "tab:e4protocol",
                 "tab:e4lofo", "tab:e5", "tab:errquality", "tab:errfamily", "tab:uncertainty"]:
        check(need in labels, f"报告缺少表格标签 {need}", str(REPORT_TEX))
    if REPORT_LOG.exists():
        log = REPORT_LOG.read_text(encoding="utf-8", errors="ignore")
        missing = re.findall(r"Missing character:.*", log)
        overfull = re.findall(r"Overfull \\hbox \([0-9.]+pt too wide\)", log)
        check(not missing, f"报告编译日志有缺字警告 {len(missing)} 条: {missing[:2]}", str(REPORT_LOG))
        check(not overfull, f"报告编译日志有 Overfull hbox {len(overfull)} 条", str(REPORT_LOG))
        m = re.search(r"Output written on main\.pdf \((\d+) pages?", log)
        check(bool(m) and int(m.group(1)) >= 20, "报告编译日志页数异常", str(REPORT_LOG))
    else:
        check(False, "缺少 report main.log 编译日志", str(REPORT_LOG))

    # PDF 文本抽查
    ptxt = pdf_text(REPORT_PDF)
    if ptxt:
        pn = re.sub(r"\s+", " ", ptxt)
        for st in stale + ["??"]:
            check(st not in pn, f"报告 PDF 出现过期/异常文本: {st!r}", str(REPORT_PDF))
        for token in [fmt(E1["best_mae"], 4), fmt(E1["best_r2"], 3), "0.0289", "0.636", "0.597", "0.437",
                      "28.3%", "0.862", "0.281"] + ([cur_torch] if cur_torch else []):
            check(token in pn, f"报告 PDF 未出现最新指标 {token}", str(REPORT_PDF))
        check("覆盖率实测" in pn and "93.4%" in pn, "报告 PDF 缺少覆盖率实测 93.4%", str(REPORT_PDF))
    else:
        FAILS.append("pdftotext 不可用，跳过 PDF 文本抽查")


def verify_ppt(src: dict, M: dict):
    """③ 汇报 PPT 文本数值与指标产物一致；④ 版式检查。"""
    check(PPT_FILE.exists(), "缺少汇报 PPT", str(PPT_FILE))
    if not PPT_FILE.exists():
        return
    slides = ppt_slide_texts(PPT_FILE)
    check(len(slides) == 16, f"PPT 页数 {len(slides)} != 16", str(PPT_FILE))
    D, LA, ATT = M["data"], M["label_audit"], M["attention"]
    E1, E2, E3, E4, E5 = M["e1"], M["e2"], M["e3"], M["e4"], M["e5"]
    EQ0 = next((x for x in M["error_by_quality"] if int(x["quality_label"]) == 0), {})
    EQ1 = next((x for x in M["error_by_quality"] if int(x["quality_label"]) == 1), {})
    demo = src["demo_example.json"]
    q = demo.get("quality", {})
    pred = demo.get("prediction", {})
    all_text = "\n".join(slides)

    def on(idx: int, *tokens: str, source: str = "PPT"):
        body = slides[idx - 1]
        for t in tokens:
            check(str(t) in body, f"PPT 第 {idx} 页缺少指标 {t!r}", source)

    on(1, fmt(E1["best_mae"], 4), fmt(E1["best_r2"], 3), str(int(D["unique_waveforms"])), source="e1_all_models.csv/audit")
    on(2, str(int(D["raw_files"])), str(int(D["unique_waveforms"])), fmt(LA["pearson_r"], 3),
       f"{float(D['review_ratio']) * 100:.1f}%", source="data_audit.json/results_summary.json")
    on(3, fmt(pred["mu_ensemble"], 4), fmt(demo["label_mu"], 4), source="demo_example.json")
    on(4, fmt(pred["mu_ensemble"], 4), fmt(demo["label_mu"], 4),
       f"{float(q['risk_probability']) * 100:.1f}%", q["verdict"], source="demo_example.json")
    on(5, fmt(D["mu"]["mean"], 4), fmt(D["mu"]["median"], 4), str(int(D["quality_ok"])),
       str(int(D["quality_review"])), str(int(D["families"])), source="data_audit.json")
    on(6, fmt(E1["best_mae"], 4), f"{RISK_LOW * 100:.0f}%", f"{RISK_HIGH * 100:.0f}%", source="results_summary.json/rules")
    on(7, str(int(D["raw_files"])), str(int(D["unique_waveforms"])), str(int(D["mu_valid"])),
       fmt(LA["pearson_r"], 3), str(int(LA["overlap"])), source="data_audit.json")
    on(8, fmt(E1["best_mae"], 4), fmt(E1["best_r2"], 3), fmt(EQ0["mae"], 4), fmt(EQ0["r2"], 3),
       fmt(E1["b0_simple"]["mae"], 4), fmt(E1["deep_best"]["mae"], 4), source="results_summary.json/e1_all_models.csv")
    on(9, fmt(E2["force_only"]["mae"], 4), fmt(E2["force_only"]["r2"], 3),
       fmt(E3["uniform"]["r2"], 3), fmt(E3["learned"]["r2"], 3), fmt(E3["oracle"]["r2"], 3),
       fmt(ATT["iou_mean"], 3), source="e2/e3/e6 attention")
    on(10, fmt(E5["best_f1"]["value"], 3), fmt(E5["best_auc"]["value"], 3),
       fmt(E5["best_auc_runner_up"]["value"], 3), fmt(E5["unsupervised"]["roc_auc"], 3),
       fmt(E5["deep_quality"]["roc_auc"], 3), source="e5_quality_summary.csv/e5_deep_quality_summary.csv")
    on(11, fmt(E4["lofo"]["压强×温度(Y)"]["r2"], 3), fmt(E4["lofo"]["速度预实验"]["r2"], 3),
       fmt(E4["lofo"]["速度"]["r2"], 3), fmt(E4["random"]["r2"], 3), fmt(E4["grouped"]["r2"], 3),
       fmt(EQ1["mae"], 4), source="e4/e6")
    on(13, fmt(E1["best_mae"], 4), fmt(E1["best_r2"], 3), fmt(EQ0["r2"], 3),
       fmt(E1["b0_simple"]["mae"], 4), fmt(E5["best_auc"]["value"], 3),
       fmt(ATT["iou_mean"], 3), source="results_summary.json")
    on(14, str(int(D["unique_waveforms"])), fmt(ATT["iou_mean"], 3),
       f"{float(E5['supervised_auc_min']):.2f}", f"{float(E5['supervised_auc_max']):.2f}",
       fmt(LA["median_abs_diff"], 2), fmt(LA["mae"], 2), source="results_summary.json")
    try:
        cur_torch = md.version("torch")
    except Exception:
        cur_torch = None
    on(15, str(int(D["unique_waveforms"])), str(int(D["features"])), str(len(slides)),
       *([cur_torch] if cur_torch else []), source="data_audit.json")

    # 过期/错误文本检查
    stale = ["25.4%", "36 页", "表 19", "ExtraTrees 最优", "13 项测试", "13项测试", "0.646", "0.476", "0.514"]
    for st in stale:
        check(st not in all_text, f"PPT 出现过期/无来源数值: {st!r}", str(PPT_FILE))
    # 版式检查
    res = check_ppt(PPT_FILE)
    for issue in res["issues"]:
        check(False, f"PPT 版式问题: {issue}", str(PPT_FILE))
    check(res["slides"] == 16, f"PPT 版式检查页数 {res['slides']} != 16", str(PPT_FILE))
    check(len(res["page_numbers"]) == 14, f"PPT 内部页页码数量 {len(res['page_numbers'])} != 14", str(PPT_FILE))
    for f in res["fonts_used"]:
        check(f in {"Microsoft YaHei", "Bahnschrift", "Consolas"}, f"PPT 字体未统一: {f}", str(PPT_FILE))


def verify_assets(src: dict, M: dict):
    """⑤ 截图/裁剪几何/小报告样例/FFT v2 结论产物。"""
    geo_p = SHOT / "geometry.json"
    check(geo_p.exists(), "缺少 06_截图/geometry.json（截图未按控件几何重建）", str(geo_p))
    if geo_p.exists():
        geo = json.loads(geo_p.read_text(encoding="utf-8"))
        rect = (geo.get("shots", {}).get("01_智能读数.png", {}) or {}).get("viewport")
        check(bool(rect) and len(rect) == 4 and all(0 <= float(v) <= 1 for v in rect),
              f"geometry.json viewport 比例异常: {rect}", str(geo_p))
    manifest_p = ROOT / "outputs" / "ppt_assets" / "assets_manifest.json"
    check(manifest_p.exists(), "缺少 PPT 素材清单 assets_manifest.json", str(manifest_p))
    if manifest_p.exists():
        man = json.loads(manifest_p.read_text(encoding="utf-8"))
        vp = man.get("shot_viewport.png") or {}
        check(bool(vp.get("crop_box")) and vp.get("source"), "shot_viewport 裁剪未记录几何来源", str(manifest_p))
        check(vp.get("visual_w_px", 0) > 0 and vp.get("visual_h_px", 0) > 0,
              "shot_viewport 可视尺寸缺失", str(manifest_p))
    for name in ["01_智能读数.png", "02_批量分析.png", "03_数据总览.png", "04_模型与说明.png"]:
        p = SHOT / name
        check(p.exists() and p.stat().st_size > 80_000, f"缺少标准截图 {name}", str(p))
        hp = SHOT / "hdpi" / name.replace(".png", "@2x.png")
        check(hp.exists() and hp.stat().st_size > 200_000, f"缺少高 DPI 截图 {hp.name}", str(hp))

    demo = src["demo_example.json"]
    pred = demo["prediction"]["mu_ensemble"]
    risk = demo["quality"]["risk_probability"] * 100
    for fn in ["sample_000_report.html", "sample_000_report.md"]:
        p = SAMPLE_DIR / fn
        check(p.exists(), f"缺少小报告样例 {fn}", str(p))
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            check(fmt(pred, 4) in txt and fmt(demo["label_mu"], 4) in txt and f"{risk:.1f}%" in txt
                  and demo["quality"]["verdict"] in txt,
                  f"小报告样例 {fn} 数值与 demo_example.json 不一致", str(p))
            check("Top 特征敏感度" in txt or "敏感度" in txt, f"小报告样例 {fn} 缺少敏感度说明（关闭态）", str(p))

    # 阶段三 FFT v2 结论产物存在且与报告/README 一致（主特征保留）
    dec = src["e7_fft_v2_decision.json"]
    check(bool(dec), "缺少 e7 FFT v2 决策产物", str(MET / "e7_fft_v2_decision.json"))
    if dec:
        check(dec.get("recommend_switch") is False and "保留" in str(dec.get("decision", "")),
              f"FFT v2 决策应为保留主特征集 v1: {dec}", "e7_fft_v2_decision.json")


def main() -> int:
    src = load_sources()
    M = load_metrics_view()
    tex = REPORT_TEX.read_text(encoding="utf-8") if REPORT_TEX.exists() else ""
    verify_metrics_view(src, M)
    verify_report(src, M, tex)
    verify_ppt(src, M)
    verify_assets(src, M)
    print(f"[consistency] checks passed={PASSED} failed={len(FAILS)}")
    print("sources: outputs/metrics/*.csv|json, outputs/audit/data_audit.json, core.metrics_view, "
          "03_报告/latex/main.tex, 03_报告/FrictionLabAI_大作业报告.pdf, 04_PPT/FrictionLabAI_汇报PPT.pptx, "
          "06_截图/geometry.json, 02_代码/outputs/report_samples/*")
    if FAILS:
        print(f"[consistency] FAILED ({len(FAILS)}):")
        for f in FAILS:
            print("  -", f)
        return 1
    print("[consistency] ALL OK — 指标产物 / 展示字典 / 报告 / PPT / 截图与小报告 全链路一致")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
