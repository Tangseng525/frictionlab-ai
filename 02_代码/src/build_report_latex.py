# -*- coding: utf-8 -*-
"""生成 LaTeX 版大作业报告：填充表格、复制图表、调用 XeLaTeX 编译并导出 PDF。"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]          # 02_代码
OUT = ROOT / "outputs"
MET = OUT / "metrics"
FIG = OUT / "figures"
HW = ROOT.parent
REPORT = HW / "03_报告"
LATEX = REPORT / "latex"
LFIG = LATEX / "figures"
SHOT = HW / "06_截图"
SUBMIT = HW / "提交"
TEMPLATE = Path(__file__).resolve().parent / "report_template.tex"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from core.metrics_view import load_metrics_view  # noqa: E402
from core.preprocess import (QUALITY_CV_THR, QUALITY_N_STEADY_THR, QUALITY_SPIKE_THR,  # noqa: E402
                             WIN_LEN)
from core.rules import RISK_HIGH, RISK_LOW, load_ensemble_weights  # noqa: E402
from team_config import load_team  # noqa: E402
LFIG.mkdir(parents=True, exist_ok=True)


def esc(v) -> str:
    s = str(v)
    s = s.replace("\\", r"\textbackslash{}")
    for a, b in [("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("$", r"\$"),
                 ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        s = s.replace(a, b)
    return s


def code(v) -> str:
    return r"\texttt{" + esc(v) + "}"


def table(caption: str, label: str, colspec: str, headers, rows, size="\\small", wide=False) -> str:
    body = []
    for r in rows:
        body.append(" & ".join(str(x) for x in r) + r" \\")
    inner = "\n".join(body)
    tab = (f"\\begin{{table}}[H]\n\\centering\n\\caption{{{caption}}}\\label{{{label}}}\n{size}\n"
           f"\\begin{{tabular}}{{{colspec}}}\n\\toprule\n" + " & ".join(headers) + " \\\\\n\\midrule\n"
           + inner + "\n\\bottomrule\n\\end{tabular}\n\\end{table}\n")
    if wide:
        tab = tab.replace("\\begin{tabular}", "\\resizebox{\\textwidth}{!}{%\n\\begin{tabular}", 1).replace(
            "\\end{tabular}", "\\end{tabular}}", 1)
    return tab


def copy_figs(target_dir: Path = LFIG):
    target_dir.mkdir(parents=True, exist_ok=True)
    names = ["fig_data_funnel.png", "fig_label_bland_altman.png", "fig_mu_hist.png", "fig_quality_dist.png",
             "fig_family_counts.png", "fig_architecture.png", "fig_pgap_architecture.png",
             "fig_all_models_comparison.png", "fig_pred_vs_actual.png", "fig_input_ablation.png",
             "fig_attention_examples.png", "fig_protocol_comparison.png", "fig_quality_roc_pr.png",
             "fig_quality_confusion.png", "fig_physics_dependence.png", "fig_error_analysis.png"]
    for n in names:
        shutil.copy2(FIG / n, target_dir / n)
    shots = {"01_智能读数.png": "shot_predict.png", "02_批量分析.png": "shot_batch.png",
             "03_数据总览.png": "shot_overview.png", "04_模型与说明.png": "shot_about.png",
             "05_3D运动重建帧.jpg": "shot_3d.jpg"}
    for src, dst in shots.items():
        if (SHOT / src).exists():
            shutil.copy2(SHOT / src, target_dir / dst)


def team_block(team: dict):
    """返回封面署名块、第 1.5 节导语与分工表；未配置本地署名文件时输出匿名版本。"""
    if team["personal"]:
        rows = team["members"]
        cover = []
        for i, m in enumerate(rows):
            tail = "[8pt]" if i == len(rows) - 1 else "[4pt]"
            who = f"{m['name']}（{m.get('id', '')}）" if m.get("id") else str(m["name"])
            if i == 0:
                cover.append(f"    {{\\sffamily\\color{{muted}} 小组成员}} & {{\\large {who}}} \\\\{tail}")
            else:
                cover.append(f"                      & {{\\large {who}}} \\\\{tail}")
        intro = ("第 2 章介绍数据来源、去重、标签审计、重采样与 96 维特征工程；第 3 章给出物理基线、经典模型、深度模型、"
                 "PGAP-Net 及 E1--E6 实验设计；第 4 章报告全部实验结果、消融、误差分析与工作台演示；第 5 章总结局限并提出"
                 "可执行改进建议。本项目由三人小组共同完成，成员及主要分工如表~\\ref{tab:team} 所示，三名成员共同参与方案讨论、"
                 "实验结果复核与报告定稿。")
        tbl = table("小组成员与主要分工", "tab:team", "@{}p{2.0cm}p{2.2cm}p{10.6cm}@{}",
                    ["成员", "学号", "主要分工"],
                    [[m["name"], m.get("id", ""), m.get("role", "")] for m in rows], size="\\footnotesize")
        return "\n".join(cover), intro, tbl
    cover = "    {\\sffamily\\color{muted} 项目团队} & {\\large FrictionLab AI 项目组} \\\\[8pt]"
    intro = ("第 2 章介绍数据来源、去重、标签审计、重采样与 96 维特征工程；第 3 章给出物理基线、经典模型、深度模型、"
             "PGAP-Net 及 E1--E6 实验设计；第 4 章报告全部实验结果、消融、误差分析与工作台演示；第 5 章总结局限并提出"
             "可执行改进建议。本项目由课程大作业小组协作完成，项目角色与主要分工如表~\\ref{tab:team} 所示，全部成员共同参与"
             "方案讨论、实验结果复核与报告定稿。")
    tbl = table("项目角色与主要分工", "tab:team", "@{}p{2.8cm}p{12.0cm}@{}",
                ["角色", "主要分工"],
                [[m["name"], m.get("role", "")] for m in team["members"]], size="\\footnotesize")
    return cover, intro, tbl


def build_tables(team: dict):
    ds = pd.read_csv(ROOT / "data" / "dataset.csv", encoding="utf-8-sig", dtype={"id": str})
    feats = pd.read_csv(ROOT / "data" / "features.csv", encoding="utf-8-sig", dtype={"id": str})
    audit = json.load(open(OUT / "audit" / "data_audit.json", encoding="utf-8"))
    label_audit = json.load(open(OUT / "audit" / "label_version_audit.json", encoding="utf-8"))
    summ = json.load(open(MET / "results_summary.json", encoding="utf-8"))
    e1 = pd.read_csv(MET / "e1_all_models.csv")
    e2 = pd.read_csv(MET / "e2_input_ablation_summary.csv").sort_values("MAE_mean")
    e3 = pd.read_csv(MET / "e3_attention_ablation.csv")
    e4p = pd.read_csv(MET / "e4_protocol_summary.csv")
    e4f = pd.read_csv(MET / "e4_protocol_folds.csv")
    e5 = pd.read_csv(MET / "e5_quality_summary.csv").sort_values("F1_pos_mean", ascending=False)
    e5d = pd.read_csv(MET / "e5_deep_quality.csv")
    e5ds = pd.read_csv(MET / "e5_deep_quality_summary.csv") \
        if (MET / "e5_deep_quality_summary.csv").exists() else None
    e5dp = e5d[e5d["fold"] == -1].iloc[0]
    ci_cal = json.load(open(MET / "uncertainty_calibration.json", encoding="utf-8")) \
        if (MET / "uncertainty_calibration.json").exists() else {}
    ci_cov = pd.read_csv(MET / "e6_interval_coverage.csv", encoding="utf-8-sig") \
        if (MET / "e6_interval_coverage.csv").exists() else pd.DataFrame()
    by_q = pd.DataFrame(summ["error_by_quality"])
    by_fam = pd.DataFrame(summ["error_by_family"])
    iou = pd.read_csv(MET / "e6_attention_iou.csv")
    M = load_metrics_view(OUT)
    D = M.get("data", {})
    LA = M.get("label_audit", {})
    best_f1_row = e5.loc[e5["F1_pos_mean"].idxmax()]
    best_auc_row = e5.loc[e5["ROC_AUC_mean"].idxmax()]
    q_rows = by_q.set_index("quality_label") if "quality_label" in by_q.columns else pd.DataFrame()
    q_ok_r2 = float(q_rows.loc[0, "R2"]) if (not q_rows.empty and 0 in q_rows.index) else None
    n_ok = int(D["quality_ok"]) if D.get("quality_ok") is not None else int((ds["quality_label"] == 0).sum())
    n_review = int(D["quality_review"]) if D.get("quality_review") is not None else int((ds["quality_label"] == 1).sum())
    ratio_txt = f"{(D['review_ratio'] * 100):.1f}" if D.get("review_ratio") is not None else (
        f"{n_review / max(n_ok + n_review, 1) * 100:.1f}")
    raw_n = D.get("raw_files")
    uniq_records = D.get("unique_records")
    uniq_wave = D.get("unique_waveforms")
    exact_dup = D.get("exact_duplicate_rows")
    mu_valid_n = D.get("mu_valid")
    feat_n = D.get("features")
    fam_n = D.get("families")
    dtc = D.get("dt_counts", {}) or {}
    w = load_ensemble_weights()
    w_ph, w_gb = float(w["physics_huber"]), float(w["gbr_huber"])
    la_v2_ok = LA.get("v2_OK")
    la_v2_unique = LA.get("v2_unique_rows")
    la_app_valid = LA.get("app_valid")
    v2_ok_txt = (f"OK {int(la_v2_ok)}（{float(la_v2_ok) / float(la_v2_unique) * 100:.1f}\\%）"
                 if la_v2_ok is not None and la_v2_unique else "OK 212（86.9\\%）")
    app_valid_txt = (f"$\\mu$ 在范围内 {int(la_app_valid)}（{float(la_app_valid) / float(la_v2_unique) * 100:.1f}\\%）"
                     if la_app_valid is not None and la_v2_unique else "$\\mu$ 在范围内 185（75.8\\%）")

    T = {}
    T["QC_CV_THR"] = f"{QUALITY_CV_THR:.2f}"
    T["QC_SPIKE_THR"] = f"{QUALITY_SPIKE_THR:.2f}"
    T["QC_N_STEADY_THR"] = str(int(QUALITY_N_STEADY_THR))
    T["RISK_LOW_PCT"] = f"{RISK_LOW * 100:.0f}"
    T["RISK_HIGH_PCT"] = f"{RISK_HIGH * 100:.0f}"
    # 不确定性区间：优先来自 E6 校准产物，真实标注“覆盖率实测”
    T["CI_RMSE_USABLE"] = f"{float(ci_cal.get('rmse_usable', 0.03942)):.4f}"
    T["CI_RMSE_REVIEW"] = f"{float(ci_cal.get('rmse_review', 0.05005)):.4f}"
    cov_map = ci_cov.set_index("group") if len(ci_cov) and "group" in ci_cov.columns else pd.DataFrame()
    if len(cov_map) and "overall" in cov_map.index:
        ov = cov_map.loc["overall"]
        T["CI_COVERAGE_PCT"] = f"{float(ov['empirical_coverage']) * 100:.1f}"
        T["CI_MEAN_WIDTH"] = f"{float(ov['mean_width']):.4f}"
    else:
        T["CI_COVERAGE_PCT"] = "—"
        T["CI_MEAN_WIDTH"] = "—"
    T["CI_COVERAGE_CONCLUSION"] = esc(str(ci_cal.get("coverage_conclusion", "尚未生成覆盖率实测结果。")))

    # 正文中的模型数值也由指标表注入，避免重训后正文与表格不一致
    def _mval(model: str, col: str, default: float = float("nan")) -> float:
        row = e1[e1["model"] == model]
        return float(row[col].iloc[0]) if len(row) else default
    T["CNNBI_MAE"] = f"{_mval('CNN-BiGRU', 'MAE_mean'):.4f}"
    T["CNNBI_R2"] = f"{_mval('CNN-BiGRU', 'R2_mean'):.3f}"
    T["PGAP_MAE"] = f"{_mval('PGAP-Net', 'MAE_mean'):.4f}"
    T["PGAP_R2"] = f"{_mval('PGAP-Net', 'R2_mean'):.3f}"
    T["CNN_MAE"] = f"{_mval('1D-CNN', 'MAE_mean'):.4f}"
    T["BIGRU_MAE"] = f"{_mval('BiGRU', 'MAE_mean'):.4f}"
    pg_bs = pd.read_csv(MET / "e1_pgap_by_seed.csv", encoding="utf-8-sig") \
        if (MET / "e1_pgap_by_seed.csv").exists() else pd.DataFrame()
    T["PGAP_SPEARMAN"] = f"{float(pg_bs['Spearman'].mean()):.3f}" if len(pg_bs) else "—"
    e3i = e3.set_index("attention")
    def _e3val(name: str, col: str, default: float = float("nan")) -> float:
        return float(e3i.loc[name, col]) if name in e3i.index else default
    T["E3_UNIFORM_R2"] = f"{_e3val('均匀注意力(整段平均)', 'R2'):.3f}"
    T["E3_UNIFORM_MAE"] = f"{_e3val('均匀注意力(整段平均)', 'MAE'):.4f}"
    T["E3_LEARN_R2"] = f"{_e3val('PGAP-Net学习注意力', 'R2'):.3f}"
    T["E3_LEARN_MAE"] = f"{_e3val('PGAP-Net学习注意力', 'MAE'):.4f}"
    T["E3_ORACLE_R2"] = f"{_e3val('Oracle稳态窗(v5)', 'R2'):.3f}"
    T["E3_ORACLE_MAE"] = f"{_e3val('Oracle稳态窗(v5)', 'MAE'):.4f}"
    att = summ.get("attention", {})
    T["ATT_IOU_MEAN"] = f"{float(att.get('iou_mean', 0.0)):.3f}"
    T["ATT_IOU_STD"] = f"{float(att.get('iou_std', 0.0)):.3f}"
    T["ATT_MASS_MEAN"] = f"{float(att.get('mass_in_steady_mean', 0.0)):.3f}"
    T["ATT_CENTER_DIFF"] = f"{float(att.get('center_diff_mean', 0.0)):.3f}"
    ci_rows = []
    if len(ci_cov):
        gname = {"overall": "全部有效样本", "usable": "质量可用 (0)", "review": "需复核 (1)"}
        for _, r in ci_cov.iterrows():
            ci_rows.append([
                gname.get(str(r["group"]), esc(r["group"])), int(r["n"]),
                f"{float(r['nominal_coverage']) * 100:.0f}\\%",
                f"{float(r['empirical_coverage']) * 100:.1f}\\%（覆盖率实测）",
                f"{float(r['mean_width']):.4f}", f"{float(r['median_width']):.4f}",
                f"{float(r['mean_sigma']):.4f}",
            ])
    T["TABLE_UNCERTAINTY"] = table(
        "近似 90\\% 波动区间的覆盖率实测与区间宽度（分组 OOF，未按覆盖率调整区间宽度）", "tab:uncertainty",
        "@{}lcccccc@{}", ["分组", "n", "名义覆盖率", "覆盖率", "平均宽度", "中位宽度", "平均 $\\sigma$"],
        ci_rows, size="\\footnotesize") if ci_rows else ""
    T["TABLE_TEAM"] = team_block(team)[2]
    T["TABLE_TASKS"] = table(
        "任务矩阵定义（T1 主回归 + T2 辅助质量分类 + T3 可解释分析）", "tab:tasks", "@{}cp{2.6cm}p{4.3cm}p{3.0cm}p{2.9cm}@{}",
        ["编号", "任务", "输入", "输出 / 标签", "评估指标"], [
            ["T1（主）", "摩擦系数 $\\mu$ 回归", "8 通道$\\times$192 点时序 + 13 维上下文（或 96 维特征）", "连续 $\\mu$；v5 核心重算标签", "MAE、RMSE、$R^2$、MAPE、Spearman"],
            ["T2（辅）", "信号质量判别", "同一段多通道时序 / 特征", f"可用 / 需复核概率；{n_ok} vs {n_review}", "Accuracy、F1、ROC-AUC、PR-AUC"],
            ["T3（解释）", "注意力与误差分析", "训练后模型、注意力权重、特征", "注意力区间 vs v5 稳态 IoU；分族误差", "IoU、中心偏差、Spearman"],
        ], size="\\footnotesize", wide=False)
    T["TABLE_TARGETS"] = table(
        "可衡量目标与实测结果对照", "tab:targets", "@{}lccc@{}",
        ["指标", "立项参考目标", "实测结果（5 折分组 CV，均值$\\pm$标准差）", "说明"], [
            ["T1 MAE", "$\\le 0.015$", f"{summ['e1_best_mae']:.4f} $\\pm$ {summ['e1_best_mae_std']:.4f}", "最优集成模型"],
            ["T1 $R^2$", "$\\ge 0.90$", f"{summ['e1_best_r2']:.3f} $\\pm$ {summ['e1_best_r2_std']:.3f}",
             f"质量可用子集 $R^2={q_ok_r2:.3f}$" if q_ok_r2 is not None else "质量可用子集"],
            ["T2 正类 F1", "$\\ge 0.70$", f"{e5['F1_pos_mean'].max():.3f}",
             f"{best_f1_row['model']} 最优（argmax F1_pos）"],
            ["T2 ROC-AUC", "$\\ge 0.90$", f"{e5['ROC_AUC_mean'].max():.3f}",
             f"{best_auc_row['model']} 最优（argmax ROC_AUC）"],
            ["T3 注意力 IoU", "$\\ge 0.35$", f"{iou['iou'].mean():.3f} $\\pm$ {iou['iou'].std():.3f}", "PGAP-Net 稳态注意力"],
        ], size="\\small")
    mu_stats = audit["mu_stats"]
    T["TABLE_DATASET"] = table(
        f"清洗后数据集统计汇总（SHA256 去重后 {int(uniq_wave) if uniq_wave is not None else 229} 条独立波形）",
        "tab:dataset", "@{}lcc@{}",
        ["统计项", "数值", "说明"], [
            ["原始 CSV", f"{int(raw_n) if raw_n is not None else '—'}", "含重复副本与同名不同内容文件"],
            ["结果行去重 / 内容哈希去重",
             f"{int(uniq_records) if uniq_records is not None else '—'} / "
             f"{int(uniq_wave) if uniq_wave is not None else '—'}",
             f"删除 {int(exact_dup) if exact_dup is not None else '—'} 条完全重复行"],
            ["$\\mu$ 有效 / 质量可用 / 需复核",
             f"{int(mu_valid_n) if mu_valid_n is not None else '—'} / {n_ok} / {n_review}",
             f"需复核占 {ratio_txt}\\%"],
            ["实验族", f"{int(fam_n) if fam_n is not None else len(audit.get('family_counts', {}))}",
             "粗糙度重复、压强$\\times$温度、速度、组合等"],
            ["采样间隔 0.1 / 0.2 / 1.0 s",
             f"{dtc.get('0.1', '—')} / {dtc.get('0.2', '—')} / {dtc.get('1.0', '—')}",
             f"重采样统一到 {WIN_LEN} 点"],
            ["$\\mu$ 均值 / 标准差 / 中位数", f"{mu_stats['mean']:.4f} / {mu_stats['std']:.4f} / {mu_stats['50%']:.4f}", f"范围 {mu_stats['min']:.3f} -- {mu_stats['max']:.3f}"],
            ["特征维度", f"{int(feat_n) if feat_n is not None else len(feats.columns) - 1}",
             "力 58 + 惯性 25 + 上下文 13"],
        ], size="\\small")
    T["TABLE_LABELAUDIT"] = table(
        "三个标签版本的审计对照", "tab:labelaudit", "@{}p{3.7cm}cp{2.0cm}p{2.5cm}p{4.4cm}@{}",
        ["结果表", "生成时间", "唯一记录", "有效 / OK", "备注"], [
            [code("_v2_all.csv"), "2026-11-10", f"{int(la_v2_unique) if la_v2_unique is not None else '244'}",
             v2_ok_txt, "严格质量标记（CV 偏高/尖峰偏多/稀疏采样/样本不足/无稳态段等）"],
            [code("示例结果_全批.csv"), "2026-11-16", f"{int(la_v2_unique) if la_v2_unique is not None else '244'}",
             app_valid_txt, "事件式选窗；质量标记多为信息性说明"],
            ["v5 核心重算（本文采用）", "2026-11-17", "244 / 229", "$\\mu$ 有效 242（405/408 行）", "检出能力提升；8 条唯一记录带缺陷标记"],
        ], size="\\footnotesize")
    T["TABLE_FEATURES"] = table(
        "96 维特征分组与设计依据", "tab:features", "@{}p{2.5cm}cp{6.3cm}p{4.0cm}@{}",
        ["特征组", "维度", "代表特征", "设计依据"], [
            ["力信号形态与频域", "58", code("f_act_q10/q25/q50/q75") + "、f\\_mean、f\\_iqr、f\\_plateau\\_mu/cv/pos、f\\_spike\\_ratio、fft\\_low/mid/high\\_ratio 等", "动摩擦平台位于活跃段低分位；频域与尖峰比例反映平稳性"],
            ["惯性通道", "25", code("acc_ax/ay/az_mean/rms/maxabs/corr") + "、gyro\\_\\_rms/maxabs、inertia\\_force\\_est 等", "惯性修正与匀速判据；量化加速度/角速度异常"],
            ["工况上下文", "13", code("meta_n/dt/duration") + "、baseline/noise/snr、chan\\_acc/gyro/temp、temp\\_mean/start/end/drift/slope/std", "采样条件与温度场解释；缺失用掩码表示"],
        ], size="\\footnotesize")
    T["TABLE_CLASSICPARAMS"] = table(
        "经典 / 物理模型超参数设置", "tab:classicparams", "@{}p{3.2cm}p{7.6cm}p{2.8cm}@{}",
        ["模型", "主要超参数", "备注"], [
            ["Ridge", "QuantileTransformer + Ridge($\\alpha=1.0$)", "线性基线"],
            ["SVR", "QuantileTransformer + SVR($C=1.0,\\ \\epsilon=0.01$, RBF)", "核方法基线"],
            ["KNN", "QuantileTransformer + KNeighbors($k=7$, distance)", "近邻基线"],
            ["RandomForest", "n\\_estimators=500, min\\_samples\\_leaf=2, max\\_features=sqrt", "表格强基线"],
            ["ExtraTrees", "n\\_estimators=500, min\\_samples\\_leaf=2, max\\_features=sqrt", "随机森林变体"],
            ["HistGradientBoosting", "max\\_iter=300, lr=0.05, max\\_depth=4, min\\_samples\\_leaf=5, l2=1.0", "直方图 GBDT"],
            ["GBR-Huber", "n\\_estimators=300, lr=0.03, max\\_depth=2, subsample=0.9, loss=huber", "全特征稳健提升树"],
            ["MLP", "QuantileTransformer + (64,32), $\\alpha=10^{-2}$, early\\_stopping", "表格神经网络"],
            ["Physics-Huber", "HuberRegressor($\\epsilon=1.35,\\ \\alpha=10^{-3}$)，输入 $f_{act,q10}/q25/q50$", "本文物理先验模型（4 参数）"],
            ["集成模型", f"{w_ph:g}$\\times$Physics-Huber + {w_gb:g}$\\times$GBR-Huber", "本文最优模型"],
        ], size="\\footnotesize")
    T["TABLE_DEEPPARAMS"] = table(
        "深度时序模型结构与参数量", "tab:deepparams", "@{}p{2.0cm}p{9.9cm}c@{}",
        ["模型", "结构要点", "参数量"], [
            ["1D-CNN", "Conv1D(8$\\rightarrow$32,k=5)+BN+GELU $\\rightarrow$ ResBlock(32$\\rightarrow$64,k=5) $\\rightarrow$ ResBlock(64$\\rightarrow$128,k=3) $\\rightarrow$ 全局平均池化+上下文 $\\rightarrow$ MLP", "126,561"],
            ["BiGRU", "输入 (B,192,8) $\\rightarrow$ 双向 GRU(hidden=48) $\\rightarrow$ 时间平均池化+上下文 $\\rightarrow$ MLP", "23,809"],
            ["CNN-BiGRU", "Conv1D(8$\\rightarrow$32,k=5) $\\rightarrow$ ResBlock(32$\\rightarrow$64,k=5) $\\rightarrow$ 双向 GRU(64$\\rightarrow$48) $\\rightarrow$ 平均池化+上下文 $\\rightarrow$ MLP", "74,529"],
            ["PGAP-Net", "共享编码器（Stem 32 + 3 个残差膨胀卷积 64，dilation 1/2/4）；稳态分割头 Conv1D(64$\\rightarrow$1)；物理读数层 $\\mu=\\sum\\alpha(F-b)/N$；质量多任务头", "89,634"],
        ], size="\\footnotesize")
    T["TABLE_PGAPPARAMS"] = table(
        "PGAP-Net 关键模块与训练参数", "tab:pgapparams", "@{}p{2.7cm}p{6.8cm}p{3.8cm}@{}",
        ["参数 / 模块", "设置", "说明"], [
            ["输入序列", "8 通道 $\\times$ 192 点；上下文 13 维", "整记录时间归一化重采样"],
            ["编码器", "Residual Dilated Conv1D $\\times$3（64 通道，dilation 1/2/4）", "感受野覆盖数十个时间步"],
            ["分割 / 注意力", "Conv1D(64$\\rightarrow$1)，sigmoid 后归一化；弱监督 BCE + Dice", "以 v5 稳态区间作为辅助标签"],
            ["物理读数", "$\\mu=\\sum_t\\alpha_t\\cdot((F_t-b)/N)$", "无自由回归参数"],
            ["质量头", "Linear(77$\\rightarrow$64) $\\rightarrow$ GELU $\\rightarrow$ Dropout(0.2) $\\rightarrow$ Linear(64$\\rightarrow$1)", "与主任务共享编码器"],
            ["优化器 / 学习率", "AdamW，lr=$1.5\\times10^{-3}$，weight decay=$1\\times10^{-4}$，cosine 退火", "稳定训练"],
            ["Batch / Epoch / 早停", "batch=32，最多 120 epoch，patience=20（监控内层验证 MAE）", "小样本友好"],
            ["随机种子 / 设备", "42（外层 5 折）；PyTorch 2.14.1，CUDA 优先、CPU 回退", "可复现"],
        ], size="\\footnotesize")
    T["TABLE_EXPERIMENTS"] = table(
        "E1--E6 实验矩阵", "tab:experiments", "@{}cp{2.6cm}p{7.6cm}p{3.0cm}@{}",
        ["编号", "实验组", "对比内容", "目的"], [
            ["E1", "主任务模型对比", "物理基线 B0-simple + 10 个经典/物理/集成模型 + 4 个深度时序模型", "找到最优模型并量化物理特征与深度模型差距"],
            ["E2", "输入消融", "仅力信号 / +惯性 / +上下文 / 全部特征 / 仅上下文（RF，5 折$\\times$3 种子）", "分析不同特征组贡献"],
            ["E3", "注意力消融", "均匀注意力 vs PGAP-Net 学习注意力 vs Oracle 稳态窗", "验证稳态定位对读数的决定性作用"],
            ["E4", "评估协议与标签", "随机 KFold vs 分组 StratifiedGroupKFold vs 留一族外推；三版本标签审计", "检验数据泄漏与标签噪声影响"],
            ["E5", "质量判别对比", "Logistic / RF / ExtraTrees / HGB / 无监督 IsolationForest / QualityCNN", "评估质量门可行性"],
            ["E6", "可解释与误差分析", "注意力 IoU、误差按质量/实验族、物理特征依赖、RF 特征重要性", "解释模型依据与失败模式"],
        ], size="\\footnotesize")
    T["TABLE_E1"] = table(
        "E1 全部模型主任务结果（5 折分组交叉验证，按 MAE 排序；指标为均值$\\pm$标准差）", "tab:e1",
        "@{}c>{\\raggedright\\arraybackslash}p{5.5cm}>{\\centering\\arraybackslash}p{2.55cm}>{\\centering\\arraybackslash}p{2.55cm}>{\\raggedright\\arraybackslash}p{2.2cm}@{}",
        ["排名", "模型", "MAE", "$R^2$", "类别"],
        [[i + 1, esc(r["model"]),
          (f"{r['MAE_mean']:.4f}$\\pm${r['MAE_std']:.4f}" if pd.notna(r["MAE_std"]) else f"{r['MAE_mean']:.4f}"),
          (f"{r['R2_mean']:.3f}$\\pm${r['R2_std']:.3f}" if pd.notna(r["R2_std"]) else f"{r['R2_mean']:.3f}"),
          ("经典/集成" if r["family"] == "经典/物理/集成" else esc(r["family"]))] for i, (_, r) in enumerate(e1.iterrows())],
        size="\\footnotesize")
    T["TABLE_E2"] = table(
        "E2 输入消融结果（RandomForest，5 折 $\\times$ 3 种子）", "tab:e2", "@{}lccc@{}",
        ["输入特征组", "特征数", "MAE", "$R^2$"],
        [[esc(r["subset"]), int(r["n_features"]), f"{r['MAE_mean']:.4f} $\\pm$ {r['MAE_std']:.4f}", f"{r['R2_mean']:.3f} $\\pm$ {r['R2_std']:.3f}"]
         for _, r in e2.iterrows()], size="\\small")
    def e3_order(name):
        if "均匀" in name: return 0
        if "Oracle" in name: return 2
        return 1
    e3 = e3.assign(_ord=[e3_order(x) for x in e3["attention"]]).sort_values("_ord")
    T["TABLE_E3"] = table(
        "E3 注意力机制消融（物理读数层固定）", "tab:e3", "@{}lcccc@{}",
        ["注意力方式", "MAE", "RMSE", "$R^2$", "相关系数"],
        [[esc(r["attention"]), f"{r['MAE']:.4f}", f"{r['RMSE']:.4f}", f"{r['R2']:.3f}", f"{r['corr']:.3f}"]
         for _, r in e3.iterrows()], size="\\small")
    T["TABLE_E4PROTOCOL"] = table(
        "E4 评估协议对比（RandomForest）", "tab:e4protocol", "@{}p{6.6cm}ccc@{}",
        ["评估协议", "MAE", "RMSE", "$R^2$"],
        [[esc(r["protocol"]), f"{r['MAE_mean']:.4f}", f"{r['RMSE_mean']:.4f}", f"{r['R2_mean']:.3f}"]
         for _, r in e4p.iterrows()], size="\\footnotesize")
    lofo = e4f[e4f["protocol"].str.startswith("留一族")].copy()
    lofo["family"] = lofo["protocol"].str.replace("留一族外推:", "", regex=False)
    lofo = lofo.groupby("family").agg(MAE=("MAE", "mean"), R2=("R2", "mean")).reset_index()
    fam_n = ds["实验族"].value_counts().to_dict()
    lofo["n"] = lofo["family"].map(lambda x: fam_n.get(x, 0))
    lofo = lofo.sort_values("MAE")
    T["TABLE_E4LOFO"] = table(
        "E4 留一族外推结果（按实验族，RandomForest）", "tab:e4lofo", "@{}lccc@{}",
        ["留出实验族", "样本数", "MAE", "$R^2$"],
        [[esc(r["family"]), int(r["n"]), f"{r['MAE']:.4f}", f"{r['R2']:.3f}"] for _, r in lofo.iterrows()], size="\\small")
    qrows = [[esc(r["model"]), f"{r['Accuracy_mean']:.3f}", f"{r['F1_pos_mean']:.3f}", f"{r['F1_macro_mean']:.3f}",
              f"{r['ROC_AUC_mean']:.3f}", f"{r['PR_AUC_mean']:.3f}"] for _, r in e5.iterrows()]
    if e5ds is not None and len(e5ds):
        qr = e5ds.iloc[0]
        qrows.append(["QualityCNN（深度，3 种子均值±标准差）",
                      f"{qr['Accuracy_mean']:.3f}$\\pm${qr['Accuracy_std']:.3f}",
                      f"{qr['F1_pos_mean']:.3f}$\\pm${qr['F1_pos_std']:.3f}",
                      f"{qr['F1_macro_mean']:.3f}$\\pm${qr['F1_macro_std']:.3f}",
                      f"{qr['ROC_AUC_mean']:.3f}$\\pm${qr['ROC_AUC_std']:.3f}",
                      f"{qr['PR_AUC_mean']:.3f}$\\pm${qr['PR_AUC_std']:.3f}"])
    else:
        qrows.append(["QualityCNN（深度）", f"{e5dp['Accuracy']:.3f}", f"{e5dp['F1_pos']:.3f}", f"{e5dp['F1_macro']:.3f}",
                      f"{e5dp['ROC_AUC']:.3f}", f"{e5dp['PR_AUC']:.3f}"])
    T["TABLE_E5"] = table(
        "E5 信号质量分类结果（5 折分组 CV；深度为 5 折 OOF）", "tab:e5", "@{}lccccc@{}",
        ["模型", "Accuracy", "F1$_{\\text{pos}}$", "F1$_{\\text{macro}}$", "ROC-AUC", "PR-AUC"],
        qrows, size="\\small")
    T["TABLE_ERRQUALITY"] = table(
        "集成模型按质量标签分层的误差", "tab:errquality", "@{}lcccc@{}",
        ["质量标签", "样本数", "MAE", "RMSE", "$R^2$"],
        [[("可用 (0)" if int(r["quality_label"]) == 0 else "需复核 (1)"), int(r["n"]), f"{r['MAE']:.4f}",
          f"{r['RMSE']:.4f}", f"{r['R2']:.3f}"] for _, r in by_q.iterrows()], size="\\small")
    T["TABLE_ERRFAMILY"] = table(
        "E6 集成模型按实验族的误差分析", "tab:errfamily", "@{}lcccc@{}",
        ["实验族", "样本数", "MAE", "$R^2$", "平均偏差"],
        [[esc(r["实验族"]), int(r["n"]), f"{r['MAE']:.4f}", (f"{r['R2']:.3f}" if pd.notna(r["R2"]) else "—"),
          f"{r['bias']:+.4f}"] for _, r in by_fam.iterrows()], size="\\footnotesize")
    T["TABLE_IMPROVE"] = table(
        "具体可执行的改进建议", "tab:improve", "@{}cp{10.6cm}p{2.8cm}@{}",
        ["序号", "改进措施（可直接执行）", "预期改进方向"], [
            ["1", "补充多金属（304 不锈钢/纯铜/纯铁/铍铜）与更密集温度、速度、压强、粗糙度工况数据，并同步记录完整 Ra、转速、质量等元数据", "扩大样本多样性与分组外推能力"],
            ["2", "引入冰摩擦物理本构约束（Arrhenius 温度项、犁沟项、Stribeck 速度关系、压力熔化）作为特征、正则项或物理读数先验", "提升少样本与未见工况外推可信度"],
            ["3", "将均匀/Oracle 差距转化为更强稳态定位模型：多尺度窗口候选 + 排序学习；探索 IcesAEs、PUTany、ML-Tribo 等外部数据迁移", "提升注意力 IoU 与 $\\mu$ 读数，逼近 Oracle"],
            ["4", "质量标签升级为多标签缺陷分类 + 仪器不确定度融合；引入共形预测/集成不确定度并主动学习挑选下一次实验点", "提高质量门可靠性，降低实验成本"],
            ["5", "将轻量特征模型与 PGAP-Net 蒸馏为边缘模型，接入 ESP32/滑台装置实现在线实时读数与质量预警", "从离线研究走向装置端应用"],
        ], size="\\footnotesize")
    T["TABLE_CODEFILES"] = table(
        "代码与数据文件清单（位于 02\\_代码/）", "tab:codefiles", "@{}p{5.5cm}p{9.5cm}@{}",
        ["路径", "功能说明"], [
            [code("src/io_utils.py"), "原始 CSV 的 GBK/UTF-8 稳健读取与列名标准化"],
            [code("src/features.py"), "96 维特征提取（力形态/频域/惯性/温度/物理先验）"],
            [code("src/data_build.py"), "SHA256 去重、v5 标签重算、重采样、特征与审计输出"],
            [code("src/models_classic.py"), "E1/E2/E4/E5 经典模型、输入消融、协议对比与质量分类"],
            [code("src/deep_models.py"), "1D-CNN / BiGRU / CNN-BiGRU 主实验与 QualityCNN"],
            [code("src/pgap_net.py"), "PGAP-Net 稳态分割注意力 + 物理读数 + 质量多任务"],
            [code("src/interpret.py"), "E6 注意力 IoU、误差分析、物理依赖与结果汇总"],
            [code("src/make_figures.py"), "出版级报告/PPT 图表重绘脚本"],
            [code("src/inference.py"), "模型集成与 PGAP-Net 5 折推理封装"],
            [code("src/motion3d.py"), "基于 CSV 的名义位移/微动重建（Plotly 三维场景与运动学摘要）"],
            [code("src/desktop_theme.py"), "桌面版液态玻璃视觉系统与自绘组件（玻璃卡片、波浪图、环形图、直方图、水平条）"],
            [code("src/desktop_app.py"), "FrictionLab AI 本地桌面工作台（PyQt5；智能读数/批量分析/数据总览/模型说明；QThread 后台加载与推理、快捷键）"],
            [code("src/motion3d_pane.py"), "CSV 实时 3D 运动视口：Cycles 背景板/透明滑块/倒影 + 固定机位直线稳定滑行、实时阴影、辉光与冰尘"],
            [code("src/blender_scene.py, prepare_blender_motion.py"), "Blender 5.3 场景脚本：视口素材（--mode viewport）与参考影片（Cycles OptiX，150 帧 720p）"],
            [code("src/make_viewport_assets.py, make_ppt_assets.py"), "视口素材后期（辉光/裁切/倒影/元数据）与 PPT 背景、截图、E1/E5/E6 定制图表"],
            [code("src/core/, tests/, packaging/"), "共享规则/预处理/指标视图（core）、pytest 回归（tests）、PyInstaller 打包与版本信息（packaging）"],
            [code("src/legacy/streamlit_app.py"), "归档的旧版 Streamlit 网页演示（诊断规则委托 core.rules）"],
            [code("src/build_report_latex.py"), "LaTeX 报告生成与编译脚本（默认匿名公开版；--personal 生成署名提交版）"],
            [code("src/build_ppt.py"), "汇报 PPT 生成脚本（默认匿名公开版；--personal 生成署名提交版）"],
            [code("assets/"), "Blender 参考影片/海报/视口素材、CC0 HDRI/PBR 贴图、Inter 字体、3D 玻璃图标与虚化背景"],
            [code("data/raw/"), "229 个去重后的原始波形（000.csv--228.csv）及 raw\\_manifest.csv"],
            [code("data/dataset.csv, features.csv, windows.npz"), "处理后的标签/元数据、特征矩阵与重采样张量"],
            [code("outputs/models/, metrics/, predictions/, figures/, audit/"), "模型权重、指标、OOF 预测、图表与审计产物"],
        ], size="\\footnotesize")
    T["TABLE_ENV"] = table(
        "复现环境与配置", "tab:env", "@{}p{3.0cm}p{12.0cm}@{}",
        ["项目", "说明"], [
            ["操作系统 / Python", "Windows 11；Python 3.12（Anaconda）"],
            ["核心依赖", "torch 2.14.1（CUDA 可用）、onnxruntime 1.20.1、scikit-learn 1.5.1、pandas 2.2.2、numpy 1.26.4、scipy 1.13.1、matplotlib 3.9.2、plotly 5.24.1、PyQt5 5.15.10、joblib、python-docx、python-pptx；pytest 7.4.4、ruff、PyInstaller 6.22（独立打包）；Blender 5.3（Cycles OptiX GPU）用于参考影片渲染"],
            ["随机种子", "42、2025、2026（经典模型 3 seeds；深度模型 seed=42，折内 seed=42+fold）"],
            ["数据版本", f"原始 {int(raw_n) if raw_n is not None else '—'} CSV；SHA256 去重 "
                          f"{int(uniq_wave) if uniq_wave is not None else '—'} 条；v5 标签重算文件 data/labels\\_v5.csv"],
            ["输出与日志", "outputs/metrics/*.csv、outputs/predictions/*.csv/npz、outputs/models/*.joblib/pt、outputs/figures/*.png、outputs/audit/*.json"],
            ["复现差异", "GPU 非确定性算子可能使深度模型末位小数有微小波动；经典模型可完全复现"],
        ], size="\\footnotesize")

    # 特征清单（完整 96 维分组）
    fcols = [c for c in feats.columns if c != "id"]
    inertia = [c for c in fcols if c.startswith(("acc_", "gyro_", "inertia_")) or c in ("w_acc_rms_max", "w_gyro_rms_max")]
    context = [c for c in fcols if c.startswith(("meta_", "chan_", "temp_"))]
    force = [c for c in fcols if c not in inertia and c not in context]
    def fmt_list(cols):
        return "，".join(r"\texttt{" + esc(c) + "}" for c in cols)
    feat_tex = (
        f"\\paragraph{{力信号特征（{len(force)} 维）：}}{fmt_list(force)}。\n\n"
        f"\\paragraph{{惯性通道特征（{len(inertia)} 维）：}}{fmt_list(inertia)}。\n\n"
        f"\\paragraph{{工况上下文特征（{len(context)} 维）：}}{fmt_list(context)}。\n"
    )
    T["FEATURE_LIST"] = feat_tex
    T["TABLE_CODEFILES"] = T["TABLE_CODEFILES"]
    return T


def compile_latex(work_dir: Path, out_pdf: Path):
    for i in range(3):
        r = subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"],
                           cwd=str(work_dir), capture_output=True, timeout=240)
        out = (r.stdout or b"").decode("utf-8", errors="ignore")
        if r.returncode != 0:
            print(f"[xelatex pass {i+1} FAILED rc={r.returncode}]")
            print(out[-2500:])
            return None
    pdf = work_dir / "main.pdf"
    if not pdf.exists():
        print("[error] main.pdf not generated")
        return None
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(pdf, out_pdf)
    print("[saved]", out_pdf, round(out_pdf.stat().st_size / 1e6, 2), "MB")
    return out_pdf


def build(personal: bool = False):
    # 公开版（personal=False）强制匿名，绝不读取本地署名文件
    team = load_team(allow_local=personal)
    if personal and not team["personal"]:
        print("[skip] 未找到 02_代码/team_local.json，无法生成署名版")
        return None
    if personal:
        work = HW / "07_临时文件" / "latex_personal"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        copy_figs(work / "figures")
        out_pdf = SUBMIT / f"01_大作业报告_{team['file_names']}.pdf"
    else:
        work = LATEX
        work.mkdir(parents=True, exist_ok=True)
        copy_figs(LFIG)
        out_pdf = REPORT / "FrictionLabAI_大作业报告.pdf"
    tpl = TEMPLATE.read_text(encoding="utf-8")
    tables = build_tables(team)
    cover, intro, _ = team_block(team)
    tables["PDFAUTHOR"] = team["pdf_author"]
    tables["TEAM_COVER"] = cover
    tables["TEAM_INTRO"] = intro
    for k, v in tables.items():
        tpl = tpl.replace(f"%%{k}%%", v)
    import re
    left = re.findall(r"%%[A-Z0-9_]+%%", tpl)
    if left:
        print("[warn] unreplaced placeholders:", set(left))
    (work / "main.tex").write_text(tpl, encoding="utf-8")
    print("[tex]", work / "main.tex")
    pdf = compile_latex(work, out_pdf)
    if personal and pdf is not None:
        zpath = SUBMIT / "01_大作业报告_LaTeX源码.zip"
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
            z.write(work / "main.tex", "main.tex")
            for f in sorted((work / "figures").glob("*.png")):
                z.write(f, f"figures/{f.name}")
        print("[saved]", zpath)
    return pdf


def main():
    personal = "--personal" in sys.argv
    build(personal=personal)
    if not personal and load_team()["personal"]:
        build(personal=True)


if __name__ == "__main__":
    main()
