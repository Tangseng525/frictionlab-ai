# -*- coding: utf-8 -*-
"""单次读数小报告导出：直接消费 `PredictPage.snapshot_payload()`，不另起数据源。

提供 Markdown 与独立 HTML 两种可读格式，供现场留档、粘贴或打印。
"""
from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Dict, List


def _fmt(v: Any, nd: int = 4, dash: str = "—") -> str:
    try:
        if v is None:
            return dash
        f = float(v)
        if f != f:  # NaN
            return dash
        return f"{f:.{nd}f}"
    except Exception:
        return dash


def _pct(v: Any, nd: int = 1) -> str:
    try:
        if v is None:
            return "—"
        f = float(v)
        if f != f:
            return "—"
        return f"{f * 100:.{nd}f}%"
    except Exception:
        return "—"


def _top_contrib(payload: Dict) -> List[Dict]:
    contrib = payload.get("feature_sensitivity") or {}
    items = [{"feature": str(k), "delta": float(v)} for k, v in contrib.items()
             if isinstance(v, (int, float)) and v == v]
    items.sort(key=lambda x: abs(x["delta"]), reverse=True)
    return items[:5]


def _summary_rows(payload: Dict) -> List[tuple[str, str]]:
    pred = payload.get("prediction") or {}
    quality = payload.get("quality") or {}
    unc = payload.get("uncertainty") or {}
    ood = payload.get("ood") or {}
    sig = payload.get("signal") or {}
    label = payload.get("label") or {}
    steady = payload.get("steady") or {}
    rows = [
        ("来源", str(payload.get("source") or "—")),
        ("样例 ID", str(payload.get("sample_id") or "—")),
        ("正压力 N", f"{_fmt(payload.get('normal_force_N'), 2)} N"),
        ("集成 μ", _fmt(pred.get("mu_ensemble"))),
        ("分量模型", f"Physics-Huber {_fmt(pred.get('physics_huber'))} ｜ GBR-Huber {_fmt(pred.get('gbr_huber'))} "
                    f"｜ RandomForest {_fmt(pred.get('random_forest'))} ｜ PGAP-Net {_fmt(pred.get('pgap_net'))}"),
        ("集成权重", str(pred.get("weights") or "—")),
        ("质量风险概率", _pct(quality.get("risk_probability"))),
        ("质量判定", str(quality.get("verdict") or "—")),
        ("分量风险", f"RandomForest {_pct(quality.get('risk_rf'))} ｜ PGAP-Net 质量头 {_pct(quality.get('risk_pgap'))}"),
        ("近似 90% 区间", f"[{_fmt(unc.get('lo'))}, {_fmt(unc.get('hi'))}]（σ={_fmt(unc.get('sigma'))}，"
                         f"分量分歧 σ={_fmt(unc.get('component_std'))}，覆盖率实测 "
                         f"{_pct(unc.get('coverage_measured'))}，名义 90%）"),
        ("OOD 提示", f"{ood.get('label', '—')}（超界特征占比 {_pct(ood.get('out_frac'))}）"),
        ("稳态区间", (f"{_fmt(steady.get('start_s'), 1)}–{_fmt(steady.get('end_s'), 1)} s ｜ "
                     f"注意力稳态质量占比 {_pct(steady.get('mass_frac'))}")
                    if steady.get("available") else "不可用"),
        ("信号", f"基线 {_fmt(sig.get('baseline_N'))} N ｜ dt {_fmt(sig.get('dt_s'), 2)} s ｜ "
                f"时长 {_fmt(sig.get('duration_s'), 1)} s ｜ 原始 {sig.get('n_points', '—')} 点 / "
                f"重采样 {sig.get('resampled_points', '—')} 点"),
    ]
    if label.get("mu") is not None:
        rows.append(("标签对照", f"标签 μ={_fmt(label.get('mu'))} ｜ v5 质量标签={label.get('quality_label')}"))
    return rows


def render_markdown(payload: Dict) -> str:
    """把 snapshot_payload 渲染为可读 Markdown 小报告。"""
    pred = payload.get("prediction") or {}
    quality = payload.get("quality") or {}
    lines = [
        "# FrictionLab AI 单次读数报告",
        "",
        f"- 生成时间：{payload.get('generated_at', '—')}",
        f"- 读数 μ：**{_fmt(pred.get('mu_ensemble'))}** ｜ 质量判定：**{quality.get('verdict', '—')}** "
        f"（风险概率 {_pct(quality.get('risk_probability'))}）",
        "",
        "## 读数摘要",
        "",
        "| 项目 | 值 |",
        "| --- | --- |",
    ]
    for key, val in _summary_rows(payload):
        lines.append(f"| {key} | {val.replace('|', '/')} |")
    diags = quality.get("diagnostics") or []
    lines += ["", "## 自动诊断", ""]
    if diags:
        for d in diags:
            lines.append(f"- **[{d.get('sev', 'ok')}] {d.get('title', '')}**：{d.get('text', '')}")
    else:
        lines.append("- 无诊断条目")
    sens = _top_contrib(payload)
    if sens:
        lines += ["", "## Top 特征敏感度（局部置换）", "", "| 特征 | Δμ |", "| --- | --- |"]
        for it in sens:
            lines.append(f"| {it['feature']} | {it['delta']:+.5f} |")
    thr = payload.get("thresholds") or {}
    lines += ["", "## 口径与边界", "",
              f"- 质量阈值：{thr.get('rule', '—')}",
              f"- 规则来源：{thr.get('source', '—')}",
              f"- 说明：{payload.get('note', '—')}", ""]
    return "\n".join(lines)


def render_html(payload: Dict) -> str:
    """把 snapshot_payload 渲染为独立 HTML 小报告（内联样式，可离线打开/打印）。"""
    pred = payload.get("prediction") or {}
    quality = payload.get("quality") or {}
    diags = quality.get("diagnostics") or []
    sens = _top_contrib(payload)
    esc = html.escape
    rows = "".join(
        f"<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in _summary_rows(payload))
    diag_html = "".join(
        f"<li class='sev-{esc(str(d.get('sev', 'ok')))}'><b>{esc(str(d.get('title', '')))}</b>"
        f"<span>{esc(str(d.get('text', '')))}</span></li>" for d in diags) or "<li>无诊断条目</li>"
    sens_html = ""
    if sens:
        sens_rows = "".join(
            f"<tr><td>{esc(it['feature'])}</td><td class='num'>{it['delta']:+.5f}</td></tr>" for it in sens)
        sens_html = (f"<h2>Top 特征敏感度（局部置换）</h2>"
                     f"<table><thead><tr><th>特征</th><th>Δμ</th></tr></thead><tbody>{sens_rows}</tbody></table>")
    thr = payload.get("thresholds") or {}
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>FrictionLab AI 单次读数报告</title>
<style>
  :root {{ color-scheme: light; }}
  body {{ font-family: "Inter", "Microsoft YaHei", "PingFang SC", system-ui, sans-serif;
         margin: 0; padding: 32px; background: #f4f8fb; color: #0f2433; line-height: 1.55; }}
  main {{ max-width: 880px; margin: 0 auto; background: #fff; border-radius: 16px; padding: 28px 32px;
          box-shadow: 0 8px 30px rgba(15, 36, 51, 0.08); }}
  h1 {{ font-size: 22px; margin: 0 0 4px; }}
  h2 {{ font-size: 15px; margin: 26px 0 8px; color: #0b5b73; border-bottom: 1px solid #e2ecf2; padding-bottom: 4px; }}
  .meta {{ color: #55707f; font-size: 12px; }}
  .headline {{ display: flex; gap: 16px; flex-wrap: wrap; margin: 16px 0 4px; }}
  .card {{ flex: 1 1 220px; border: 1px solid #dce9f0; border-radius: 12px; padding: 12px 16px; background: #f8fbfd; }}
  .card .k {{ font-size: 12px; color: #55707f; }}
  .card .v {{ font-size: 26px; font-weight: 700; color: #073b4c; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ text-align: left; padding: 7px 10px; border-bottom: 1px solid #edf3f7; vertical-align: top; }}
  th {{ width: 160px; color: #46606f; font-weight: 600; white-space: nowrap; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  ul {{ margin: 6px 0; padding-left: 18px; font-size: 13px; }}
  li span {{ display: block; color: #46606f; }}
  li.sev-warn b {{ color: #b45309; }}
  li.sev-danger b {{ color: #b91c1c; }}
  li.sev-ok b {{ color: #047857; }}
  footer {{ margin-top: 24px; font-size: 11.5px; color: #6a8291; }}
  @media print {{ body {{ background: #fff; padding: 0; }} main {{ box-shadow: none; }} }}
</style>
</head>
<body>
<main>
  <h1>FrictionLab AI 单次读数报告</h1>
  <div class="meta">生成时间：{esc(str(payload.get('generated_at', '—')))} ｜ 本地推理，数据不出本机</div>
  <div class="headline">
    <div class="card"><div class="k">集成摩擦系数 μ</div><div class="v">{_fmt(pred.get('mu_ensemble'))}</div></div>
    <div class="card"><div class="k">质量判定</div><div class="v">{esc(str(quality.get('verdict', '—')))}</div>
      <div class="k">风险概率 {_pct(quality.get('risk_probability'))}</div></div>
  </div>
  <h2>读数摘要</h2>
  <table><tbody>{rows}</tbody></table>
  <h2>自动诊断</h2>
  <ul>{diag_html}</ul>
  {sens_html}
  <h2>口径与边界</h2>
  <table><tbody>
    <tr><th>质量阈值</th><td>{esc(str(thr.get('rule', '—')))}</td></tr>
    <tr><th>规则来源</th><td>{esc(str(thr.get('source', '—')))}</td></tr>
    <tr><th>说明</th><td>{esc(str(payload.get('note', '—')))}</td></tr>
  </tbody></table>
  <footer>FrictionLab AI · 单次读数报告由 snapshot_payload 直接生成，指标口径与界面/JSON 导出一致。</footer>
</main>
</body>
</html>
"""


def render_report(payload: Dict, suffix: str) -> str:
    """按文件后缀选择 Markdown / HTML 渲染。"""
    s = suffix.lower()
    if s in (".md", ".markdown"):
        return render_markdown(payload)
    return render_html(payload)


def write_report(payload: Dict, path: Path | str) -> Path:
    p = Path(path)
    p.write_text(render_report(payload, p.suffix), encoding="utf-8")
    return p
