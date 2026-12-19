# -*- coding: utf-8 -*-
"""FrictionLab AI 交互工作台（Streamlit）。

启动：streamlit run src/app.py
"""
from __future__ import annotations

import datetime
import json
import sys
import tempfile
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
sys.path.insert(0, str(SRC))
from inference import InferenceEngine, read_sensor_csv  # noqa: E402
from io_utils import read_sensor_csv_bytes  # noqa: E402
from motion3d import build_motion_figure  # noqa: E402

st.set_page_config(page_title="FrictionLab AI", page_icon=None, layout="wide", initial_sidebar_state="expanded")

COLORS = {
    "primary": "#0E7490", "secondary": "#0EA5E9", "accent": "#D97706",
    "bg": "#F2F6FA", "fg": "#0B1F33", "card": "#FFFFFF", "muted": "#E6EEF5",
    "muted_fg": "#52657A", "border": "#DCE6EF", "destructive": "#B91C1C",
    "success": "#0F766E", "violet": "#6D5BD0", "navy": "#0B2C47",
    "cyan": "#22D3EE", "ice": "#E0F2FE",
}

st.markdown(f"""
<style>
html, body, [class*="css"], .stApp {{
    font-family: 'Segoe UI', 'Microsoft YaHei', 'PingFang SC', sans-serif;
    color: {COLORS['fg']};
}}
.stApp {{
    background: radial-gradient(1100px 520px at 88% -8%, #DDEFFA 0%, rgba(221,239,250,0) 60%),
                linear-gradient(180deg, #F4F9FC 0%, #EEF4F9 100%);
}}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ max-width: 1380px; padding-top: 1.25rem !important; padding-bottom: 3rem !important; }}
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #061E30 0%, #0B3B60 62%, #0E4F6E 100%);
    border-right: none;
}}
section[data-testid="stSidebar"] > div {{ padding-top: 1.15rem; }}
section[data-testid="stSidebar"] .stRadio > div {{ gap: 4px; }}
section[data-testid="stSidebar"] .stRadio label {{
    padding: 10px 12px; border-radius: 9px; margin: 1px 0; cursor: pointer;
    transition: background .18s ease, transform .18s ease;
}}
section[data-testid="stSidebar"] .stRadio label:hover {{ background: rgba(255,255,255,.08); }}
section[data-testid="stSidebar"] .stRadio label p {{ color: #CFE8F5 !important; font-size: 14px; font-weight: 500; letter-spacing: .01em; }}
section[data-testid="stSidebar"] .stRadio label:has(input:checked) {{
    background: linear-gradient(90deg, rgba(34,211,238,.22), rgba(34,211,238,.06));
    box-shadow: inset 3px 0 0 #22D3EE;
}}
section[data-testid="stSidebar"] .stRadio label:has(input:checked) p {{ color: #FFFFFF !important; font-weight: 700; }}
section[data-testid="stSidebar"] hr {{ border-color: rgba(255,255,255,.14); }}
section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{ color: #B9D6E6; }}
.fl-brand {{ padding: 4px 2px 16px 2px; margin-bottom: 10px; border-bottom: 1px solid rgba(255,255,255,.12); }}
.fl-brand .mark {{ display: flex; align-items: center; gap: 10px; }}
.fl-brand .logo {{
    width: 34px; height: 34px; border-radius: 9px; display: flex; align-items: center; justify-content: center;
    background: linear-gradient(135deg, #22D3EE, #0E7490); color: #06202F;
    font-family: 'Bahnschrift', 'Segoe UI', sans-serif; font-weight: 700; font-size: 15px;
    box-shadow: 0 4px 14px rgba(34,211,238,.28);
}}
.fl-brand .name {{ font-size: 21px; font-weight: 700; color: #FFFFFF; letter-spacing: -.01em; }}
.fl-brand .sub {{ font-size: 11.5px; color: #9FC3D9; margin-top: 5px; line-height: 1.55; }}
.fl-side-card {{
    background: rgba(255,255,255,.06); border: 1px solid rgba(255,255,255,.12); border-radius: 10px;
    padding: 10px 12px; margin-top: 8px; font-size: 11.5px; color: #C9E3F2 !important; line-height: 1.65;
}}
.fl-side-status {{
    display: inline-flex; align-items: center; gap: 6px; margin-top: 10px; padding: 4px 10px;
    border-radius: 999px; background: rgba(16,185,129,.16); color: #6EE7B7;
    font-size: 11.5px; font-weight: 600; border: 1px solid rgba(16,185,129,.3);
}}
.fl-side-status::before {{
    content: ""; width: 6px; height: 6px; border-radius: 50%; background: #34D399; box-shadow: 0 0 8px #34D399;
}}
.fl-hero-head {{
    position: relative; overflow: hidden; margin: 0 0 16px 0; padding: 24px 28px 22px 28px; border-radius: 18px;
    background: linear-gradient(118deg, #071E30 0%, #0B3B60 54%, #0E7490 100%);
    box-shadow: 0 14px 32px rgba(11,44,71,.18);
}}
.fl-hero-head::after {{
    content: ""; position: absolute; right: -70px; top: -110px; width: 340px; height: 340px; border-radius: 50%;
    background: radial-gradient(circle, rgba(34,211,238,.28) 0%, rgba(34,211,238,0) 68%); pointer-events: none;
}}
.fl-hero-head .eyebrow {{ font-size: 11px; letter-spacing: .16em; text-transform: uppercase; color: #7DD3FC; font-weight: 700; }}
.fl-hero-head .title {{ font-size: 29px; font-weight: 700; color: #FFFFFF; margin: 5px 0 4px 0; letter-spacing: -.02em; line-height: 1.25; }}
.fl-hero-head .desc {{ font-size: 13.5px; color: #C9E3F2; line-height: 1.65; max-width: 980px; margin: 0; }}
.fl-kpi {{
    background: #FFFFFF; border: 1px solid #DCE6EF; border-radius: 12px; padding: 14px 16px 12px 16px;
    position: relative; overflow: hidden; height: 100%; box-shadow: 0 2px 8px rgba(11,44,71,.04);
    transition: transform .18s ease, box-shadow .18s ease;
}}
.fl-kpi::before {{
    content: ""; position: absolute; left: 0; top: 0; width: 100%; height: 3px;
    background: linear-gradient(90deg, #0E7490, #22D3EE);
}}
.fl-kpi:hover {{ transform: translateY(-2px); box-shadow: 0 10px 22px rgba(11,44,71,.09); }}
.fl-kpi .label {{ font-size: 11px; letter-spacing: .05em; text-transform: uppercase; color: #52657A; font-weight: 700; }}
.fl-kpi .value {{ font-size: 27px; font-weight: 700; color: #0B3B60; font-family: 'Bahnschrift', 'Segoe UI', 'Microsoft YaHei', sans-serif; line-height: 1.2; margin-top: 2px; }}
.fl-kpi .hint {{ font-size: 11.5px; color: #64748B; margin-top: 2px; }}
.fl-card {{
    background: #FFFFFF; border: 1px solid #DCE6EF; border-radius: 12px; padding: 14px 16px; margin-bottom: 12px;
    box-shadow: 0 2px 8px rgba(11,44,71,.03);
}}
.fl-result {{
    background: linear-gradient(118deg, #071E30 0%, #0B3B60 62%, #0E7490 100%);
    border-radius: 16px; padding: 20px 24px; margin: 4px 0 14px 0; color: #FFFFFF; position: relative;
    overflow: hidden; box-shadow: 0 12px 28px rgba(11,44,71,.18);
}}
.fl-result .label {{ color: #7DD3FC; font-size: 11px; letter-spacing: .12em; text-transform: uppercase; font-weight: 700; }}
.fl-result .mu {{ font-family: 'Bahnschrift', 'Segoe UI', sans-serif; font-size: 52px; font-weight: 700; color: #FFFFFF; line-height: 1.05; margin-top: 4px; }}
.fl-result .sub {{ color: #C9E3F2; font-size: 13px; }}
.fl-result .meta {{ color: #9FC3D9; font-size: 12px; margin-top: 8px; line-height: 1.55; }}
.fl-badge {{ display: inline-block; padding: 4px 11px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
.fl-badge.ok {{ background: #D1FAE5; color: #065F46; }}
.fl-badge.warn {{ background: #FEE2E2; color: #991B1B; }}
.fl-badge.dark {{ background: rgba(34,211,238,.16); color: #A5F3FC; border: 1px solid rgba(34,211,238,.35); }}
.fl-eyebrow {{ font-size: 11px; letter-spacing: .12em; text-transform: uppercase; color: {COLORS['muted_fg']}; font-weight: 600; }}
.fl-title {{ font-size: 28px; font-weight: 700; color: {COLORS['fg']}; margin: 2px 0 2px 0; }}
.fl-desc {{ font-size: 14px; color: {COLORS['muted_fg']}; margin-bottom: 14px; }}
.fl-formula {{
    background: #F0F9FF; border-left: 3px solid #0EA5E9; border-radius: 8px; padding: 10px 14px;
    font-family: 'Bahnschrift', 'Consolas', monospace; font-size: 13px; color: #0B3B60;
}}
.fl-hero {{
    background: linear-gradient(120deg, #E7F5FC 0%, #FFFFFF 55%, #E6F7F2 100%);
    border: 1px solid #CFE5F1; border-radius: 16px; padding: 20px 24px; margin: 2px 0 16px 0;
    box-shadow: 0 4px 16px rgba(11,44,71,.05);
}}
.fl-hero .t {{ font-size: 21px; font-weight: 700; color: #0B3B60; letter-spacing: -.01em; }}
.fl-hero .d {{ font-size: 13px; color: #52657A; margin-top: 5px; line-height: 1.6; }}
.fl-chip {{
    display: inline-block; padding: 4px 11px; border-radius: 999px; background: #E0F2FE; color: #075985;
    font-size: 11.5px; font-weight: 600; margin: 7px 6px 0 0; border: 1px solid #BAE6FD;
}}
.fl-chip.green {{ background: #D1FAE5; color: #065F46; border-color: #A7F3D0; }}
.fl-chip.amber {{ background: #FEF3C7; color: #92400E; border-color: #FDE68A; }}
.fl-flow {{ display: flex; gap: 10px; flex-wrap: wrap; margin: 10px 0 16px 0; }}
.fl-flow .item {{
    flex: 1 1 220px; background: #FFFFFF; border: 1px solid #DCE6EF; border-top: 3px solid #0E7490;
    border-radius: 12px; padding: 12px 14px; box-shadow: 0 2px 8px rgba(11,44,71,.04);
}}
.fl-flow .item .n {{ font-family: 'Bahnschrift', sans-serif; font-size: 11px; letter-spacing: .12em; color: #0E7490; font-weight: 700; }}
.fl-flow .item .t {{ font-size: 14px; font-weight: 700; color: #0B3B60; margin: 2px 0; }}
.fl-flow .item .d {{ font-size: 12px; color: #52657A; line-height: 1.5; }}
.fl-steps {{ display: flex; gap: 10px; flex-wrap: wrap; margin: 8px 0 14px 0; }}
.fl-step {{ flex: 1 1 160px; background: #FFFFFF; border: 1px solid #DCE6EF; border-radius: 10px; padding: 12px 14px; }}
.fl-step .n {{ font-size: 11px; color: {COLORS['primary']}; font-weight: 700; font-family: 'Bahnschrift', sans-serif; letter-spacing: .08em; }}
.fl-step .t {{ font-size: 13.5px; font-weight: 700; color: #0B3B60; margin: 2px 0; }}
.fl-step .d {{ font-size: 11.5px; color: {COLORS['muted_fg']}; line-height: 1.5; }}
.fl-takeaway {{
    background: #FFFBEB; border-left: 3px solid #D97706; border-radius: 8px;
    padding: 10px 14px; font-size: 13px; color: #78350F; margin: 8px 0 12px 0; line-height: 1.55;
}}
.fl-takeaway.blue {{ background: #F0F9FF; border-left-color: #0EA5E9; color: #0C4A6E; }}
.fl-sec-title {{
    font-size: 17px; font-weight: 700; color: #0B3B60; margin: 20px 0 4px 0; padding-left: 10px;
    border-left: 4px solid #0E7490; line-height: 1.35;
}}
.fl-sec-sub {{ font-size: 12.5px; color: #52657A; margin: 2px 0 10px 14px; line-height: 1.6; }}
.fl-diag-item {{
    background: #FFFFFF; border: 1px solid #DCE6EF; border-left: 4px solid #0EA5E9; border-radius: 8px;
    padding: 10px 14px; margin: 6px 0; font-size: 13px; line-height: 1.55; box-shadow: 0 1px 4px rgba(11,44,71,.03);
}}
.fl-diag-item.warn {{ border-left-color: #D97706; background: #FFFBEB; }}
.fl-diag-item.danger {{ border-left-color: #B91C1C; background: #FEF2F2; }}
.fl-diag-item.ok {{ border-left-color: #0F766E; background: #ECFDF5; }}
.fl-diag-item b {{ color: #0B1F33; }}
.stButton button {{
    background: #0B3B60; color: #FFFFFF; border: none; border-radius: 9px; font-weight: 600;
    transition: background .18s ease, transform .18s ease;
}}
.stButton button:hover {{ background: #0E7490; color: #FFFFFF; transform: translateY(-1px); }}
.stDownloadButton button {{
    background: #0B3B60; color: #FFFFFF; border: none; border-radius: 9px; font-weight: 600; padding: 10px 16px;
    transition: all .18s ease;
}}
.stDownloadButton button:hover {{ background: #0E7490; color: #FFFFFF; transform: translateY(-1px); }}
div[data-testid="stPlotlyChart"] {{
    border-radius: 14px; overflow: hidden; border: 1px solid #E2EAF2;
    box-shadow: 0 4px 16px rgba(11,44,71,.06);
}}
div[data-testid="stFileUploaderDropzone"] {{
    background: #F7FBFF; border: 1.5px dashed #7DD3FC; border-radius: 12px; padding: 16px;
}}
.stTabs [data-baseweb="tab-list"] {{ gap: 6px; border-bottom: 1px solid #DCE6EF; }}
.stTabs [data-baseweb="tab"] {{ font-weight: 600; color: #52657A; padding: 8px 12px; }}
.stTabs [aria-selected="true"] {{ color: #0E7490 !important; border-bottom: 2px solid #0E7490; }}
div[data-testid="stExpander"] {{ border: 1px solid #DCE6EF; border-radius: 10px; background: #FFFFFF; }}
div[data-testid="stMetricValue"] {{ font-family: 'Bahnschrift', 'Segoe UI', sans-serif; color: #0E7490; }}
table {{ font-size: 12.5px; }}
thead tr th {{ background: #EAF5FA !important; color: #0B3B60 !important; }}
@media (prefers-reduced-motion: reduce) {{ * {{ animation: none !important; transition: none !important; }} }}
@media (max-width: 900px) {{
    .fl-hero-head {{ padding: 18px 18px; }}
    .fl-hero-head .title {{ font-size: 23px; }}
}}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_tables():
    ds = pd.read_csv(DATA / "dataset.csv", encoding="utf-8-sig", dtype={"id": str})
    feats = pd.read_csv(DATA / "features.csv", encoding="utf-8-sig", dtype={"id": str})
    return ds, feats


@st.cache_data
def load_summary():
    p = OUT / "metrics" / "results_summary.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else {}


@st.cache_resource
def get_engine():
    return InferenceEngine()


@st.cache_data
def load_raw_by_id(rid: str):
    return read_sensor_csv(DATA / "raw" / f"{rid}.csv")


@st.cache_data
def load_window_by_id(rid: str):
    z = np.load(DATA / "windows.npz", allow_pickle=True)
    ids = z["ids"].astype(str)
    i = int(np.where(ids == rid)[0][0])
    return {"force": z["force"][i].astype(float), "steady": z["steady_mask"][i].astype(bool)}


def plot_layout(fig, title: str, height: int = 320):
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color=COLORS["fg"], family="Segoe UI, Microsoft YaHei"), x=0.01, xanchor="left"),
        height=height, margin=dict(l=12, r=12, t=56, b=12),
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        font=dict(family="Segoe UI, Microsoft YaHei", size=12, color=COLORS["fg"]),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="right", x=1, font=dict(size=10.5)),
        hoverlabel=dict(font=dict(family="Segoe UI, Microsoft YaHei")),
    )
    fig.update_xaxes(gridcolor="#EAF1F6", zerolinecolor="#DCE6EF", linecolor="#DCE6EF")
    fig.update_yaxes(gridcolor="#EAF1F6", zerolinecolor="#DCE6EF", linecolor="#DCE6EF")
    return fig


def kpi(label: str, value: str, hint: str = "") -> str:
    return f"<div class='fl-kpi'><div class='label'>{label}</div><div class='value'>{value}</div><div class='hint'>{hint}</div></div>"


def page_header(eyebrow: str, title: str, desc: str):
    st.markdown(f"<div class='fl-hero-head'><div class='eyebrow'>{eyebrow}</div><div class='title'>{title}</div><div class='desc'>{desc}</div></div>",
                unsafe_allow_html=True)


def page_overview(ds: pd.DataFrame, summary: dict):
    page_header("FRICTIONLAB AI / 数据总览", "冰-金属摩擦实验数据总览",
                "408 个原始 CSV 经 SHA256 去重后得到 229 条独立波形；标签由最新 v5 规则核心统一重算，并附质量弱监督标签。")
    st.markdown("""
<div class="fl-flow">
  <div class="item"><div class="n">STEP 01</div><div class="t">认识数据集</div><div class="d">229 条独立波形 · 96 维特征 · 162 可用 / 67 需复核 · 10 个实验族</div></div>
  <div class="item"><div class="n">STEP 02</div><div class="t">智能读数与 3D 仿真</div><div class="d">上传 CSV → μ、质量风险、自动诊断，以及由传感数据重建的 3D 运动过程</div></div>
  <div class="item"><div class="n">STEP 03</div><div class="t">批量处理与证据核查</div><div class="d">“批量分析”批量处理 CSV；“实验对比”查看 E1–E6 结果与误差分析</div></div>
</div>
""", unsafe_allow_html=True)
    mu = pd.to_numeric(ds["摩擦系数mu"], errors="coerce")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(kpi("独立波形", f"{len(ds)}", "408 原始 → 229 唯一"), unsafe_allow_html=True)
    c2.markdown(kpi("有效 μ", f"{int(mu.notna().sum())}", f"范围 {mu.min():.3f} – {mu.max():.3f}"), unsafe_allow_html=True)
    c3.markdown(kpi("实验族", f"{ds['实验族'].nunique()}", "速度 / 温度 / 粗糙度 / 压强 / 组合"), unsafe_allow_html=True)
    c4.markdown(kpi("需复核样本", f"{int(ds['quality_label'].sum())}", f"占比 {ds['quality_label'].mean()*100:.1f}%"), unsafe_allow_html=True)
    c5.markdown(kpi("特征维度", f"{summary.get('data', {}).get('features', 96)}", "5 组可解释特征"), unsafe_allow_html=True)

    left, right = st.columns([1.35, 1])
    with left:
        fig = go.Figure()
        fig.add_trace(go.Histogram(x=mu.dropna(), nbinsx=24, marker_color=COLORS["secondary"], opacity=0.85, name="μ"))
        fig.add_vline(x=float(mu.median()), line_dash="dash", line_color=COLORS["accent"],
                      annotation_text=f"中位数 {mu.median():.3f}", annotation_position="top")
        plot_layout(fig, "摩擦系数 μ 分布（v5 标签）", 300)
        fig.update_xaxes(title_text="摩擦系数 μ"); fig.update_yaxes(title_text="频数")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = go.Figure(data=[go.Pie(labels=["可用", "需复核"], values=[
            int((ds["quality_label"] == 0).sum()), int((ds["quality_label"] == 1).sum())],
            hole=0.62, marker=dict(colors=[COLORS["success"], COLORS["destructive"]]),
            textinfo="label+percent", sort=False)])
        plot_layout(fig, "信号质量弱监督标签", 300)
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    fam = ds["实验族"].fillna("未知").value_counts().reset_index()
    fam.columns = ["实验族", "数量"]
    fig = go.Figure(go.Bar(x=fam["数量"], y=fam["实验族"], orientation="h", marker_color=COLORS["primary"]))
    plot_layout(fig, "实验族分布（229 条独立波形）", 330)
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("##### 数据筛选")
    f1, f2, f3 = st.columns([1.2, 1, 1.2])
    fams = f1.multiselect("实验族", sorted(ds["实验族"].dropna().unique()), default=[])
    qsel = f2.selectbox("质量标签", ["全部", "可用", "需复核"])
    kw = f3.text_input("搜索文件名 / ID", "")
    view = ds.copy()
    if fams:
        view = view[view["实验族"].isin(fams)]
    if qsel != "全部":
        view = view[view["quality_label"] == (0 if qsel == "可用" else 1)]
    if kw.strip():
        k = kw.strip().lower()
        view = view[view["文件名"].astype(str).str.lower().str.contains(k) | view["id"].str.contains(k) | view["source_name"].astype(str).str.lower().str.contains(k)]
    cols = ["id", "source_name", "实验族", "摩擦系数mu", "Smu", "稳态样本数", "CV原始", "质量标记", "quality_label"]
    show = view[cols].rename(columns={"id": "ID", "source_name": "原始文件", "摩擦系数mu": "μ", "Smu": "Sμ", "稳态样本数": "稳态点数",
                                      "CV原始": "CV", "质量标记": "质量标记", "quality_label": "质量标签"})
    show["质量标签"] = show["质量标签"].map({0: "可用", 1: "需复核"})
    st.dataframe(show.round(4), use_container_width=True, hide_index=True, height=300)
    st.caption(f"筛选结果 {len(view)} / {len(ds)} 条。质量标签规则：v5 缺陷/无效/宽松稳态，或 CV>0.30、尖峰比例>0.03、稳态点<5。")


def page_browser(ds: pd.DataFrame):
    page_header("FRICTIONLAB AI / 信号浏览器", "多通道原始波形浏览",
                "查看力、加速度、角速度、温度通道与 v5 稳态区间的对应关系，辅助理解物理信号与质量标记。")
    opts = ds.apply(lambda r: f"{r['id']} · {r['source_name']} · {r['实验族']} · μ={float(r['摩擦系数mu']):.3f} · {'可用' if int(r['quality_label']) == 0 else '需复核'}", axis=1).tolist()
    sel = st.selectbox("选择样本", opts, index=0)
    rid = sel.split(" · ")[0]
    row = ds[ds["id"] == rid].iloc[0]
    raw = load_raw_by_id(rid)
    t = raw["t"]; F = raw["F"]; N = float(row["正压力N"]); b = float(row["基线F_N"])
    dev = F - b; sign = 1.0 if dev[np.argmax(np.abs(dev))] >= 0 else -1.0
    y_norm = sign * dev / N
    mu = float(row["摩擦系数mu"]); s0, s1 = float(row["稳态起点_s"]), float(row["稳态终点_s"])

    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("μ (v5)", f"{mu:.4f}")
    m2.metric("Sμ", f"{float(row['Smu']):.4f}")
    m3.metric("采样 dt", f"{float(row['dt']):.2f} s")
    m4.metric("采样点", f"{int(row['n_points'])}")
    m5.metric("基线", f"{b:.3f} N")
    m6.metric("质量", "可用" if int(row["quality_label"]) == 0 else "需复核")

    tabs = st.tabs(["力 – 时间", "三轴加速度", "三轴角速度", "温度", "归一化力（192 点）"])
    with tabs[0]:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=t, y=F, mode="lines", name="原始力 F (N)", line=dict(color=COLORS["primary"], width=1.5)))
        fig.add_hline(y=b, line_dash="dash", line_color=COLORS["accent"], annotation_text="基线 b")
        if np.isfinite(s0) and np.isfinite(s1):
            fig.add_vrect(x0=s0, x1=s1, fillcolor=COLORS["accent"], opacity=0.16, line_width=0, annotation_text="v5 稳态区间", annotation_position="top left")
        plot_layout(fig, f"{row['source_name']} 力信号与稳态区间", 360)
        fig.update_xaxes(title_text="时间 (s)"); fig.update_yaxes(title_text="力 (N)")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"质量标记：{row['质量标记']} ｜ 质量规则触发：{row['quality_reason'] or '无'}")
    with tabs[1]:
        fig = go.Figure()
        for k, col, c in zip(["ax", "ay", "az"], ["加速度 X", "加速度 Y", "加速度 Z"], [COLORS["primary"], COLORS["accent"], COLORS["success"]]):
            fig.add_trace(go.Scatter(x=t, y=raw[k], mode="lines", name=col, line=dict(color=c, width=1.1)))
        plot_layout(fig, "三轴加速度", 340); fig.update_xaxes(title_text="时间 (s)"); fig.update_yaxes(title_text="m/s²")
        st.plotly_chart(fig, use_container_width=True)
    with tabs[2]:
        fig = go.Figure()
        for k, col, c in zip(["gx", "gy", "gz"], ["角速度 X", "角速度 Y", "角速度 Z"], [COLORS["primary"], COLORS["accent"], COLORS["success"]]):
            fig.add_trace(go.Scatter(x=t, y=raw[k], mode="lines", name=col, line=dict(color=c, width=1.1)))
        plot_layout(fig, "三轴角速度", 340); fig.update_xaxes(title_text="时间 (s)"); fig.update_yaxes(title_text="rad/s")
        st.plotly_chart(fig, use_container_width=True)
    with tabs[3]:
        fig = go.Figure(go.Scatter(x=t, y=raw["T"], mode="lines", name="温度", line=dict(color=COLORS["accent"], width=1.6)))
        plot_layout(fig, "温度通道", 340); fig.update_xaxes(title_text="时间 (s)"); fig.update_yaxes(title_text="°C")
        st.plotly_chart(fig, use_container_width=True)
    with tabs[4]:
        wz = load_window_by_id(rid)
        dur = float(row["duration_s"]); tx2 = np.linspace(0, dur, len(wz["force"]))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=tx2, y=wz["force"], mode="lines", name="物理归一化力 (F−b)/N", line=dict(color=COLORS["primary"], width=1.8)))
        if wz["steady"].any():
            fig.add_trace(go.Scatter(x=tx2[wz["steady"]], y=wz["force"][wz["steady"]], mode="markers", marker=dict(size=4, color=COLORS["accent"]),
                                     name="v5 稳态区间采样点"))
        plot_layout(fig, "模型输入：整记录时间归一化重采样 192 点", 340)
        fig.update_xaxes(title_text="时间 (s)"); fig.update_yaxes(title_text="μ 尺度力")
        st.plotly_chart(fig, use_container_width=True)
        st.caption("重采样使不同采样率（0.1 / 0.2 / 1.0 s）与不同时长的记录统一为 8×192 张量；物理读数层在稳态区间的加权平均即 μ。")


def _build_diagnostics(res, raw, minfo, N_val, qprob):
    f = res.get("features", {})
    items = []

    def add(sev, title, txt):
        items.append({"sev": sev, "title": title, "text": txt})

    dt = float(f.get("meta_dt", res.get("dt", 0.0)) or 0.0)
    dur = float(res.get("duration", 0.0) or 0.0)
    spike = float(f.get("f_spike_ratio", 0.0) or 0.0)
    pcv = float(f.get("f_plateau_cv", 0.0) or 0.0)
    active_frac = float(f.get("f_act_frac", 0.0) or 0.0)
    if dt > 0.25:
        add("warn", "采样间隔偏大", f"中位采样间隔约 {dt:.2f} s，稳态平台细节可能不足；建议按 0.1–0.2 s（5–10 Hz）采集。")
    if spike > 0.10:
        add("warn", "尖峰比例偏高", f"Hampel 尖峰比例 {spike * 100:.1f}%，建议检查传感器接线、机械冲击与牵引启停瞬间。")
    if pcv > 0.30:
        add("warn", "稳态平台波动较大", f"自适应平台 CV = {pcv:.2f}，建议延长匀速牵引段，并检查冰面平整度与速度稳定性。")
    if active_frac > 0.85:
        add("warn", "静息段不足", f"活跃段占比 {active_frac * 100:.0f}%，建议在牵引前后各保留约 2 s 静息以稳定基线估计。")
    if dur < 5:
        add("warn", "记录时长偏短", f"有效时长约 {dur:.1f} s，建议延长采样以覆盖完整启动—稳态—停止过程。")
    T = raw.get("T")
    if T is None or np.isfinite(np.asarray(T, dtype=float)).mean() < 0.5:
        add("warn", "温度通道缺失", "本次记录未检测到有效温度通道；建议人工记录温度变化，避免影响温控工况分析。")
    comp = [res.get("pred_huber"), res.get("pred_gbr"), res.get("pred_rf")]
    comp = [float(x) for x in comp if x is not None and np.isfinite(x)]
    if len(comp) >= 3 and (max(comp) - min(comp)) > 0.015:
        add("warn", "分量模型存在分歧", f"Physics-Huber / GBR / RF 读数范围 {min(comp):.4f}–{max(comp):.4f}（极差 {max(comp) - min(comp):.4f}），建议结合原始曲线复核稳态区间。")
    if qprob >= 0.65:
        add("danger", "质量风险较高", f"质量风险概率 {qprob * 100:.1f}%，建议重新测量或人工核对稳态平台后再采用该读数。")
    elif qprob >= 0.35:
        add("warn", "质量门提示复核", f"质量风险概率 {qprob * 100:.1f}%，建议对照原始曲线确认无明显尖峰、漂移或多事件干扰。")
    fp = np.asarray(res.get("force_phys", []), dtype=float)
    if fp.size >= 8:
        thr = max(0.02, 0.35 * float(np.nanmax(fp)))
        above = fp > thr
        runs = []
        s = None
        for i, flag in enumerate(above):
            if flag and s is None:
                s = i
            elif not flag and s is not None:
                if i - s >= 2:
                    runs.append((s, i))
                s = None
        if s is not None and len(above) - s >= 2:
            runs.append((s, len(above)))
        if len(runs) >= 2:
            add("warn", "检测到多段牵引事件", f"力曲线中存在 {len(runs)} 个明显活跃段，建议按单次牵引切分后分别读数，或确认是否属于同一测量过程。")
    if not items:
        add("ok", "未发现明显质量风险", "采样间隔、平台稳定性、尖峰比例与温度通道均在合理范围，可按当前集成读数采用，并建议通过重复测量确认一致性。")
    return items


def _render_diag(items):
    sev_map = {"ok": ("ok", "正常"), "warn": ("warn", "提示"), "danger": ("danger", "高风险")}
    html = []
    for it in items:
        css, lab = sev_map.get(it["sev"], ("warn", "提示"))
        html.append(f"<div class='fl-diag-item {css}'><b>[{lab}] {it['title']}</b>：{it['text']}</div>")
    st.markdown("".join(html), unsafe_allow_html=True)


def page_predict(ds: pd.DataFrame):
    page_header("FRICTIONLAB AI / 智能读数", "上传力传感器 CSV，得到可信的摩擦系数读数与三维运动重建",
                "集成模型给出 μ 与分量读数，质量门评估单次测量可信度，PGAP-Net 定位稳态区间并给出注意力依据，3D 仿真还原牵引—运动过程。")
    engine = get_engine()
    mode = st.radio("数据来源", ["仓库样例", "上传 CSV 文件"], horizontal=True, label_visibility="collapsed")
    raw, known_id, known_baseline = None, None, None
    truth_mu, truth_q = None, None
    N_val = 3.85
    if mode == "仓库样例":
        opts = ds.apply(lambda r: f"{r['id']} · {r['source_name']} · μ={float(r['摩擦系数mu']):.4f}", axis=1).tolist()
        sel = st.selectbox("选择样例", opts, index=0)
        rid = sel.split(" · ")[0]
        row = ds[ds["id"] == rid].iloc[0]
        raw = load_raw_by_id(rid); known_id = rid; known_baseline = float(row["基线F_N"])
        truth_mu = float(row["摩擦系数mu"]); truth_q = int(row["quality_label"]); truth_name = f"{row['source_name']}（{row['实验族']}）"
    else:
        with st.expander("CSV 格式要求与示例（点击展开）", expanded=False):
            st.markdown("""
- 一次测量一个 CSV，逗号分隔，GBK 或 UTF-8 编码；列顺序不限，按表头关键词识别。
- **必需列**：力（表头含“力”/`F`/`force`，单位 N）、时间（含“时间”/`time`/`t`，单位 s，递增）。
- **推荐列**：加速度 X/Y/Z（m/s²）、角速度 X/Y/Z（rad/s）、温度（°C）——缺失也能运行，但 3D 仿真微动与精度会下降。
- 不需要提前扣基线、滤波或找稳态段，程序会自动重采样、提特征、预测并重建 3D 运动仿真。
```csv
力,加速度_X,加速度_Y,加速度_Z,角速度_X,角速度_Y,角速度_Z,温度,时间
-0.305,-0.029,0.043,-0.005,0.07,0,0,-8.66,0
-0.286,-0.029,0.043,-0.005,0.07,0,0,-8.66,0.2
```
""")
        up = st.file_uploader("上传 CSV（支持 GBK / UTF-8，需包含力、时间列；可选加速度/角速度/温度）", type=["csv"])
        if up is None:
            st.markdown("<div class='fl-card'>等待上传 CSV 文件。也可以切换到<b>“仓库样例”</b>直接体验完整推理与 3D 仿真流程。上传文件不在训练集中时，基线由启发式估计，结果仅供演示；仓库样例使用 v5 基线以获得与训练一致的预处理。</div>", unsafe_allow_html=True)
            return
        try:
            raw = read_sensor_csv_bytes(up.getvalue(), source=up.name)
        except Exception as e:
            st.error(f"读取失败：{e}"); return
        truth_name = up.name
        ncol1, ncol2 = st.columns([1, 2.2])
        with ncol1:
            N_val = st.number_input("正压力 N (N)", min_value=0.1, max_value=50.0, value=3.85, step=0.05,
                                    help="默认 3.85 N（铁块 5×5×2 cm）；更换砝码或配重后按 m·g 修改。")
        with ncol2:
            st.caption("上传文件不在训练集中：基线由启发式估计，结果仅供演示；仓库样例使用 v5 基线以获得与训练一致的预处理。")

    with st.spinner("正在提取特征、运行集成模型并重建 3D 运动..."):
        t0 = time.time()
        res = engine.predict(raw, known_id=known_id, known_baseline=known_baseline, normal_force=N_val)
        cost_ms = (time.time() - t0) * 1000
    qprob = float(res["quality_prob"])
    if qprob < 0.35:
        qlabel, qcls, qtips = "质量门：可用", "ok", "信号波动/尖峰等风险较低，可直接采用该读数。"
    elif qprob < 0.65:
        qlabel, qcls, qtips = "质量门：建议复核", "warn", "存在一定质量风险，建议结合原始曲线或实验记录复核后再采用。"
    else:
        qlabel, qcls, qtips = "质量门：高风险", "warn", "信号质量风险较高，建议重新测量或人工核对稳态平台。"
    b0_mu = float(res["features"].get("f_mean", float("nan")))
    badge = f"<span class='fl-badge {qcls}'>{qlabel}</span>"
    st.markdown(f"<div class='fl-result'><div class='label'>MEASUREMENT · {truth_name}</div>"
                f"<div style='display:flex;align-items:flex-end;gap:22px;flex-wrap:wrap;margin-top:4px'>"
                f"<div class='mu'>{res['pred_ensemble']:.4f}</div>"
                f"<div style='padding-bottom:7px'><div class='sub'>集成预测 μ ｜ Physics-Huber 0.6 + GBR-Huber 0.4</div>"
                f"<div style='margin-top:6px'>{badge}</div></div></div>"
                f"<div class='meta'>{qtips} ｜ 基线 b = {res['baseline']:.4f} N ｜ 正压力 N = {N_val:.2f} N ｜ 重采样 {len(res['force_phys'])} 点 ｜ 推理耗时 {cost_ms:.0f} ms</div></div>",
                unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(kpi("Physics-Huber", f"{res['pred_huber']:.4f}", "活跃段 q10/q25/q50 · 4 参数"), unsafe_allow_html=True)
    c2.markdown(kpi("GBR-Huber", f"{res['pred_gbr']:.4f}", "96 维物理/信号特征"), unsafe_allow_html=True)
    c3.markdown(kpi("RandomForest", f"{res['pred_rf']:.4f}", "树集成对照"), unsafe_allow_html=True)
    c4.markdown(kpi("PGAP-Net 物理读数", f"{res['pred_pgap']:.4f}" if np.isfinite(res['pred_pgap']) else "—", "μ = Σα·(F−b)/N"), unsafe_allow_html=True)
    c5.markdown(kpi("物理基线 B0-simple", f"{b0_mu:.4f}" if np.isfinite(b0_mu) else "—", "整段平均 μ（未找稳态）"), unsafe_allow_html=True)
    if truth_mu is not None:
        err = res["pred_ensemble"] - truth_mu
        st.markdown(f"<div class='fl-takeaway blue'>v5 标签 μ = <b>{truth_mu:.4f}</b> ｜ 集成误差 = <b>{err:+.4f}</b> ｜ 标签质量 = <b>{'可用' if truth_q == 0 else '需复核'}</b> ｜ 物理基线 B0-simple 误差 = <b>{b0_mu - truth_mu:+.4f}</b></div>", unsafe_allow_html=True)

    # ============ 3D 仿真运动图像（由当前 CSV 重建） ============
    st.markdown("<div class='fl-sec-title'>3D 仿真运动图像（由当前 CSV 实时重建）</div>", unsafe_allow_html=True)
    st.markdown("<div class='fl-sec-sub'>冰面轨道、金属滑块、接触轨迹与瞬时牵引力箭头均由当前记录的力/加速度/角速度/时间轴驱动：名义位移由物理归一化牵引力累积归一化得到，竖向微动与横向摆动由去均值后的加速度与角速度驱动。点击图中“播放运动仿真”观察一次牵引的受力—运动过程。</div>", unsafe_allow_html=True)
    with st.spinner("正在重建三维运动仿真..."):
        fig3d, minfo = build_motion_figure(raw, baseline=res["baseline"], normal_force=N_val,
                                           pred_mu=res["pred_ensemble"], file_label=truth_name)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.markdown(kpi("有效时长", f"{minfo['duration']:.1f} s", f"{minfo['n_points']} 点均匀重采样"), unsafe_allow_html=True)
    m2.markdown(kpi("采样间隔", f"{minfo['dt']:.2f} s", "中位 dt"), unsafe_allow_html=True)
    m3.markdown(kpi("峰值牵引尺度", f"{minfo['peak_force']:.4f}", "max((F−b)/N) ≈ μ_peak"), unsafe_allow_html=True)
    m4.markdown(kpi("活跃段占比", f"{minfo['active_ratio'] * 100:.1f}%", "高于阈值的时长比例"), unsafe_allow_html=True)
    m5.markdown(kpi("仿真帧数", f"{minfo['n_frames']} 帧", "支持播放 / 暂停 / 完整轨迹"), unsafe_allow_html=True)
    st.plotly_chart(fig3d, use_container_width=True, config={"displaylogo": False, "scrollZoom": True})
    with st.expander("3D 重建方法与物理含义（点击展开）", expanded=False):
        st.markdown("""
- **名义位移**：由物理归一化牵引力 $f_t=(F_t-b)/N$ 的正向活跃部分对时间累积积分后归一化到 0–1，反映一次牵引过程中滑块从启动到停止的推进阶段；冰面轨道仅为可视化示意，不代表真实几何尺寸。
- **竖向微动与横向摆动**：由去均值后的三轴加速度模长与角速度/横向加速度平滑后缩放得到，用于在三维场景中表现振动与姿态扰动。
- **瞬时牵引力箭头**：长度按当前时刻归一化牵引力缩放，方向沿名义运动方向；颜色与走势与力–时间曲线一致。
- **科学边界**：装置未安装位移编码器，因此该 3D 图像是“基于多通道传感数据重建的运动仿真”，用于检查实验过程与展示物理阶段，不替代真实位移/速度计量；定量分析仍以 μ 读数、质量门与注意力区间为准。
""")
        st.caption("如需逐帧检查，可下载下方“三维运动与信号时序 CSV”，其中包含每个重采样点的时间、原始力、物理归一化力、名义推进、相对速度与微动量。")

    # ============ 详细分析：Tab 分组，减少页面长度与认知负担 ============
    f = res.get("features", {})

    def fval(k, default=np.nan):
        try:
            v = float(f.get(k, default))
            return v
        except Exception:
            return default

    diags = _build_diagnostics(res, raw, minfo, N_val, qprob)
    tab_quality, tab_explain, tab_diag, tab_export = st.tabs(
        ["质量评估与模型对比", "注意力与特征敏感度", "物理指标与自动诊断", "结果导出"])

    with tab_quality:
        gcol, mcol = st.columns([1, 1.65])
        with gcol:
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=qprob * 100,
                number={"suffix": "%", "font": {"size": 28, "color": COLORS["primary"], "family": "Bahnschrift"}},
                title={"text": "信号质量风险概率", "font": {"size": 13, "color": COLORS["muted_fg"]}},
                gauge={"axis": {"range": [0, 100], "showticklabels": False, "ticks": "", "tickwidth": 0},
                       "bar": {"color": COLORS["secondary"] if qprob < 0.65 else COLORS["destructive"]},
                       "steps": [{"range": [0, 35], "color": "#D1FAE5"},
                                 {"range": [35, 65], "color": "#FEF3C7"},
                                 {"range": [65, 100], "color": "#FEE2E2"}]}))
            fig.update_layout(height=250, margin=dict(l=18, r=18, t=44, b=8), paper_bgcolor="#FFFFFF",
                              font=dict(family="Segoe UI, Microsoft YaHei"))
            st.plotly_chart(fig, use_container_width=True)
        with mcol:
            comp = [("Physics-Huber", res["pred_huber"]), ("GBR-Huber", res["pred_gbr"]), ("RandomForest", res["pred_rf"]),
                    ("PGAP-Net", res["pred_pgap"]), ("集成模型", res["pred_ensemble"]), ("B0-simple", b0_mu)]
            comp = [(k, v) for k, v in comp if np.isfinite(v)][::-1]
            cols_bar = [COLORS["muted_fg"] if k == "B0-simple" else (COLORS["accent"] if k == "集成模型" else COLORS["secondary"]) for k, _ in comp]
            fig = go.Figure(go.Bar(x=[v for _, v in comp], y=[k for k, _ in comp], orientation="h", marker_color=cols_bar,
                                   text=[f"{v:.4f}" for _, v in comp], textposition="outside"))
            plot_layout(fig, "各模型与物理基线读数对比（μ）", 250)
            fig.update_xaxes(title_text="μ", range=[0, max(v for _, v in comp) * 1.25])
            st.plotly_chart(fig, use_container_width=True)
        st.markdown("<div class='fl-takeaway blue'>质量门约定：风险概率 &lt; 35% 判为可用，35%–65% 建议复核，≥ 65% 判为高风险。质量门用于提示人工复核，不替代计量校准。</div>", unsafe_allow_html=True)

    with tab_explain:
        left, right = st.columns([1.5, 1])
        with left:
            dur = float(res["duration"])
            tx = np.linspace(0, dur, len(res["force_phys"]))
            fig = go.Figure()
            ymax = float(np.max(res["force_phys"])) if len(res["force_phys"]) else 1.0
            ymax = max(ymax, 1e-3)
            fig.add_trace(go.Scatter(x=tx, y=res["force_phys"], mode="lines", name="f=(F−b)/N", line=dict(color=COLORS["primary"], width=1.8)))
            if res["alpha"] is not None:
                a = res["alpha"] / (res["alpha"].max() + 1e-9)
                fig.add_trace(go.Scatter(x=tx, y=a * ymax, mode="lines", name="注意力 α（缩放显示）", line=dict(color=COLORS["success"], width=1.7),
                                         fill="tozeroy", fillcolor="rgba(15,118,110,0.16)"))
                high = res["alpha"] > res["alpha"].mean()
                if high.any():
                    fig.add_trace(go.Scatter(x=tx[high], y=np.full(high.sum(), ymax), mode="markers",
                                             marker=dict(symbol="line-ns", size=12, color=COLORS["accent"]),
                                             name="高注意力区"))
            if known_id is not None:
                rr = ds[ds["id"] == known_id].iloc[0]
                s0, s1 = float(rr["稳态起点_s"]), float(rr["稳态终点_s"])
                if np.isfinite(s0) and np.isfinite(s1):
                    fig.add_vrect(x0=s0, x1=s1, fillcolor=COLORS["accent"], opacity=0.12, line_width=0, annotation_text="v5 稳态区间")
            plot_layout(fig, "物理归一化力与 PGAP-Net 注意力权重", 360)
            fig.update_xaxes(title_text="时间 (s)"); fig.update_yaxes(title_text="μ 尺度力 / 缩放注意力")
            st.plotly_chart(fig, use_container_width=True)
        with right:
            contrib = res.get("contrib", {})
            if contrib:
                items = sorted(contrib.items(), key=lambda kv: abs(kv[1]), reverse=True)[:8]
                names = [k for k, _ in items][::-1]; vals = [v for _, v in items][::-1]
                fig = go.Figure(go.Bar(x=vals, y=names, orientation="h",
                                       marker_color=[COLORS["accent"] if v > 0 else COLORS["secondary"] for v in vals]))
                plot_layout(fig, "局部敏感度：特征置为中位数时 μ 的变化", 360)
                fig.update_xaxes(title_text="Δμ")
                st.plotly_chart(fig, use_container_width=True)
            st.markdown("<div class='fl-formula'>物理读数层：μ = Σ<sub>t</sub> α<sub>t</sub> · ((F<sub>t</sub> − b) / N)<br>α = 稳态定位概率（192 个时间点）</div>", unsafe_allow_html=True)
            st.caption("局部敏感度用于快速解释当前样本的主要影响特征；全局特征重要性见“实验对比 / E6”。")

    with tab_diag:
        p1, p2, p3, p4, p5 = st.columns(5)
        p1.markdown(kpi("峰值牵引尺度 μ_peak", f"{minfo['peak_force']:.4f}", "max((F−b)/N)"), unsafe_allow_html=True)
        p2.markdown(kpi("自适应平台估计", f"{fval('f_plateau_mu'):.4f}" if np.isfinite(fval('f_plateau_mu')) else "—", "无监督平台均值"), unsafe_allow_html=True)
        p3.markdown(kpi("平台变异系数 CV", f"{fval('f_plateau_cv'):.3f}" if np.isfinite(fval('f_plateau_cv')) else "—", "越小表示平台越平稳"), unsafe_allow_html=True)
        p4.markdown(kpi("Hampel 尖峰比例", f"{fval('f_spike_ratio') * 100:.1f}%" if np.isfinite(fval('f_spike_ratio')) else "—", "异常点占比"), unsafe_allow_html=True)
        p5.markdown(kpi("温度变化 ΔT", f"{fval('temp_drift'):+.2f} °C" if np.isfinite(fval('temp_drift')) else "—", "记录内温度漂移"), unsafe_allow_html=True)
        _render_diag(diags)
        st.caption("自动诊断基于采样间隔、Hampel 尖峰比例、平台变异系数、活跃段占比、温度通道完整性、分量模型分歧与多段牵引事件等规则生成，仅作为实验复核建议。")

    with tab_export:
        report = {
            "file": truth_name,
            "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "normal_force_N": float(N_val), "baseline_N": float(res["baseline"]),
            "mu_ensemble": float(res["pred_ensemble"]), "mu_huber": float(res["pred_huber"]),
            "mu_gbr": float(res["pred_gbr"]), "mu_rf": float(res["pred_rf"]),
            "mu_pgap": float(res["pred_pgap"]) if np.isfinite(res["pred_pgap"]) else None,
            "mu_b0_simple": float(b0_mu) if np.isfinite(b0_mu) else None,
            "quality_prob": float(qprob), "quality_label": qlabel,
            "quality_prob_rf": float(res.get("quality_prob_rf", float("nan"))),
            "quality_prob_pgap": (float(res.get("quality_prob_pgap", float("nan"))) if np.isfinite(res.get("quality_prob_pgap", float("nan"))) else None),
            "duration_s": float(res["duration"]), "dt_s": float(res["dt"]),
            "motion_summary": {k: (float(v) if isinstance(v, (int, float, np.floating, np.integer)) else v) for k, v in minfo.items() if k != "motion"},
            "metrics": {
                "f_act_q25": fval("f_act_q25") if np.isfinite(fval("f_act_q25")) else None,
                "f_plateau_mu": fval("f_plateau_mu") if np.isfinite(fval("f_plateau_mu")) else None,
                "f_plateau_cv": fval("f_plateau_cv") if np.isfinite(fval("f_plateau_cv")) else None,
                "f_spike_ratio": fval("f_spike_ratio") if np.isfinite(fval("f_spike_ratio")) else None,
                "temp_mean": fval("temp_mean") if np.isfinite(fval("temp_mean")) else None,
                "temp_drift": fval("temp_drift") if np.isfinite(fval("temp_drift")) else None,
            },
            "diagnostics": diags,
        }
        e1, e2 = st.columns(2)
        e1.download_button("下载单次分析报告 (JSON)", data=json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"),
                           file_name=f"friction_report_{known_id or 'upload'}.json", mime="application/json", use_container_width=True)
        e2.download_button("下载 3D 运动与信号时序 (CSV)", data=minfo["motion"].to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"friction_motion_{known_id or 'upload'}.csv", mime="text/csv", use_container_width=True)
        st.markdown("**三维运动时序数据预览（前 8 行）**")
        st.dataframe(minfo["motion"].head(8).round(4), use_container_width=True, hide_index=True)
        st.caption("JSON 报告包含读数、质量风险、物理指标与诊断建议；CSV 包含 3D 重建所用的逐点信号与运动学量，便于二次分析或存档。")


def show_table(path: Path, fmt: int = 4):
    if path.exists():
        df = pd.read_csv(path)
        st.markdown(df.round(fmt).to_markdown(index=False, floatfmt=f".{fmt}f"))
    else:
        st.info("结果文件尚未生成。")


def show_image(name: str, caption: str = ""):
    p = FIG / name
    if p.exists():
        st.image(str(p), caption=caption, use_column_width=True)
    else:
        st.info(f"缺少图片：{name}")


def page_benchmark():
    page_header("FRICTIONLAB AI / 实验对比", "E1–E6 实验与消融结果",
                "全部回归结果基于 5 折分组交叉验证（分组键：实验族 + 工况码）；经典模型 3 个随机种子（42/2025/2026）取均值±标准差。")
    s = load_summary()
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(kpi("最优 MAE", f"{s.get('e1_best_mae', 0.0291):.4f}", "集成模型 · 越低越好"), unsafe_allow_html=True)
    c2.markdown(kpi("最优 R²", f"{s.get('e1_best_r2', 0.627):.3f}", "可用子集 R² = 0.718"), unsafe_allow_html=True)
    c3.markdown(kpi("质量 ROC-AUC", "0.749", "ExtraTrees（RandomForest 0.749）"), unsafe_allow_html=True)
    c4.markdown(kpi("注意力 IoU", f"{s.get('attention', {}).get('iou_mean', 0.264):.3f}", "Oracle R² = 0.686"), unsafe_allow_html=True)
    c5.markdown(kpi("深度最优 R²", "0.341", "CNN-BiGRU（MAE 0.0371）"), unsafe_allow_html=True)
    exp = st.radio("选择实验组", ["E1 模型对比", "E2 输入消融", "E3 注意力消融", "E4 评估协议", "E5 质量判别", "E6 可解释性"],
                   horizontal=True, label_visibility="collapsed")
    if exp == "E1 模型对比":
        st.markdown("<div class='fl-takeaway'>核心结论：物理特征集成模型（0.6×Physics-Huber + 0.4×GBR-Huber）取得最优 MAE 0.0291、R² 0.627；仅 3 个物理特征的 Physics-Huber（4 参数）优于 11 个端到端深度模型中的全部结果，小样本下物理先验比参数量更重要。</div>", unsafe_allow_html=True)
        show_table(OUT / "metrics" / "e1_all_models.csv")
        show_image("fig_all_models_comparison.png", "E1 全部模型 MAE 对比（误差棒为跨折/种子标准差）")
        show_image("fig_pred_vs_actual.png", "最佳集成模型 OOF 预测 vs 真实 μ 与残差图（seed=42 OOF）")
    elif exp == "E2 输入消融":
        st.markdown("<div class='fl-takeaway'>核心结论：仅使用 58 维力信号特征时 MAE 0.0305 / R² 0.546，反而略优于加入惯性/上下文后的全特征（0.0313 / 0.527）；仅使用 13 维上下文时 R² 为 −0.113，说明 μ 的主要信息在力信号形态中，小样本下冗余特征会增加方差。</div>", unsafe_allow_html=True)
        show_table(OUT / "metrics" / "e2_input_ablation_summary.csv")
        show_image("fig_input_ablation.png", "E2 特征组输入消融（RandomForest，5 折 × 3 种子）")
    elif exp == "E3 注意力消融":
        st.markdown("<div class='fl-takeaway'>核心结论：均匀注意力 / PGAP-Net 学习注意力 / Oracle 稳态窗的 R² 分别为 0.020 / 0.307 / 0.686；注意力 IoU = 0.264。μ 预测的瓶颈不在读数公式，而在“选对稳态区间”。</div>", unsafe_allow_html=True)
        show_table(OUT / "metrics" / "e3_attention_ablation.csv")
        show_table(OUT / "metrics" / "e1_deep_summary.csv")
        show_image("fig_attention_examples.png", "PGAP-Net 注意力权重与 v5 稳态区间对照（高/中/低/失败案例）")
    elif exp == "E4 评估协议":
        st.markdown("<div class='fl-takeaway'>核心结论：去重后随机 KFold 与分组 KFold 差异很小（MAE 0.0313 vs 0.0314），说明规范化去重与分组有效控制了泄漏；但留一族外推波动明显（速度族 R² 仅 0.007、组合(Z) MAE 0.058），未见实验族泛化仍是挑战。</div>", unsafe_allow_html=True)
        show_table(OUT / "metrics" / "e4_protocol_summary.csv")
        show_image("fig_protocol_comparison.png", "E4 留一族外推 vs 随机/分组划分")
    elif exp == "E5 质量判别":
        st.markdown("<div class='fl-takeaway'>核心结论：逻辑回归取得最高正类 F1 = 0.545；ExtraTrees / RandomForest 的 ROC-AUC 为 0.745 / 0.749，但默认阈值下召回率偏低；无监督 IsolationForest AUC 仅 0.571，深度 QualityCNN AUC 0.646。质量门更适合作为“风险提示 + 人工复核”。</div>", unsafe_allow_html=True)
        show_table(OUT / "metrics" / "e5_quality_summary.csv")
        deepq = OUT / "metrics" / "e5_deep_quality.csv"
        if deepq.exists():
            dq = pd.read_csv(deepq)
            st.caption("深度质量分类器 QualityCNN（5 折 OOF）：")
            st.markdown(dq[dq["fold"] == -1].round(4).to_markdown(index=False))
        show_image("fig_quality_roc_pr.png", "E5 质量分类 ROC / PR 曲线")
        show_image("fig_quality_confusion.png", "最佳质量分类模型混淆矩阵")
    else:
        st.markdown("<div class='fl-takeaway'>核心结论：f_act_q25 与 μ 的 Spearman ρ = 0.755；在质量可用子集上集成模型 R² = 0.718，需复核子集 R² = −0.030；误差随 μ 增大而放大，组合(Z) 与长程温度样本误差最大。</div>", unsafe_allow_html=True)
        if (OUT / "metrics" / "e6_attention_iou.csv").exists():
            iou = pd.read_csv(OUT / "metrics" / "e6_attention_iou.csv")
            st.markdown(f"<div class='fl-card'>注意力 vs v5 稳态区间：平均 IoU = <b>{iou['iou'].mean():.3f}</b> ± {iou['iou'].std():.3f}；注意力质量落在稳态窗内比例 = <b>{iou['mass_in_steady'].mean():.3f}</b>；中心位置偏差 = {iou['center_diff'].mean():.3f}（归一化时间）。</div>", unsafe_allow_html=True)
        show_image("fig_attention_examples.png", "PGAP-Net 注意力权重与 v5 稳态区间对照")
        show_image("fig_error_analysis.png", "误差结构：按质量标签 / 实验族")
        show_image("fig_physics_dependence.png", "物理特征依赖：f_act_q25 与 μ、温度与 μ、RF 特征重要性")
        for fn in ["e6_error_by_quality.csv", "e6_error_by_family.csv"]:
            p = OUT / "metrics" / fn
            if p.exists():
                st.markdown(f"**{fn}**")
                show_table(p)


def page_batch():
    page_header("FRICTIONLAB AI / 批量分析", "一次上传多个 CSV，批量得到 μ、质量风险与 3D 运动仿真",
                "适合一次处理一组实验记录：自动读取、估计基线、运行集成模型与质量门，汇总为可下载表格；并可对任一文件查看 3D 运动重建。")
    engine = get_engine()
    up_files = st.file_uploader("批量上传 CSV（支持多选；GBK / UTF-8；单次最多 30 个）", type=["csv"], accept_multiple_files=True)
    bc1, bc2 = st.columns([1, 2.6])
    with bc1:
        N_batch = st.number_input("批量正压力 N (N)", min_value=0.1, max_value=50.0, value=3.85, step=0.05, key="batch_normal_force")
    with bc2:
        st.caption("输出每个文件的 μ、质量风险与建议；再选择任一文件查看 3D 仿真与运动数据。上传文件不在训练集中时，基线由启发式估计。")
    if not up_files:
        st.markdown("""
<div class="fl-flow">
  <div class="item"><div class="n">STEP 01</div><div class="t">多选 CSV 上传</div><div class="d">一次选择一批测量记录（同一实验批次），避免逐个复制粘贴参数和手工记录结果。</div></div>
  <div class="item"><div class="n">STEP 02</div><div class="t">批量推理与质量筛选</div><div class="d">逐文件自动读取与预测，汇总文件名、时长、μ、各分量模型读数、质量风险与判定，支持导出 CSV。</div></div>
  <div class="item"><div class="n">STEP 03</div><div class="t">单文件 3D 复核</div><div class="d">对可疑或代表性文件调出 3D 运动仿真与逐点运动学数据，辅助判断多次牵引、尖峰或平台异常。</div></div>
</div>
""", unsafe_allow_html=True)
        return
    rows, cache = [], {}
    with st.spinner(f"正在批量分析 {min(len(up_files), 30)} 个 CSV..."):
        for up in up_files[:30]:
            t0 = time.time()
            try:
                raw = read_sensor_csv_bytes(up.getvalue(), source=up.name)
                res = engine.predict(raw, normal_force=float(N_batch))
                qp = float(res["quality_prob"])
                qtag = "可用" if qp < 0.35 else ("建议复核" if qp < 0.65 else "高风险")
                rows.append({
                    "文件": up.name, "采样点": int(res["n_points"]), "时长_s": round(float(res["duration"]), 2),
                    "dt_s": round(float(res["dt"]), 3), "预测μ": round(float(res["pred_ensemble"]), 4),
                    "Physics-Huber": round(float(res["pred_huber"]), 4), "GBR-Huber": round(float(res["pred_gbr"]), 4),
                    "PGAP-Net": (round(float(res["pred_pgap"]), 4) if np.isfinite(res["pred_pgap"]) else None),
                    "质量风险": round(qp, 3), "质量判定": qtag, "耗时_ms": round((time.time() - t0) * 1000, 0),
                    "备注": "",
                })
                cache[up.name] = (raw, res)
            except Exception as e:
                rows.append({"文件": up.name, "采样点": None, "时长_s": None, "dt_s": None, "预测μ": None,
                             "Physics-Huber": None, "GBR-Huber": None, "PGAP-Net": None, "质量风险": None,
                             "质量判定": "读取失败", "耗时_ms": None, "备注": str(e)[:80]})
    df = pd.DataFrame(rows)
    ok_df = df[df["预测μ"].notna()] if "预测μ" in df.columns else pd.DataFrame()
    st.markdown("<div class='fl-sec-title'>批量分析结果</div>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(kpi("上传文件数", f"{len(df)}", "单次最多 30 个"), unsafe_allow_html=True)
    c2.markdown(kpi("成功分析", f"{len(ok_df)}", "可读取并完成推理"), unsafe_allow_html=True)
    usable = int((df["质量判定"] == "可用").sum())
    c3.markdown(kpi("质量可用", f"{usable} / {len(df)}", f"{(usable / max(len(df), 1)) * 100:.1f}% 可直接采用"), unsafe_allow_html=True)
    c4.markdown(kpi("平均预测 μ", f"{ok_df['预测μ'].mean():.4f}" if len(ok_df) else "—", "批量样本均值"), unsafe_allow_html=True)
    st.dataframe(df, use_container_width=True, hide_index=True, height=min(430, 42 + 36 * len(df)))
    st.download_button("下载批量汇总 CSV", data=df.to_csv(index=False).encode("utf-8-sig"),
                       file_name="friction_batch_summary.csv", mime="text/csv")
    names = list(cache.keys())
    if names:
        st.markdown("<div class='fl-sec-title'>单文件详情与 3D 运动仿真</div>", unsafe_allow_html=True)
        sel_name = st.selectbox("选择文件", names)
        raw, res = cache[sel_name]
        qp = float(res["quality_prob"])
        with st.spinner("正在重建三维运动仿真..."):
            fig3d, minfo = build_motion_figure(raw, baseline=res["baseline"], normal_force=float(N_batch),
                                               pred_mu=res["pred_ensemble"], file_label=sel_name)
        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(kpi("集成预测 μ", f"{res['pred_ensemble']:.4f}", "Physics-Huber 0.6 + GBR-Huber 0.4"), unsafe_allow_html=True)
        k2.markdown(kpi("质量风险概率", f"{qp * 100:.1f}%", "低于 35% 可直接采用"), unsafe_allow_html=True)
        k3.markdown(kpi("有效时长", f"{minfo['duration']:.1f} s", f"{minfo['n_points']} 点重采样"), unsafe_allow_html=True)
        k4.markdown(kpi("峰值牵引尺度", f"{minfo['peak_force']:.4f}", "max((F−b)/N)"), unsafe_allow_html=True)
        st.plotly_chart(fig3d, use_container_width=True, config={"displaylogo": False, "scrollZoom": True})
        st.download_button("下载该文件 3D 运动与信号时序 (CSV)", data=minfo["motion"].to_csv(index=False).encode("utf-8-sig"),
                           file_name=f"friction_motion_{Path(sel_name).stem}.csv", mime="text/csv")


def page_about(summary: dict):
    page_header("FRICTIONLAB AI / 模型说明", "系统架构、参数与复现说明",
                "FrictionLab AI 是面向冰-金属摩擦实验的多任务时序学习工作台：从原始多通道波形给出 μ 读数，评估读数可信度，解释稳态注意力，并重建 3D 运动仿真。")
    st.markdown("""
<div class="fl-steps">
  <div class="fl-step"><div class="n">STEP 01</div><div class="t">数据工程</div><div class="d">408 CSV → SHA256 去重 229 条；GBK/UTF-8 兼容；v5 规则核心统一重算 μ 标签；质量弱监督标签 162 可用 / 67 需复核。</div></div>
  <div class="fl-step"><div class="n">STEP 02</div><div class="t">时序与特征</div><div class="d">整记录时间归一化重采样 192 点（8 通道）；提取 96 维物理/统计/频域/惯性特征（5 组）；训练折内标准化。</div></div>
  <div class="fl-step"><div class="n">STEP 03</div><div class="t">模型对比</div><div class="d">物理基线 + 9 个经典/物理模型 + 4 个深度时序模型（1D-CNN / BiGRU / CNN-BiGRU / PGAP-Net）；分组 5 折防泄漏。</div></div>
  <div class="fl-step"><div class="n">STEP 04</div><div class="t">可信读数与 3D 运动</div><div class="d">集成 μ、质量门、PGAP-Net 稳态注意力、实验物理指标与自动诊断；由 CSV 重建 3D 运动仿真，并支持批量分析与导出。</div></div>
</div>
""", unsafe_allow_html=True)
    if (FIG / "fig_architecture.png").exists():
        st.image(str(FIG / "fig_architecture.png"), caption="FrictionLab AI 总体技术路线", use_column_width=True)
    c1, c2 = st.columns([1.15, 1])
    with c1:
        st.markdown("### PGAP-Net 结构")
        if (FIG / "fig_pgap_architecture.png").exists():
            st.image(str(FIG / "fig_pgap_architecture.png"), caption="PGAP-Net：稳态注意力池化 + 物理读数层 + 质量多任务头", use_column_width=True)
        st.markdown("""
<div class="fl-card">
<b>输入</b>：8 通道 × 192 点（物理归一化力、a<sub>x/y/z</sub>、ω<sub>x/y/z</sub>、温度）+ 13 维上下文（通道掩码、dt、时长、N、采样率等）<br><br>
<b>共享编码器</b>：Stem Conv1D(32, k=5) → 3 × Residual Dilated Conv1D（32→64→64→64，dilation 1/2/4，GroupNorm + GELU）<br><br>
<b>稳态注意力头</b>：Conv1D(64→1) 输出逐时刻稳态 logit σ<sub>t</sub>；经 v5 稳态区间弱监督（BCE + Dice）训练；归一化 α<sub>t</sub> = σ<sub>t</sub> / Σσ<br><br>
<b>物理读数层（无自由回归参数）</b>：μ<sub>PGAP</sub> = Σ<sub>t</sub> α<sub>t</sub> · ((F<sub>t</sub> − b)/N)<br><br>
<b>质量多任务头</b>：以注意力池化表示 z = Σ α<sub>t</sub> h<sub>t</sub> 与上下文 c 拼接 → MLP → 质量 logit（加权 BCE）
</div>
""", unsafe_allow_html=True)
        st.markdown("""
<div class="fl-formula">训练损失 = BCE<sub>seg</sub>(σ, steady_mask) + 0.5·Dice + 0.2·BCE<sub>quality</sub><br>
优化器 AdamW（lr=1.5e-3，weight decay=1e-4，cosine，batch=32，早停 patience=20，seed=42/2025/2026）</div>
""", unsafe_allow_html=True)
    with c2:
        st.markdown("### 关键结果")
        test_best = summary.get("e1_best_model", "集成(Physics-Huber 0.6 + GBR-Huber 0.4)")
        st.markdown(f"""
<div class="fl-card">
<b>数据规模</b>：229 条独立波形（μ 有效 227；需复核 67）<br>
<b>主任务最优</b>：{test_best}<br>
&nbsp;&nbsp;MAE = <b>{summary.get('e1_best_mae', 0):.4f}</b> ± {summary.get('e1_best_mae_std', 0):.4f}　R² = <b>{summary.get('e1_best_r2', 0):.3f}</b> ± {summary.get('e1_best_r2_std', 0):.3f}<br>
<b>物理基线 B0-simple</b>：MAE = 0.0512，R² = 0.015 → 找稳态平台是核心难点<br>
<b>最佳单个经典模型</b>：Physics-Huber（活跃段 q10/q25/q50）MAE≈0.0305，R²≈0.575<br>
<b>深度模型中最好</b>：CNN-BiGRU MAE≈0.0371，R²≈0.341（小样本下弱于物理特征模型）<br>
<b>PGAP-Net</b>：MAE≈0.0353，R²≈0.307，注意力 IoU≈{summary.get('attention', {}).get('iou_mean', 0.264):.3f}；Oracle 稳态窗 R²=0.686 指示提升空间<br>
<b>质量分类</b>：最佳正类 F1≈0.545（逻辑回归），最高 ROC-AUC≈0.745–0.749（ExtraTrees / RandomForest）；深度 QualityCNN AUC≈0.646
</div>
""", unsafe_allow_html=True)
        st.markdown("### 局限与声明")
        st.markdown("""
<div class="fl-card">
· 样本仅 229 条且实验族分布不均；μ 标签来自规则管线 v5，不是独立计量金标准；v2/APP/v5 三版本一致性 r=0.661，提示标签噪声上限。<br>
· 上传的新文件不在训练集内时，基线由启发式估计，精度可能低于仓库样例；本工具仅用于教学/科研辅助，不替代计量校准。<br>
· PGAP-Net 的注意力监督来自 v5 稳态区间（规则知识蒸馏）；其 IoU 评估的是跨折泛化能力，而非完全无监督发现。
</div>
""", unsafe_allow_html=True)
    st.markdown("### 复现命令")
    st.code("""cd 02_代码
pip install -r requirements.txt
python src/data_build.py            # 数据工程：408 -> 229，标签/特征/审计图
python src/models_classic.py        # E1/E2/E4/E5 经典模型与消融
python src/deep_models.py --stage main
python src/pgap_net.py              # PGAP-Net 5 折
python src/deep_models.py --stage quality
python src/interpret.py             # E6 可解释性与汇总
streamlit run src/app.py            # 启动本工作台""", language="bash")


def main():
    ds, feats = load_tables()
    summary = load_summary()
    with st.sidebar:
        st.markdown("""
<div class="fl-brand">
  <div class="mark"><div class="logo">FL</div><div class="name">FrictionLab AI</div></div>
  <div class="sub">冰-金属摩擦系数智能预测与质量评估工作台</div>
</div>
""", unsafe_allow_html=True)
        page = st.radio("导航", ["数据总览", "信号浏览器", "智能读数", "批量分析", "实验对比", "模型说明"],
                        label_visibility="collapsed")
        st.markdown("""
<div class="fl-side-card"><b style="color:#FFFFFF">建议使用路径</b><br>
① 数据总览：了解 229 条独立波形与质量标签<br>
② 智能读数：上传 CSV → μ、质量风险、3D 运动仿真与诊断<br>
③ 批量分析：一次处理多个 CSV 并导出汇总表<br>
④ 实验对比：查看 E1–E6 图表与证据</div>
<div class="fl-side-status">v1.2 · 模型与 3D 引擎已就绪</div>
""", unsafe_allow_html=True)
    if page == "数据总览":
        page_overview(ds, summary)
    elif page == "信号浏览器":
        page_browser(ds)
    elif page == "智能读数":
        page_predict(ds)
    elif page == "批量分析":
        page_batch()
    elif page == "实验对比":
        page_benchmark()
    else:
        page_about(summary)


if __name__ == "__main__":
    main()
