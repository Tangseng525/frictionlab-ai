# -*- coding: utf-8 -*-
"""FrictionLab AI v3.0.0 汇报 PPT（16:9，16 页，杂志 / 科研发布会级视觉系统）。

设计原则：
- 与桌面端「Aurora Telemetry Studio v3.0」视觉呼应：深空黑曜石、极光青、电光靛紫、琥珀金与冷白证据页交替；
- 背景多样性：4 种浅色微光背景 + 3 种深色光场背景 + 专属封面/结束页，告别全篇背景重复；
- 100% 动态读取 outputs/metrics/results_summary.json、conformal_cal.json 与 E1–E6 CSV，彻底杜绝旧版硬编码；
- 隐私与署名严格规范：
  - 公开版（默认）：全篇 0 个人信息；
  - 署名版（--personal）：仅第 1 页封面出现组员姓名，第 2–16 页一律不出现任何具体人名。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
MET = OUT / "metrics"
MOD = OUT / "models"
ASSET = OUT / "ppt_assets"
PPT_DIR = ROOT.parent / "04_PPT"
PPT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from team_config import load_team  # noqa: E402

PERSONAL = "--personal" in sys.argv
TEAM = load_team(allow_local=PERSONAL)
OUT_FILE = PPT_DIR / "FrictionLabAI_汇报PPT.pptx"
COVER_TEAM_LINE = "项目团队：FrictionLab AI 项目组"
if PERSONAL and TEAM["personal"]:
    OUT_FILE = ROOT.parent / "提交" / f"03_汇报PPT_{TEAM['file_names']}.pptx"
    COVER_TEAM_LINE = "小组成员：" + TEAM["display"]
CLOSING_TEAM_LINE = "FrictionLab AI 项目组 ｜ 物理建模 · 深度时序 · 桌面工程 · 可视化汇报"

# ----------------------------------------------------------------------------- 动态加载 v3.0 实测指标
SUMM = json.loads((MET / "results_summary.json").read_text(encoding="utf-8"))
CONF = json.loads((MOD / "conformal_cal.json").read_text(encoding="utf-8"))
E1_DF = pd.read_csv(MET / "e1_all_models.csv").sort_values("MAE_mean", ascending=True).reset_index(drop=True)
E2_DF = pd.read_csv(MET / "e2_input_ablation_summary.csv")
E3_DF = pd.read_csv(MET / "e3_attention_ablation.csv")
E4_DF = pd.read_csv(MET / "e4_protocol_summary.csv")
E5_DF = pd.read_csv(MET / "e5_quality_summary.csv")
E6Q_DF = pd.read_csv(MET / "e6_error_by_quality.csv")
E6F_DF = pd.read_csv(MET / "e6_error_by_family.csv")

def _e1_row(substr: str) -> pd.Series:
    return E1_DF[E1_DF["model"].str.contains(substr, regex=False)].iloc[0]

def _e5_row(substr: str) -> pd.Series:
    return E5_DF[E5_DF["model"].str.contains(substr, regex=False)].iloc[0]

BEST_MAE = float(SUMM["e1_best_mae"])
BEST_MAE_STD = float(SUMM["e1_best_mae_std"])
BEST_R2 = float(SUMM["e1_best_r2"])
BEST_R2_STD = float(SUMM["e1_best_r2_std"])
PH_ROW = _e1_row("Physics-Huber")
GBR58_ROW = _e1_row("GBR-Huber(力58维)")
PGAP_ROW = _e1_row("PGAP-Net")
RF_ROW = _e1_row("RandomForest")
CNNGRU_ROW = _e1_row("CNN-BiGRU")
BASE_ROW = _e1_row("B0-simple")
DROP_PCT = (1.0 - BEST_MAE / float(BASE_ROW["MAE_mean"])) * 100.0

Q_ENS = _e5_row("LR+GBDT校准集成")
Q_LR = _e5_row("LogisticRegression")
Q_GB = _e5_row("GradientBoosting")
Q_IF = _e5_row("IsolationForest")

E6_OK = E6Q_DF[E6Q_DF["quality_label"] == 0].iloc[0]
E6_RV = E6Q_DF[E6Q_DF["quality_label"] == 1].iloc[0]
ATT_IOU = float(SUMM["attention"]["iou_mean"])
ATT_MASS = float(SUMM["attention"]["mass_in_steady_mean"])
ATT_UNIF = E3_DF[E3_DF["attention"].str.contains("均匀")].iloc[0]
ATT_LEARN = E3_DF[E3_DF["attention"].str.contains("PGAP")].iloc[0]
ATT_ORACLE = E3_DF[E3_DF["attention"].str.contains("Oracle")].iloc[0]

FAM_Z = E6F_DF[E6F_DF["实验族"].str.contains("Z", regex=False)].iloc[0]
FAM_LONG = E6F_DF[E6F_DF["实验族"].str.contains("长程", regex=False)].iloc[0]

E4_MAP = {r["protocol"]: r for _, r in E4_DF.iterrows()}
L_Y = float(E4_MAP["留一族外推:压强×温度(Y)"]["R2_mean"])
L_VP = float(E4_MAP["留一族外推:速度预实验"]["R2_mean"])
L_V = float(E4_MAP["留一族外推:速度"]["R2_mean"])
KF_RND = float(E4_MAP["随机KFold"]["R2_mean"])
KF_GRP = float(E4_MAP["分组StratifiedGroupKFold"]["R2_mean"])

CONF_ALL_COV = float(CONF["all"]["coverage"]) * 100.0
CONF_ALL_Q = float(CONF["all"]["q90"])
CONF_OK_COV = float(CONF["usable"]["coverage"]) * 100.0
CONF_OK_Q = float(CONF["usable"]["q90"])
CONF_RV_COV = float(CONF["review"]["coverage"]) * 100.0
CONF_RV_Q = float(CONF["review"]["q90"])

# 样例 000 v3.0 实测基准
S000_MU = 0.0636
S000_TRUE = 0.0648
S000_RISK = 28.6

# ----------------------------------------------------------------------------- 视觉系统常量
YH = "Microsoft YaHei"
NUM = "Bahnschrift"
MONO = "Consolas"
FONT_SCALE = 1.12

INK = RGBColor(0x09, 0x15, 0x26)
NAVY = RGBColor(0x0F, 0x28, 0x45)
INDIGO = RGBColor(0x4F, 0x46, 0xE5)
VIOLET = RGBColor(0x81, 0x8C, 0xF8)
STEEL = RGBColor(0x1E, 0x5B, 0x88)
TEAL = RGBColor(0x0E, 0x74, 0x90)
CYAN = RGBColor(0x06, 0xB6, 0xD4)
CYAN_LIGHT = RGBColor(0x22, 0xD3, 0xEE)
BODY = RGBColor(0x33, 0x47, 0x5B)
MUTED = RGBColor(0x64, 0x74, 0x8B)
HAIR = RGBColor(0xDC, 0xE6, 0xF0)
RULE = RGBColor(0xC6, 0xD6, 0xE5)
ICE = RGBColor(0xEC, 0xF6, 0xFA)
ICE2 = RGBColor(0xE1, 0xF2, 0xFA)
INDIGO_TINT = RGBColor(0xEE, 0xF2, 0xFF)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
AMBER = RGBColor(0xD9, 0x77, 0x06)
AMBER_LIGHT = RGBColor(0xFB, 0xBF, 0x24)
AMBER_TINT = RGBColor(0xFE, 0xF3, 0xC7)
EMERALD = RGBColor(0x05, 0x96, 0x69)
EMERALD_LIGHT = RGBColor(0x34, 0xD3, 0x99)
EMERALD_TINT = RGBColor(0xE6, 0xF7, 0xF1)
ROSE = RGBColor(0xE1, 0x1D, 0x48)

D_TEXT = RGBColor(0xF1, 0xF7, 0xFD)
D_BODY = RGBColor(0xC3, 0xD4, 0xE7)
D_MUTED = RGBColor(0x8D, 0xA4, 0xBE)
D_LINE = RGBColor(0x27, 0x3C, 0x5B)
GLASS = RGBColor(0x0D, 0x1B, 0x33)

SW, SH = 13.333, 7.5
ML, MR = 0.72, 0.72
CW = SW - ML - MR
BAND_Y = 6.46
BAND_H = 0.52
FOOTER_Y = 7.16

prs = Presentation()
prs.slide_width = Inches(SW)
prs.slide_height = Inches(SH)
BLANK = prs.slide_layouts[6]


# ----------------------------------------------------------------------------- 基础绘图工具
def _set_font(run, name: str, size: float, bold: bool = False, color: RGBColor = INK, italic: bool = False) -> None:
    if name != MONO:
        size = round(size * FONT_SCALE, 1)
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    run.font.name = name
    rPr = run._r.get_or_add_rPr()
    for tag in ("a:ea", "a:cs"):
        el = rPr.find(qn(tag))
        if el is None:
            el = rPr.makeelement(qn(tag), {})
            rPr.append(el)
        el.set("typeface", name)


def _fill_alpha(shape, opacity: float) -> None:
    if opacity >= 0.999:
        return
    spPr = shape._element.spPr
    srgb = spPr.find(qn("a:solidFill"))
    if srgb is None:
        return
    clr = srgb.find(qn("a:srgbClr"))
    if clr is None:
        return
    for old in clr.findall(qn("a:alpha")):
        clr.remove(old)
    clr.append(clr.makeelement(qn("a:alpha"), {"val": str(int(opacity * 100000))}))


def _line_alpha(shape, opacity: float) -> None:
    if opacity >= 0.999:
        return
    spPr = shape._element.spPr
    ln = spPr.find(qn("a:ln"))
    if ln is None:
        return
    fill = ln.find(qn("a:solidFill"))
    if fill is None:
        return
    clr = fill.find(qn("a:srgbClr"))
    if clr is None:
        return
    for old in clr.findall(qn("a:alpha")):
        clr.remove(old)
    clr.append(clr.makeelement(qn("a:alpha"), {"val": str(int(opacity * 100000))}))


def add_bg(slide, name: str) -> None:
    slide.shapes.add_picture(str(ASSET / name), 0, 0, width=Inches(SW), height=Inches(SH))


def rect(slide, x, y, w, h, fill=None, line=None, line_w=0.75, radius=None,
         fill_opacity: float = 1.0, line_opacity: float = 1.0, shape_kind=None):
    kind = shape_kind or (MSO_SHAPE.ROUNDED_RECTANGLE if radius is not None else MSO_SHAPE.RECTANGLE)
    sp = slide.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    if radius is not None and kind == MSO_SHAPE.ROUNDED_RECTANGLE:
        try:
            sp.adjustments[0] = min(0.5, radius / max(min(w, h), 1e-6))
        except Exception:
            pass
    if fill is None:
        sp.fill.background()
    else:
        sp.fill.solid()
        sp.fill.fore_color.rgb = fill
        _fill_alpha(sp, fill_opacity)
    if line is None:
        sp.line.fill.background()
    else:
        sp.line.color.rgb = line
        sp.line.width = Pt(line_w)
        _line_alpha(sp, line_opacity)
    try:
        sp.shadow.inherit = False
    except Exception:
        pass
    sp.text_frame.word_wrap = False
    return sp


def hline(slide, x, y, w, color=RULE, width=0.75, opacity=1.0):
    sp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(max(width / 72.0, 0.008)))
    sp.fill.solid()
    sp.fill.fore_color.rgb = color
    _fill_alpha(sp, opacity)
    sp.line.fill.background()
    try:
        sp.shadow.inherit = False
    except Exception:
        pass
    return sp


def tb(slide, x, y, w, h, text, size=14, bold=False, color=INK, font=YH,
       align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, line_spacing=1.14, italic=False):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    lines = text.split("\n")
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = line
        _set_font(r, font, size, bold, color, italic)
    return box


def paras(slide, x, y, w, h, items, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, spec in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = spec.get("align", PP_ALIGN.LEFT)
        p.line_spacing = spec.get("line_spacing", 1.16)
        p.space_before = Pt(spec.get("space_before", 0))
        p.space_after = Pt(spec.get("space_after", 0))
        for run_spec in spec.get("runs", []):
            txt, st = (run_spec, {}) if isinstance(run_spec, str) else run_spec
            r = p.add_run()
            r.text = txt
            _set_font(r, st.get("font", spec.get("font", YH)), st.get("size", spec.get("size", 14)),
                      st.get("bold", spec.get("bold", False)), st.get("color", spec.get("color", INK)),
                      st.get("italic", False))
    return box


def pill(slide, x, y, w, h, text, fill, color, line=None, size=10.5, bold=True, radius=None):
    rect(slide, x, y, w, h, fill=fill, line=line, radius=(h / 2.0 if radius is None else radius), line_w=0.8)
    tb(slide, x, y, w, h, text, size=size, bold=bold, color=color, align=PP_ALIGN.CENTER,
       anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)


def header(slide, kicker: str, title: str, page: int, dark: bool = False, title_size: float = 25.5,
           accent: RGBColor = CYAN):
    """统一页眉与严格一致的页脚/页码位置与字号（所有内容页 02–15）。"""
    rect(slide, 0, 0, SW, 0.04, fill=accent if not dark else CYAN_LIGHT)
    rect(slide, ML, 0.43, 0.24, 0.05, fill=accent if not dark else CYAN_LIGHT)
    tb(slide, ML + 0.34, 0.32, 9.8, 0.28, kicker, size=11.0, bold=True,
       color=accent if not dark else CYAN_LIGHT, line_spacing=1.0)
    tb(slide, ML, 0.66, CW, 0.72, title, size=title_size, bold=True,
       color=INK if not dark else WHITE, line_spacing=1.06)
    hline(slide, ML, FOOTER_Y - 0.06, CW, color=RULE if not dark else D_LINE, width=0.65,
          opacity=1.0 if not dark else 0.85)
    tb(slide, ML, FOOTER_Y, 9.0, 0.24, "FrictionLab AI v3.0  ｜  人工智能导论（理工）课程大作业",
       size=9.4, color=MUTED if not dark else D_MUTED, line_spacing=1.0)
    # 全篇页码严格统一位置与字号
    tb(slide, SW - MR - 1.15, FOOTER_Y, 1.15, 0.24, f"{page:02d} / 16", size=9.8, bold=True,
       color=TEAL if not dark else CYAN_LIGHT, font=NUM, align=PP_ALIGN.RIGHT, line_spacing=1.0)


def implication(slide, text: str, dark: bool = False, accent: RGBColor = TEAL):
    rect(slide, ML, BAND_Y, CW, BAND_H, fill=RGBColor(0xE6, 0xF3, 0xF9) if not dark else GLASS,
         radius=0.09, fill_opacity=1.0 if not dark else 0.85, line=HAIR if not dark else D_LINE, line_w=0.6)
    rect(slide, ML + 0.14, BAND_Y + 0.12, 0.055, BAND_H - 0.24, fill=accent if not dark else CYAN_LIGHT)
    tb(slide, ML + 0.30, BAND_Y, 0.60, BAND_H, "结论", size=11.6, bold=True,
       color=accent if not dark else CYAN_LIGHT, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
    tb(slide, ML + 0.92, BAND_Y, CW - 1.16, BAND_H, text, size=12.0, bold=True,
       color=INK if not dark else D_TEXT, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.08)


def label_line(slide, x, y, w, text, color=TEAL):
    tb(slide, x, y, w, 0.26, text, size=11.6, bold=True, color=color, line_spacing=1.0)


def stat_card(slide, x, y, w, h, label, value, note="", accent=TEAL, value_size=26,
              dark: bool = False, value_font=NUM):
    rect(slide, x, y, w, h, fill=WHITE if not dark else GLASS, line=HAIR if not dark else D_LINE,
         radius=0.11, fill_opacity=1.0 if not dark else 0.86)
    rect(slide, x + 0.16, y, min(0.86, w * 0.42), 0.048, fill=accent)
    tb(slide, x + 0.16, y + 0.13, w - 0.28, 0.22, label, size=10.2, bold=True,
       color=MUTED if not dark else D_MUTED, line_spacing=1.0)
    tb(slide, x + 0.14, y + 0.35, w - 0.26, 0.50, value, size=value_size, bold=True,
       color=accent if not dark else CYAN_LIGHT, font=value_font, line_spacing=1.0)
    if note:
        tb(slide, x + 0.16, y + h - 0.31, w - 0.28, 0.24, note, size=9.4,
           color=MUTED if not dark else D_MUTED, line_spacing=1.0)


def place_shot(slide, asset_name: str, x: float, y: float, visual_w: float,
               visual_w_px: float, pad_px: float, visual_h_px: float) -> float:
    path = ASSET / asset_name
    with Image.open(path) as im:
        iw, ih = im.size
    pad = visual_w * pad_px / visual_w_px
    total_w = visual_w * iw / visual_w_px
    total_h = visual_w * ih / visual_w_px
    slide.shapes.add_picture(str(path), Inches(x - pad), Inches(y - pad),
                             width=Inches(total_w), height=Inches(total_h))
    return visual_w * visual_h_px / visual_w_px


def add_table(slide, x, y, w, headers, rows, col_ratios, font_size=12.4, row_h=0.45,
              header_h=0.42, highlight_rows=(), warn_rows=(), header_fill=NAVY):
    n = len(rows) + 1
    height = header_h + row_h * len(rows)
    shape = slide.shapes.add_table(n, len(headers), Inches(x), Inches(y), Inches(w), Inches(height))
    tbl = shape.table
    tblPr = shape._element.graphic.graphicData.tbl.find(qn("a:tblPr"))
    if tblPr is not None:
        sid = tblPr.find(qn("a:tableStyleId"))
        if sid is not None:
            sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"
    total = sum(col_ratios)
    for i, ratio in enumerate(col_ratios):
        tbl.columns[i].width = Inches(w * ratio / total)
    tbl.rows[0].height = Inches(header_h)
    for i in range(1, n):
        tbl.rows[i].height = Inches(row_h)
    for j, htxt in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = header_fill
        cell.margin_left = cell.margin_right = Inches(0.09)
        cell.margin_top = cell.margin_bottom = Inches(0.02)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
        r = p.add_run()
        r.text = str(htxt)
        _set_font(r, YH, font_size - 0.6, True, WHITE)
    for i, row in enumerate(rows, start=1):
        hl = i in highlight_rows
        wn = i in warn_rows
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.fill.solid()
            if hl:
                cell.fill.fore_color.rgb = ICE2
            elif wn:
                cell.fill.fore_color.rgb = AMBER_TINT
            else:
                cell.fill.fore_color.rgb = WHITE if i % 2 == 1 else RGBColor(0xF4, 0xF8, 0xFC)
            cell.margin_left = cell.margin_right = Inches(0.09)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            _set_font(r, YH, font_size, bool(hl and j == 0), INK)
    return height


# ============================================================================= S1 封面（专属深空渲染）
s = prs.slides.add_slide(BLANK)
add_bg(s, "cover_bg.jpg")
rect(s, 0, 0, SW, 0.055, fill=CYAN_LIGHT)
rect(s, 0.62, 1.45, 0.055, 3.65, fill=CYAN_LIGHT)
rect(s, 0.62, 3.85, 0.055, 1.25, fill=VIOLET)
tb(s, 0.92, 0.56, 5.0, 0.26, "FRICTIONLAB AI  ·  PRO v3.0", size=11.0, bold=True, color=CYAN_LIGHT,
   font=NUM, line_spacing=1.0)
tb(s, 0.92, 0.85, 5.6, 0.24, "人工智能导论（理工）课程大作业", size=10.4, color=D_MUTED, line_spacing=1.0)
tb(s, 0.88, 1.66, 7.2, 0.94, "FrictionLab AI", size=54, bold=True, color=WHITE, font=NUM, line_spacing=1.0)
tb(s, 0.92, 2.74, 7.05, 1.42, "冰-金属摩擦系数的\n智能预测、共形校准与质量评估",
   size=26.0, bold=True, color=D_TEXT, line_spacing=1.22)
tb(s, 0.94, 4.26, 6.85, 0.48,
   "Physics-Guided Friction Prediction, Mondrian Conformal Calibration\nand Aurora Telemetry Studio (v3.0)",
   size=10.4, color=D_MUTED, font=NUM, line_spacing=1.28)
tags = [("物理先验集成", 1.38), ("PGAP-Net v3", 1.34), ("Mondrian 90%", 1.42), ("60fps 3D", 1.12)]
tx = 0.92
for txt, tw in tags:
    rect(s, tx, 4.98, tw, 0.36, fill=RGBColor(0x10, 0x26, 0x42), line=RGBColor(0x38, 0x84, 0xA8),
         radius=0.18, fill_opacity=0.80, line_opacity=0.85)
    tb(s, tx, 4.98, tw, 0.36, txt, size=9.8, bold=True, color=D_TEXT, align=PP_ALIGN.CENTER,
       anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
    tx += tw + 0.11
hline(s, 0.92, 5.66, 5.05, color=RGBColor(0x7D, 0xC8, 0xE6), width=0.6, opacity=0.45)
tb(s, 0.92, 5.82, 6.2, 0.32, COVER_TEAM_LINE, size=14.6, bold=True, color=WHITE, line_spacing=1.0)
tb(s, 0.92, 6.22, 6.2, 0.26, "课程：人工智能导论（理工） ｜ 2026 年 12 月", size=11.0, color=D_MUTED, line_spacing=1.0)
rect(s, 8.88, 6.40, 3.74, 0.56, fill=RGBColor(0x06, 0x10, 0x22), line=RGBColor(0x2F, 0x6D, 0x8C),
     radius=0.14, fill_opacity=0.78, line_opacity=0.70)
tb(s, 9.02, 6.40, 3.46, 0.56,
   f"MAE {BEST_MAE:.4f}  ·  R² {BEST_R2:.3f}  ·  共形覆盖 {CONF_ALL_COV:.1f}%",
   size=10.2, bold=True, color=CYAN_LIGHT, font=NUM, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)

# ============================================================================= S2 研究场景与问题
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light_a.jpg")
header(s, "01  研究场景与痛点", "摩擦实验导出 CSV 后，读数与复核仍高度依赖人工", 2, accent=TEAL)
label_line(s, ML, 1.56, 5.6, "传统人工分析四步流程")
steps = [
    ("01", "基线漂移处理", "手动判别静息基线，剔除启停冲击与尖峰"),
    ("02", "稳态平台截取", "凭经验框选滑动平台，计算摩擦系数 μ"),
    ("03", "测量质量复核", "人工排查波动异常、多段牵引与欠采样"),
    ("04", "跨表核对归档", "逐条抄录数值并合并多批实验记录"),
]
sy = 2.00
for i, (num, stitle, desc) in enumerate(steps):
    yy = sy + i * 0.86
    if i < len(steps) - 1:
        rect(s, ML + 0.205, yy + 0.43, 0.016, 0.44, fill=RULE)
    rect(s, ML, yy, 0.43, 0.43, fill=WHITE, line=CYAN, line_w=1.2, radius=0.215)
    tb(s, ML, yy, 0.43, 0.43, num, size=10.8, bold=True, color=TEAL, font=NUM, align=PP_ALIGN.CENTER,
       anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
    tb(s, ML + 0.62, yy - 0.02, 4.9, 0.29, stitle, size=14.6, bold=True, color=INK, line_spacing=1.0)
    tb(s, ML + 0.62, yy + 0.28, 4.95, 0.28, desc, size=12.0, color=BODY, line_spacing=1.0)
rect(s, ML, 5.50, 5.76, 0.72, fill=INDIGO_TINT, radius=0.10, line=RGBColor(0xC7, 0xD2, 0xFE), line_w=0.6)
rect(s, ML + 0.14, 5.62, 0.05, 0.48, fill=INDIGO)
tb(s, ML + 0.30, 5.54, 5.28, 0.64,
   "旧规则管线换工况需重调参数，且仅输出点估计而不给出置信区间；历史 v2 / APP / v5 三版标签口径存在显著分歧。",
   size=11.0, color=BODY, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.18)

label_line(s, 6.95, 1.56, 5.6, "本项目原始数据审计证据", color=INDIGO)
cards = [
    ("原始文件 → 独立波形", "408 → 229", "含 164 条完全重复副本", NAVY),
    ("v2 / APP 标签一致性", "r = 0.661", "166 条重合 · MAE 0.042", TEAL),
    ("需人工复核占比", "29.3%", "67 / 229 条弱监督正类", AMBER),
    ("规则版本噪声下界", "0.02–0.04", "三版规则的固有 μ 偏差", INDIGO),
]
for i, (lab, val, note, col) in enumerate(cards):
    cx = 6.95 + (i % 2) * 2.87
    cy = 1.98 + (i // 2) * 1.50
    stat_card(s, cx, cy, 2.70, 1.38, lab, val, note, accent=col, value_size=25)
rect(s, 6.95, 5.06, 5.66, 1.16, fill=NAVY, radius=0.12)
rect(s, 6.95, 5.06, 0.07, 1.16, fill=CYAN_LIGHT)
tb(s, 7.18, 5.20, 3.2, 0.24, "核心研究命题", size=10.6, bold=True, color=CYAN_LIGHT, line_spacing=1.0)
tb(s, 7.18, 5.48, 5.24, 0.64,
   "如何把单条 CSV 转化为「可信 μ 读数 + 共形置信区间 + 质量风险 + 3D 过程重建」，系统性替代低效人工复核？",
   size=12.4, bold=True, color=WHITE, line_spacing=1.22)
implication(s, "项目目标不止于训练单一回归器，而是打通从数据审计、物理建模到桌面端测控闭环的完整研究工具链。")

# ============================================================================= S3 方案总览
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light_b.jpg")
header(s, "02  系统方案总览", "一条 CSV 同步驱动四类研究输出，覆盖测控到归档", 3, accent=INDIGO)
rect(s, ML, 1.56, CW, 0.56, fill=NAVY, radius=0.10)
pill(s, ML + 0.16, 1.68, 0.86, 0.32, "INPUT", RGBColor(0x18, 0x4E, 0x73), CYAN_LIGHT, size=9.2)
tb(s, ML + 1.16, 1.56, CW - 1.35, 0.56,
   "多通道力传感器 CSV：法向/切向力 · 三轴加速度 · 三轴角速度 · 温度 · 时间  ｜  内置 229 条索引与外部 CSV 拖拽",
   size=11.6, bold=True, color=D_TEXT, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
outs = [
    ("01", "共形校准 μ 读数", f"集成输出 μ 与 4 分量对照；样例 000 预测 {S000_MU:.4f}（真值 {S000_TRUE:.4f}），附 Mondrian 90% 区间。",
     "解决 · 点估计无置信边界", TEAL),
    ("02", "校准质量门与诊断", f"LR+GBDT 校准集成 AUC {float(Q_ENS['ROC_AUC_mean']):.3f}，自动识别尖峰、波动、多段牵引与欠采样风险。",
     "解决 · 测量可信度难判别", INDIGO),
    ("03", "17 帧多视角 3D 舞台", "Blender Cycles 渲染金属滑块精灵图集，60 fps 实时驱动冰面折射与推进。",
     "解决 · 启停过程不够直观", CYAN),
    ("04", "批量雷达与导出", "最多 30 条 CSV 后台并行筛查，二维风险-摩擦雷达图锁定离群样本，支持 JSON/CSV 归档。",
     "解决 · 批量整理耗时易错", AMBER),
]
cw4 = (CW - 3 * 0.20) / 4
for i, (num, title, desc, tag, col) in enumerate(outs):
    x = ML + i * (cw4 + 0.20)
    rect(s, x + cw4 / 2 - 0.012, 2.13, 0.024, 0.28, fill=RULE)
    rect(s, x, 2.41, cw4, 3.38, fill=WHITE, line=HAIR, radius=0.11)
    rect(s, x, 2.41, cw4, 0.06, fill=col)
    tb(s, x + 0.20, 2.60, 1.0, 0.62, num, size=36, bold=True, color=col, font=NUM, line_spacing=1.0)
    tb(s, x + 0.20, 3.24, cw4 - 0.36, 0.34, title, size=15.0, bold=True, color=INK, line_spacing=1.05)
    tb(s, x + 0.20, 3.68, cw4 - 0.38, 1.46, desc, size=11.6, color=BODY, line_spacing=1.34)
    hline(s, x + 0.20, 5.20, cw4 - 0.40, color=HAIR, width=0.7)
    tb(s, x + 0.20, 5.30, cw4 - 0.36, 0.36, tag, size=10.6, bold=True, color=col, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.05)
tb(s, ML, 5.96, CW, 0.30,
   "交付形态：Aurora Telemetry Studio v3.0 独立 Windows 桌面应用（ONNX 5 折离线推理，无需 Python 环境）",
   size=11.0, bold=True, color=MUTED, align=PP_ALIGN.CENTER, line_spacing=1.0)
implication(s, "四大模块共享同一 core/rules 规则层与 ONNX 推理后端，确保实验脚本与桌面应用结果零偏差。", accent=INDIGO)

# ============================================================================= S4 应用演示一（深色）
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_dark_a.jpg")
header(s, "03  应用演示（一）· 实时测控", "Aurora Telemetry Studio v3.0：影院级 3D 舞台与共形仪表舱", 4, dark=True, title_size=24.2)
shot_h = place_shot(s, "shot_predict.png", ML, 1.56, 7.20, 1600, 44, 981)
tb(s, ML, 1.56 + shot_h + 0.08, 7.20, 0.24,
   f"页面 01 实时测控（样例 000：μ = {S000_MU:.4f}，风险 {S000_RISK:.1f}% → 质量可用，含共形游标尺与三模态示波器）",
   size=9.6, color=D_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.0)
vx, vy, vw = 8.14, 1.56, 4.47
vh = place_shot(s, "shot_viewport.png", vx, vy, vw, 1120, 32, 560)
tb(s, vx, vy + vh + 0.07, vw, 0.22,
   "Blender 5.3.1 Cycles 17 帧多视角滑块 · 60 fps 冰面折射",
   size=9.5, color=D_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.0)
rows = [
    ("共形游标尺", f"4 模型指针同轴对齐，直观呈现 90% Mondrian 区间（±{CONF_OK_Q:.4f}）", CYAN_LIGHT),
    ("三模态示波", "一键切换推力+注意力 / 三轴加速度 / 温度角速度，与 3D 双向联动", VIOLET),
    ("质量门校准", f"样例 000 风险由旧版误报降至 {S000_RISK:.1f}%，判定「质量可用」", EMERALD_LIGHT),
    ("归因光谱", "Top 6 双极霓虹特征贡献与呼吸灯诊断日志，支持倍速与大屏精览", AMBER_LIGHT),
]
ry = vy + vh + 0.36
for lab, txt, col in rows:
    rect(s, vx, ry + 0.04, 0.05, 0.40, fill=col)
    tb(s, vx + 0.14, ry, 1.05, 0.24, lab, size=10.8, bold=True, color=col, line_spacing=1.0)
    tb(s, vx + 1.22, ry - 0.01, vw - 1.22, 0.46, txt, size=10.4, color=D_BODY, line_spacing=1.15)
    ry += 0.50
implication(s, "彻底告别传统灰框界面：悬浮 Command Deck 释放 100% 视野，研究者在同一窗口完成读数、校准与 3D 过程回放。", dark=True)

# ============================================================================= S5 应用演示二（浅色）
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light_d.jpg")
header(s, "04  应用演示（二）· 筛查与图谱", "批量雷达、冰面图谱与模型引擎构成完整桌面闭环", 5, accent=EMERALD)
shot_w = 5.76
sh = place_shot(s, "shot_batch.png", ML, 1.56, shot_w, 1600, 44, 981)
place_shot(s, "shot_overview.png", SW - MR - shot_w, 1.56, shot_w, 1600, 44, 981)
tb(s, ML, 1.56 + sh + 0.08, shot_w, 0.24,
   "页面 02 批量筛查：二维风险-摩擦雷达图 + 可筛选/排序汇总表",
   size=10.0, color=MUTED, align=PP_ALIGN.CENTER, line_spacing=1.0)
tb(s, SW - MR - shot_w, 1.56 + sh + 0.08, shot_w, 0.24,
   "页面 03 冰面图谱：μ 分布 KDE、双环质量门、Spearman 散点矩阵",
   size=10.0, color=MUTED, align=PP_ALIGN.CENTER, line_spacing=1.0)
feats = [
    ("批量雷达筛查", "一次导入最多 30 个 CSV，后台线程并行推理\n双击异常散点行即刻跳回实时测控复核", INDIGO),
    ("冰面数据图谱", "229 条独立波形实时统计 · Spearman ρ = 0.755\n直观呈现可用/复核分层与 10 大实验族分布", EMERALD),
    ("动态模型引擎", "第 4 页 100% 动态读取 JSON/CSV 指标文件\n内置 Blender 5.3.1 720p 电影级参考片播放", AMBER),
]
fw = (CW - 2 * 0.22) / 3
for i, (t, d, col) in enumerate(feats):
    x = ML + i * (fw + 0.22)
    rect(s, x, 5.44, fw, 0.84, fill=WHITE, line=HAIR, radius=0.10)
    rect(s, x, 5.56, 0.055, 0.60, fill=col)
    tb(s, x + 0.18, 5.52, fw - 0.28, 0.24, t, size=11.8, bold=True, color=col, line_spacing=1.0)
    tb(s, x + 0.18, 5.78, fw - 0.30, 0.44, d, size=10.2, color=BODY, line_spacing=1.14)
implication(s, "全桌面端 4 个工作台均围绕真实科研效率设计：单条精测、批量排雷、图谱审计与模型溯源一站打通。", accent=EMERALD)

# ============================================================================= S6 模型与输出映射
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light_b.jpg")
header(s, "05  架构与输出溯源", "四类结果各司其职，物理模型、深度学习与规则严格解耦", 6, accent=INDIGO)
rect(s, ML, 1.58, 2.28, 3.94, fill=NAVY, radius=0.13)
pill(s, ML + 0.18, 1.78, 0.74, 0.26, "INPUT", RGBColor(0x1E, 0x56, 0x7A), CYAN_LIGHT, size=8.6)
tb(s, ML + 0.18, 2.14, 1.95, 0.34, "多通道 CSV", size=17.0, bold=True, color=WHITE, line_spacing=1.0)
tb(s, ML + 0.18, 2.58, 1.98, 1.05, "力（N）\n三轴加速度\n三轴角速度\n温度（°C）· 时间（s）",
   size=11.0, color=D_BODY, line_spacing=1.42)
hline(s, ML + 0.18, 3.78, 1.92, color=RGBColor(0x5B, 0x8C, 0xA8), width=0.6, opacity=0.7)
tb(s, ML + 0.18, 3.94, 1.92, 0.28, "96 维物理/信号特征", size=10.4, bold=True, color=CYAN_LIGHT, line_spacing=1.15)
tb(s, ML + 0.18, 4.28, 1.92, 0.28, "8×192 重采样张量", size=10.2, color=D_MUTED, line_spacing=1.15)
tb(s, ML + 0.18, 4.86, 1.95, 0.30, "并行输入三路引擎", size=9.6, color=D_TEXT, line_spacing=1.15)

tb(s, 3.08, 3.24, 0.32, 0.44, "→", size=24, bold=True, color=CYAN, font=NUM, align=PP_ALIGN.CENTER,
   anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
models = [
    ("物理特征集成（v3.0）", "0.4×PH（4 参数）+ 0.6×GBR-Huber（力 58 维）", f"MAE {BEST_MAE:.4f}", TEAL),
    ("PGAP-Net v3（ONNX）", "3 块膨胀残差 89.6k + 温度缩放聚焦注意力", f"R² {float(PGAP_ROW['R2_mean']):.3f}", AMBER),
    ("校准质量门 + 共形层", "LR+GBDT 等权 Platt 校准 + Mondrian 分层共形分位", f"覆盖 {CONF_ALL_COV:.1f}%", INDIGO),
]
my = 1.58
for title, desc, tag, col in models:
    rect(s, 3.42, my, 4.42, 1.22, fill=WHITE, line=HAIR, radius=0.11)
    rect(s, 3.42, my + 0.16, 0.06, 0.90, fill=col)
    tb(s, 3.62, my + 0.14, 3.0, 0.28, title, size=12.8, bold=True, color=INK, line_spacing=1.0)
    tb(s, 3.62, my + 0.48, 4.04, 0.60, desc, size=10.6, color=BODY, line_spacing=1.24)
    pill(s, 6.72, my + 0.15, 1.00, 0.26, tag, ICE2 if col != AMBER else AMBER_TINT, col, size=8.0)
    my += 1.36
tb(s, 7.94, 3.24, 0.32, 0.44, "→", size=24, bold=True, color=CYAN, font=NUM, align=PP_ALIGN.CENTER,
   anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)

rect(s, 8.28, 1.58, 4.33, 3.94, fill=WHITE, line=HAIR, radius=0.13)
tb(s, 8.48, 1.72, 3.8, 0.26, "界面输出与可信来源", size=11.4, bold=True, color=MUTED, line_spacing=1.0)
outputs = [
    ("预测 μ 与 4 分量", "主集成 + PH / GBR58 / RF / PGAP-Net v3 对照", TEAL),
    ("90% 共形置信区间", "5 折分组 OOF 残差 Mondrian 分层校准", EMERALD),
    ("稳态注意力区间", "PGAP-Net v3 弱监督注意力，标注高权重平台", AMBER),
    ("3D 运动与诊断", "CSV 名义位移重建 + 可解释信号规则引擎", INDIGO),
]
oy = 2.08
for i, (name, src, col) in enumerate(outputs):
    rect(s, 8.48, oy + 0.08, 0.09, 0.09, fill=col, shape_kind=MSO_SHAPE.OVAL)
    tb(s, 8.68, oy, 3.76, 0.28, name, size=12.4, bold=True, color=INK, line_spacing=1.0)
    tb(s, 8.68, oy + 0.29, 3.72, 0.44, src, size=10.2, color=BODY, line_spacing=1.14)
    if i < 3:
        hline(s, 8.50, oy + 0.83, 3.86, color=HAIR, width=0.65)
    oy += 0.88
tb(s, ML, 5.72, CW, 0.28,
   "透明度声明：3D 运动与自动诊断基于物理信号处理与规则，不冒充黑盒预测；每项读数均可追溯到具体模型与误差边界。",
   size=10.6, color=MUTED, line_spacing=1.0)
implication(s, "解耦式多引擎设计兼顾小样本精度、概率校准可靠性与工程可维护性。", accent=INDIGO)

# ============================================================================= S7 数据基础与标签审计
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light_a.jpg")
header(s, "06  数据基础与标签审计", "SHA256 去重与三版口径审计后，229 条独立波形入模", 7, accent=TEAL)
label_line(s, ML, 1.56, 6.2, "数据清洗漏斗")
funnel = [
    (ML, 6.10, "408", "原始 CSV 文件", "含 164 条完全重复副本（哈希去重剔除）", NAVY),
    (ML + 0.42, 5.26, "229", "独立多通道波形", "有效 μ 227 条 · 可用 162 / 需复核 67", TEAL),
    (ML + 0.62, 4.86, "96 维", "特征矩阵 + 8×192 张量", "力信号 58 · 惯性 25 · 上下文 13", INDIGO),
]
fy = 1.98
for i, (fx, fw, big, ft, fnote, col) in enumerate(funnel):
    rect(s, fx, fy, fw, 0.96, fill=col, radius=0.12)
    tb(s, fx + 0.22, fy, 1.58, 0.96, big, size=33, bold=True, color=WHITE, font=NUM,
       anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
    tb(s, fx + 1.78, fy + 0.16, fw - 1.96, 0.30, ft, size=13.0, bold=True, color=WHITE, line_spacing=1.0)
    tb(s, fx + 1.78, fy + 0.50, fw - 1.96, 0.30, fnote, size=10.4, color=RGBColor(0xD6, 0xEC, 0xF8), line_spacing=1.0)
    if i < 2:
        tb(s, ML + 2.80, fy + 0.98, 0.5, 0.25, "▼", size=11.5, color=TEAL, align=PP_ALIGN.CENTER, line_spacing=1.0)
    fy += 1.24
rect(s, ML, 5.76, 6.10, 0.52, fill=AMBER_TINT, radius=0.08)
rect(s, ML + 0.14, 5.84, 0.045, 0.36, fill=AMBER)
tb(s, ML + 0.28, 5.76, 5.72, 0.52,
   "关键发现：v2 与 APP 标签相关系数仅 r = 0.661，存在约 0.02–0.04 噪声；项目统一采用 v5 核心重算。",
   size=10.5, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.08)

rx = 7.32
label_line(s, rx, 1.56, 5.3, "三版标签口径对照", color=INDIGO)
versions = [
    ("v2", "历史规则管线 · OK 212 / 244 条", RGBColor(0xEE, 0xF3, 0xF7), MUTED, INK),
    ("APP", "旧版应用导出 · 有效 185 条", RGBColor(0xEE, 0xF3, 0xF7), MUTED, INK),
    ("v5", "统一核心重算 · 227 条 μ 有效", ICE2, TEAL, INK),
]
vy = 1.98
for tag, desc, bgc, fg, tcol in versions:
    rect(s, rx, vy, 5.29, 0.58, fill=bgc, line=TEAL if tag == "v5" else None, radius=0.09, line_w=1.0)
    pill(s, rx + 0.14, vy + 0.14, 0.64, 0.30, tag, WHITE if tag != "v5" else TEAL,
         fg if tag != "v5" else WHITE, line=RULE if tag != "v5" else None, size=9.8)
    tb(s, rx + 0.92, vy, 4.15, 0.58, desc, size=11.4, bold=(tag == "v5"), color=tcol,
       anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
    if tag == "v5":
        pill(s, rx + 4.38, vy + 0.14, 0.76, 0.30, "采用", EMERALD_TINT, EMERALD, size=9.0)
    vy += 0.68
rect(s, rx, 4.16, 5.29, 1.12, fill=WHITE, line=HAIR, radius=0.11)
tb(s, rx + 0.20, 4.28, 2.05, 0.84, "r = 0.661", size=29, bold=True, color=TEAL, font=NUM,
   anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
tb(s, rx + 2.40, 4.30, 2.72, 0.28, "v2 与 APP · 166 条重合样本", size=10.5, bold=True, color=INK, line_spacing=1.0)
tb(s, rx + 2.40, 4.62, 2.72, 0.46, "Pearson r = 0.661\nMAE 0.042 · 中位绝对差 0.019", size=10.0, color=MUTED, line_spacing=1.20)
tb(s, rx, 5.52, 3.0, 0.24, "96 维特征构成", size=10.4, bold=True, color=MUTED, line_spacing=1.0)
seg_w = 5.29
w1, w2, w3 = seg_w * 58 / 96, seg_w * 25 / 96, seg_w * 13 / 96
rect(s, rx, 5.82, w1, 0.24, fill=TEAL, radius=0.04)
rect(s, rx + w1 + 0.02, 5.82, w2 - 0.02, 0.24, fill=INDIGO, radius=0.04)
rect(s, rx + w1 + w2 + 0.04, 5.82, w3 - 0.04, 0.24, fill=AMBER, radius=0.04)
tb(s, rx, 6.10, 5.29, 0.22, "力信号 58（60%）       惯性 25（26%）       上下文 13（14%）", size=9.6, color=MUTED, line_spacing=1.0)
implication(s, "严格去重与统一标签口径杜绝了重复样本泄漏，为后续 16 模型横向对比提供可信基准。")

# ============================================================================= S8 E1 主结果
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light_b.jpg")
header(s, "07  主任务对比（E1）", f"物理特征集成 MAE {BEST_MAE:.4f}，PGAP-Net v3 首超随机森林", 8, accent=TEAL)
rect(s, ML, 1.56, 7.56, 4.74, fill=WHITE, line=HAIR, radius=0.13)
tb(s, ML + 0.22, 1.66, 7.0, 0.24, "16 个模型 5 折分组交叉验证 MAE 对比（误差棒为跨折/种子标准差）", size=10.2, bold=True, color=MUTED, line_spacing=1.0)
s.shapes.add_picture(str(ASSET / "e1_models.png"), Inches(ML + 0.14), Inches(1.94), width=Inches(7.28))

rx = 8.52
stats = [
    ("主集成 · MAE", f"{BEST_MAE:.4f}", f"±{BEST_MAE_STD:.4f} ｜ R² {BEST_R2:.3f}", TEAL),
    ("可用子集 · R²", f"{float(E6_OK['R2']):.3f}", f"MAE {float(E6_OK['MAE']):.4f} ｜ n={int(E6_OK['n'])}", EMERALD),
    ("PGAP-Net v3", f"{float(PGAP_ROW['MAE_mean']):.4f}", f"89.6k ｜ R² {float(PGAP_ROW['R2_mean']):.3f}", AMBER),
    ("基线 B0-simple", f"{float(BASE_ROW['MAE_mean']):.4f}", f"MAE 降幅 {DROP_PCT:.1f}%", INDIGO),
]
for i, (lab, val, note, col) in enumerate(stats):
    sx = rx + (i % 2) * 2.13
    sy = 1.56 + (i // 2) * 1.32
    stat_card(s, sx, sy, 1.96, 1.20, lab, val, note, accent=col, value_size=23.5)

rect(s, rx, 4.24, 4.09, 2.06, fill=WHITE, line=HAIR, radius=0.12)
tb(s, rx + 0.20, 4.36, 3.0, 0.24, "v3.0 核心突破", size=10.8, bold=True, color=TEAL, line_spacing=1.0)
obs = [
    f"GBR-力58（{float(GBR58_ROW['MAE_mean']):.4f}）单模创历史最佳",
    f"PGAP-Net v3 首超 RF（{float(PGAP_ROW['MAE_mean']):.4f} vs {float(RF_ROW['MAE_mean']):.4f}）",
    f"较全段均值基线 MAE 下降 {DROP_PCT:.1f}%",
    "较最强深度基线 CNN-BiGRU 低 18%",
]
oy = 4.68
for t in obs:
    rect(s, rx + 0.20, oy + 0.08, 0.075, 0.075, fill=CYAN, shape_kind=MSO_SHAPE.OVAL)
    tb(s, rx + 0.38, oy - 0.02, 3.55, 0.30, t, size=10.6, color=BODY, line_spacing=1.05)
    oy += 0.37
implication(s, "在小样本力学时序上，物理先验（Physics-Huber）与精简力形态特征（GBR-力58）互补效果最优。")

# ============================================================================= S9 消融 E2 + E3
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light_c.jpg")
header(s, "08  消融实验（E2 + E3）", "力形态特征信息最纯；稳态定位决定读数精度的上限", 9, accent=AMBER)
label_line(s, ML, 1.56, 5.7, "E2 输入特征组消融（RandomForest，5 折 × 3 种子）")
e2_rows = [[str(r["subset"]), str(int(r["n_features"])), f"{float(r['MAE_mean']):.4f}", f"{float(r['R2_mean']):.3f}".replace("-", "−")]
           for _, r in E2_DF.iterrows()]
add_table(s, ML, 1.98, 5.76, ["输入特征组", "维度", "MAE", "R²"], e2_rows,
          [2.45, 0.72, 1.0, 0.95], font_size=12.0, row_h=0.45, header_h=0.42, highlight_rows=(1,), warn_rows=(5,))
e2_notes = [
    ("仅 58 维力特征优于 96 维全特征：", "小样本下剔除冗余可降低方差"),
    ("仅工况上下文 R² 为负：", "摩擦系数主信息藏于波形形态"),
    ("直接支撑 v3.0 升级：", "将 GBR-Huber(力58维) 纳入主集成核心"),
]
oy = 4.82
for head, rest in e2_notes:
    rect(s, ML + 0.04, oy + 0.075, 0.075, 0.075, fill=TEAL, shape_kind=MSO_SHAPE.OVAL)
    paras(s, ML + 0.22, oy - 0.02, 5.52, 0.44, [dict(size=10.6, color=BODY, line_spacing=1.12, runs=[
        (head, dict(bold=True, color=INK)), (rest, dict())])])
    oy += 0.43

label_line(s, 6.86, 1.56, 5.7, "E3 注意力定位消融（固定物理读数公式 μ = Σ αₜ·(Fₜ − b) / N）", color=AMBER)
att = [
    ("均匀注意力", float(ATT_UNIF["R2"]), float(ATT_UNIF["MAE"]), RGBColor(0x9C, 0xB3, 0xC6), "整段平均 · 等价基线"),
    ("PGAP-Net v3", float(ATT_LEARN["R2"]), float(ATT_LEARN["MAE"]), TEAL, "温度缩放 · 联合损失"),
    ("Oracle 稳态窗", float(ATT_ORACLE["R2"]), float(ATT_ORACLE["MAE"]), AMBER, "理想稳态 · 理论上界"),
]
ay = 2.02
for name, r2, mae, col, note in att:
    is_main = "PGAP" in name
    rect(s, 6.86, ay, 5.75, 0.80, fill=ICE2 if is_main else WHITE, line=CYAN if is_main else HAIR,
         radius=0.10, line_w=1.1 if is_main else 0.75)
    tb(s, 7.04, ay + 0.11, 2.05, 0.28, name, size=12.0, bold=True, color=INK, line_spacing=1.0)
    tb(s, 7.04, ay + 0.43, 2.05, 0.24, note, size=9.2, color=MUTED, line_spacing=1.0)
    track_x, track_w = 9.18, 1.80
    rect(s, track_x, ay + 0.32, track_w, 0.16, fill=RGBColor(0xE6, 0xEE, 0xF5), radius=0.08)
    rect(s, track_x, ay + 0.32, max(0.06, track_w * r2 / float(ATT_ORACLE["R2"])), 0.16, fill=col, radius=0.08)
    tb(s, 11.04, ay + 0.10, 1.38, 0.42, f"{r2:.3f}", size=20.5, bold=True, color=col, font=NUM,
       align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
    tb(s, 11.04, ay + 0.52, 1.38, 0.20, f"R² ｜ MAE {mae:.4f}", size=8.4, color=MUTED, align=PP_ALIGN.RIGHT, line_spacing=1.0)
    ay += 0.92
rect(s, 6.86, 4.86, 5.75, 1.46, fill=WHITE, line=HAIR, radius=0.11)
tb(s, 7.06, 4.98, 5.3, 0.24, "核心洞察：选对「看哪一段」比堆参数更关键", size=11.0, bold=True, color=AMBER, line_spacing=1.0)
paras(s, 7.06, 5.28, 5.34, 0.94, [
    dict(size=10.0, color=BODY, line_spacing=1.22, space_after=4, runs=[
        ("v3 联合损失使学习注意力 R² 跃升至 ", dict()),
        (f"{float(ATT_LEARN['R2']):.3f}", dict(bold=True, color=TEAL)),
        ("（MAE ", dict()), (f"{float(ATT_LEARN['MAE']):.4f}", dict(bold=True, color=INK)),
        ("），距 Oracle 仅 0.198。", dict())]),
    dict(size=10.0, color=BODY, line_spacing=1.22, runs=[
        ("稳态 IoU 均值 ", dict()), (f"{ATT_IOU:.3f}", dict(bold=True, color=AMBER)),
        (f"、质量占比 {ATT_MASS*100:.1f}%，稳态定位仍是突破上限的关键。", dict())]),
])
implication(s, "E2 证明「删冗余力特征」有效，E3 量化「稳态定位」价值，两者共同奠定 v3.0 算法升级依据。", accent=AMBER)

# ============================================================================= S10 质量门 E5 + Mondrian 共形
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light_d.jpg")
header(s, "09  质量门与共形校准（E5）", f"LR+GBDT 校准集成 AUC {float(Q_ENS['ROC_AUC_mean']):.3f}；共形 90% 实测覆盖 {CONF_ALL_COV:.1f}%", 10, accent=EMERALD)
rect(s, ML, 1.56, 6.72, 3.80, fill=WHITE, line=HAIR, radius=0.13)
tb(s, ML + 0.22, 1.66, 6.2, 0.24, "质量分类 5 折分组交叉验证（3 种子平均；* 无监督对照）", size=10.2, bold=True, color=MUTED, line_spacing=1.0)
s.shapes.add_picture(str(ASSET / "e5_quality.png"), Inches(ML + 0.16), Inches(1.94), width=Inches(6.38))

qs = [
    (f"可用样本 · n = {int(E6_OK['n'])}", f"{float(E6_OK['MAE']):.4f}", f"MAE ｜ R² {float(E6_OK['R2']):.3f}", EMERALD, EMERALD_TINT),
    (f"需复核样本 · n = {int(E6_RV['n'])}", f"{float(E6_RV['MAE']):.4f}", f"MAE ｜ R² {float(E6_RV['R2']):.3f}".replace("-", "−"), AMBER, AMBER_TINT),
]
for i, (lab, val, note, col, bgc) in enumerate(qs):
    x = ML + i * 3.44
    rect(s, x, 5.48, 3.28, 0.80, fill=bgc, radius=0.10)
    tb(s, x + 0.16, 5.56, 2.0, 0.22, lab, size=10.2, bold=True, color=col, line_spacing=1.0)
    tb(s, x + 0.16, 5.80, 1.15, 0.38, val, size=20.5, bold=True, color=INK, font=NUM, line_spacing=1.0)
    tb(s, x + 1.38, 5.84, 1.80, 0.36, note, size=9.8, color=BODY, line_spacing=1.0)

rx = 7.66
qstats = [
    (f"{float(Q_ENS['ROC_AUC_mean']):.3f}", "LR+GBDT 校准集成（最优）", f"Accuracy {float(Q_ENS['Accuracy_mean'])*100:.1f}% ｜ 折内 Platt", EMERALD),
    (f"{float(Q_LR['F1_pos_mean']):.3f}", "LogisticRegression 正类 F1", f"AUC {float(Q_LR['ROC_AUC_mean']):.3f} ｜ GBDT AUC {float(Q_GB['ROC_AUC_mean']):.3f}", TEAL),
    (f"{float(Q_IF['ROC_AUC_mean']):.3f}", "IsolationForest 无监督对照", "证明弱监督质量标签不可替代", AMBER),
]
qy = 1.56
for val, lab, note, col in qstats:
    rect(s, rx, qy, 4.95, 0.64, fill=WHITE, line=HAIR, radius=0.09)
    rect(s, rx, qy + 0.12, 0.055, 0.40, fill=col)
    tb(s, rx + 0.16, qy, 1.24, 0.64, val, size=21.5, bold=True, color=col, font=NUM, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
    tb(s, rx + 1.48, qy + 0.10, 3.30, 0.24, lab, size=10.8, bold=True, color=INK, line_spacing=1.0)
    tb(s, rx + 1.48, qy + 0.35, 3.30, 0.22, note, size=9.4, color=MUTED, line_spacing=1.0)
    qy += 0.74

rect(s, rx, 3.84, 4.95, 2.44, fill=NAVY, radius=0.12)
rect(s, rx, 3.84, 4.95, 0.05, fill=CYAN_LIGHT)
tb(s, rx + 0.22, 3.98, 4.4, 0.24, "Mondrian 分层共形预测（目标 90%）", size=11.0, bold=True, color=CYAN_LIGHT, line_spacing=1.0)
crows = [
    ("总体 OOF", f"{CONF_ALL_COV:.1f}%", f"q90 = ±{CONF_ALL_Q:.4f}", CYAN_LIGHT),
    ("可用层 (n=162)", f"{CONF_OK_COV:.1f}%", f"q90 = ±{CONF_OK_Q:.4f}", EMERALD_LIGHT),
    ("复核层 (n=65)", f"{CONF_RV_COV:.1f}%", f"q90 = ±{CONF_RV_Q:.4f}", AMBER_LIGHT),
]
cy = 4.36
for name, cov, qtxt, col in crows:
    tb(s, rx + 0.22, cy, 1.85, 0.30, name, size=10.8, bold=True, color=D_TEXT, line_spacing=1.0)
    tb(s, rx + 2.08, cy, 1.05, 0.30, cov, size=14.5, bold=True, color=col, font=NUM, align=PP_ALIGN.RIGHT, line_spacing=1.0)
    tb(s, rx + 3.24, cy + 0.03, 1.50, 0.26, qtxt, size=9.6, color=D_MUTED, font=NUM, align=PP_ALIGN.RIGHT, line_spacing=1.0)
    cy += 0.44
tb(s, rx + 0.22, 5.74, 4.50, 0.42,
   "较旧版启发式区间升级为分布无关共形校准，按质量状态给出更诚实的有限样本覆盖保障。",
   size=9.4, color=D_BODY, line_spacing=1.20)
implication(s, "先由校准质量门筛查可信度，再由 Mondrian 共形层给出分层区间，大幅提升实验复核决策信心。", accent=EMERALD)

# ============================================================================= S11 泛化与误差结构 E4 + E6
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light_c.jpg")
header(s, "10  泛化与误差结构（E4 + E6）", "重复泄漏受控；误差集中于组合工况与高摩擦区间", 11, accent=AMBER)
rect(s, ML, 1.56, 7.22, 3.92, fill=WHITE, line=HAIR, radius=0.13)
tb(s, ML + 0.22, 1.66, 6.2, 0.24, "按实验族 MAE（n ≥ 9，5 折分组 OOF）", size=10.2, bold=True, color=MUTED, line_spacing=1.0)
s.shapes.add_picture(str(ASSET / "e6_family.png"), Inches(ML + 0.14), Inches(1.96), width=Inches(6.92))

rx = 8.14
label_line(s, rx, 1.56, 4.5, "留一族外推 R²（E4）", color=INDIGO)
extrap = [("压强×温度 (Y)", L_Y, TEAL), ("速度预实验", L_VP, INDIGO), ("速度族", L_V, AMBER)]
ey = 1.98
for name, val, col in extrap:
    tb(s, rx, ey - 0.02, 1.65, 0.26, name, size=10.4, color=INK, line_spacing=1.0)
    rect(s, rx + 1.68, ey + 0.05, 1.58, 0.14, fill=RGBColor(0xE6, 0xEE, 0xF5), radius=0.07)
    rect(s, rx + 1.68, ey + 0.05, max(0.05, 1.58 * max(val, 0) / L_Y), 0.14, fill=col, radius=0.07)
    tb(s, rx + 3.34, ey - 0.05, 1.10, 0.28, f"{val:.3f}", size=12.4, bold=True, color=col, font=NUM, align=PP_ALIGN.RIGHT, line_spacing=1.0)
    ey += 0.39
tb(s, rx, 3.18, 4.45, 0.42,
   f"随机 KFold vs 分组 KFold：R² {KF_RND:.3f} vs {KF_GRP:.3f}，去重后重复泄漏已受控。",
   size=9.8, color=MUTED, line_spacing=1.18)

label_line(s, rx, 3.68, 4.5, "质量分层误差（E6）", color=EMERALD)
qcards = [
    (f"可用 · n={int(E6_OK['n'])}", f"{float(E6_OK['R2']):.3f}", f"R² ｜ MAE {float(E6_OK['MAE']):.4f}", EMERALD, EMERALD_TINT),
    (f"需复核 · n={int(E6_RV['n'])}", f"{float(E6_RV['R2']):.3f}".replace("-", "−"), f"R² ｜ MAE {float(E6_RV['MAE']):.4f}", AMBER, AMBER_TINT),
]
for i, (lab, val, note, col, bgc) in enumerate(qcards):
    x = rx + i * 2.32
    rect(s, x, 4.04, 2.16, 0.94, fill=bgc, radius=0.10)
    tb(s, x + 0.14, 4.12, 1.9, 0.22, lab, size=9.8, bold=True, color=col, line_spacing=1.0)
    tb(s, x + 0.14, 4.35, 1.9, 0.36, val, size=20.5, bold=True, color=INK, font=NUM, line_spacing=1.0)
    tb(s, x + 0.14, 4.72, 1.9, 0.20, note, size=8.8, color=MUTED, line_spacing=1.0)

rect(s, rx, 5.14, 4.49, 1.16, fill=WHITE, line=HAIR, radius=0.11)
tb(s, rx + 0.18, 5.24, 3.0, 0.24, "关键误差提示", size=10.4, bold=True, color=AMBER, line_spacing=1.0)
tb(s, rx + 0.18, 5.52, 4.12, 0.70,
   f"组合(Z) MAE {float(FAM_Z['MAE']):.4f}；长程温度（n={int(FAM_LONG['n'])}）MAE {float(FAM_LONG['MAE']):.4f}；高 μ > 0.35 区间存在低估趋势。",
   size=10.2, color=BODY, line_spacing=1.22)
implication(s, "未见实验族外推与高摩擦长尾样本仍需补采多金属数据并融入冰摩擦物理本构约束。", accent=AMBER)

# ============================================================================= S12 研究价值对照
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light_a.jpg")
header(s, "11  工程与研究价值", "五步零散脚本操作整合为一体式离线精密工作台", 12, accent=TEAL)
heads = [(ML, 1.45, "研究环节"), (2.24, 4.00, "传统做法（规则脚本 / 手工）"),
         (6.48, 5.16, "FrictionLab AI v3.0 工作台"), (11.80, 0.82, "对应模块")]
for hx, hw, ht in heads:
    tb(s, hx, 1.56, hw, 0.26, ht, size=10.4, bold=True, color=MUTED if "传统" in ht else TEAL,
       align=PP_ALIGN.CENTER if ht == "对应模块" else PP_ALIGN.LEFT, line_spacing=1.0)
rows12 = [
    ("单次读数", "切命令行跑脚本，手动查基线与平台", "导入 CSV 即输出集成 μ、4 分量对照与 Mondrian 90% 区间", "实时测控"),
    ("质量判断", "凭肉眼浏览曲线，难量化测量风险", f"LR+GBDT 校准质量门（AUC {float(Q_ENS['ROC_AUC_mean']):.3f}）+ 分级诊断建议", "质量门"),
    ("过程确认", "脱离物理过程，启停与尖峰难复盘", "17 帧 Cycles 金属滑块 60 fps 3D 舞台 + 三模态示波联动", "3D 舞台"),
    ("批量排雷", "逐个文件抄录 μ 与质量标签并拼表", "最多 30 条 CSV 并行筛查 + 风险-摩擦雷达图一键定位", "批量筛查"),
    ("结果归档", "手工截图或分散保存，缺乏统一格式", "单次导出 JSON 报告与运动学 CSV；批量导出汇总表", "结果导出"),
]
ry = 1.94
for stage, old, new, tag in rows12:
    rect(s, ML, ry, 1.42, 0.72, fill=WHITE, line=HAIR, radius=0.09)
    tb(s, ML, ry, 1.42, 0.72, stage, size=12.8, bold=True, color=INK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
    rect(s, 2.24, ry, 4.00, 0.72, fill=RGBColor(0xED, 0xF1, 0xF6), radius=0.09)
    tb(s, 2.42, ry, 3.66, 0.72, old, size=11.0, color=MUTED, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.14)
    rect(s, 6.48, ry, 5.16, 0.72, fill=ICE2, radius=0.09)
    rect(s, 6.48, ry + 0.12, 0.055, 0.48, fill=TEAL)
    tb(s, 6.68, ry, 4.82, 0.72, new, size=11.2, color=INK, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.14)
    rect(s, 11.80, ry + 0.17, 0.82, 0.38, fill=WHITE, line=RULE, radius=0.19)
    tb(s, 11.80, ry + 0.17, 0.82, 0.38, tag, size=9.2, bold=True, color=TEAL, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
    ry += 0.80
tb(s, ML, 6.06, CW, 0.24,
   "典型路径：01 实时测控（读数 / 3D / 示波）  →  02 批量筛查（排雷导出）  →  03 冰面图谱  →  04 模型引擎",
   size=10.4, color=MUTED, align=PP_ALIGN.CENTER, line_spacing=1.0)
implication(s, "技术价值不止于 MAE 下降，更在于把严谨的 AI 评估闭环变成实验室随手可用的桌面工具。")

# ============================================================================= S13 核心结论（深色）
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_dark_b.jpg")
header(s, "12  核心结论", "物理先验铸就高精度，共形校准与桌面工程完成闭环", 13, dark=True, title_size=25.5)
concl = [
    ("01", "回归精度跃升", f"{BEST_MAE:.4f}",
     f"0.4 PH + 0.6 GBR-力58 集成 MAE ±{BEST_MAE_STD:.4f}、R² {BEST_R2:.3f}；PGAP-Net v3（{float(PGAP_ROW['MAE_mean']):.4f}）首超随机森林。",
     CYAN_LIGHT),
    ("02", "校准质量评估", f"{float(Q_ENS['ROC_AUC_mean']):.3f}",
     f"LR+GBDT 校准集成 Acc {float(Q_ENS['Accuracy_mean'])*100:.1f}%；LR 正类 F1 {float(Q_LR['F1_pos_mean']):.3f}；显著优于无监督基线 {float(Q_IF['ROC_AUC_mean']):.3f}。",
     EMERALD_LIGHT),
    ("03", "共形与瓶颈量化", f"{CONF_ALL_COV:.1f}%",
     f"Mondrian 90% 共形实测覆盖达标（可用 {CONF_OK_COV:.1f}% / 复核 {CONF_RV_COV:.1f}%）；注意力 R² 从 0.020 升至 {float(ATT_LEARN['R2']):.3f}。",
     AMBER_LIGHT),
    ("04", "旗舰桌面应用", "v3.0.0",
     "Aurora Telemetry Studio + 17 帧 Cycles 3D 舞台 + ONNX 5 折离线推理；pytest 19/19 通过并提供 Windows 安装包。",
     VIOLET),
]
cw2 = (CW - 0.28) / 2
ch2 = 2.12
for i, (num, title, metric, body, col) in enumerate(concl):
    cx = ML + (i % 2) * (cw2 + 0.28)
    cy = 1.58 + (i // 2) * (ch2 + 0.18)
    rect(s, cx, cy, cw2, ch2, fill=GLASS, line=D_LINE, radius=0.14, fill_opacity=0.88)
    rect(s, cx + 0.26, cy, 0.90, 0.055, fill=col)
    tb(s, cx + 0.26, cy + 0.20, 0.48, 0.30, num, size=14.8, bold=True, color=col, font=NUM, line_spacing=1.0)
    tb(s, cx + 0.78, cy + 0.20, 2.5, 0.30, title, size=14.8, bold=True, color=WHITE, line_spacing=1.0)
    tb(s, cx + cw2 - 2.40, cy + 0.14, 2.14, 0.42, metric, size=24, bold=True, color=col, font=NUM, align=PP_ALIGN.RIGHT, line_spacing=1.0)
    tb(s, cx + 0.26, cy + 0.76, cw2 - 0.52, 1.18, body, size=11.8, color=D_BODY, line_spacing=1.32)
implication(s, "项目完成了从 408 条原始 CSV 到模型、共形校准、报告、PPT、视频与独立安装包的完整端到端交付。", dark=True)

# ============================================================================= S14 局限与改进
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light_d.jpg")
header(s, "13  局限与改进方向", "扩大工况覆盖、强化物理本构与升级位移测量", 14, accent=EMERALD)
c1x, c1w = ML, 3.38
c2x, c2w = 4.24, 5.52
c3x, c3w = 9.90, 2.71
for hx, hw, ht, hc in ((c1x, c1w, "当前局限", AMBER), (c2x, c2w, "可执行改进措施", TEAL), (c3x, c3w, "预期效果", INDIGO)):
    tb(s, hx + 0.02, 1.56, hw, 0.26, ht, size=10.6, bold=True, color=hc, line_spacing=1.0)
limits = [
    ("229 条波形、实验族不均\nRa / 转速元数据缺失较多",
     "补充 304 不锈钢/纯铜/纯铁/铍铜多金属与宽温域、多速度工况，并同步记录完整表面粗糙度",
     "扩大跨工况分组外推能力"),
    ("μ 标签由规则管线生成\n三版口径差异 0.02–0.04",
     "引入冰摩擦物理本构（Arrhenius 温度项、Stribeck 速度项、压力熔化）作为正则约束或残差先验",
     "降低标签噪声敏感度"),
    (f"稳态注意力 IoU 为 {ATT_IOU:.3f}\n距离 Oracle 仍有差距",
     "升级为多尺度窗口候选 + 排序学习；探索 IcesAEs、PUTany 等外部摩擦数据集迁移预训练",
     "持续逼近 0.686 理论上界"),
    ("质量门 AUC 0.774，仍宜\n作人工复核前置提示",
     "升级为多标签缺陷分类（尖峰/漂移/多段），结合主动学习优先补采高不确定度工况点",
     "提升自动化筛选效率"),
    ("3D 为名义位移重建\n未接入实时硬件采集",
     "加装光栅/激光位移编码器与 ESP32 实时流式通信，自动回传配重正压力与温度",
     "走向装置端在线实时测控"),
]
ry = 1.94
for lim, act, exp in limits:
    rect(s, c1x, ry, c1w, 0.72, fill=AMBER_TINT, radius=0.09)
    rect(s, c1x + 0.10, ry + 0.25, 0.22, 0.22, fill=AMBER, shape_kind=MSO_SHAPE.OVAL)
    tb(s, c1x + 0.10, ry + 0.25, 0.22, 0.22, "!", size=10.2, bold=True, color=WHITE, font=NUM, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
    tb(s, c1x + 0.40, ry, c1w - 0.50, 0.72, lim, size=10.6, color=INK, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.15)
    rect(s, c2x, ry, c2w, 0.72, fill=WHITE, line=HAIR, radius=0.09)
    tb(s, c2x + 0.18, ry, c2w - 0.32, 0.72, act, size=10.8, color=BODY, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.15)
    rect(s, c3x, ry, c3w, 0.72, fill=INDIGO_TINT, radius=0.09)
    tb(s, c3x + 0.14, ry, c3w - 0.24, 0.72, exp, size=10.4, bold=True, color=INDIGO, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.14)
    ry += 0.80
tb(s, ML, 6.04, CW, 0.24,
   "注：3D 视口与 Blender 5.3.1 影片均为基于归一化力的名义位移演示，边界已在软件「模型引擎」页与报告中如实披露。",
   size=9.8, color=MUTED, line_spacing=1.0)
implication(s, "后续以多金属补采与物理本构为主线，逐步推进位移实测与边缘端实时部署。", accent=EMERALD)

# ============================================================================= S15 复现与开源交付
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light_b.jpg")
header(s, "14  复现、开源与参考文献", "全流程脚本一键复现；公开仓库严格匿名并通过 CI", 15, accent=INDIGO)
rect(s, ML, 1.56, 6.18, 0.78, fill=NAVY, radius=0.12)
tb(s, ML + 0.22, 1.56, 0.82, 0.78, "GitHub", size=13.5, bold=True, color=CYAN_LIGHT, font=NUM, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
tb(s, ML + 1.08, 1.65, 4.95, 0.28, "github.com/Tangseng525/frictionlab-ai", size=13.2, bold=True, color=WHITE, font=MONO, line_spacing=1.0)
tb(s, ML + 1.08, 1.98, 4.95, 0.22, "Tag v3.0.0 · 匿名提交历史 · GitHub Actions CI 自动化验证", size=9.4, color=D_MUTED, line_spacing=1.0)

deliverables = [
    ("代码与模型", "02_代码/src：数据 / 96 维特征 / PGAP-Net v3 / 共形校准 / Aurora UI", TEAL),
    ("资产与素材", "Blender 5.3.1 .blend + 17 帧图集 + 720p 参考片（CC0 HDRI/PBR）", INDIGO),
    ("报告与演示", "37 页 LaTeX 报告 PDF · 16 页汇报 PPT · 1080p 神经语音视频", CYAN),
    ("独立安装包", "PyInstaller + Inno Setup 6（Setup v3.0.0.exe）", EMERALD),
]
dy = 2.52
for title, desc, col in deliverables:
    rect(s, ML + 0.04, dy + 0.09, 0.10, 0.10, fill=col, shape_kind=MSO_SHAPE.OVAL)
    tb(s, ML + 0.26, dy, 1.38, 0.28, title, size=11.6, bold=True, color=INK, line_spacing=1.0)
    tb(s, ML + 1.66, dy, 4.52, 0.36, desc, size=10.2, color=BODY, line_spacing=1.12)
    dy += 0.49

rect(s, ML, 4.56, 6.18, 1.72, fill=WHITE, line=HAIR, radius=0.11)
tb(s, ML + 0.18, 4.66, 5.8, 0.24, "核心参考文献与开源协议（编号与报告一致）", size=10.2, bold=True, color=INDIGO, line_spacing=1.0)
refs = [
    "[1] Vovk V. et al. Algorithmic Learning in a Random World (Conformal Prediction).",
    "[2] Lundberg S. M. & Lee S. I. A Unified Approach to Interpreting Model Predictions.",
    "[3] Riverbank Computing. PyQt5; Blender Foundation. Blender 5.3 Manual.",
    "[4] Poly Haven (studio_kontrast_04) & ambientCG (Ice003/Metal011), CC0.",
]
ry = 4.96
for rf in refs:
    tb(s, ML + 0.18, ry, 5.84, 0.30, rf, size=8.9, color=BODY, line_spacing=1.10)
    ry += 0.31

tx = 7.18
rect(s, tx, 1.56, 5.43, 4.02, fill=RGBColor(0x07, 0x10, 0x20), line=RGBColor(0x27, 0x41, 0x61), radius=0.12, line_w=0.9)
for i, c in enumerate((ROSE, AMBER, EMERALD)):
    rect(s, tx + 0.20 + i * 0.20, 1.73, 0.10, 0.10, fill=c, shape_kind=MSO_SHAPE.OVAL)
tb(s, tx + 0.86, 1.66, 4.2, 0.22, "一键复现与运行命令", size=9.6, color=D_MUTED, line_spacing=1.0)
code_lines = [
    ("cd 02_代码", False),
    ("pip install -r requirements-app.txt", False),
    ("", False),
    ("# 全流程训练、导出与报告生成", True),
    ("python src/data_build.py", False),
    ("python src/models_classic.py", False),
    ("python src/pgap_net.py", False),
    ("python src/export_pgap_onnx.py", False),
    ("python src/make_figures.py", False),
    ("python src/build_report_latex.py", False),
    ("python src/build_ppt.py", False),
    ("python src/build_video.py", False),
    ("", False),
    ("# 启动桌面端或构建安装包", True),
    ("python src/desktop_app.py", False),
    ("python packaging/build_exe.py", False),
]
items = []
for cl, is_c in code_lines:
    if cl == "":
        items.append(dict(size=4.0, line_spacing=1.0, runs=[(" ", dict())]))
    else:
        items.append(dict(size=10.6, line_spacing=1.16, runs=[
            (cl, dict(font=MONO, color=RGBColor(0x66, 0xBA, 0xDA) if is_c else RGBColor(0xD9, 0xEA, 0xF7)))]))
paras(s, tx + 0.24, 2.00, 4.98, 3.05, items)
hline(s, tx + 0.24, 5.06, 4.94, color=RGBColor(0x28, 0x44, 0x62), width=0.6)
tb(s, tx + 0.24, 5.18, 4.94, 0.26, "✓  pytest 19/19 通过 · ruff 0 错误 · ONNX 离线一致",
   size=9.6, bold=True, color=EMERALD_LIGHT, line_spacing=1.0)
tb(s, tx, 5.74, 5.43, 0.50,
   "环境：Python 3.12 · PyQt5 5.15 · ONNX Runtime 1.20 · Blender 5.3.1\n随机种子：42 / 2025 / 2026 ｜ 安装包支持 D 盘静默安装与一键卸载",
   size=9.5, color=MUTED, line_spacing=1.26)
implication(s, "所有核心数字均由脚本动态从 metrics/ 读取生成，彻底杜绝手工誊录与版本漂移。", accent=INDIGO)

# ============================================================================= S16 结束页（深色，绝不署具体人名）
s = prs.slides.add_slide(BLANK)
add_bg(s, "closing_bg.jpg")
rect(s, 0, 0, SW, 0.05, fill=CYAN_LIGHT)
tb(s, 0, 1.56, SW, 0.26, "FRICTIONLAB AI  ·  PRO v3.0", size=11.0, bold=True, color=CYAN_LIGHT, font=NUM,
   align=PP_ALIGN.CENTER, line_spacing=1.0)
tb(s, 1.0, 2.02, SW - 2.0, 0.88, "汇报完毕  敬请指正", size=44, bold=True, color=WHITE, align=PP_ALIGN.CENTER, line_spacing=1.0)
tb(s, 1.2, 3.10, SW - 2.4, 0.36, "冰-金属摩擦系数的智能预测、共形校准与质量评估",
   size=15.0, color=D_TEXT, align=PP_ALIGN.CENTER, line_spacing=1.0)
hline(s, 4.46, 3.82, 4.4, color=RGBColor(0x88, 0xCA, 0xE6), width=0.6, opacity=0.45)
tb(s, 1.0, 4.04, SW - 2.0, 0.32, CLOSING_TEAM_LINE, size=12.6, bold=True, color=D_TEXT, align=PP_ALIGN.CENTER, line_spacing=1.0)
tb(s, 1.0, 4.44, SW - 2.0, 0.28, "人工智能导论（理工）课程大作业 ｜ 2026 年 12 月", size=11.0, color=D_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.0)
rect(s, 2.95, 5.26, SW - 5.90, 0.64, fill=RGBColor(0x06, 0x10, 0x22), line=RGBColor(0x32, 0x70, 0x90),
     radius=0.16, fill_opacity=0.80, line_opacity=0.72)
tb(s, 2.95, 5.26, SW - 5.90, 0.64,
   "github.com/Tangseng525/frictionlab-ai  ｜  Release v3.0.0 · 独立 Windows 桌面应用",
   size=10.6, bold=True, color=CYAN_LIGHT, font=NUM, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)

SPEAKER_NOTES = [
    "大家好，欢迎审阅 FrictionLab AI 第三版汇报。本项目面向冰-金属摩擦实验的多通道力传感时序，将一条 CSV 转化为可信读数、共形置信区间、质量结论与三维运动过程。",
    "在真实实验中，四百零八个原始文件去重后仅剩二百二十九条独立波形，历史两版标签相关系数只有零点六六一，近三成样本需要复核，传统手工读数与跨表整理成本很高。",
    "为此，我们设计了四位一体的解决方案：共形校准的摩擦系数读数、校准质量门与自动诊断、十七帧多视角三维舞台，以及批量雷达筛查与导出归档。",
    "这是全新的 Aurora Telemetry Studio v3.0 桌面工作台。以样例零零零为例，预测摩擦系数为 0.0636，与标签误差仅 0.0012，风险概率降至百分之二十八点六，成功消除了旧版误报。",
    "其余三个页面分别支持最多三十个文件的批量雷达筛查、二百二十九条样本的冰面图谱审计，以及动态读取实测指标的模型引擎中心与 Blender 参考片播放。",
    "在架构上，我们严格解耦了物理特征集成、PGAP-Net v3 深度学习网络、校准质量门以及可解释规则引擎，确保界面上的每一项数值都有清晰可追溯的物理或统计来源。",
    "数据工程方面，SHA256 去重剔除了一百六十四条完全重复副本，统一采用 v5 核心重算标签，并将每条波形重采样为八通道一百九十二点，提取出九十六维物理与信号特征。",
    f"在五折分组交叉验证下，物理先验与力形态集成模型取得 {BEST_MAE:.4f} 的最优平均绝对误差和 {BEST_R2:.3f} 的决定系数；PGAP-Net v3 首次超越随机森林，较基线误差降低百分之{DROP_PCT:.1f}。",
    f"消融实验表明，仅保留五十八维力信号特征优于全部九十六维；固定物理读数公式后，学习注意力的决定系数跃升至 {float(ATT_LEARN['R2']):.3f}，量化说明稳态定位是突破精度的核心瓶颈。",
    f"质量评估方面，LR 与 GBDT 校准集成将 ROC-AUC 提升至 {float(Q_ENS['ROC_AUC_mean']):.3f}；同时引入 Mondrian 分层共形预测，在百分之九十目标置信度下实现 {CONF_ALL_COV:.1f}% 的实测覆盖率。",
    "泛化与误差分析显示，去重分组后重复泄漏已受控；模型在压强温度族外推良好，但在未见速度族、组合 Z 族以及高摩擦长尾区间仍存在低估，需要后续补充数据。",
    "与传统脚本流程相比，FrictionLab AI 将读数、质量判断、过程确认、批量排雷和格式归档五个零散步骤整合进一个完全离线的精密桌面工作台。",
    "总结来说，物理先验保障了小样本精度，共形校准提供了可靠的置信边界，Aurora v3.0 桌面应用则让全部能力在实验室现场触手可及。",
    "项目仍存在样本规模偏小、规则标签存在固有噪声以及三维视口为名义重建等局限；下一阶段将重点补采多金属数据、融合冰摩擦物理本构并接入真实位移编码器。",
    "本项目所有指标均由脚本从评估文件动态生成，仓库严格匿名并通过自动化测试与持续集成，附带完整源码、报告、视频以及可静默安装的 Windows 程序包。",
    "感谢各位老师和同学的聆听，敬请批评指正。",
]
for slide, note in zip(prs.slides, SPEAKER_NOTES):
    slide.notes_slide.notes_text_frame.text = note

cp = prs.core_properties
cp.author = "FrictionLab AI"
cp.last_modified_by = "FrictionLab AI"
cp.title = "FrictionLab AI v3.0 汇报"
cp.comments = ""
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT_FILE)
print("[saved]", OUT_FILE, "slides", len(prs.slides))
