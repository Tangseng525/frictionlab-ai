# -*- coding: utf-8 -*-
"""FrictionLab AI 汇报 PPT（16:9，16 页，问题—应用—证据结构）。

视觉系统（参考 jingmei-ppt 咨询研报配方与 ppt-master 设计规范）：
- 主题：「冷峻、克制、有科技感的分析型研报」——冰蓝金属质感 × 严谨科研证据；
- 节奏：深色封面 / 应用演示 / 结论 / 结束页，浅色冷白证据页交替；
- 版式：统一 0.72in 边距、claim 式标题、左侧 kicker、底部结论带；
- 素材：Blender Cycles 渲染封面、定制 E1/E5/E6 图表、圆角阴影桌面截图。
"""
from __future__ import annotations

import importlib.metadata as md
import json
import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
ASSET = OUT / "ppt_assets"
PPT_DIR = ROOT.parent / "04_PPT"
PPT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from core.metrics_view import fmt as _metric_fmt, load_metrics_view  # noqa: E402
from core.preprocess import WIN_LEN  # noqa: E402
from core.rules import RISK_HIGH, RISK_LOW, load_ensemble_weights  # noqa: E402
from team_config import load_team  # noqa: E402

TEAM = load_team()
OUT_FILE = PPT_DIR / "FrictionLabAI_汇报PPT.pptx"
TEAM_LINE = "项目团队：FrictionLab AI 项目组"
if "--personal" in sys.argv and TEAM["personal"]:
    OUT_FILE = ROOT.parent / "提交" / f"03_汇报PPT_{TEAM['file_names']}.pptx"
    TEAM_LINE = "小组成员：" + TEAM["display"]

# ---- 指标字典（单一来源；缺失文件时自动降级为占位符“—”，不崩溃） ----
M = load_metrics_view()
D = M.get("data", {})
LA = M.get("label_audit", {})
ATT = M.get("attention", {})
E1 = M.get("e1", {})
E2 = M.get("e2", {})
E3 = M.get("e3", {})
E4 = M.get("e4", {})
E5 = M.get("e5", {})
EQ = M.get("error_by_quality", [])
EFAM = M.get("error_by_family", [])
EQ0 = next((x for x in EQ if int(x.get("quality_label") or 0) == 0), {})
EQ1 = next((x for x in EQ if int(x.get("quality_label") or 0) == 1), {})
E2_ROWS = {"force": E2.get("force_only") or {}, "inertia": E2.get("force_inertia") or {},
           "context": E2.get("force_context") or {}, "all": E2.get("all") or {},
           "ctx_only": E2.get("context_only") or {}}
E3_ROWS = [E3.get("uniform") or {}, E3.get("learned") or {}, E3.get("oracle") or {}]
W = load_ensemble_weights()
PPT_TOTAL_PAGES = int(M.get("ppt_pages", 16)) if M.get("ppt_pages") else 16
ASSET_MANIFEST = json.loads((ASSET / "assets_manifest.json").read_text(encoding="utf-8")) \
    if (ASSET / "assets_manifest.json").exists() else {}
_DEMO_RAW = M.get("demo") or {}
_DEMO_PRED = (_DEMO_RAW.get("prediction") or {}).get("mu_ensemble")
_DEMO_LABEL = _DEMO_RAW.get("label_mu")
_DEMO_RISK = (_DEMO_RAW.get("quality") or {}).get("risk_probability")
DEMO = {
    "id": str(_DEMO_RAW.get("sample_id") or "—"),
    "source": str(_DEMO_RAW.get("source_name") or "—"),
    "pred": _metric_fmt(_DEMO_PRED, 4),
    "label": _metric_fmt(_DEMO_LABEL, 4),
    "risk": (f"{float(_DEMO_RISK) * 100:.1f}%" if _DEMO_RISK is not None else "—"),
    "verdict": str((_DEMO_RAW.get("quality") or {}).get("verdict") or "—"),
}
BUILTIN_SAMPLES = 6
BATCH_MAX = 30
FEAT_GROUPS = tuple(D.get("feature_groups") or (58, 25, 13))
_ratio_raw = D.get("review_ratio")
if _ratio_raw is None and D.get("quality_review") is not None and D.get("unique_waveforms"):
    _ratio_raw = float(D["quality_review"]) / float(D["unique_waveforms"])
REVIEW_PCT = f"{float(_ratio_raw) * 100:.1f}%" if _ratio_raw is not None else "—"


def _f(v, nd: int = 4, default: str = "—", uni_minus: bool = False) -> str:
    s = _metric_fmt(v, nd, default)
    if uni_minus and s.startswith("-"):
        s = "−" + s[1:]
    return s


def _int(v, default: str = "—") -> str:
    return _metric_fmt(v, 0, default)


def _e4_lofo(match: str) -> float:
    lofo = E4.get("lofo", {}) or {}
    for k, v in lofo.items():
        if str(k) == match:
            return v.get("r2")
    for k, v in lofo.items():
        if match in str(k):
            return v.get("r2")
    return None

YH = "Microsoft YaHei"
NUM = "Bahnschrift"
MONO = "Consolas"

INK = RGBColor(0x0B, 0x1B, 0x2B)
NAVY = RGBColor(0x12, 0x30, 0x4C)
STEEL = RGBColor(0x1E, 0x5F, 0x86)
TEAL = RGBColor(0x0E, 0x74, 0x90)
CYAN = RGBColor(0x22, 0xB8, 0xD4)
CYAN_LIGHT = RGBColor(0x7A, 0xDD, 0xF2)
BODY = RGBColor(0x33, 0x48, 0x5C)
MUTED = RGBColor(0x64, 0x74, 0x8B)
HAIR = RGBColor(0xDF, 0xE9, 0xF1)
RULE = RGBColor(0xCB, 0xD9, 0xE5)
ICE = RGBColor(0xEC, 0xF5, 0xFA)
ICE2 = RGBColor(0xE3, 0xF3, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
AMBER = RGBColor(0xD9, 0x8A, 0x1E)
AMBER_LIGHT = RGBColor(0xFB, 0xD3, 0x8A)
AMBER_TINT = RGBColor(0xFB, 0xF2, 0xE2)
GREEN = RGBColor(0x2F, 0x9B, 0x86)
GREEN_LIGHT = RGBColor(0x8E, 0xE6, 0xC8)
ROSE = RGBColor(0xBE, 0x46, 0x5C)

D_TEXT = RGBColor(0xEE, 0xF6, 0xFC)
D_BODY = RGBColor(0xC2, 0xD6, 0xE6)
D_MUTED = RGBColor(0x93, 0xAE, 0xC4)
D_LINE = RGBColor(0x2B, 0x4B, 0x66)
GLASS = RGBColor(0x10, 0x28, 0x3F)

SW, SH = 13.333, 7.5
ML, MR = 0.72, 0.72
CW = SW - ML - MR
BAND_Y = 6.46
BAND_H = 0.54
FOOTER_Y = 7.16

prs = Presentation()
prs.slide_width = Inches(SW)
prs.slide_height = Inches(SH)
BLANK = prs.slide_layouts[6]


# ----------------------------------------------------------------------------- 基础工具
def _set_font(run, name: str, size: float, bold: bool = False, color: RGBColor = INK,
              italic: bool = False) -> None:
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
    """给已设置的纯色填充添加透明度（0..1）。"""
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
    a = clr.makeelement(qn("a:alpha"), {"val": str(int(opacity * 100000))})
    clr.append(a)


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
    """items: [dict(runs=[(text, style_dict)], align, line_spacing, space_before, space_after)]"""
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
            if isinstance(run_spec, str):
                txt, st = run_spec, {}
            else:
                txt, st = run_spec
            r = p.add_run()
            r.text = txt
            _set_font(r, st.get("font", spec.get("font", YH)), st.get("size", spec.get("size", 14)),
                      st.get("bold", spec.get("bold", False)), st.get("color", spec.get("color", INK)),
                      st.get("italic", False))
    return box


def pill(slide, x, y, w, h, text, fill, color, line=None, size=11.0, bold=True, radius=None):
    rect(slide, x, y, w, h, fill=fill, line=line, radius=(h / 2.0 if radius is None else radius), line_w=0.8)
    tb(slide, x, y, w, h, text, size=size, bold=bold, color=color, align=PP_ALIGN.CENTER,
       anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)


def header(slide, kicker: str, title: str, page: int, dark: bool = False, title_size: float = 27.0):
    rect(slide, ML, 0.44, 0.11, 0.11, fill=CYAN if not dark else CYAN_LIGHT)
    tb(slide, ML + 0.21, 0.33, 9.8, 0.3, kicker, size=11.8, bold=True,
       color=TEAL if not dark else CYAN_LIGHT, line_spacing=1.0)
    tb(slide, ML, 0.68, CW, 0.78, title, size=title_size, bold=True,
       color=INK if not dark else WHITE, line_spacing=1.04)
    hline(slide, ML, FOOTER_Y - 0.06, CW, color=RULE if not dark else D_LINE, width=0.65,
          opacity=1.0 if not dark else 0.9)
    tb(slide, ML, FOOTER_Y, 8.8, 0.24, "FrictionLab AI ｜ 人工智能导论（理工）课程大作业",
       size=9.5, color=MUTED if not dark else D_MUTED, line_spacing=1.0)
    tb(slide, SW - MR - 1.1, FOOTER_Y, 1.1, 0.24, f"{page:02d} / {PPT_TOTAL_PAGES}", size=9.8, bold=True,
       color=TEAL if not dark else CYAN_LIGHT, font=NUM, align=PP_ALIGN.RIGHT, line_spacing=1.0)


def implication(slide, text: str, dark: bool = False):
    rect(slide, ML, BAND_Y, CW, BAND_H, fill=RGBColor(0xE4, 0xF2, 0xF8) if not dark else GLASS,
         radius=0.10, fill_opacity=1.0 if not dark else 0.82)
    rect(slide, ML + 0.14, BAND_Y + 0.13, 0.055, BAND_H - 0.26, fill=TEAL if not dark else CYAN_LIGHT)
    tb(slide, ML + 0.30, BAND_Y, 0.60, BAND_H, "结论", size=12.0, bold=True,
       color=TEAL if not dark else CYAN_LIGHT, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
    tb(slide, ML + 0.93, BAND_Y, CW - 1.18, BAND_H, text, size=14.2, bold=True,
       color=INK if not dark else D_TEXT, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.08)


def label_line(slide, x, y, w, text, color=TEAL):
    tb(slide, x, y, w, 0.28, text, size=12.2, bold=True, color=color, line_spacing=1.0)


def stat_card(slide, x, y, w, h, label, value, note="", accent=TEAL, value_size=30,
              dark: bool = False, value_font=NUM):
    rect(slide, x, y, w, h, fill=WHITE if not dark else GLASS, line=HAIR if not dark else D_LINE,
         radius=0.12, fill_opacity=1.0 if not dark else 0.86)
    rect(slide, x + 0.16, y, 0.52, 0.045, fill=accent)
    tb(slide, x + 0.16, y + 0.13, w - 0.3, 0.22, label, size=10.6, bold=True,
       color=MUTED if not dark else D_MUTED, line_spacing=1.0)
    tb(slide, x + 0.14, y + 0.34, w - 0.26, 0.52, value, size=value_size, bold=True,
       color=accent if not dark else CYAN_LIGHT, font=value_font, line_spacing=1.0)
    if note:
        tb(slide, x + 0.16, y + h - 0.32, w - 0.28, 0.24, note, size=9.8,
           color=MUTED if not dark else D_MUTED, line_spacing=1.0)


def place_shot(slide, asset_name: str, x: float, y: float, visual_w: float, visual_h: float | None = None):
    """放置带透明阴影留白的圆角截图；(x, y) 为截图可视区域左上角。

    可视区域像素尺寸与阴影留白从 make_ppt_assets 生成的 assets_manifest.json 读取，
    不再在版式脚本里写死旧截图的像素坐标/尺寸。
    """
    path = ASSET / asset_name
    with Image.open(path) as im:
        iw, ih = im.size
    meta = ASSET_MANIFEST.get(asset_name) or {}
    vw_px = float(meta.get("visual_w_px") or iw)
    vh_px = float(meta.get("visual_h_px") or ih)
    pad_px = float(meta.get("pad_px") or 0.0)
    pad = visual_w * pad_px / vw_px
    total_w = visual_w * iw / vw_px
    total_h = visual_w * ih / vw_px
    slide.shapes.add_picture(str(path), Inches(x - pad), Inches(y - pad),
                             width=Inches(total_w), height=Inches(total_h))
    return float(visual_h) if visual_h is not None else visual_w * vh_px / vw_px


def add_table(slide, x, y, w, headers, rows, col_ratios, font_size=13.0, row_h=0.46,
              header_h=0.44, highlight_rows=(), warn_rows=(), header_fill=NAVY):
    n = len(rows) + 1
    height = header_h + row_h * len(rows)
    shape = slide.shapes.add_table(n, len(headers), Inches(x), Inches(y), Inches(w), Inches(height))
    tbl = shape.table
    # 去掉默认主题表格样式，改为自绘填充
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
        _set_font(r, YH, font_size - 0.5, True, WHITE)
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
                cell.fill.fore_color.rgb = WHITE if i % 2 == 1 else RGBColor(0xF5, 0xF9, 0xFC)
            cell.margin_left = cell.margin_right = Inches(0.09)
            cell.margin_top = cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            r = p.add_run()
            r.text = str(val)
            _set_font(r, YH, font_size, bool(hl and j == 0), INK)
    return height


# ============================================================================= S1 封面（深色）
s = prs.slides.add_slide(BLANK)
add_bg(s, "cover_bg.jpg")
rect(s, 0.62, 1.42, 0.06, 3.72, fill=CYAN)
tb(s, 0.92, 0.58, 4.0, 0.26, "FRICTIONLAB AI  ·  2026", size=11.2, bold=True, color=CYAN_LIGHT,
   font=NUM, line_spacing=1.0)
tb(s, 0.92, 0.86, 5.4, 0.24, "人工智能导论（理工）课程大作业", size=10.5, color=D_MUTED, line_spacing=1.0)
tb(s, 0.86, 1.75, 7.2, 0.95, "FrictionLab AI", size=56, bold=True, color=WHITE, font=NUM, line_spacing=1.0)
tb(s, 0.92, 2.78, 7.05, 1.50, "基于多通道力传感时序的\n冰-金属摩擦系数智能预测与质量评估",
   size=26.5, bold=True, color=D_TEXT, line_spacing=1.22)
tb(s, 0.94, 4.38, 6.85, 0.46,
   "Friction Coefficient Prediction and Signal Quality Assessment\nfrom Multi-channel Force-Sensor Time Series",
   size=10.8, color=D_MUTED, font=NUM, line_spacing=1.28)
tags = [("智能读数", 1.18), ("质量评估", 1.18), ("实时 3D 视口", 1.52), ("批量分析", 1.18)]
tx = 0.92
for txt, tw in tags:
    rect(s, tx, 5.06, tw, 0.38, fill=RGBColor(0x14, 0x3C, 0x58), line=RGBColor(0x3C, 0x7E, 0x9E), radius=0.19,
         fill_opacity=0.78, line_opacity=0.8)
    tb(s, tx, 5.06, tw, 0.38, txt, size=10.6, bold=True, color=D_TEXT, align=PP_ALIGN.CENTER,
       anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
    tx += tw + 0.12
hline(s, 0.92, 5.72, 4.95, color=RGBColor(0x8F, 0xC8, 0xDE), width=0.6, opacity=0.45)
tb(s, 0.92, 5.86, 5.6, 0.32, TEAM_LINE, size=15.0, bold=True, color=WHITE, line_spacing=1.0)
tb(s, 0.92, 6.25, 6.2, 0.28, "课程：人工智能导论（理工） ｜ 2026 年 12 月", size=11.5, color=D_MUTED,
   line_spacing=1.0)
# 右下角玻璃数据条
rect(s, 9.30, 6.42, 3.32, 0.58, fill=RGBColor(0x07, 0x1A, 0x2B), line=RGBColor(0x3C, 0x6E, 0x8C), radius=0.14,
     fill_opacity=0.72, line_opacity=0.6)
tb(s, 9.48, 6.42, 3.0, 0.58,
   f"MAE {_f(E1.get('best_mae'), 4)}  ·  R² {_f(E1.get('best_r2'), 3)}  ·  {_int(D.get('unique_waveforms'))} 条波形", size=10.5, bold=True,
   color=RGBColor(0xB8, 0xE6, 0xF5), font=NUM, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
rect(s, 0, 0, SW, 0.055, fill=CYAN)

# ============================================================================= S2 场景与问题
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light.jpg")
header(s, "01  研究场景与问题", "一次摩擦实验得到 CSV 后，读数、复核与整理仍主要依赖人工", 2)
label_line(s, ML, 1.58, 5.6, "研究者的实际工作流程")
steps = [
    ("01", "基线处理", "判断静息基线，去除启动/停止瞬间与尖峰"),
    ("02", "稳态读数", "找到真正的稳态平台，计算摩擦系数 μ"),
    ("03", "质量判断", "判断测量是否平稳、是否多次牵引或采样不足"),
    ("04", "核对归档", "逐条人工核对、抄录并汇总多条记录"),
]
sy = 2.02
for i, (num, stitle, desc) in enumerate(steps):
    yy = sy + i * 0.86
    if i < len(steps) - 1:
        hline(s, ML + 0.21, yy + 0.44, 0.015, color=RULE, width=0.9)
        rect(s, ML + 0.203, yy + 0.44, 0.015, 0.44, fill=RULE)
    rect(s, ML, yy, 0.43, 0.43, fill=WHITE, line=CYAN, line_w=1.1, radius=0.215)
    tb(s, ML, yy, 0.43, 0.43, num, size=11.2, bold=True, color=TEAL, font=NUM, align=PP_ALIGN.CENTER,
       anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
    tb(s, ML + 0.62, yy - 0.03, 4.9, 0.30, stitle, size=15.0, bold=True, color=INK, line_spacing=1.0)
    tb(s, ML + 0.62, yy + 0.28, 4.95, 0.30, desc, size=12.6, color=BODY, line_spacing=1.0)
rect(s, ML, 5.52, 5.78, 0.70, fill=RGBColor(0xE9, 0xF4, 0xF9), radius=0.10)
rect(s, ML + 0.16, 5.62, 0.05, 0.50, fill=TEAL)
tb(s, ML + 0.32, 5.56, 5.30, 0.62,
   "现有规则管线 v5 虽能自动读数，但换工况需重调参数、只输出数值而不说明可信度，且 v2 / APP / v5 三版规则并不一致。",
   size=11.6, color=BODY, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.18)

label_line(s, 6.95, 1.58, 5.6, "来自本项目的实际数据证据")
cards = [
    ("原始数据 → 独立波形", f"{_int(D.get('raw_files'))} → {_int(D.get('unique_waveforms'))}",
     f"含 {_int(D.get('exact_duplicate_rows'))} 条重复副本（SHA256）", NAVY),
    ("标签口径一致性", f"r = {_f(LA.get('pearson_r'), 3)}",
     f"v2 与 APP 重合 {_int(LA.get('overlap'))} 条 · MAE {_f(LA.get('mae'), 3)}", TEAL),
    ("需人工复核占比", REVIEW_PCT,
     f"{_int(D.get('quality_review'))} / {_int(D.get('unique_waveforms'))} 条 · 质量弱监督正类", AMBER),
    ("标签版本差异", f"≈ {_f(LA.get('median_abs_diff'), 2)}–{_f(LA.get('mae'), 2)}",
     "v2 / APP / v5 三版规则的 μ 噪声", STEEL),
]
for i, (lab, val, note, col) in enumerate(cards):
    cx = 6.95 + (i % 2) * 2.87
    cy = 1.98 + (i // 2) * 1.52
    stat_card(s, cx, cy, 2.70, 1.40, lab, val, note, accent=col, value_size=26)
rect(s, 6.95, 5.10, 5.66, 1.12, fill=NAVY, radius=0.12)
tb(s, 7.15, 5.22, 3.0, 0.24, "核心问题", size=11.0, bold=True, color=CYAN_LIGHT, line_spacing=1.0)
tb(s, 7.15, 5.47, 5.28, 0.68,
   "如何把一条 CSV 直接转化为「可信读数 + 质量结论 + 过程解释 + 可汇总结果」，减少人工复核与整理成本？",
   size=13.8, bold=True, color=WHITE, line_spacing=1.22)
implication(s, "本文目标不是只做一个回归模型，而是围绕摩擦实验研究流程，把读数、质量控制与过程检查做成可用的工具。")

# ============================================================================= S3 方案总览
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light.jpg")
header(s, "02  方案总览", "一条 CSV 转化为四类研究可用结果，覆盖从读数到归档的完整环节", 3)
rect(s, ML, 1.58, CW, 0.56, fill=NAVY, radius=0.10)
pill(s, ML + 0.16, 1.70, 0.86, 0.32, "INPUT", RGBColor(0x1F, 0x5E, 0x7C), CYAN_LIGHT, size=9.6)
tb(s, ML + 1.16, 1.58, CW - 1.35, 0.56,
   "多通道力传感器 CSV：力（N）· 三轴加速度 · 三轴角速度 · 温度（°C）· 时间（s）｜ 支持内置样例或任意同格式上传",
   size=12.8, bold=True, color=D_TEXT, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
outs = [
    ("01", "可信的 μ 读数", f"集成模型给出 μ，同时展示 Physics-Huber、GBR-Huber、RandomForest 与 PGAP-Net 分量；样例 {DEMO['id']}：预测 {DEMO['pred']}，标签 {DEMO['label']}。",
     "解决 · 读数与结果对照", NAVY),
    ("02", "质量评估与自动诊断", "输出质量风险概率与可用 / 建议复核 / 高风险判定；自动提示采样间隔、尖峰、平台波动、静息段不足与多段牵引。",
     "解决 · 判断这次测量能不能信", TEAL),
    ("03", "CSV 驱动 3D 运动视口", "按当前 CSV 的力与惯性实时重建 3D 视口：滑块位姿、稳态轨迹、接触纹理、拖尾、速度/摩擦力矢量与倍速回放随文件更新；另附 Blender 参考片。",
     "解决 · 过程不可见、启停难确认", CYAN),
    ("04", "批量分析、导出与复核", "上传或拖入多个 CSV，筛选/排序/取消/重试并导出需复核子集；单次可导出 JSON、同源 HTML / Markdown 小报告与运动学 CSV。",
     "解决 · 批量整理与归档耗时", AMBER),
]
cw4 = (CW - 3 * 0.20) / 4
for i, (num, title, desc, tag, col) in enumerate(outs):
    x = ML + i * (cw4 + 0.20)
    hline(s, x + cw4 / 2 - 0.012, 2.16, 0.024, color=RULE, width=0.8)
    rect(s, x, 2.44, cw4, 0.055, fill=col)
    tb(s, x, 2.60, 0.9, 0.66, num, size=40, bold=True, color=col, font=NUM, line_spacing=1.0)
    tb(s, x, 3.28, cw4, 0.34, title, size=16.2, bold=True, color=INK, line_spacing=1.05)
    tb(s, x, 3.72, cw4, 1.55, desc, size=12.4, color=BODY, line_spacing=1.34)
    hline(s, x, 5.34, cw4, color=HAIR, width=0.7)
    tb(s, x, 5.44, cw4, 0.46, tag, size=11.2, bold=True, color=col, line_spacing=1.12)
rect(s, ML, 5.98, CW, 0.34, fill=None, line=None)
tb(s, ML, 5.96, CW, 0.32,
   "使用入口：Windows 独立桌面应用（FrictionLabAI.exe / 启动工作台.bat）｜ 四页面：智能读数 / 批量分析 / 数据总览 / 模型与说明",
   size=11.4, color=MUTED, line_spacing=1.0)
implication(s, "把「读数、可信度、过程查看、批量汇总」整合到一个入口，直接对应摩擦实验从采集后到结果归档的主要环节。")

# ============================================================================= S4 应用演示一（深色）
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_dark.jpg")
header(s, "03  应用演示（一）", "智能读数：一条 CSV 即得可信 μ、质量结论与 3D 运动过程", 4, dark=True)
shot_h = place_shot(s, "shot_predict.png", ML, 1.60, 7.02)
tb(s, ML, 1.60 + shot_h + 0.10, 7.02, 0.24,
   f"桌面工作台 · 智能读数（样例 {DEMO['id']}：μ {DEMO['pred']}，{DEMO['verdict']}，CSV 实时 3D 视口）",
   size=10.2, color=D_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.0)
# 右侧：3D 视口特写 + 三条说明
vx, vy, vw = 7.98, 1.60, 4.63
vh = place_shot(s, "shot_viewport.png", vx, vy, vw)
tb(s, vx, vy + vh + 0.08, vw, 0.24, "CSV 实时 3D 视口 · 位姿 / 轨迹 / 拖尾 / 矢量随文件更新",
   size=10.0, color=D_MUTED, align=PP_ALIGN.CENTER, line_spacing=1.0)
rows = [
    ("读数", f"集成 μ = {DEMO['pred']}（标签 {DEMO['label']}），4 个分量模型与误差对照", CYAN_LIGHT),
    ("质量", f"风险概率 {DEMO['risk']} → {DEMO['verdict']}；自动诊断给出具体复核建议", GREEN_LIGHT),
    ("交互", "播放 / 暂停、进度拖动、0.5×–2× 倍速回看，支持拖拽 CSV 直接导入", AMBER_LIGHT),
]
ry = vy + vh + 0.40
for lab, txt, col in rows:
    rect(s, vx, ry + 0.05, 0.045, 0.42, fill=col)
    tb(s, vx + 0.15, ry, 0.62, 0.26, lab, size=11.8, bold=True, color=col, line_spacing=1.0)
    tb(s, vx + 0.82, ry - 0.015, vw - 0.82, 0.48, txt, size=11.6, color=D_BODY, line_spacing=1.16)
    ry += 0.55
implication(s, "研究者不再需要在多个脚本和表格间切换：选样例或上传 CSV，即可同时看到读数、可信度与运动过程。", dark=True)

# ============================================================================= S5 应用演示二（浅色）
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light.jpg")
header(s, "04  应用演示（二）", "桌面工作台的其余页面：批量分析、数据总览与结果导出", 5)
shot_w = 5.44
sh = place_shot(s, "shot_batch.png", ML, 1.58, shot_w)
place_shot(s, "shot_overview.png", SW - MR - shot_w, 1.58, shot_w)
tb(s, ML, 1.58 + sh + 0.08, shot_w, 0.24,
   f"批量分析：{BUILTIN_SAMPLES} 条内置样例汇总、区间/OOD/基线列与子集导出",
   size=10.3, color=MUTED, align=PP_ALIGN.CENTER, line_spacing=1.0)
tb(s, SW - MR - shot_w, 1.58 + sh + 0.08, shot_w, 0.24,
   f"数据总览：{_int(D.get('unique_waveforms'))} 条独立波形、μ 分布与实验族构成",
   size=10.3, color=MUTED, align=PP_ALIGN.CENTER, line_spacing=1.0)
feats = [
    ("批量分析", f"最多 {BATCH_MAX} 个 CSV 后台计算 μ、风险、区间与 OOD\n支持筛选排序、取消重试、双击复核与子集导出", TEAL),
    ("数据总览", f"μ 均值 {_f(D.get('mu', {}).get('mean'), 4)} · 中位 {_f(D.get('mu', {}).get('median'), 4)}\n"
                 f"{_int(D.get('quality_ok'))} 可用 / {_int(D.get('quality_review'))} 需复核 · {_int(D.get('families'))} 个实验族", STEEL),
    ("结果导出", "单次：JSON / HTML / Markdown 小报告\n批量：汇总与复核 / 失败子集 CSV", AMBER),
]
fw = (CW - 2 * 0.22) / 3
for i, (t, d, col) in enumerate(feats):
    x = ML + i * (fw + 0.22)
    rect(s, x, 5.44, fw, 0.80, fill=WHITE, line=HAIR, radius=0.10)
    rect(s, x, 5.56, 0.045, 0.56, fill=col)
    tb(s, x + 0.16, 5.50, fw - 0.26, 0.24, t, size=12.3, bold=True, color=col, line_spacing=1.0)
    tb(s, x + 0.16, 5.75, fw - 0.28, 0.44, d, size=10.8, color=BODY, line_spacing=1.10)
implication(s, "工作台覆盖「单条读数 → 质量诊断 → 批量筛选 → 结果导出」的完整流程，而不只是模型演示页面。")

# ============================================================================= S6 输出从哪来（模型映射）
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light.jpg")
header(s, "05  模型与输出的对应关系", "四类输出分别来自物理特征集成、PGAP-Net 与可解释规则", 6)
# 输入卡
rect(s, ML, 1.60, 2.28, 3.94, fill=NAVY, radius=0.13)
pill(s, ML + 0.18, 1.78, 0.74, 0.26, "INPUT", RGBColor(0x1F, 0x5E, 0x7C), CYAN_LIGHT, size=8.8)
tb(s, ML + 0.18, 2.14, 1.95, 0.34, "多通道 CSV", size=17.5, bold=True, color=WHITE, line_spacing=1.0)
tb(s, ML + 0.18, 2.58, 1.98, 1.05, "力（N）\n三轴加速度\n三轴角速度\n温度（°C）· 时间（s）",
   size=11.2, color=D_BODY, line_spacing=1.42)
hline(s, ML + 0.18, 3.78, 1.92, color=RGBColor(0x5B, 0x8C, 0xA8), width=0.6, opacity=0.7)
tb(s, ML + 0.18, 3.94, 1.92, 0.28,
   f"{_int(D.get('features'))} 维统计 / 形态 / 频域特征", size=10.8, bold=True, color=CYAN_LIGHT, line_spacing=1.15)
tb(s, ML + 0.18, 4.30, 1.92, 0.28, f"8 × {WIN_LEN} 重采样时序张量", size=10.4, color=D_MUTED, line_spacing=1.15)
tb(s, ML + 0.18, 4.90, 1.95, 0.40, "一条 CSV 同时进入\n三路模型与规则", size=10.4, color=D_TEXT, line_spacing=1.22)
# 箭头
tb(s, 3.10, 3.18, 0.30, 0.44, "→", size=24, bold=True, color=CYAN, font=NUM, align=PP_ALIGN.CENTER,
   anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
# 三路模型
models = [
    ("经典 / 物理集成",
     f"Physics-Huber（4 参数）+ GBR-Huber 残差校正，{float(W['physics_huber']):g} / {float(W['gbr_huber']):g} 加权",
     f"MAE {_f(E1.get('best_mae'), 4)}", TEAL),
    ("PGAP-Net 稳态注意力", "μ = Σ αₜ·(Fₜ − b) / N（无自由回归参数）+ 质量多任务头", "5 折集成", STEEL),
    ("可解释规则引擎", "采样间隔 / 尖峰 / 平台波动 / 多段牵引 / 静息段不足 → 诊断与阈值", "可追溯", AMBER),
]
my = 1.60
for title, desc, tag, col in models:
    rect(s, 3.42, my, 4.42, 1.22, fill=WHITE, line=HAIR, radius=0.11)
    rect(s, 3.42, my + 0.16, 0.06, 0.90, fill=col)
    tb(s, 3.62, my + 0.14, 3.2, 0.28, title, size=13.6, bold=True, color=INK, line_spacing=1.0)
    tb(s, 3.62, my + 0.47, 4.02, 0.64, desc, size=10.9, color=BODY, line_spacing=1.22)
    pill(s, 6.95, my + 0.16, 0.76, 0.26, tag, RGBColor(0xEC, 0xF5, 0xFA) if col != AMBER else AMBER_TINT,
         col, size=8.6)
    my += 1.36
# 箭头
tb(s, 7.96, 3.18, 0.30, 0.44, "→", size=24, bold=True, color=CYAN, font=NUM, align=PP_ALIGN.CENTER,
   anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
# 输出映射卡
rect(s, 8.30, 1.60, 4.31, 3.94, fill=WHITE, line=HAIR, radius=0.13)
tb(s, 8.50, 1.74, 3.8, 0.26, "输出与来源映射", size=11.6, bold=True, color=MUTED, line_spacing=1.0)
outputs = [
    ("预测摩擦系数 μ", "Physics-Huber + GBR-Huber 集成；分量模型对照", TEAL),
    ("质量风险与判定", f"RandomForest + PGAP-Net 质量头 + {RISK_LOW * 100:.0f}% / {RISK_HIGH * 100:.0f}% 阈值", GREEN),
    ("稳态注意力区间", "PGAP-Net 弱监督注意力，解释模型关注的稳态段", AMBER),
    ("3D 运动 + 自动诊断", "CSV 运动学重建 + 信号处理与可解释规则", STEEL),
]
oy = 2.10
for i, (name, src, col) in enumerate(outputs):
    rect(s, 8.50, oy + 0.08, 0.08, 0.08, fill=col, shape_kind=MSO_SHAPE.OVAL)
    tb(s, 8.68, oy, 3.78, 0.28, name, size=12.8, bold=True, color=INK, line_spacing=1.0)
    tb(s, 8.68, oy + 0.29, 3.74, 0.44, src, size=10.5, color=BODY, line_spacing=1.12)
    if i < 3:
        hline(s, 8.52, oy + 0.83, 3.86, color=HAIR, width=0.65)
    oy += 0.88
tb(s, ML, 5.72, CW, 0.28,
   "注：3D 运动与自动诊断来自信号处理与可解释规则，不冒充模型预测；每个界面输出都可追溯到明确的模型或物理规则。",
   size=10.9, color=MUTED, line_spacing=1.0)
implication(s, "模型既有数据驱动的读数精度，也保留实验可解释性：每类输出都能说明它从哪里来、边界在哪里。")

# ============================================================================= S7 数据基础
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light.jpg")
header(s, "06  数据基础",
       f"内容去重与标签审计后，{_int(D.get('unique_waveforms'))} 条独立波形进入训练与评估", 7)
label_line(s, ML, 1.58, 6.4, "数据漏斗：从原始文件到特征张量")
funnel = [
    (ML, 6.10, _int(D.get("raw_files")), "原始 CSV 文件",
     f"含 {_int(D.get('exact_duplicate_rows'))} 条完全重复副本，按文件名直接统计会高估样本量", NAVY),
    (ML + 0.50, 5.10, _int(D.get("unique_waveforms")), "SHA256 内容去重后的独立波形",
     f"μ 有效 {_int(D.get('mu_valid'))} 条 · 质量可用 {_int(D.get('quality_ok'))} / 需复核 {_int(D.get('quality_review'))}", TEAL),
    (ML + 0.62, 4.86, f"{_int(D.get('features'))} 维", f"特征矩阵 + 8×{WIN_LEN} 张量",
     f"力 {FEAT_GROUPS[0]} · 惯性 {FEAT_GROUPS[1]} · 上下文 {FEAT_GROUPS[2]}", STEEL),
]
fy = 1.96
for i, (fx, fw, big, ft, fnote, col) in enumerate(funnel):
    rect(s, fx, fy, fw, 0.96, fill=col, radius=0.12)
    tb(s, fx + 0.22, fy, 1.55, 0.96, big, size=34, bold=True, color=WHITE, font=NUM,
       anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
    tb(s, fx + 1.72, fy + 0.15, fw - 1.9, 0.30, ft, size=13.4, bold=True, color=WHITE, line_spacing=1.0)
    tb(s, fx + 1.72, fy + 0.50, fw - 1.9, 0.30, fnote, size=10.7, color=RGBColor(0xD2, 0xE8, 0xF4), line_spacing=1.0)
    if i < 2:
        tb(s, ML + 2.80, fy + 0.98, 0.5, 0.26, "▼", size=12, color=TEAL, align=PP_ALIGN.CENTER, line_spacing=1.0)
    fy += 1.24
rect(s, ML, 5.82, 6.10, 0.44, fill=RGBColor(0xE9, 0xF4, 0xF9), radius=0.08)
rect(s, ML + 0.14, 5.89, 0.045, 0.30, fill=AMBER)
tb(s, ML + 0.28, 5.82, 5.72, 0.44,
   f"核心发现：v2 与 APP 标签一致性仅 r = {_f(LA.get('pearson_r'), 3)}，"
   f"构成约 {_f(LA.get('median_abs_diff'), 2)}–{_f(LA.get('mae'), 2)} 的标签噪声；统一采用 v5 核心重算标签。",
   size=11.3, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.08)

rx = 7.32
label_line(s, rx, 1.58, 5.3, "标签版本审计：三版口径并不一致")
versions = [
    ("v2", f"规则管线历史版本 · OK {_int(LA.get('v2_OK'))} / {_int(LA.get('v2_unique_rows'))} 条",
     RGBColor(0xEE, 0xF3, 0xF7), MUTED, INK),
    ("APP", f"旧版应用导出 · 有效 {_int(LA.get('app_valid'))} 条", RGBColor(0xEE, 0xF3, 0xF7), MUTED, INK),
    ("v5", f"核心重算 · {_int(D.get('mu_valid'))} 条 μ 有效（统一口径）", ICE2, TEAL, INK),
]
vy = 1.98
for tag, desc, bgc, fg, tcol in versions:
    rect(s, rx, vy, 5.29, 0.58, fill=bgc, line=TEAL if tag == "v5" else None, radius=0.09, line_w=1.0)
    pill(s, rx + 0.14, vy + 0.14, 0.62, 0.30, tag, WHITE if tag != "v5" else TEAL, fg if tag != "v5" else WHITE,
         line=RULE if tag != "v5" else None, size=10.2)
    desc_w = 3.42 if tag == "v5" else 4.15
    tb(s, rx + 0.92, vy, desc_w, 0.58, desc, size=11.6, bold=(tag == "v5"), color=tcol, anchor=MSO_ANCHOR.MIDDLE,
       line_spacing=1.0)
    if tag == "v5":
        pill(s, rx + 4.42, vy + 0.14, 0.72, 0.30, "采用", RGBColor(0xD7, 0xF2, 0xE9), GREEN, size=9.2)
    vy += 0.68
# 相关性卡
rect(s, rx, 4.16, 5.29, 1.12, fill=WHITE, line=HAIR, radius=0.11)
tb(s, rx + 0.20, 4.28, 2.0, 0.84, f"r = {_f(LA.get('pearson_r'), 3)}", size=30, bold=True, color=TEAL, font=NUM,
   anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
tb(s, rx + 2.42, 4.30, 2.70, 0.28, f"v2 与 APP · {_int(LA.get('overlap'))} 条重合样本", size=10.7, bold=True, color=INK, line_spacing=1.0)
tb(s, rx + 2.42, 4.62, 2.70, 0.46,
   f"Pearson 相关仅 {_f(LA.get('pearson_r'), 3)}\nMAE {_f(LA.get('mae'), 3)} · 中位差 {_f(LA.get('median_abs_diff'), 3)}",
   size=10.2, color=MUTED, line_spacing=1.20)
# 特征构成条
feat_total = sum(FEAT_GROUPS) or 96
tb(s, rx, 5.52, 3.0, 0.24, f"{_int(D.get('features'))} 维特征构成", size=10.8, bold=True, color=MUTED, line_spacing=1.0)
seg_w = 5.29
w1, w2, w3 = (seg_w * FEAT_GROUPS[0] / feat_total, seg_w * FEAT_GROUPS[1] / feat_total,
              seg_w * FEAT_GROUPS[2] / feat_total)
rect(s, rx, 5.82, w1, 0.24, fill=TEAL, radius=0.04)
rect(s, rx + w1 + 0.02, 5.82, w2 - 0.02, 0.24, fill=CYAN, radius=0.04)
rect(s, rx + w1 + w2 + 0.04, 5.82, w3 - 0.04, 0.24, fill=AMBER, radius=0.04)
tb(s, rx, 6.10, 5.29, 0.22,
   f"力信号 {FEAT_GROUPS[0]}（{FEAT_GROUPS[0] / feat_total * 100:.0f}%）        "
   f"惯性 {FEAT_GROUPS[1]}（{FEAT_GROUPS[1] / feat_total * 100:.0f}%）        "
   f"上下文 {FEAT_GROUPS[2]}（{FEAT_GROUPS[2] / feat_total * 100:.0f}%）",
   size=9.8, color=MUTED, line_spacing=1.0)
implication(s, "统一的数据清洗与标签审计，让后续读数精度与质量评估结论建立在可复现、可解释的数据之上。")

# ============================================================================= S8 E1 主结果
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light.jpg")
header(s, "07  主任务结果（E1）",
       f"物理特征集成模型 MAE {_f(E1.get('best_mae'), 4)}，质量可用样本 R² 达到 {_f(EQ0.get('r2'), 3)}", 8)
rect(s, ML, 1.56, 7.52, 4.74, fill=WHITE, line=HAIR, radius=0.13)
tb(s, ML + 0.24, 1.68, 6.9, 0.26,
   f"{_int(E1.get('n_models'))} 个模型 MAE 对比（5 折分组交叉验证，误差棒为折间标准差）", size=10.6, bold=True,
   color=MUTED, line_spacing=1.0)
s.shapes.add_picture(str(ASSET / "e1_models.png"), Inches(ML + 0.28), Inches(1.90), width=Inches(6.95))
rx = 8.50
phys = E1.get("physics_huber") or {}
b0 = E1.get("b0_simple") or {}
stats = [
    ("最优集成模型 · MAE", _f(E1.get("best_mae"), 4),
     f"MAE ± {_f(E1.get('best_mae_std'), 4)} ｜ R² {_f(E1.get('best_r2'), 3)}", TEAL),
    ("质量可用样本 · R²", _f(EQ0.get("r2"), 3),
     f"MAE {_f(EQ0.get('mae'), 4)} ｜ n = {_int(EQ0.get('n'))}", STEEL),
    ("Physics-Huber · MAE", _f(phys.get("mae"), 4),
     f"R² {_f(phys.get('r2'), 3)} ｜ 仅 4 个参数", CYAN),
    ("物理基线 B0-simple", _f(b0.get("mae"), 4), f"MAE ｜ R² {_f(b0.get('r2'), 3)}", AMBER),
]
for i, (lab, val, note, col) in enumerate(stats):
    sx = rx + (i % 2) * 2.14
    sy = 1.58 + (i // 2) * 1.32
    stat_card(s, sx, sy, 1.97, 1.20, lab, val, note, accent=col, value_size=24)
rect(s, rx, 4.24, 4.11, 2.06, fill=WHITE, line=HAIR, radius=0.12)
tb(s, rx + 0.20, 4.36, 3.0, 0.24, "关键观察", size=11.0, bold=True, color=TEAL, line_spacing=1.0)
obs = [
    f"较全段均值基线 MAE 降低 {_f(E1.get('improvement_vs_b0_pct'), 1)}%",
    f"3 个物理特征优于 {_int(D.get('features'))} 维 RandomForest",
    f"端到端深度模型均更弱（最优 {_f((E1.get('deep_best') or {}).get('mae'), 4)}）",
    "质量门筛选后误差进一步下降",
]
oy = 4.68
for t in obs:
    rect(s, rx + 0.22, oy + 0.07, 0.07, 0.07, fill=CYAN, shape_kind=MSO_SHAPE.OVAL)
    tb(s, rx + 0.40, oy - 0.02, 3.55, 0.28, t, size=11.5, color=BODY, line_spacing=1.0)
    oy += 0.37
implication(s, f"在 {_int(D.get('mu_valid'))} 条有效样本上，物理先验特征带来的归纳偏置比增加网络参数量更有效，给出可信的 μ 主读数。")

# ============================================================================= S9 消融 E2+E3
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light.jpg")
header(s, "08  消融实验（E2 + E3）", "力形态特征最有效；稳态区间定位决定读数精度的上限", 9)
label_line(s, ML, 1.58, 5.52, "E2 输入特征组消融（RandomForest，5 折 × 3 种子）")
e2r = E2_ROWS
add_table(s, ML, 2.02, 5.72, ["输入特征组", "维度", "MAE", "R²"], [
    ["仅力信号特征", _int(e2r["force"].get("n_features")), _f(e2r["force"].get("mae"), 4),
     _f(e2r["force"].get("r2"), 3)],
    ["力 + 惯性", _int(e2r["inertia"].get("n_features")), _f(e2r["inertia"].get("mae"), 4),
     _f(e2r["inertia"].get("r2"), 3)],
    ["力 + 工况上下文", _int(e2r["context"].get("n_features")), _f(e2r["context"].get("mae"), 4),
     _f(e2r["context"].get("r2"), 3)],
    ["全部特征", _int(e2r["all"].get("n_features")), _f(e2r["all"].get("mae"), 4),
     _f(e2r["all"].get("r2"), 3)],
    ["仅工况上下文（参照）", _int(e2r["ctx_only"].get("n_features")), _f(e2r["ctx_only"].get("mae"), 4),
     _f(e2r["ctx_only"].get("r2"), 3, uni_minus=True)],
], [2.3, 0.7, 1.0, 0.95], font_size=12.6, row_h=0.46, header_h=0.42, highlight_rows=(1,), warn_rows=(5,))
e2_notes = [
    (f"仅 {_int(e2r['force'].get('n_features'))} 维力形态 / 频域特征略优于 "
     f"{_int(e2r['all'].get('n_features'))} 维全特征：", "小样本下冗余的惯性 / 上下文特征会增加方差"),
    ("仅工况上下文 R² 为负：", "μ 的信息主要来自力信号形态，而非工况标签"),
    ("支持 Physics-Huber 设计：",
     f"仅用活跃段 q10 / q25 / q50 三项特征即可取得 {_f((E1.get('physics_huber') or {}).get('mae'), 4)}"),
]
oy = 4.86
for head, rest in e2_notes:
    rect(s, ML + 0.04, oy + 0.075, 0.07, 0.07, fill=TEAL, shape_kind=MSO_SHAPE.OVAL)
    paras(s, ML + 0.22, oy - 0.02, 5.48, 0.50, [dict(size=11.6, color=BODY, line_spacing=1.16, runs=[
        (head, dict(bold=True, color=INK)), (rest, dict())])])
    oy += 0.44
label_line(s, 6.86, 1.58, 5.6, "E3 注意力定位消融（读数公式 μ = Σ αₜ·(Fₜ − b) / N 固定）")
e3u, e3l, e3o = E3_ROWS
_e3_vals = [e3u.get("r2"), e3l.get("r2"), e3o.get("r2")]
_track_max = max([all(v is not None for v in _e3_vals) and max(abs(v) for v in _e3_vals) or 1e-6, 1e-6])
att = [
    ("均匀注意力（整段平均）", e3u.get("r2"), e3u.get("mae"), RGBColor(0x9D, 0xB4, 0xC6), "等价于物理基线"),
    ("PGAP-Net 学习注意力", e3l.get("r2"), e3l.get("mae"), TEAL, "弱监督定位稳态区间"),
    ("Oracle 稳态窗（上界）", e3o.get("r2"), e3o.get("mae"), AMBER, "理想稳态区间"),
]
ay = 2.06
for name, r2, mae, col, note in att:
    is_main = "PGAP-Net" in name
    rect(s, 6.86, ay, 5.75, 0.80, fill=ICE2 if is_main else WHITE, line=CYAN if is_main else HAIR, radius=0.10,
         line_w=1.0 if is_main else 0.75)
    tb(s, 7.04, ay + 0.10, 2.0, 0.28, name, size=12.2, bold=True, color=INK, line_spacing=1.0)
    tb(s, 7.04, ay + 0.42, 2.0, 0.24, note, size=9.9, color=MUTED, line_spacing=1.0)
    track_x, track_w = 9.02, 1.92
    rect(s, track_x, ay + 0.32, track_w, 0.16, fill=RGBColor(0xE7, 0xEE, 0xF4), radius=0.08)
    r2_num = float(r2) if r2 is not None else 0.0
    rect(s, track_x, ay + 0.32, max(0.05, track_w * r2_num / _track_max), 0.16, fill=col, radius=0.08)
    tb(s, 11.05, ay + 0.10, 1.36, 0.42, _f(r2, 3), size=21, bold=True, color=col, font=NUM,
       align=PP_ALIGN.RIGHT, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
    tb(s, 11.05, ay + 0.52, 1.36, 0.20, f"R² ｜ MAE {_f(mae, 4)}", size=8.6, color=MUTED,
       align=PP_ALIGN.RIGHT, line_spacing=1.0)
    ay += 0.92
rect(s, 6.86, 4.88, 5.75, 1.42, fill=WHITE, line=HAIR, radius=0.11)
tb(s, 7.06, 5.00, 5.3, 0.24, "读数的上限由「看哪一段」决定", size=11.2, bold=True, color=TEAL, line_spacing=1.0)
paras(s, 7.06, 5.30, 5.36, 0.92, [
    dict(size=11.4, color=BODY, line_spacing=1.22, space_after=4, runs=[
        ("读数公式固定时，仅改变注意力区间：R² ", dict()),
        (f"{_f(e3u.get('r2'), 3)} → {_f(e3l.get('r2'), 3)} → {_f(e3o.get('r2'), 3)}", dict(bold=True, color=INK)),
        ("；注意力与 v5 稳态区间平均 IoU 仅 ", dict()),
        (_f(ATT.get("iou_mean"), 3), dict(bold=True, color=AMBER)), ("。", dict())]),
    dict(size=11.4, color=BODY, line_spacing=1.22, runs=[
        ("注意力仍不够准，也解释了自动诊断为何重点关注平台波动、多段牵引与尖峰。", dict())]),
])
implication(s, "提升读数精度的重点不是更复杂的回归头，而是更稳健地找到稳态平台；下一步将强化多尺度窗口与物理约束。")

# ============================================================================= S10 质量门 E5
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light.jpg")
header(s, "09  质量评估（E5）", "质量门与 μ 预测互补：先判断能不能信，再给出读数", 10)
rect(s, ML, 1.58, 6.72, 3.78, fill=WHITE, line=HAIR, radius=0.13)
tb(s, ML + 0.24, 1.70, 6.0, 0.24, "质量分类（5 折分组交叉验证，3 种子平均；* 无监督对照）", size=10.5, bold=True,
   color=MUTED, line_spacing=1.0)
s.shapes.add_picture(str(ASSET / "e5_quality.png"), Inches(ML + 0.22), Inches(1.98), width=Inches(6.28))
qs = [
    (f"可用样本 · n = {_int(EQ0.get('n'))}", _f(EQ0.get("mae"), 4),
     f"MAE ｜ R² {_f(EQ0.get('r2'), 3)}", GREEN, RGBColor(0xE7, 0xF6, 0xF0)),
    (f"需复核样本 · n = {_int(EQ1.get('n'))}", _f(EQ1.get("mae"), 4),
     f"MAE ｜ R² {_f(EQ1.get('r2'), 3, uni_minus=True)}", AMBER, AMBER_TINT),
]
for i, (lab, val, note, col, bgc) in enumerate(qs):
    x = ML + i * 3.44
    rect(s, x, 5.50, 3.28, 0.78, fill=bgc, radius=0.10)
    tb(s, x + 0.16, 5.57, 1.9, 0.22, lab, size=10.5, bold=True, color=col, line_spacing=1.0)
    tb(s, x + 0.16, 5.80, 1.05, 0.40, val, size=21, bold=True, color=INK, font=NUM, line_spacing=1.0)
    tb(s, x + 1.32, 5.84, 1.85, 0.38, note, size=10.0, color=BODY, line_spacing=1.0)
rx = 7.66
_bf1 = E5.get("best_f1") or {}
_bauc = E5.get("best_auc") or {}
_bauc_ru = E5.get("best_auc_runner_up") or {}
_unsup = E5.get("unsupervised") or {}
qstats = [
    (_f(_bf1.get("value"), 3), "正类 F1 最高", str(_bf1.get("model") or "—"), TEAL),
    (_f(_bauc.get("value"), 3), "ROC-AUC 最高",
     f"{_bauc.get('model') or '—'} / {_bauc_ru.get('model') or '—'}", NAVY),
    (_f(_unsup.get("roc_auc"), 3), "无监督 AUC 对照",
     str(_unsup.get("model") or "IsolationForest") + ("" if "无监督" in str(_unsup.get("model") or "") else "（无监督）"),
     AMBER),
]
qy = 1.58
for val, lab, note, col in qstats:
    rect(s, rx, qy, 4.95, 0.62, fill=WHITE, line=HAIR, radius=0.09)
    tb(s, rx + 0.18, qy, 1.28, 0.62, val, size=22, bold=True, color=col, font=NUM,
       anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
    tb(s, rx + 1.55, qy + 0.09, 2.0, 0.24, lab, size=11.2, bold=True, color=INK, line_spacing=1.0)
    tb(s, rx + 1.55, qy + 0.34, 3.2, 0.22, note, size=9.8, color=MUTED, line_spacing=1.0)
    qy += 0.72
rect(s, rx, 3.90, 4.95, 2.38, fill=WHITE, line=HAIR, radius=0.12)
tb(s, rx + 0.20, 4.02, 3.0, 0.24, "解读与使用边界", size=11.0, bold=True, color=TEAL, line_spacing=1.0)
qnotes = [
    f"{_bf1.get('model') or '—'} 正类 F1 最高 {_f(_bf1.get('value'), 3)}；"
    f"{_bauc.get('model') or '—'} AUC 最高 {_f(_bauc.get('value'), 3)}"
    f"（{_bauc_ru.get('model') or '—'} {_f(_bauc_ru.get('value'), 3)}）。",
    f"无监督 {_unsup.get('model') or '—'} AUC 仅 {_f(_unsup.get('roc_auc'), 3)}；"
    f"QualityCNN AUC {_f((E5.get('deep_quality') or {}).get('roc_auc'), 3)}。",
    f"可用样本 MAE {_f(EQ0.get('mae'), 4)} / R² {_f(EQ0.get('r2'), 3)}；"
    f"需复核 R² {_f(EQ1.get('r2'), 3, uni_minus=True)}。",
    "质量门定位为「人工复核前的风险提示」，标准偏严而非自动剔除。",
]
oy = 4.36
for t in qnotes:
    rect(s, rx + 0.22, oy + 0.08, 0.07, 0.07, fill=TEAL, shape_kind=MSO_SHAPE.OVAL)
    tb(s, rx + 0.40, oy - 0.02, 4.30, 0.46, t, size=11.2, color=BODY, line_spacing=1.16)
    oy += 0.46
implication(s, f"质量门用于提示人工复核：可用样本读数更可靠；需复核样本占 {REVIEW_PCT}，正是自动诊断优先介入的对象。")

# ============================================================================= S11 泛化与误差 E4+E6
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light.jpg")
header(s, "10  泛化与误差结构（E4 + E6）", "跨工况泛化仍是限制；误差集中在低质量与高摩擦系数区间", 11)
rect(s, ML, 1.58, 7.22, 3.88, fill=WHITE, line=HAIR, radius=0.13)
tb(s, ML + 0.24, 1.70, 5.8, 0.24, "按实验族的 MAE（n ≥ 9，5 折分组 OOF）", size=10.5, bold=True, color=MUTED, line_spacing=1.0)
s.shapes.add_picture(str(ASSET / "e6_family.png"), Inches(ML + 0.18), Inches(1.99), width=Inches(6.86))
rx = 8.14
label_line(s, rx, 1.58, 4.5, "留一族外推（E4）")
_ex_y, _ex_sp, _ex_s = _e4_lofo("压强×温度(Y)"), _e4_lofo("速度预实验"), _e4_lofo("速度")
_ex_max = max([v for v in (_ex_y, _ex_sp, _ex_s) if v is not None and v > 0] + [1e-6])
extrap = [
    ("压强×温度 (Y)", _ex_y, TEAL),
    ("速度预实验", _ex_sp, TEAL),
    ("速度族", _ex_s, AMBER),
]
ey = 1.98
for name, val, col in extrap:
    tb(s, rx, ey - 0.02, 1.65, 0.26, name, size=10.8, color=INK, line_spacing=1.0)
    rect(s, rx + 1.68, ey + 0.045, 1.58, 0.14, fill=RGBColor(0xE7, 0xEE, 0xF4), radius=0.07)
    val_num = float(val) if val is not None else 0.0
    rect(s, rx + 1.68, ey + 0.045, max(0.045, 1.58 * max(val_num, 0) / _ex_max), 0.14, fill=col, radius=0.07)
    tb(s, rx + 3.34, ey - 0.05, 1.10, 0.28, _f(val, 3), size=12.6, bold=True, color=col, font=NUM,
       align=PP_ALIGN.RIGHT, line_spacing=1.0)
    ey += 0.38
_grp = E4.get("grouped") or {}
_rnd = E4.get("random") or {}
tb(s, rx, 3.18, 4.45, 0.42,
   f"随机 KFold vs 分组 KFold：R² {_f(_rnd.get('r2'), 3)} vs {_f(_grp.get('r2'), 3)}，重复泄漏受控。",
   size=10.4, color=MUTED, line_spacing=1.14)
label_line(s, rx, 3.66, 4.5, "质量分层（E6）")
qcards = [
    (f"可用 · n={_int(EQ0.get('n'))}", _f(EQ0.get("r2"), 3), f"R² ｜ MAE {_f(EQ0.get('mae'), 4)}",
     GREEN, RGBColor(0xE7, 0xF6, 0xF0)),
    (f"需复核 · n={_int(EQ1.get('n'))}", _f(EQ1.get("r2"), 3, uni_minus=True),
     f"R² ｜ MAE {_f(EQ1.get('mae'), 4)}", AMBER, AMBER_TINT),
]
for i, (lab, val, note, col, bgc) in enumerate(qcards):
    x = rx + i * 2.32
    rect(s, x, 4.04, 2.16, 0.92, fill=bgc, radius=0.10)
    tb(s, x + 0.14, 4.12, 1.9, 0.22, lab, size=10.2, bold=True, color=col, line_spacing=1.0)
    tb(s, x + 0.14, 4.34, 1.9, 0.36, val, size=21, bold=True, color=INK, font=NUM, line_spacing=1.0)
    tb(s, x + 0.14, 4.70, 1.9, 0.20, note, size=9.2, color=MUTED, line_spacing=1.0)
rect(s, rx, 5.14, 4.49, 1.16, fill=WHITE, line=HAIR, radius=0.11)
tb(s, rx + 0.18, 5.24, 3.0, 0.24, "误差提示", size=10.8, bold=True, color=AMBER, line_spacing=1.0)
_ef_combo = next((x for x in EFAM if "组合" in x.get("family", "") and "Z" in x.get("family", "")), {})
_ef_long = next((x for x in EFAM if "长程温度" in x.get("family", "")), {})
tb(s, rx + 0.18, 5.50, 4.12, 0.72,
   f"组合 (Z) MAE {_f(_ef_combo.get('mae'), 4)}；长程温度（n={_int(_ef_long.get('n'))}）"
   f"MAE {_f(_ef_long.get('mae'), 4)}；μ > 0.35 区间存在系统性低估，需补样本与物理约束。",
   size=10.8, color=BODY, line_spacing=1.20)
implication(s, "模型对未见实验族的外推能力有限；后续需补充多金属 / 多工况数据，并引入冰摩擦物理约束。")

# ============================================================================= S12 价值对照
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light.jpg")
header(s, "11  对摩擦实验研究的实际价值", "把多个零散步骤合并到一个工作台，减少读数后处理与复核成本", 12)
heads = [(ML, 1.45, "研究环节"), (2.24, 4.05, "传统做法（规则管线 / 手工）"),
         (6.52, 5.12, "FrictionLab AI 工作台"), (11.80, 0.82, "对应页面")]
for hx, hw, ht in heads:
    tb(s, hx, 1.56, hw, 0.26, ht, size=10.6, bold=True, color=MUTED if "传统" in ht else TEAL,
       align=PP_ALIGN.CENTER if ht == "对应页面" else PP_ALIGN.LEFT, line_spacing=1.0)
rows12 = [
    ("单次读数", "运行规则脚本，人工检查基线、稳态窗与 μ", "选样例或上传 CSV，输出集成 μ、分量模型与物理基线对照", "智能读数"),
    ("质量判断", "查看曲线与质量标记，逐条判断是否需复核", "质量风险概率 + 可用 / 建议复核 / 高风险 + 自动诊断建议", "质量诊断"),
    ("过程确认", "凭经验对照启停与异常，难以直观看到运动", "CSV 实时驱动 3D 运动视口（位姿 / 稳态轨迹 / 倒影）+ Blender 参考片", "3D 视口"),
    ("批量整理", "逐个文件抄录 μ 与质量标记，再汇总成表", f"一次最多 {BATCH_MAX} 个 CSV 后台汇总，可双击单文件复核，导出 CSV", "批量分析"),
    ("结果归档", "截图、手抄或自行拼表，缺少统一结构", "单次导出 JSON / HTML / Markdown 小报告与运动学 CSV；批量导出汇总与子集 CSV", "结果导出"),
]
ry = 1.94
for stage, old, new, tag in rows12:
    rect(s, ML, ry, 1.42, 0.72, fill=WHITE, line=HAIR, radius=0.09)
    tb(s, ML, ry, 1.42, 0.72, stage, size=13.4, bold=True, color=INK, align=PP_ALIGN.CENTER,
       anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
    rect(s, 2.24, ry, 4.05, 0.72, fill=RGBColor(0xEE, 0xF2, 0xF6), radius=0.09)
    tb(s, 2.42, ry, 3.72, 0.72, old, size=11.6, color=MUTED, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.14)
    rect(s, 6.52, ry, 5.12, 0.72, fill=ICE2, radius=0.09)
    rect(s, 6.52, ry + 0.12, 0.055, 0.48, fill=TEAL)
    tb(s, 6.72, ry, 4.80, 0.72, new, size=11.8, color=INK, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.14)
    rect(s, 11.80, ry + 0.17, 0.82, 0.38, fill=WHITE, line=RULE, radius=0.19)
    tb(s, 11.80, ry + 0.17, 0.82, 0.38, tag, size=9.8, bold=True, color=TEAL, align=PP_ALIGN.CENTER,
       anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
    ry += 0.80
tb(s, ML, 6.06, 1.40, 0.26, "典型操作路径：", size=10.8, bold=True, color=TEAL, line_spacing=1.0)
tb(s, ML + 1.38, 6.06, CW - 1.38, 0.26,
   "智能读数（读数 / 3D 视口 / 诊断） → 批量分析（筛选导出） → 数据总览 → 模型与说明",
   size=10.8, color=MUTED, line_spacing=1.0)
implication(s, f"模型的价值不仅体现在 MAE {_f(E1.get('best_mae'), 4)}，更体现在把读数、质量、过程与批量归档整合为研究可直接使用的工作流。")

# ============================================================================= S13 结论（深色）
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_dark.jpg")
header(s, "12  结论", "物理先验给出可信读数，桌面工作台解决研究流程问题", 13, dark=True)
concl = [
    ("01", "读数精度", _f(E1.get("best_mae"), 4),
     f"集成模型 MAE ± {_f(E1.get('best_mae_std'), 4)} · R² {_f(E1.get('best_r2'), 3)}；"
     f"质量可用样本 R² {_f(EQ0.get('r2'), 3)}；优于全段均值基线 {_f((E1.get('b0_simple') or {}).get('mae'), 4)}"
     f" 与最优深度模型 {_f((E1.get('deep_best') or {}).get('mae'), 4)}。", CYAN_LIGHT),
    ("02", "质量评估", _f(_bauc.get("value"), 3),
     f"质量门正类 F1 最高 {_f(_bf1.get('value'), 3)}、ROC-AUC 最高 {_f(_bauc.get('value'), 3)}；"
     "可用与需复核样本误差差异明显，适合作为人工复核前的风险提示。", GREEN_LIGHT),
    ("03", "可解释与瓶颈", f"{_f(e3u.get('r2'), 3)}→{_f(e3o.get('r2'), 3)}",
     f"均匀 / 学习 / Oracle 稳态窗 R²；注意力 IoU 仅 {_f(ATT.get('iou_mean'), 3)}，"
     "稳态区间定位是后续提升精度与诊断可靠性的核心。", AMBER_LIGHT),
    ("04", "桌面工作台", "独立 exe", "后台线程加载与推理 · 近似 90% 区间与 OOD 提示 · CSV 实时 3D 视口 · 批量分析与 JSON/CSV 导出。",
     RGBColor(0x9A, 0xD8, 0xEE)),
]
cw2 = (CW - 0.25) / 2
ch2 = 2.13
for i, (num, title, metric, body, col) in enumerate(concl):
    cx = ML + (i % 2) * (cw2 + 0.25)
    cy = 1.58 + (i // 2) * (ch2 + 0.16)
    rect(s, cx, cy, cw2, ch2, fill=GLASS, line=D_LINE, radius=0.14, fill_opacity=0.86)
    rect(s, cx + 0.26, cy, 0.78, 0.05, fill=col)
    tb(s, cx + 0.26, cy + 0.18, 0.48, 0.30, num, size=15.5, bold=True, color=col, font=NUM, line_spacing=1.0)
    tb(s, cx + 0.78, cy + 0.18, 2.4, 0.30, title, size=15.2, bold=True, color=WHITE, line_spacing=1.0)
    msize = 25 if len(metric) <= 8 else 18.5
    tb(s, cx + cw2 - 2.85, cy + 0.12, 2.62, 0.42, metric, size=msize, bold=True, color=col, font=NUM,
       align=PP_ALIGN.RIGHT, line_spacing=1.0)
    tb(s, cx + 0.26, cy + 0.72, cw2 - 0.52, 1.22, body, size=12.4, color=D_BODY, line_spacing=1.30)
implication(s, "项目形成了从数据审计、物理特征建模、注意力分析到质量门、实时 3D 视口与批量分析的完整闭环，结果可一键复现。", dark=True)

# ============================================================================= S14 局限与改进
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light.jpg")
header(s, "13  局限与改进方向", "样本规模、跨工况泛化与稳态定位是下一阶段主要改进方向", 14)
c1x, c1w = ML, 3.34
c2x, c2w = 4.20, 5.56
c3x, c3w = 9.90, 2.71
for hx, hw, ht, hc in ((c1x, c1w, "当前局限", AMBER), (c2x, c2w, "改进措施", TEAL), (c3x, c3w, "预期改进", STEEL)):
    tb(s, hx + 0.02, 1.56, hw, 0.26, ht, size=10.8, bold=True, color=hc, line_spacing=1.0)
limits = [
    (f"样本 {_int(D.get('unique_waveforms'))} 条、实验族不均；Ra / 转速等元数据缺失严重",
     "补测多金属（304 不锈钢 / 纯铜 / 纯铁 / 铍铜）与更密集温度、速度、压强、粗糙度工况，并同步记录完整元数据",
     "扩大工况覆盖与分组外推能力"),
    (f"μ 标签由规则管线生成，三版差异约 {_f(LA.get('median_abs_diff'), 2)}–{_f(LA.get('mae'), 2)}，存在噪声下界",
     "引入冰摩擦物理本构（Arrhenius 温度项、犁沟项、Stribeck 速度关系、压力熔化）作为特征、正则项或先验",
     "降低标签依赖，提高少样本外推可信度"),
    (f"端到端深度模型弱于物理特征；稳态注意力 IoU 仅 {_f(ATT.get('iou_mean'), 3)}",
     "多尺度窗口候选 + 排序学习定位稳态；探索 IcesAEs、PUTany、ML-Tribo 等外部数据迁移",
     "提升稳态定位与 μ 读数，逼近 Oracle 上界"),
    (f"质量分类 ROC-AUC 仅 {_f(E5.get('supervised_auc_min'), 2)}–{_f(E5.get('supervised_auc_max'), 2)}，"
     "尚不足以自动剔除低质量样本",
     "扩展为多标签缺陷分类，融合仪器不确定度；引入共形预测与主动学习",
     "提高质量门可靠性与实验采样效率"),
    ("3D 运动为名义重建（无位移编码器）；新文件正压力需手输",
     "加装位移编码器或视觉标定；接入 ESP32 实时采集与自动配重识别",
     "升级为可校准运动测量与装置端实时读数"),
]
ry = 1.94
for lim, act, exp in limits:
    rect(s, c1x, ry, c1w, 0.72, fill=AMBER_TINT, radius=0.09)
    rect(s, c1x + 0.10, ry + 0.10, 0.22, 0.22, fill=AMBER, shape_kind=MSO_SHAPE.OVAL)
    tb(s, c1x + 0.10, ry + 0.10, 0.22, 0.22, "!", size=10.5, bold=True, color=WHITE, font=NUM, align=PP_ALIGN.CENTER,
       anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
    tb(s, c1x + 0.40, ry, c1w - 0.50, 0.72, lim, size=11.3, color=INK, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.14)
    rect(s, c2x, ry, c2w, 0.72, fill=WHITE, line=HAIR, radius=0.09)
    tb(s, c2x + 0.18, ry, c2w - 0.32, 0.72, act, size=11.3, color=BODY, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.14)
    rect(s, c3x, ry, c3w, 0.72, fill=ICE2, radius=0.09)
    tb(s, c3x + 0.14, ry, c3w - 0.24, 0.72, exp, size=10.9, bold=True, color=TEAL, anchor=MSO_ANCHOR.MIDDLE,
       line_spacing=1.14)
    ry += 0.80
tb(s, ML, 6.04, CW, 0.24,
   "注：改进措施与报告「改进建议」一节对应；3D 视口与参考影片均为名义位移重建演示，边界已在工作台「模型与说明」页标注。",
   size=10.2, color=MUTED, line_spacing=1.0)
implication(s, "后续优先补充多金属多工况数据、引入物理约束、提升稳态定位与位移测量，再推进装置端部署。")

# ============================================================================= S15 复现与交付
s = prs.slides.add_slide(BLANK)
add_bg(s, "bg_light.jpg")
header(s, "14  复现与交付", "代码、数据、报告与 PPT 全部开放，支持一键复现", 15)
rect(s, ML, 1.58, 6.15, 0.80, fill=NAVY, radius=0.12)
tb(s, ML + 0.22, 1.58, 0.78, 0.80, "GitHub", size=14.0, bold=True, color=CYAN_LIGHT, font=NUM,
   anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)
tb(s, ML + 1.06, 1.66, 4.9, 0.28, "github.com/Tangseng525/frictionlab-ai", size=14.0, bold=True, color=WHITE,
   font=MONO, line_spacing=1.0)
tb(s, ML + 1.06, 2.00, 4.9, 0.24, "匿名提交历史 · 不含成员姓名 / 学号 / 邮箱 · 报告与 PPT 脚本一键生成", size=9.8,
   color=D_MUTED, line_spacing=1.0)
deliverables = [
    ("代码与模型", f"02_代码/src：数据工程 / {_int(D.get('features'))} 维特征 / 经典与深度模型 / PGAP-Net / 桌面工作台 / 测试与打包", TEAL),
    ("数据与结果", f"{_int(D.get('unique_waveforms'))} 条去重波形 · {_int(D.get('features'))} 维特征 · 5 折 ONNX 模型 · E1–E6 指标与出版级图表", STEEL),
    ("报告与 PPT", f"LaTeX 源码 + PDF 报告 · {PPT_TOTAL_PAGES} 页汇报 PPT · 四页桌面截图与 Blender 3D 影帧", CYAN),
    ("素材与许可", "Blender 影片 · Poly Haven HDRI / ambientCG PBR（CC0）· Inter 字体 · PyQt5 GPL 提示", AMBER),
    ("提交包", "提交/：署名版报告 PDF、LaTeX 源码包、代码压缩包与汇报 PPT（不进入公开仓库）", GREEN),
]
dy = 2.60
for title, desc, col in deliverables:
    rect(s, ML + 0.04, dy + 0.08, 0.10, 0.10, fill=col, shape_kind=MSO_SHAPE.OVAL)
    tb(s, ML + 0.28, dy - 0.02, 1.42, 0.28, title, size=12.8, bold=True, color=INK, line_spacing=1.0)
    tb(s, ML + 1.72, dy - 0.02, 4.42, 0.56, desc, size=10.9, color=BODY, line_spacing=1.16)
    dy += 0.72
# 终端卡
tx = 7.15
rect(s, tx, 1.58, 5.46, 3.96, fill=RGBColor(0x0A, 0x16, 0x24), line=RGBColor(0x28, 0x44, 0x5C), radius=0.12, line_w=0.9)
for i, c in enumerate((ROSE, AMBER, GREEN)):
    rect(s, tx + 0.20 + i * 0.20, 1.74, 0.10, 0.10, fill=c, shape_kind=MSO_SHAPE.OVAL)
tb(s, tx + 0.86, 1.67, 4.2, 0.22, "本地运行与复现命令", size=9.8, color=D_MUTED, line_spacing=1.0)
code_lines = [
    ("cd 02_代码", False),
    ("pip install -r requirements-app.txt", False),
    ("", False),
    ("# 启动桌面应用（或双击 启动工作台.bat）", True),
    ("python src/desktop_app.py", False),
    ("", False),
    ("# 产物、报告与 PPT 一键复现", True),
    ("python src/make_demo_example.py", False),
    ("python src/make_screenshots.py", False),
    ("python src/make_ppt_assets.py", False),
    ("python src/build_report_latex.py", False),
    ("python src/build_ppt.py", False),
    ("python src/verify_consistency.py", False),
]
items = []
for cl, is_comment in code_lines:
    if cl == "":
        items.append(dict(size=5.5, line_spacing=1.0, runs=[(" ", dict())]))
    else:
        items.append(dict(size=11.2, line_spacing=1.14, runs=[
            (cl, dict(font=MONO, color=RGBColor(0x6F, 0xB9, 0xD4) if is_comment else RGBColor(0xD8, 0xE8, 0xF4)))]))
paras(s, tx + 0.24, 2.02, 5.02, 2.86, items)
hline(s, tx + 0.24, 4.92, 4.98, color=RGBColor(0x28, 0x44, 0x5C), width=0.6)
tb(s, tx + 0.24, 5.06, 5.0, 0.26, "✓  pytest 回归通过 · ONNX 推理已验证 · 独立 exe 可直接运行",
   size=9.8, bold=True, color=GREEN_LIGHT, line_spacing=1.0)
def _pkg_ver(pkg: str, default: str = "—") -> str:
    try:
        return md.version(pkg)
    except Exception:
        return default


_env_line = (f"环境：Python 3.12 · PyQt5 {_pkg_ver('PyQt5', '5.15')} · "
             f"ONNX {_pkg_ver('onnxruntime', '1.20')} · PyTorch {_pkg_ver('torch')}\n"
             "Blender 5.3 ｜ 随机种子：42 / 2025 / 2026 ｜ 打包版 exe 约 389MB")
tb(s, tx, 5.66, 5.46, 0.52, _env_line, size=9.7, color=MUTED, line_spacing=1.22)
implication(s, "全部实验指标、图表与界面截图均由仓库脚本自动生成，支持从原始数据到报告 / PPT 的完整复现。")

# ============================================================================= S16 结束页（深色）
s = prs.slides.add_slide(BLANK)
add_bg(s, "closing_bg.jpg")
tb(s, 0, 1.62, SW, 0.26, "FRICTIONLAB AI  ·  2026", size=11.0, bold=True, color=CYAN_LIGHT, font=NUM,
   align=PP_ALIGN.CENTER, line_spacing=1.0)
tb(s, 1.0, 2.05, SW - 2.0, 0.86, "汇报完毕  敬请指正", size=43, bold=True, color=WHITE, align=PP_ALIGN.CENTER,
   line_spacing=1.0)
tb(s, 1.2, 3.14, SW - 2.4, 0.36, "FrictionLab AI：基于多通道力传感时序的冰-金属摩擦系数智能预测与质量评估",
   size=14.5, color=D_TEXT, align=PP_ALIGN.CENTER, line_spacing=1.0)
hline(s, 4.66, 3.86, 4.0, color=RGBColor(0xB6, 0xD8, 0xE8), width=0.55, opacity=0.45)
tb(s, 1.0, 4.06, SW - 2.0, 0.32, TEAM_LINE, size=14.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER,
   line_spacing=1.0)
tb(s, 1.0, 4.48, SW - 2.0, 0.28, "人工智能导论（理工）课程大作业 ｜ 2026 年 12 月", size=11.5, color=D_MUTED,
   align=PP_ALIGN.CENTER, line_spacing=1.0)
rect(s, 3.10, 5.30, SW - 6.20, 0.66, fill=RGBColor(0x07, 0x18, 0x29), line=RGBColor(0x3C, 0x6E, 0x8C), radius=0.16,
     fill_opacity=0.74, line_opacity=0.65)
tb(s, 3.10, 5.30, SW - 6.20, 0.66,
   "github.com/Tangseng525/frictionlab-ai  ｜  Windows 独立桌面应用 · 启动工作台.bat",
   size=10.8, bold=True, color=RGBColor(0xC4, 0xE4, 0xF2), font=NUM, align=PP_ALIGN.CENTER,
   anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.0)

cp = prs.core_properties
cp.author = "FrictionLab AI"
cp.last_modified_by = "FrictionLab AI"
cp.title = "FrictionLab AI 汇报"
cp.comments = ""
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT_FILE)
print("[saved]", OUT_FILE, "slides", len(prs.slides))
