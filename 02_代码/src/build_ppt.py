# -*- coding: utf-8 -*-
"""FrictionLab AI 汇报 PPT（16:9，16 页，问题—应用—证据结构，分析型研报风格）。

叙事顺序：研究场景与问题 → 方案与四类输出 → 工作台应用演示（智能读数/3D 仿真/自动诊断/批量分析）
→ 输出对应的模型与可解释规则 → 数据与实验结果 → 研究流程价值 → 结论/局限/复现。
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
FIG = OUT / "figures"
SHOT = ROOT.parent / "06_截图"
PPT_DIR = ROOT.parent / "04_PPT"
PPT_DIR.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(Path(__file__).resolve().parent))
from team_config import load_team  # noqa: E402

TEAM = load_team()
OUT_FILE = PPT_DIR / "FrictionLabAI_汇报PPT.pptx"
TEAM_LINE = "项目团队：FrictionLab AI 项目组"
if "--personal" in sys.argv and TEAM["personal"]:
    OUT_FILE = ROOT.parent / "提交" / f"03_汇报PPT_{TEAM['file_names']}.pptx"
    TEAM_LINE = "小组成员：" + TEAM["display"]

FONT = "Microsoft YaHei"
MONO = "Consolas"
NAVY = RGBColor(0x1E, 0x3A, 0x8A)
INK = RGBColor(0x0F, 0x17, 0x2A)
BODY = RGBColor(0x33, 0x41, 0x55)
MUTED = RGBColor(0x64, 0x74, 0x8B)
TEAL = RGBColor(0x0E, 0x74, 0x90)
CYAN = RGBColor(0x0E, 0xA5, 0xE9)
AMBER = RGBColor(0xB4, 0x53, 0x09)
RED = RGBColor(0x9F, 0x12, 0x39)
RULE = RGBColor(0xCB, 0xD5, 0xE1)
HAIR = RGBColor(0xE2, 0xE8, 0xF0)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TINT = RGBColor(0xF8, 0xFA, 0xFC)

SW, SH = 13.333, 7.5
ML, MR = 0.62, 0.62
CW = SW - ML - MR
TOP = 1.50
FOOTER_Y = 7.10

prs = Presentation()
prs.slide_width = Inches(SW)
prs.slide_height = Inches(SH)
BLANK = prs.slide_layouts[6]


def add_slide():
    s = prs.slides.add_slide(BLANK)
    bg = s.background.fill
    bg.solid()
    bg.fore_color.rgb = WHITE
    return s


def line(slide, x1, y1, x2, y2, color=RULE, width=0.75):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    conn.line.color.rgb = color
    conn.line.width = Pt(width)
    return conn


def rect(slide, x, y, w, h, color, line_color=None):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = color
    if line_color is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line_color
        shp.line.width = Pt(0.75)
    return shp


def tb(slide, x, y, w, h, text, size=14, bold=False, color=BODY, align=PP_ALIGN.LEFT,
       anchor=MSO_ANCHOR.TOP, line_spacing=1.22, font=FONT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.0)
    tf.margin_top = tf.margin_bottom = Inches(0.0)
    for i, txt in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = txt
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = color
        r.font.name = font
    return box


def header(slide, section: str, title: str, page: int):
    tb(slide, ML, 0.22, 9.5, 0.28, section, size=12.5, bold=True, color=TEAL)
    tb(slide, ML, 0.47, CW, 0.70, title, size=27, bold=True, color=INK)
    line(slide, ML, 1.27, SW - MR, 1.27, RULE, 0.75)
    line(slide, ML, FOOTER_Y - 0.08, SW - MR, FOOTER_Y - 0.08, HAIR, 0.5)
    tb(slide, ML, FOOTER_Y, 8.5, 0.24, "FrictionLab AI ｜ 人工智能导论（理工）课程大作业", size=10.5, color=MUTED)
    tb(slide, SW - MR - 0.9, FOOTER_Y, 0.9, 0.24, f"{page:02d} / 16", size=10.5, color=MUTED, align=PP_ALIGN.RIGHT)


def implication(slide, text: str, y=6.47):
    line(slide, ML, y - 0.08, SW - MR, y - 0.08, RULE, 0.6)
    tb(slide, ML, y, 0.85, 0.38, "结论", size=14, bold=True, color=TEAL)
    tb(slide, ML + 0.80, y, CW - 0.80, 0.42, text, size=14, bold=True, color=INK)


def sublabel(slide, x, y, w, text, color=NAVY, size=15):
    tb(slide, x, y, w, 0.32, text, size=size, bold=True, color=color)
    line(slide, x, y + 0.38, x + w, y + 0.38, HAIR, 0.75)


def pic_fit(slide, path, x, y, max_w, max_h):
    path = Path(path)
    if not path.exists():
        return
    with Image.open(path) as im:
        iw, ih = im.size
    scale = min(max_w / iw, max_h / ih)
    w, h = iw * scale, ih * scale
    slide.shapes.add_picture(str(path), Inches(x + (max_w - w) / 2), Inches(y + (max_h - h) / 2),
                             width=Inches(w), height=Inches(h))


def table(slide, x, y, w, headers, rows, col_ratios, font_size=12.3, row_h=0.5, header_h=0.42,
          highlight_rows=None):
    n = len(rows) + 1
    height = header_h + row_h * len(rows)
    shape = slide.shapes.add_table(n, len(headers), Inches(x), Inches(y), Inches(w), Inches(height))
    tbl = shape.table
    total = sum(col_ratios)
    for i, ratio in enumerate(col_ratios):
        tbl.columns[i].width = Inches(w * ratio / total)
    tbl.rows[0].height = Inches(header_h)
    for i in range(1, n):
        tbl.rows[i].height = Inches(row_h)
    highlight_rows = highlight_rows or []
    for j, htxt in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid(); cell.fill.fore_color.rgb = NAVY
        cell.margin_left = cell.margin_right = Inches(0.07)
        cell.margin_top = cell.margin_bottom = Inches(0.03)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
        r = p.add_run(); r.text = str(htxt); r.font.size = Pt(font_size); r.font.bold = True
        r.font.color.rgb = WHITE; r.font.name = FONT
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xEE, 0xF4, 0xFA) if i in highlight_rows else (TINT if i % 2 == 0 else WHITE)
            cell.margin_left = cell.margin_right = Inches(0.07)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
            r = p.add_run(); r.text = str(val); r.font.size = Pt(font_size)
            r.font.bold = i in highlight_rows
            r.font.color.rgb = INK; r.font.name = FONT
    return tbl


def key_stat(slide, x, y, w, label, value, note="", color=NAVY):
    tb(slide, x, y, w, 0.26, label, size=12.0, color=MUTED)
    tb(slide, x, y + 0.25, w, 0.56, value, size=30, bold=True, color=color)
    if note:
        tb(slide, x, y + 0.83, w, 0.26, note, size=11.0, color=MUTED)


# =============================== S1 封面 ===============================
s = add_slide()
rect(s, 0, 0, SW, 0.07, NAVY)
rect(s, 0.90, 0.80, 0.055, 0.34, TEAL)
tb(s, 1.10, 0.80, 10.5, 0.34, "人工智能导论（理工）课程大作业汇报", size=15, color=MUTED)
line(s, 0.90, 1.38, SW - 0.90, 1.38, RULE, 0.75)
tb(s, 0.90, 1.85, 11.5, 1.05, "FrictionLab AI", size=58, bold=True, color=NAVY)
tb(s, 0.90, 3.00, 11.6, 1.35, "基于多通道力传感时序的冰-金属摩擦系数\n智能预测与质量评估", size=29, bold=True, color=NAVY, line_spacing=1.28)
tb(s, 0.90, 4.42, 11.6, 0.34, "Friction Coefficient Prediction and Signal Quality Assessment from Multi-channel Force-Sensor Time Series", size=12.5, color=MUTED)
line(s, 0.90, 4.92, SW - 0.90, 4.92, RULE, 0.75)
tb(s, 0.90, 5.08, 11.6, 0.36, "面向摩擦实验研究的工作台：智能读数 · 质量评估 · 3D 运动仿真 · 批量分析", size=16, bold=True, color=TEAL)
tb(s, 0.90, 5.56, 11.6, 0.36, TEAM_LINE, size=17, color=INK)
tb(s, 0.90, 6.02, 11.6, 0.32, "课程：人工智能导论（理工） ｜ 2026 年 12 月", size=13.5, color=MUTED)
rect(s, 0, 7.30, SW, 0.20, RGBColor(0xF1, 0xF5, 0xF9))

# =============================== S2 场景与问题 ===============================
s = add_slide()
header(s, "01  研究场景与问题", "一次摩擦实验得到 CSV 后，读数、复核与整理仍主要依赖人工", 2)
sublabel(s, ML, TOP, 6.05, "研究者的实际工作流程")
tb(s, ML, TOP + 0.46, 6.05, 4.25,
   "物理竞赛装置每次牵引会产生一条多通道 CSV（力、三轴加速度、三轴角速度、温度、时间）。"
   "要得到可用的摩擦系数 μ，研究者需要依次完成：\n\n"
   "① 判断静息基线，去除启动/停止瞬间与尖峰；\n"
   "② 找到真正的稳态平台并计算 μ；\n"
   "③ 判断这次测量是否平稳、是否多次牵引、是否采样不足；\n"
   "④ 把多条记录逐个人工核对、抄录并汇总。\n\n"
   "现有规则管线（v5）虽然能自动读数，但换工况需要重新调参、只输出数值而不说明可信度，"
   "且不同版本规则（v2 / APP / v5）给出的 μ 并不一致。",
   size=14.5, color=BODY, line_spacing=1.36)
sublabel(s, 6.95, TOP, 5.75, "来自本项目的实际数据证据")
table(s, 6.95, TOP + 0.48, 5.76,
      ["实际现象", "数据", "对研究的影响"],
      [["重复记录多", "408 CSV → 229 条独立波形", "不按内容去重会高估精度"],
       ["标签口径不一致", "v2 与 APP：r = 0.661，MAE = 0.042", "同一记录 μ 可能不同"],
       ["低质量占比高", "67 / 229 需复核（29.3%）", "近三成数据需人工排查"],
       ["单文件不直观", "只有数值与原始曲线", "难以确认启停与牵引次数"]],
      col_ratios=[1.4, 2.35, 2.15], font_size=12.0, row_h=0.68, header_h=0.44)
line(s, 6.95, 5.20, SW - MR, 5.20, HAIR, 0.75)
tb(s, 6.95, 5.32, 5.76, 0.90, "核心问题：如何把一条 CSV 直接转化为“可信读数 + 质量结论 + 过程解释 + 可汇总结果”，减少人工复核与整理成本？",
   size=13.5, bold=True, color=NAVY, line_spacing=1.42)
implication(s, "本文目标不是只做一个回归模型，而是围绕摩擦实验研究流程，把读数、质量控制与过程检查做成可用的工具。")

# =============================== S3 方案总览 ===============================
s = add_slide()
header(s, "02  方案总览", "模型不是只输出一个 μ：一条 CSV 转化为四类研究可用结果", 3)
# 输入条
rect(s, ML, 1.50, CW, 0.70, RGBColor(0xEE, 0xF4, 0xFA), RGBColor(0xCB, 0xD5, 0xE1))
tb(s, ML + 0.20, 1.58, CW - 0.40, 0.54,
   "输入：一条力传感器 CSV ｜ 力（N） · 三轴加速度 · 三轴角速度 · 温度（°C） · 时间（s）｜ 支持仓库样例或任意符合格式的上传文件",
   size=13.5, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
outs = [
    ("01", "可信的 μ 读数", "集成模型给出 μ，同时显示 Physics-Huber、GBR-Huber、RandomForest 与 PGAP-Net 分量；样例 000：预测 0.0647，标签 0.0648。", "解决：读数与结果对照", NAVY),
    ("02", "质量评估与自动诊断", "质量风险概率与“可用 / 建议复核 / 高风险”判定；自动提示采样间隔、尖峰、平台波动、静息段不足与多段牵引。", "解决：判断这次测量能不能信", TEAL),
    ("03", "3D 运动重建（CSV 驱动）", "按当前 CSV 的力 / 惯性实时重建 3D 视口：滑块位姿、稳态轨迹与推力箭头随文件更新；另附 Blender 参考片。", "解决：过程不可见、启停难确认", CYAN),
    ("04", "批量分析、导出与复核", "一次上传多个 CSV，汇总 μ、分量、质量风险与判定并导出 CSV；单次可导出 JSON 报告与逐点运动学 CSV。", "解决：批量整理与归档耗时", AMBER),
]
cw = (CW - 0.45) / 4
for i, (num, title, desc, tag, col) in enumerate(outs):
    x = ML + i * (cw + 0.15)
    line(s, x, 2.40, x + cw, 2.40, col, 2.0)
    tb(s, x, 2.50, 0.62, 0.50, num, size=26, bold=True, color=col)
    tb(s, x, 3.06, cw, 0.34, title, size=15.5, bold=True, color=INK, line_spacing=1.2)
    tb(s, x, 3.48, cw, 1.72, desc, size=13, color=BODY, line_spacing=1.42)
    line(s, x, 5.30, x + cw, 5.30, HAIR, 0.75)
    tb(s, x, 5.38, cw, 0.42, tag, size=11.8, bold=True, color=col)
tb(s, ML, 5.90, CW, 0.36,
   "使用入口：本地桌面应用（启动工作台.bat）｜ 四页面：智能读数 / 批量分析 / 数据总览 / 模型与说明 ｜ 液态玻璃界面 + Blender 3D 影片",
   size=12, color=MUTED)
implication(s, "把“读数、可信度、过程查看、批量汇总”整合到一个入口，直接对应摩擦实验从采集后到结果归档的主要环节。")

# =============================== S4 应用演示 1：智能读数 + 3D ===============================
s = add_slide()
header(s, "03  应用演示（一）", "智能读数：导入 CSV 即得 μ、质量结论与 Blender 3D 影片", 4)
pic_fit(s, SHOT / "01_智能读数.png", ML, 1.50, 5.95, 3.52)
pic_fit(s, SHOT / "05_3D运动重建帧.jpg", 6.78, 1.50, 5.93, 3.52)
tb(s, ML, 5.08, 5.95, 0.26, "桌面工作台 · 智能读数（样例 000：μ 0.0647 · 含 CSV 实时 3D 视口）", size=11.5, color=MUTED, align=PP_ALIGN.CENTER)
tb(s, 6.78, 5.08, 5.93, 0.26, "Blender Cycles 参考影片帧（样例 020 · 150 帧 · 30 fps）", size=11.5, color=MUTED, align=PP_ALIGN.CENTER)
cols = [
    ("读数", "集成 μ=0.0647（标签 0.0648）；展示 4 个分量模型与误差"),
    ("质量", "质量风险 25.4% → 可用；自动诊断“未发现明显质量风险”"),
    ("3D 运动", "当前 CSV 实时驱动 3D 视口；Blender 参考片 + Poly Haven / ambientCG 素材"),
]
cw3 = (CW - 0.5) / 3
for i, (title, txt) in enumerate(cols):
    x = ML + i * (cw3 + 0.25)
    line(s, x, 5.44, x + cw3, 5.44, RULE, 0.75)
    tb(s, x, 5.50, cw3, 0.28, title, size=13.5, bold=True, color=NAVY)
    tb(s, x, 5.82, cw3, 0.48, txt, size=12, color=BODY, line_spacing=1.3)
implication(s, "研究者不再需要在多个脚本和表格间切换：选样例或上传 CSV，即可同时看到读数、可信度和运动过程。")

# =============================== S5 应用演示 2：诊断 + 批量 + 导出 ===============================
s = add_slide()
header(s, "04  应用演示（二）", "桌面工作台的其余页面：批量分析、数据总览与结果导出", 5)
pic_fit(s, SHOT / "02_批量分析.png", ML, 1.50, 5.95, 3.52)
pic_fit(s, SHOT / "03_数据总览.png", 6.78, 1.50, 5.93, 3.52)
tb(s, ML, 5.08, 5.95, 0.26, "批量分析：6 条内置样例的汇总表、质量判定与导出", size=11.5, color=MUTED, align=PP_ALIGN.CENTER)
tb(s, 6.78, 5.08, 5.93, 0.26, "数据总览：229 条独立波形、μ 分布与实验族构成", size=11.5, color=MUTED, align=PP_ALIGN.CENTER)
cols = [
    ("批量分析", "一次最多 30 个 CSV，输出 μ、分量、风险与判定，支持汇总导出与双击跳转"),
    ("数据总览", "μ 均值 0.1248 / 中位 0.1124；质量 162 可用 / 67 需复核；10 个实验族"),
    ("结果导出", "单次导出 JSON 报告与运动学 CSV；批量导出汇总 CSV，便于归档与二次分析"),
]
cw3 = (CW - 0.5) / 3
for i, (title, txt) in enumerate(cols):
    x = ML + i * (cw3 + 0.25)
    line(s, x, 5.44, x + cw3, 5.44, RULE, 0.75)
    tb(s, x, 5.50, cw3, 0.28, title, size=13.5, bold=True, color=NAVY)
    tb(s, x, 5.82, cw3, 0.48, txt, size=12, color=BODY, line_spacing=1.3)
implication(s, "工作台覆盖“单条读数 → 质量诊断 → 批量筛选 → 结果导出”的完整流程，而不只是模型演示页面。")

# =============================== S6 输出从哪来（模型映射） ===============================
s = add_slide()
header(s, "05  模型与输出的对应关系", "四类输出分别来自物理特征集成、PGAP-Net 与可解释规则", 6)
pic_fit(s, FIG / "fig_architecture.png", ML, 1.50, 6.55, 3.45)
tb(s, ML, 4.72, 6.55, 1.45,
   "· 读数：Physics-Huber 仅 4 个参数（活跃段 q10/q25/q50）+ GBR-Huber 集成；\n"
   "· PGAP-Net：注意力选择稳态窗，μ = Σα·(F−b)/N 无自由回归参数；\n"
   "· 3D 运动与自动诊断来自信号处理与可解释规则，不冒充模型预测。",
   size=12.5, color=BODY, line_spacing=1.42)
sublabel(s, 7.42, TOP, 5.29, "每类输出由什么产生")
table(s, 7.42, TOP + 0.48, 5.29,
      ["输出", "来源", "作用"],
      [["μ 读数", "Physics-Huber + GBR-Huber 集成；分量模型对照", "主读数，MAE 0.0291"],
       ["质量风险", "RandomForest + PGAP-Net 质量头", "提示是否需人工复核"],
       ["稳态定位", "PGAP-Net 弱监督注意力", "解释模型关注哪段时间"],
       ["3D 运动", "力累积推进 + 加速度/角速度微动", "重建过程，辅助判断启停"],
       ["自动诊断", "可解释规则引擎（采样/尖峰/牵引段）", "给出具体复核建议"]],
      col_ratios=[1.0, 2.45, 1.6], font_size=12.8, row_h=0.66, header_h=0.44, highlight_rows=[1, 2])
implication(s, "每个界面输出都能追溯到明确的模型或物理规则；既有数据驱动精度，也保留实验可解释性与边界说明。")

# =============================== S7 数据与标签 ===============================
s = add_slide()
header(s, "06  数据基础", "内容去重与标签审计后，229 条独立波形进入训练与评估", 7)
pic_fit(s, FIG / "fig_data_funnel.png", ML, 1.55, 6.00, 4.20)
sublabel(s, 6.95, TOP, 5.76, "数据工程与标签审计")
table(s, 6.95, TOP + 0.48, 5.76,
      ["处理步骤", "结果", "说明"],
      [["原始 CSV", "408", "含 164 条完全重复副本"],
       ["SHA256 去重", "229 条独立波形", "按内容哈希而非文件名去重"],
       ["μ 有效 / 可用 / 需复核", "227 / 162 / 67", "需复核占 29.3%"],
       ["标签版本", "v2 / APP / v5", "v2/APP 重合 166 条：r=0.661，MAE=0.042"],
       ["特征与重采样", "96 维 / 8×192", "力 58 + 惯性 25 + 上下文 13"]],
      col_ratios=[1.9, 1.5, 2.4], font_size=12.2, row_h=0.64, header_h=0.44, highlight_rows=[2, 3])
tb(s, 6.95, 5.66, 5.76, 0.60, "核心发现：v2 与 APP 标签一致性仅 r=0.661，构成约 0.02–0.04 的标签噪声；统一采用 v5 核心重算标签。",
   size=11.8, color=BODY, line_spacing=1.38)
implication(s, "统一的数据清洗与标签审计，保证后续读数精度与质量评估结论建立在可复现、可解释的数据之上。")

# =============================== S8 E1 主结果 ===============================
s = add_slide()
header(s, "07  主任务结果（E1）", "物理特征集成模型 MAE 0.0291，质量可用样本 R² 达到 0.718", 8)
pic_fit(s, FIG / "fig_all_models_comparison.png", ML, 1.50, 7.45, 4.62)
sublabel(s, 8.30, TOP, 4.41, "关键指标（5 折分组交叉验证）")
key_stat(s, 8.30, 1.96, 2.12, "最优集成模型", "0.0291", "MAE ± 0.0007 ｜ R² 0.627", color=NAVY)
key_stat(s, 10.58, 1.96, 2.13, "Physics-Huber", "0.0305", "MAE ｜ R² 0.575 ｜ 4 参数", color=TEAL)
line(s, 8.30, 3.14, SW - MR, 3.14, HAIR, 0.75)
key_stat(s, 8.30, 3.22, 2.12, "质量可用样本", "0.0277", "MAE ｜ R² 0.718（n=162）", color=CYAN)
key_stat(s, 10.58, 3.22, 2.13, "物理基线 B0-simple", "0.0512", "MAE ｜ R² 0.015", color=MUTED)
line(s, 8.30, 4.40, SW - MR, 4.40, HAIR, 0.75)
tb(s, 8.30, 4.50, 4.41, 1.75,
   "· 较全段均值基线 MAE 降低 43.2%；\n"
   "· 3 个物理特征优于 96 维 RandomForest；\n"
   "· 端到端深度模型均更弱（最优 0.0371）；\n"
   "· 质量门筛选后误差进一步下降，读数与筛选组合有效。",
   size=12.8, color=BODY, line_spacing=1.38)
implication(s, "在 227 条有效样本上，物理先验特征带来的归纳偏置比增加网络参数量更有效，给出可信的 μ 主读数。")

# =============================== S9 消融 E2 + E3 ===============================
s = add_slide()
header(s, "08  消融实验（E2 + E3）", "力形态特征最有效；稳态区间定位决定读数精度的上限", 9)
sublabel(s, ML, TOP, 5.95, "E2 输入特征组消融（RandomForest，5 折 × 3 种子）")
table(s, ML, TOP + 0.48, 5.95,
      ["输入特征组", "维度", "MAE", "R²"],
      [["仅力信号特征", "58", "0.0305", "0.546"],
       ["力 + 惯性", "83", "0.0308", "0.541"],
       ["力 + 上下文", "71", "0.0309", "0.536"],
       ["全部特征", "96", "0.0313", "0.527"],
       ["仅工况上下文", "13", "0.0555", "−0.113"]],
      col_ratios=[2.0, 0.65, 0.95, 0.9], font_size=12.5, row_h=0.50, header_h=0.42, highlight_rows=[1, 5])
tb(s, ML, 5.00, 5.95, 1.30,
   "· 仅 58 维力形态/频域特征略优于 96 维全特征：小样本下冗余惯性/上下文会增加方差；\n"
   "· 仅工况上下文 R² 为负，μ 的信息主要来自力信号形态；\n"
   "· 支持 Physics-Huber 仅用活跃段 q10/q25/q50 三项特征的设计。",
   size=12.2, color=BODY, line_spacing=1.36)
sublabel(s, 6.95, TOP, 5.76, "E3 注意力定位消融（读数层 μ 公式固定）")
table(s, 6.95, TOP + 0.48, 5.76,
      ["注意力方式", "MAE", "R²", "含义"],
      [["均匀注意力（整段平均）", "0.0509", "0.020", "等价于物理基线"],
       ["PGAP-Net 学习注意力", "0.0353", "0.307", "弱监督定位稳态"],
       ["Oracle 稳态窗（上界）", "0.0104", "0.686", "理想稳态区间"]],
      col_ratios=[2.1, 0.75, 0.7, 1.5], font_size=12.5, row_h=0.54, header_h=0.42, highlight_rows=[2, 3])
tb(s, 6.95, 4.22, 5.76, 1.75,
   "· 读数公式固定时，仅改变“看哪一段”，R² 从 0.020 → 0.307 → 0.686；\n"
   "· PGAP-Net 注意力与 v5 稳态区间平均 IoU 仅 0.264，稳态定位是主要改进空间；\n"
   "· 这也解释了质量诊断为何重点关注平台波动、多段牵引与尖峰：这些都会干扰稳态识别。",
   size=12.2, color=BODY, line_spacing=1.40)
implication(s, "提升读数精度的重点不是更复杂的回归头，而是更稳健地找到稳态平台；下一步将强化多尺度窗口与物理约束。")

# =============================== S10 质量门 E5 ===============================
s = add_slide()
header(s, "09  质量评估（E5）", "质量门与 μ 预测互补：先判断能不能信，再给出读数", 10)
pic_fit(s, FIG / "fig_quality_roc_pr.png", ML, 1.55, 7.00, 3.00)
tb(s, ML, 4.58, 7.00, 0.26, "E5 质量分类 ROC 与 PR 曲线（3 种子平均 OOF）", size=11.5, color=MUTED, align=PP_ALIGN.CENTER)
sublabel(s, 7.95, TOP, 4.76, "质量分类结果（5 折分组 CV）")
table(s, 7.95, TOP + 0.48, 4.76,
      ["模型", "Accuracy", "F1_pos", "ROC-AUC"],
      [["LogisticRegression", "0.699", "0.545", "0.701"],
       ["HistGradientBoosting", "0.647", "0.497", "0.734"],
       ["ExtraTrees", "0.629", "0.463", "0.745"],
       ["RandomForest", "0.603", "0.439", "0.749"],
       ["IsolationForest", "0.659", "0.393", "0.571"],
       ["QualityCNN（深度）", "0.624", "0.476", "0.646"]],
      col_ratios=[2.05, 1.08, 0.82, 1.0], font_size=12, row_h=0.45, header_h=0.44, highlight_rows=[1, 4])
tb(s, 7.95, 5.34, 4.76, 0.85,
   "· LR 正类 F1 最高 0.545；ET/RF AUC 最高 0.749；\n"
   "· 无监督 IF AUC 仅 0.571，质量弱监督标签不可缺；\n"
   "· 可用子集 MAE 0.0277 / R² 0.718；需复核 R² −0.030。",
   size=12, color=BODY, line_spacing=1.36)
implication(s, "质量门用于提示人工复核：可用样本读数更可靠；需复核样本占比 29.3%，正是自动诊断优先介入的对象。")

# =============================== S11 泛化与误差 E4 + E6 ===============================
s = add_slide()
header(s, "10  泛化与误差结构（E4 + E6）", "跨工况泛化仍是限制；误差集中在低质量与高摩擦系数区间", 11)
pic_fit(s, FIG / "fig_error_analysis.png", ML, 1.48, CW, 3.14)
sublabel(s, ML, 4.78, 5.85, "评估协议与留一族外推（E4）")
tb(s, ML, 5.24, 5.85, 1.10,
   "· 按键分组后，随机 KFold 与分组 KFold 几乎一致（R² 0.539 vs 0.535），重复泄漏受控；\n"
   "· 留一族外推：压强×温度(Y)/速度预实验 R² 0.862/0.763；速度族 R² 0.007，组合(Z) MAE 0.058。",
   size=12.2, color=BODY, line_spacing=1.36)
sublabel(s, 6.85, 4.78, 5.86, "误差与质量分层（E6）")
tb(s, 6.85, 5.24, 5.86, 1.10,
   "· 可用（162）MAE 0.0277 / R² 0.718，需复核（65）R² −0.030；\n"
   "· 组合(Z) MAE 0.0486，长程温度 2 条 MAE 0.0798；μ>0.35 存在系统性低估，需补样本与物理约束。",
   size=12.2, color=BODY, line_spacing=1.36)
implication(s, "模型对未见实验族的外推能力有限；后续需补充多金属/多工况数据，并引入冰摩擦物理约束。")

# =============================== S12 研究流程价值对照 ===============================
s = add_slide()
header(s, "11  对摩擦实验研究的实际价值", "把多个零散步骤合并到一个工作台，减少读数后处理与复核成本", 12)
table(s, ML, 1.52, CW,
      ["研究环节", "传统做法（规则管线 / 手工）", "FrictionLab AI 工作台", "对应位置"],
      [["单次读数", "运行规则脚本，人工检查基线、稳态窗与 μ 结果", "选择样例或上传 CSV，输出集成 μ、分量模型与物理基线对照", "智能读数"],
       ["质量判断", "查看曲线与质量标记，逐条判断是否需要复核", "质量门给出风险概率与可用/建议复核/高风险，并给出自动诊断建议", "智能读数 / 物理指标与诊断"],
       ["过程确认", "凭经验对照启停与异常，难以直观看到滑块运动", "Blender Cycles 制作金属滑块冰面滑行 3D 影片，可播放查看牵引过程", "智能读数 / 3D 影片"],
       ["批量整理", "逐个文件抄录 μ 与质量标记，再汇总成表", "一次上传最多 30 个 CSV，生成汇总表并下载，可点选单文件复核 3D 与分量", "批量分析"],
       ["结果归档", "截图、手抄或自行拼表，缺少统一结构", "单次导出 JSON 报告与逐点运动学 CSV；批量导出汇总 CSV", "结果导出"]],
      col_ratios=[1.25, 3.2, 4.55, 1.75], font_size=13.8, row_h=0.68, header_h=0.46, highlight_rows=[3])
line(s, ML, 5.94, SW - MR, 5.94, HAIR, 0.75)
tb(s, ML, 6.04, CW, 0.32, "典型操作路径：智能读数（读数 / Blender 3D / 诊断）→ 批量分析（筛选导出）→ 数据总览 → 模型与说明。",
   size=12.2, color=MUTED)
implication(s, "模型的价值不仅体现在 MAE 0.0291，更体现在把读数、质量、过程与批量归档整合为研究可直接使用的工作流。")

# =============================== S13 结论 ===============================
s = add_slide()
header(s, "12  结论", "主要结论：物理先验给出可信读数，工作台解决研究流程问题", 13)
items = [
    ("01", "读数精度", "物理特征集成模型 MAE = 0.0291 ± 0.0007、R² = 0.627 ± 0.019，优于全段均值基线（0.0512）与全部端到端深度模型（最优 0.0371）；质量可用样本 R² = 0.718。", NAVY),
    ("02", "质量评估", "质量门正类 F1 最高 0.545、ROC-AUC 最高 0.749；可用与需复核样本的误差差异明显，质量门可作为人工复核前的风险提示。", TEAL),
    ("03", "可解释与瓶颈", "均匀注意力 / 学习注意力 / Oracle 稳态窗 R² 为 0.020 / 0.307 / 0.686；注意力 IoU 0.264，稳态区间定位是后续提升精度与诊断可靠性的核心。", AMBER),
    ("04", "桌面工作台与应用", "完成可独立打包的本地桌面应用（PyQt5 液态玻璃）：CSV 导入、近似 90% 区间与 OOD 提示、质量门、CSV 实时 3D 视口、稳态注意力、自动诊断与 JSON/CSV 导出；批量分析后台线程运行。", NAVY),
]
y = 1.58
for num, title, body, col in items:
    tb(s, ML, y - 0.02, 0.75, 0.56, num, size=27, bold=True, color=col)
    tb(s, ML + 0.82, y + 0.04, 2.25, 0.36, title, size=16.5, bold=True, color=INK)
    tb(s, ML + 3.10, y, 8.95, 0.90, body, size=14.2, color=BODY, line_spacing=1.38)
    y += 1.20
    if num != "04":
        line(s, ML, y - 0.20, SW - MR, y - 0.20, HAIR, 0.75)
implication(s, "项目形成了从数据审计、物理特征建模、注意力分析到质量门、CSV 实时 3D 视口与批量分析的完整闭环，结果可一键复现。")

# =============================== S14 局限与改进 ===============================
s = add_slide()
header(s, "13  局限与改进方向", "样本规模、跨工况泛化与稳态定位是下一阶段主要改进方向", 14)
table(s, ML, 1.52, CW,
      ["当前局限", "对应改进措施", "预期改进"],
      [["样本 229 条、实验族不均，Ra/转速等元数据缺失严重",
        "补测多金属（304 不锈钢/纯铜/纯铁/铍铜）与更密集温度、速度、压强、粗糙度工况，并同步记录完整元数据",
        "扩大工况覆盖与分组外推能力"],
       ["μ 标签由规则管线生成，三版差异约 0.02–0.04，存在噪声下界",
        "引入冰摩擦物理本构约束（Arrhenius 温度项、犁沟项、Stribeck 速度关系、压力熔化）作为特征、正则项或读数先验",
        "降低标签依赖，提高少样本外推可信度"],
       ["端到端深度模型弱于物理特征；稳态注意力 IoU 仅 0.264",
        "多尺度窗口候选 + 排序学习定位稳态；探索 IcesAEs、PUTany、ML-Tribo 等外部数据迁移",
        "提升稳态定位与 μ 读数，逼近 Oracle 上界"],
       ["质量分类 ROC-AUC 仅 0.70–0.75，尚不足以自动剔除低质量样本",
        "扩展为多标签缺陷分类，融合仪器不确定度；引入共形预测与主动学习",
        "提高质量门可靠性与实验采样效率"],
       ["3D 运动为重建仿真（无位移编码器）；新文件正压力需手输",
        "加装位移编码器或视觉标定获得真实位移；接入 ESP32 实时采集与自动配重识别",
        "升级为可校准的运动测量，实现装置端实时读数"]],
      col_ratios=[3.0, 5.75, 3.1], font_size=13, row_h=0.72, header_h=0.44, highlight_rows=[1, 3])
tb(s, ML, 5.76, CW, 0.30, "注：改进措施与报告第 5.3 节表 19 对应；3D 视口与参考影片均为名义位移重建演示，边界已在工作台“模型与说明”页标注。", size=11.5, color=MUTED)
implication(s, "后续优先补充多金属多工况数据、引入物理约束、提升稳态定位与位移测量，再推进装置端部署。")

# =============================== S15 复现与交付 ===============================
s = add_slide()
header(s, "14  复现与交付", "代码、数据、报告与 PPT 全部开放，支持一键复现", 15)
sublabel(s, ML, TOP, 5.95, "项目仓库与目录")
tb(s, ML, TOP + 0.48, 5.95, 0.36, "GitHub 仓库：github.com/Tangseng525/frictionlab-ai", size=15, bold=True, color=NAVY)
tb(s, ML, TOP + 0.96, 5.95, 2.65,
   "· 02_代码/src：数据工程、96 维特征、经典与深度模型、PGAP-Net、Blender 3D 场景脚本、PyQt5 桌面工作台与报告/PPT 脚本；\n"
   "· 02_代码/assets：Blender 影片与海报、CC0 HDRI/PBR 贴图、Inter 字体与 3D 玻璃图标；\n"
   "· 02_代码/data + outputs：229 条去重波形、特征、模型权重、E1–E6 指标与出版级图表；\n"
   "· 03_报告：LaTeX 源码 + PDF；04_PPT：16 页 PPT；06_截图：桌面版截图与 3D 影帧；\n"
   "· 提交/：带署名的报告 PDF、LaTeX 源码压缩包、代码压缩包与汇报 PPT（不进入公开仓库）。",
   size=12.6, color=BODY, line_spacing=1.46)
sublabel(s, 6.85, TOP, 5.86, "本地运行与复现命令")
rect(s, 6.85, TOP + 0.48, 5.86, 3.56, RGBColor(0xF8, 0xFA, 0xFC), RULE)
code = """cd 02_代码
pip install -r requirements.txt

# 启动本地桌面工作台（或双击 启动工作台.bat）
python src/desktop_app.py

# 全流程复现
python src/data_build.py
python src/models_classic.py
python src/deep_models.py --stage main
python src/pgap_net.py
python src/deep_models.py --stage quality
python src/interpret.py
python src/make_figures.py
python src/build_report_latex.py
python src/build_ppt.py"""
tb(s, 7.02, TOP + 0.58, 5.55, 3.36, code, size=11.5, color=INK, font=MONO, line_spacing=1.12)
tb(s, 6.85, 5.68, 5.86, 0.48, "环境：Python 3.12 · PyQt5 5.15 · ONNX Runtime 1.20 · Blender 5.3 · PyTorch 2.14.1；种子 42 / 2025 / 2026。",
   size=11.5, color=MUTED, line_spacing=1.4)
implication(s, "全部实验指标、图表与界面截图均由仓库脚本自动生成，支持从原始数据到报告/PPT 的完整复现。")

# =============================== S16 结束页 ===============================
s = add_slide()
rect(s, 0, 0, SW, 0.07, NAVY)
line(s, 0.90, 1.55, SW - 0.90, 1.55, RULE, 0.75)
tb(s, 0.90, 2.10, 11.53, 0.95, "汇报完毕  敬请指正", size=50, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
tb(s, 0.90, 3.22, 11.53, 0.42, "FrictionLab AI：基于多通道力传感时序的冰-金属摩擦系数智能预测与质量评估", size=18, color=BODY, align=PP_ALIGN.CENTER)
line(s, 2.60, 3.92, SW - 2.60, 3.92, HAIR, 0.75)
tb(s, 0.90, 4.12, 11.53, 0.38, TEAM_LINE, size=16, color=INK, align=PP_ALIGN.CENTER)
tb(s, 0.90, 4.62, 11.53, 0.34, "人工智能导论（理工）课程大作业 ｜ 2026 年 12 月", size=13.5, color=MUTED, align=PP_ALIGN.CENTER)
tb(s, 0.90, 5.36, 11.53, 0.68, "项目仓库：https://github.com/Tangseng525/frictionlab-ai\n本地运行：cd 02_代码 && python src/desktop_app.py（或双击 启动工作台.bat）", size=13, color=MUTED, align=PP_ALIGN.CENTER, line_spacing=1.5)
rect(s, 0, 7.30, SW, 0.20, RGBColor(0xF1, 0xF5, 0xF9))

cp = prs.core_properties
cp.author = "FrictionLab AI"
cp.last_modified_by = "FrictionLab AI"
cp.title = "FrictionLab AI 汇报"
cp.comments = ""
OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
prs.save(OUT_FILE)
print("[saved]", OUT_FILE, "slides", len(prs.slides))
