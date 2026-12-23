# -*- coding: utf-8 -*-
"""PPT 版式自动检查：越界、文本重叠、文本溢出、字体与页码一致性。

用法：
    python src/check_ppt_layout.py [pptx_path]

默认检查 04_PPT/FrictionLabAI_汇报PPT.pptx；发现问题时逐条列出并以非零码退出。
文本溢出采用与 PPT 字体等价的系统字体做像素宽度估算（CJK 按字换行、拉丁按词换行）。
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

from PIL import ImageFont
from pptx import Presentation

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PPT = ROOT.parent / "04_PPT" / "FrictionLabAI_汇报PPT.pptx"
EMU_IN = 914400.0
TOL_IN = 0.02
ALLOWED_FONTS = {"Microsoft YaHei", "Bahnschrift", "Consolas"}
TITLE_SIZE = 27.0
PAGE_NUM_SIZE = 9.8

_FONT_CANDIDATES = {
    "Microsoft YaHei": [
        "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ],
    "Bahnschrift": [
        "C:/Windows/Fonts/bahnschrift.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ],
    "Consolas": [
        "C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/consolab.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf",
    ],
}
_FONT_CACHE: dict = {}


def _font(name: str, pt: float, bold: bool = False):
    key = (name, round(pt, 1), bool(bold))
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    px = max(6, int(round(pt * 96 / 72)))
    f = None
    cands = _FONT_CANDIDATES.get(name, [])
    if bold:
        cands = list(cands[1:2]) + list(cands[2:]) + list(cands[:2])
    for p in cands:
        if Path(p).exists():
            try:
                f = ImageFont.truetype(p, px)
                break
            except Exception:
                continue
    _FONT_CACHE[key] = f
    return f


def _text_w(text: str, name: str, pt: float, bold: bool) -> float:
    """返回文本宽度（英寸）。"""
    if not text:
        return 0.0
    f = _font(name, pt, bold)
    if f is not None:
        try:
            return f.getlength(text) * 72 / 96 / 72.0  # px -> pt -> inch
        except Exception:
            pass
    # 无字体时按启发式（CJK 全角 1em，其余 0.55em）
    em = 0.0
    for ch in text:
        em += 1.0 if ord(ch) > 0x2E7F else 0.55
    return em * pt / 72.0


def _tokens(text: str) -> list[str]:
    out = []
    buf = ""
    for ch in text:
        if ch == " ":
            if buf:
                out.append(buf)
                buf = ""
            out.append(" ")
        elif ord(ch) > 0x2E7F:
            if buf:
                out.append(buf)
                buf = ""
            out.append(ch)
        else:
            buf += ch
    if buf:
        out.append(buf)
    return out


def _wrap_lines(text: str, name: str, pt: float, bold: bool, width_in: float) -> int:
    if width_in <= 0.01:
        return 1
    lines = 0
    for seg in text.split("\n"):
        if not seg:
            lines += 1
            continue
        cur = 0.0
        n = 1
        for tok in _tokens(seg):
            tw = _text_w(tok, name, pt, bold)
            if tok == " " and cur == 0:
                continue
            if cur + tw > width_in + 1e-6 and cur > 0:
                n += 1
                cur = 0.0 if tok == " " else tw
                # 超长单词按字符再拆
                while cur > width_in + 1e-6:
                    n += 1
                    cur -= width_in
            else:
                cur += tw
        lines += n
    return max(1, lines)


def _shape_kind(shape) -> str:
    try:
        return str(shape.shape_type)
    except Exception:
        return ""


def _is_table(shape) -> bool:
    return bool(getattr(shape, "has_table", False))


def _check_text_frame(shape, page: int, issues: list, warnings: list):
    tf = shape.text_frame
    txt = tf.text.strip()
    if not txt:
        return
    w = shape.width / EMU_IN
    h = shape.height / EMU_IN
    ml = (tf.margin_left or 0) / EMU_IN
    mr = (tf.margin_right or 0) / EMU_IN
    mt = (tf.margin_top or 0) / EMU_IN
    mb = (tf.margin_bottom or 0) / EMU_IN
    avail_w = max(0.01, w - ml - mr)
    need_h = mt + mb
    max_size = 0.0
    for p in tf.paragraphs:
        runs = [r for r in p.runs if r.text]
        if not runs:
            continue
        # 以段落内最大字号估算行高；宽度按各 run 累加
        p_size = max(float(r.font.size.pt) for r in runs if r.font.size is not None) if any(
            r.font.size is not None for r in runs) else 12.0
        max_size = max(max_size, p_size)
        ls = p.line_spacing
        ls = float(ls) if isinstance(ls, (int, float)) else 1.0
        # 逐 run 宽度合并：如果全部同字体同字号直接合并文本；混合时按字符累计
        first_font = runs[0].font.name or "Microsoft YaHei"
        first_bold = bool(runs[0].font.bold)
        total_w = sum(_text_w(r.text, r.font.name or first_font,
                              float(r.font.size.pt) if r.font.size is not None else p_size,
                              bool(r.font.bold)) for r in runs)
        text_all = "".join(r.text for r in runs)
        fallback = _wrap_lines(text_all, first_font, p_size, first_bold, avail_w)
        # 混合字号/字体导致宽度不可直接比：用等效字符数估算行数
        n_lines = max(1, min(fallback + 2, int(total_w / avail_w) + 1 + text_all.count("\n")))
        if abs(total_w - _text_w(text_all, first_font, p_size, first_bold)) > 0.02:
            n_lines = max(1, int(total_w / avail_w) + 1 + text_all.count("\n"))
        else:
            n_lines = _wrap_lines(text_all, first_font, p_size, first_bold, avail_w)
        before = p.space_before.pt / 72.0 if p.space_before is not None else 0.0
        after = p.space_after.pt / 72.0 if p.space_after is not None else 0.0
        need_h += (p_size * 1.20 * ls / 72.0) * n_lines + before + after
    if need_h > h + max(0.035, 0.07 * h):
        if shape.top / EMU_IN > 6.9 and h <= 0.32:
            warnings.append(f"p{page:02d} 页脚/小标签估算偏高: 需 {need_h:.2f}in > {h:.2f}in | {txt[:34]}")
        else:
            issues.append(f"p{page:02d} 文本可能溢出框: 需高 {need_h:.2f}in > 框高 {h:.2f}in（宽 {avail_w:.2f}in, 字号 {max_size:g}）| {txt[:42]!r}")
    # 水平溢出（无换行的单行 / 框太窄无法容纳最小词宽）
    if tf.word_wrap is False and total_w > avail_w + 0.03:
        issues.append(f"p{page:02d} 不换行文本超宽: {total_w:.2f}in > {avail_w:.2f}in | {txt[:40]!r}")


def _check_table(shape, page: int, issues: list):
    tbl = shape.table
    nrows, ncols = len(tbl.rows), len(tbl.columns)
    for ri in range(nrows):
        for ci in range(ncols):
            cell = tbl.cell(ri, ci)
            txt = cell.text.strip()
            if not txt:
                continue
            cw = tbl.columns[ci].width / EMU_IN
            ch = tbl.rows[ri].height / EMU_IN
            ml = (cell.margin_left or 0) / EMU_IN
            mr = (cell.margin_right or 0) / EMU_IN
            mt = (cell.margin_top or 0) / EMU_IN
            mb = (cell.margin_bottom or 0) / EMU_IN
            avail_w = max(0.02, cw - ml - mr)
            need_h = mt + mb
            for p in cell.text_frame.paragraphs:
                runs = [r for r in p.runs if r.text]
                if not runs:
                    continue
                size = max(float(r.font.size.pt) for r in runs if r.font.size is not None) if any(
                    r.font.size is not None for r in runs) else 12.0
                name = runs[0].font.name or "Microsoft YaHei"
                bold = bool(runs[0].font.bold)
                ls = p.line_spacing
                ls = float(ls) if isinstance(ls, (int, float)) else 1.0
                n_lines = _wrap_lines("".join(r.text for r in runs), name, size, bold, avail_w)
                need_h += (size * 1.20 * ls / 72.0) * n_lines
            if need_h > ch + 0.05:
                issues.append(f"p{page:02d} 表格单元格文本可能溢出 r{ri}c{ci}: 需高 {need_h:.2f}in > {ch:.2f}in | {txt[:30]!r}")


def check_ppt(path: Path = DEFAULT_PPT) -> dict:
    prs = Presentation(str(path))
    sw = prs.slide_width / EMU_IN
    sh = prs.slide_height / EMU_IN
    issues: list[str] = []
    warnings: list[str] = []
    fonts_used: dict[str, int] = {}
    sizes_title: list[float] = []
    page_num_seen: dict[int, str] = {}
    n_slides = len(prs.slides)
    if n_slides != 16:
        issues.append(f"页数应为 16，实际 {n_slides}")
    for si, slide in enumerate(prs.slides, start=1):
        text_shapes = []
        for shape in slide.shapes:
            left = shape.left / EMU_IN
            t = shape.top / EMU_IN
            w = shape.width / EMU_IN
            h = shape.height / EMU_IN
            r, b = left + w, t + h
            if left < -TOL_IN or t < -TOL_IN or r > sw + TOL_IN or b > sh + TOL_IN:
                issues.append(f"p{si:02d} shape 越界: {shape.shape_type} name={shape.name!r} "
                              f"box=({left:.2f},{t:.2f})-({r:.2f},{b:.2f}) 超出 {sw:.2f}x{sh:.2f}")
            if _is_table(shape):
                _check_table(shape, si, issues)
                # 表格内字体/字号一致性
                for row in shape.table.rows:
                    for cell in row.cells:
                        for p in cell.text_frame.paragraphs:
                            for run in p.runs:
                                if run.text.strip():
                                    fname = run.font.name or "(继承)"
                                    fonts_used[fname] = fonts_used.get(fname, 0) + 1
                                    if fname not in ALLOWED_FONTS:
                                        issues.append(f"p{si:02d} 表格字体不在统一集合: {fname!r} | {run.text[:20]!r}")
                continue
            if getattr(shape, "has_text_frame", False) and shape.text_frame.text.strip():
                txt = shape.text_frame.text.strip()
                text_shapes.append((shape, txt))
                _check_text_frame(shape, si, issues, warnings)
                for p in shape.text_frame.paragraphs:
                    for run in p.runs:
                        if not run.text.strip():
                            continue
                        fname = run.font.name or "(继承)"
                        fonts_used[fname] = fonts_used.get(fname, 0) + 1
                        if fname not in ALLOWED_FONTS:
                            issues.append(f"p{si:02d} 文本字体不在统一集合: {fname!r} | {run.text[:20]!r}")
                # 页码
                m = re.fullmatch(r"(\d{2}) / (\d{2})", txt)
                if m:
                    page_num_seen[si] = txt
                    if int(m.group(2)) != n_slides or int(m.group(1)) != si:
                        issues.append(f"p{si:02d} 页码不一致: {txt!r}（应为 {si:02d} / {n_slides:02d}）")
                    psize = None
                    for p in shape.text_frame.paragraphs:
                        for run in p.runs:
                            if run.font.size is not None:
                                psize = float(run.font.size.pt)
                    if psize is None or abs(psize - PAGE_NUM_SIZE) > 0.05:
                        issues.append(f"p{si:02d} 页码字号不统一: {psize} != {PAGE_NUM_SIZE}")
                # 标题字号统一（主标题 27pt，加粗单行），排除深色/浅色主标题自动匹配
                for p in shape.text_frame.paragraphs:
                    for run in p.runs:
                        if run.font.size is None:
                            continue
                        rsz = float(run.font.size.pt)
                        if abs(rsz - 27.0) < 0.01 and bool(run.font.bold):
                            sizes_title.append(rsz)
        # 文本 shape 两两重叠检查
        for i in range(len(text_shapes)):
            sa, ta = text_shapes[i]
            la, ta_ = sa.left / EMU_IN, sa.top / EMU_IN
            wa, ha = sa.width / EMU_IN, sa.height / EMU_IN
            for j in range(i + 1, len(text_shapes)):
                sb, tb_ = text_shapes[j]
                lb, tb2 = sb.left / EMU_IN, sb.top / EMU_IN
                wb, hb = sb.width / EMU_IN, sb.height / EMU_IN
                ix = max(0.0, min(la + wa, lb + wb) - max(la, lb))
                iy = max(0.0, min(ta_ + ha, tb2 + hb) - max(ta_, tb2))
                if ix <= 0 or iy <= 0:
                    continue
                inter = ix * iy
                amin = min(wa * ha, wb * hb)
                # 只对真实重叠（面积占比 > 12% 且宽高均超过 0.08in）报错
                if inter / max(amin, 1e-9) > 0.12 and ix > 0.08 and iy > 0.08:
                    issues.append(f"p{si:02d} 文本 shape 重叠: {ta[:18]!r} 与 {tb_[:18]!r} "
                                  f"重叠 {ix:.2f}x{iy:.2f}in ({inter / max(amin, 1e-9) * 100:.0f}% of smaller)")
        if si not in (1, n_slides) and si not in page_num_seen:
            issues.append(f"p{si:02d} 缺少页码（内部页应为 {si:02d} / {n_slides:02d}）")
    for si in page_num_seen:
        if si in (1, n_slides):
            warnings.append(f"p{si:02d} 封面/结束页出现页码 {page_num_seen[si]}")
    if not sizes_title:
        warnings.append("未识别到 27pt 主标题（可能标题字号不统一）")
    return {
        "slides": n_slides,
        "slide_size": (sw, sh),
        "issues": issues,
        "warnings": warnings,
        "fonts_used": fonts_used,
        "page_numbers": page_num_seen,
        "title_runs_27pt": len(sizes_title),
    }


def main() -> int:
    path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT_PPT
    res = check_ppt(path)
    print(f"[ppt-layout] {path} slides={res['slides']} size={res['slide_size'][0]:.2f}x{res['slide_size'][1]:.2f}in")
    print(f"[ppt-layout] fonts={res['fonts_used']} page_numbers={len(res['page_numbers'])} "
          f"title_runs_27pt={res['title_runs_27pt']}")
    for w in res["warnings"]:
        print("  [warn]", w)
    for x in res["issues"]:
        print("  [issue]", x)
    print(f"[ppt-layout] issues={len(res['issues'])} warnings={len(res['warnings'])}")
    return 1 if res["issues"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
