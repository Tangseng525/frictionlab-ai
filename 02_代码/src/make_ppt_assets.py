# -*- coding: utf-8 -*-
"""生成新版汇报 PPT 的视觉素材：背景、截图圆角阴影、E1/E5/E6 定制图表。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
SRC = Path(__file__).resolve().parent
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from core.rules import load_ensemble_weights  # noqa: E402

OUT = ROOT / "outputs" / "ppt_assets"
OUT.mkdir(parents=True, exist_ok=True)
MET = ROOT / "outputs" / "metrics"
FIG = ROOT / "outputs" / "figures"
SHOT = ROOT.parent / "06_截图"
BLEND = ROOT / "assets" / "blender"

INK = "#0B1B2B"
NAVY = "#143A5A"
STEEL = "#1E5F86"
TEAL = "#0E7490"
CYAN = "#22B8D4"
AMBER = "#D98A1E"
MUTED = "#64748B"
GRID = "#D9E5EE"
ICE = "#F4F9FC"


def _setup_mpl():
    from matplotlib import font_manager
    avail = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((n for n in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC",
                               "Noto Sans CJK JP", "DejaVu Sans") if n in avail), "DejaVu Sans")
    plt.rcParams.update({
        "font.family": [chosen, "DejaVu Sans"],
        "axes.unicode_minus": False,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "figure.dpi": 200,
        "savefig.dpi": 200,
        "savefig.transparent": True,
    })


def _gradient_bg(w: int, h: int, top: tuple[int, int, int], bottom: tuple[int, int, int]) -> np.ndarray:
    t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    top_a = np.array(top, np.float32)[None, None, :]
    bot_a = np.array(bottom, np.float32)[None, None, :]
    arr = top_a * (1 - t) + bot_a * t
    return np.broadcast_to(arr, (h, w, 3)).astype(np.float32) / 255.0


def _add_glow(arr: np.ndarray, cx: float, cy: float, radius: float, color: tuple[int, int, int], strength: float):
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx / w - cx) * (w / h)) ** 2 + (yy / h - cy) ** 2)
    g = np.exp(-(d / radius) ** 2) * strength
    col = np.array(color, np.float32) / 255.0
    arr[:] = 1.0 - (1.0 - arr) * (1.0 - g[..., None] * col[None, None, :])


def make_backgrounds():
    # ----- 浅色证据页背景：冷白渐变 + 极淡青色氛围 + 细微纸感噪声 -----
    w, h = 1920, 1080
    arr = _gradient_bg(w, h, (250, 253, 255), (235, 244, 250))
    _add_glow(arr, 0.88, 0.05, 0.42, (34, 184, 212), 0.075)
    _add_glow(arr, 0.06, 0.96, 0.36, (14, 116, 144), 0.05)
    rng = np.random.default_rng(42)
    arr += (rng.normal(0, 1.0, (h, w, 1)).astype(np.float32)) * 0.0032
    Image.fromarray((np.clip(arr, 0, 1) * 255).astype(np.uint8)).save(OUT / "bg_light.jpg", quality=94)

    # ----- 深色章节页背景：深海军蓝渐变 + 冷/暖辉光 + 细颗粒 -----
    dark = _gradient_bg(w, h, (5, 15, 26), (8, 26, 44))
    _add_glow(dark, 0.84, 0.08, 0.50, (28, 150, 205), 0.38)
    _add_glow(dark, 0.10, 0.96, 0.42, (217, 138, 30), 0.16)
    _add_glow(dark, 0.48, 0.55, 0.75, (14, 60, 96), 0.22)
    dark += rng.normal(0, 1.0, (h, w, 1)).astype(np.float32) * 0.006
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = (xx / w - 0.5) * 2, (yy / h - 0.5) * 2
    vig = 1.0 - 0.35 * np.clip((nx * nx + ny * ny) * 0.55, 0, 1) ** 1.3
    dark *= vig[..., None]
    Image.fromarray((np.clip(dark, 0, 1) * 255).astype(np.uint8)).save(OUT / "bg_dark.jpg", quality=94)

    # ----- 封面背景：左侧深蓝文字区，右侧 Blender 海报冰面金属滑块 -----
    cover = _gradient_bg(w, h, (5, 14, 25), (7, 23, 39))
    _add_glow(cover, 0.18, 0.30, 0.55, (20, 120, 170), 0.30)
    poster = Image.open(BLEND / "poster.jpg").convert("RGB")
    pw = int(round(h * poster.width / poster.height * 1.0))  # 1920 at 1080
    poster = poster.resize((pw, h), Image.LANCZOS)
    parr = np.asarray(poster).astype(np.float32) / 255.0
    # 向右平移：滑块落在画面 63%–78% 区域
    shift = 430
    xx = np.arange(w)
    src_x = np.clip(xx - shift, 0, pw - 1)
    pshift = parr[:, src_x, :]
    # 左侧渐变遮罩：x<21% 纯深色底，到 52% 完全显示海报
    m = np.clip((xx / w - 0.20) / 0.34, 0.0, 1.0)
    m = m * m * (3 - 2 * m)
    cover = cover * (1 - m[None, :, None]) + pshift * 0.92 * m[None, :, None]
    # 底部与顶部压暗，保证文字可读
    yv = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
    cover *= (1.0 - 0.28 * np.clip(yv - 0.62, 0, 1) / 0.38)
    cover *= (1.0 - 0.18 * np.clip(0.18 - yv, 0, 1) / 0.18)
    yy, xxg = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = (xxg / w - 0.5) * 2, (yy / h - 0.5) * 2
    cover *= (1.0 - 0.28 * np.clip((nx * nx + ny * ny) * 0.5, 0, 1) ** 1.3)[..., None]
    Image.fromarray((np.clip(cover, 0, 1) * 255).astype(np.uint8)).save(OUT / "cover_bg.jpg", quality=93)

    # ----- 结束页背景：海报虚化 + 深蓝蒙版 -----
    bg = Image.open(BLEND / "poster.jpg").convert("RGB").resize((w, h), Image.LANCZOS)
    bg = bg.filter(ImageFilter.GaussianBlur(radius=9))
    barr = np.asarray(bg).astype(np.float32) / 255.0
    barr = barr * 0.42 + np.array([0.02, 0.08, 0.14], np.float32) * 0.58
    _add_glow(barr, 0.50, 0.40, 0.42, (130, 210, 240), 0.18)
    _add_glow(barr, 0.80, 0.75, 0.40, (217, 138, 30), 0.10)
    barr *= vig[..., None] * 0.92
    Image.fromarray((np.clip(barr, 0, 1) * 255).astype(np.uint8)).save(OUT / "closing_bg.jpg", quality=93)
    print("[ppt assets] backgrounds done")


def _rounded_shadow(im: Image.Image, radius: int = 34, pad: int = 44, shadow_alpha: int = 130,
                    blur: int = 22, offset: tuple[int, int] = (0, 14), glow: tuple[int, int, int] | None = None) -> Image.Image:
    im = im.convert("RGB")
    w, h = im.size
    canvas = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=255)

    sp = Image.new("L", canvas.size, 0)
    sp.paste(mask, (pad + offset[0], pad + offset[1]))
    sp = sp.filter(ImageFilter.GaussianBlur(blur))
    s_col = Image.new("RGBA", canvas.size, (2, 12, 22, shadow_alpha))
    canvas = Image.alpha_composite(canvas, Image.composite(s_col, Image.new("RGBA", canvas.size, (0, 0, 0, 0)), sp))

    if glow is not None:
        gp = Image.new("L", canvas.size, 0)
        gp.paste(mask, (pad, pad))
        gp = gp.filter(ImageFilter.GaussianBlur(blur + 10))
        g_col = Image.new("RGBA", canvas.size, (*glow, 92))
        canvas = Image.alpha_composite(canvas, Image.composite(g_col, Image.new("RGBA", canvas.size, (0, 0, 0, 0)), gp))

    layer = im.convert("RGBA")
    layer.putalpha(mask)
    canvas.alpha_composite(layer, (pad, pad))

    # 极细亮边，让卡片边缘更利落
    edge = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(edge).rounded_rectangle(
        [pad, pad, pad + w - 1, pad + h - 1], radius=radius, outline=(255, 255, 255, 70), width=2)
    canvas = Image.alpha_composite(canvas, edge)
    return canvas


def make_screenshots():
    manifest: dict = {}
    mapping = {
        "shot_predict.png": "01_智能读数.png",
        "shot_batch.png": "02_批量分析.png",
        "shot_overview.png": "03_数据总览.png",
        "shot_model.png": "04_模型与说明.png",
    }
    for out_name, src in mapping.items():
        im = Image.open(SHOT / src).convert("RGB")
        im = im.resize((1600, 1000), Image.LANCZOS)
        glow = (60, 200, 235) if out_name == "shot_predict.png" else None
        pad = 44
        _rounded_shadow(im, radius=30, pad=pad, shadow_alpha=120 if glow else 95, blur=20, glow=glow).save(
            OUT / out_name, optimize=True)
        manifest[out_name] = {"visual_w_px": 1600, "visual_h_px": 1000, "pad_px": pad}
    # 3D 视口特写：按 06_截图/geometry.json 记录的控件几何比例裁剪（不再写死像素坐标）
    geo_p = SHOT / "geometry.json"
    if not geo_p.exists():
        raise RuntimeError("缺少 06_截图/geometry.json，请先运行 python src/make_screenshots.py")
    geo = json.loads(geo_p.read_text(encoding="utf-8"))
    rect = geo["shots"]["01_智能读数.png"]["viewport"]  # [x, y, w, h] 相对窗口归一化比例
    hd_src = SHOT / "hdpi" / "01_智能读数@2x.png"
    src_im = hd_src if hd_src.exists() else (SHOT / "01_智能读数.png")
    im = Image.open(src_im).convert("RGB")
    W, H = im.size
    x, y, rw, rh = [float(v) for v in rect]
    box = (round(x * W), round(y * H), round((x + rw) * W), round((y + rh) * H))
    crop = im.crop(box)
    vpad = 26
    _rounded_shadow(crop, radius=22, pad=vpad, shadow_alpha=110, blur=14,
                    offset=(0, 8), glow=(40, 190, 230)).save(OUT / "shot_viewport.png", optimize=True)
    manifest["shot_viewport.png"] = {"visual_w_px": crop.width, "visual_h_px": crop.height, "pad_px": vpad,
                                     "crop_box": list(box), "source": src_im.name}
    # 封面/演示用 Blender 海报小图
    Image.open(BLEND / "poster.jpg").convert("RGB").save(OUT / "film_frame.jpg", quality=92)
    (OUT / "assets_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[ppt assets] screenshots done; viewport crop={crop.size} from {src_im.name}")


def make_e1_chart():
    _setup_mpl()
    df = pd.read_csv(MET / "e1_all_models.csv")
    weights = load_ensemble_weights()
    w_ph, w_gb = float(weights["physics_huber"]), float(weights["gbr_huber"])
    short = {
        f"集成(Physics-Huber {w_ph:g} + GBR-Huber {w_gb:g})": f"集成模型（{w_ph:g} PH + {w_gb:g} GBR）",
        "HistGradientBoosting": "HistGBDT",
        "PGAP-Net": "PGAP-Net（本文注意力）",
        "物理基线(B0-simple 全段均值)": "物理基线 B0-simple",
    }
    df["label"] = [short.get(m, m) for m in df["model"]]
    df = df.sort_values("MAE_mean", ascending=True).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(10.4, 6.5))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    y = np.arange(len(df))
    colors = []
    for i, row in df.iterrows():
        if i == 0:
            colors.append(TEAL)
        elif "深度时序" in str(row["family"]):
            colors.append(AMBER)
        elif "B0-simple" in str(row["model"]):
            colors.append("#B7C4D0")
        elif row["model"] in ("Physics-Huber", "GBR-Huber"):
            colors.append(STEEL)
        else:
            colors.append("#9DB9CC")
    ax.axhspan(-0.5, 0.5, color=CYAN, alpha=0.13, zorder=0)
    bars = ax.barh(y, df["MAE_mean"], height=0.62, color=colors, zorder=3,
                   xerr=df["MAE_std"].fillna(0), error_kw=dict(ecolor="#36556E", elinewidth=1.2, capsize=2.2, alpha=0.65))
    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"], fontsize=15.2)
    for lbl in ax.get_yticklabels():
        lbl.set_color(INK)
    labels = ax.get_yticklabels()
    if labels:
        labels[0].set_fontweight("bold")
        labels[0].set_color(TEAL)
    for i, v in enumerate(df["MAE_mean"]):
        ax.text(v + 0.0015, i, f"{v:.4f}", va="center", ha="left", fontsize=12.6,
                color=TEAL if i == 0 else INK, fontweight="bold" if i == 0 else "normal", zorder=5)
    ax.set_xlim(0, 0.063)
    ax.set_xticks([0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    ax.set_xticklabels(["0", "0.01", "0.02", "0.03", "0.04", "0.05", "0.06"], fontsize=13)
    ax.set_xlabel("MAE（越低越好）", fontsize=13.5, labelpad=8)
    ax.grid(axis="x", color=GRID, linewidth=0.9, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#C9D7E2")
    ax.tick_params(axis="both", length=0, pad=6)
    legend = [Patch(facecolor=TEAL, label="集成模型（最优）"),
              Patch(facecolor=STEEL, label="物理 / 经典模型"),
              Patch(facecolor=AMBER, label="深度时序模型"),
              Patch(facecolor="#B7C4D0", label="物理基线")]
    ax.legend(handles=legend, loc="upper right", bbox_to_anchor=(1.0, 0.99), frameon=False, fontsize=11.8,
              handlelength=1.1, borderpad=0.2, labelspacing=0.45)
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT / "e1_models.png", transparent=True)
    plt.close(fig)
    print("[ppt assets] e1 chart done")


def make_e5_chart():
    _setup_mpl()
    df = pd.read_csv(MET / "e5_quality_summary.csv")
    order = ["LogisticRegression", "HistGradientBoosting", "ExtraTrees", "RandomForest", "IsolationForest(无监督)"]
    df["model"] = pd.Categorical(df["model"], categories=order, ordered=True)
    df = df.sort_values("model").reset_index(drop=True)
    names = ["LogisticRegression", "HistGBDT", "ExtraTrees", "RandomForest", "IsolationForest*"]
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(9.2, 4.5))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    h = 0.34
    b1 = ax.barh(y - h / 2, df["ROC_AUC_mean"], height=h, color=TEAL, label="ROC-AUC", zorder=3)
    b2 = ax.barh(y + h / 2, df["F1_pos_mean"], height=h, color=AMBER, label="正类 F1", zorder=3)
    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=14.2)
    for i in range(len(df)):
        v1, v2 = df.loc[i, "ROC_AUC_mean"], df.loc[i, "F1_pos_mean"]
        ax.text(v1 + 0.010, i - h / 2, f"{v1:.3f}", va="center", fontsize=12, color=TEAL, fontweight="bold" if i == 3 else "normal")
        ax.text(v2 + 0.010, i + h / 2, f"{v2:.3f}", va="center", fontsize=12, color="#B56E10", fontweight="bold" if i == 0 else "normal")
    ax.set_xlim(0, 0.90)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xticklabels(["0", "0.20", "0.40", "0.60", "0.80"], fontsize=12.5)
    ax.grid(axis="x", color=GRID, linewidth=0.9, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#C9D7E2")
    ax.tick_params(axis="both", length=0, pad=5)
    ax.legend(loc="lower right", frameon=False, fontsize=12.2, ncol=1, handlelength=1.1)
    fig.tight_layout(pad=0.35)
    fig.savefig(OUT / "e5_quality.png", transparent=True)
    plt.close(fig)
    print("[ppt assets] e5 chart done")


def make_e6_chart():
    _setup_mpl()
    df = pd.read_csv(MET / "e6_error_by_family.csv")
    df = df[df["n"] >= 9].sort_values("MAE", ascending=True).reset_index(drop=True)
    labels = [f"{r['实验族']}（n={int(r['n'])}）" for _, r in df.iterrows()]
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(9.4, 4.45))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    colors = [AMBER if v >= 0.048 else (STEEL if v >= 0.03 else "#87A9C0") for v in df["MAE"]]
    ax.barh(y, df["MAE"], height=0.6, color=colors, zorder=3)
    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=13.6)
    for i, v in enumerate(df["MAE"]):
        ax.text(v + 0.0012, i, f"{v:.4f}", va="center", fontsize=11.8, color=INK,
                fontweight="bold" if v >= 0.048 else "normal")
    ax.set_xlim(0, 0.094)
    ax.set_xticks([0, 0.02, 0.04, 0.06, 0.08])
    ax.set_xticklabels(["0", "0.02", "0.04", "0.06", "0.08"], fontsize=12.2)
    ax.grid(axis="x", color=GRID, linewidth=0.9, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#C9D7E2")
    ax.tick_params(axis="both", length=0, pad=5)
    fig.tight_layout(pad=0.35)
    fig.savefig(OUT / "e6_family.png", transparent=True)
    plt.close(fig)
    print("[ppt assets] e6 chart done")


if __name__ == "__main__":
    make_backgrounds()
    make_screenshots()
    make_e1_chart()
    make_e5_chart()
    make_e6_chart()
    print("[ppt assets] all ->", OUT)
