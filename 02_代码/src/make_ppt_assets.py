# -*- coding: utf-8 -*-
"""生成 FrictionLab AI v3.0 杂志/科研发布会级汇报 PPT 视觉素材。

特点：
- 多张光影/色域各异的精致深/浅背景图，告别整份 PPT 背景千篇一律；
- 基于最新 Aurora Telemetry Studio v3.0 四页截图与高清 3D 视口素材加工圆角辉光阴影；
- 100% 动态读取 outputs/metrics/*.csv 重绘 E1 / E5 / E6 高颜值定制图表。
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
OUT = ROOT / "outputs" / "ppt_assets"
OUT.mkdir(parents=True, exist_ok=True)
MET = ROOT / "outputs" / "metrics"
SHOT = REPO / "06_截图"
BLEND = ROOT / "assets" / "blender"
DOCS_ASSET = REPO / "docs" / "assets"

INK = "#091526"
NAVY = "#0F2A47"
INDIGO = "#4F46E5"
STEEL = "#1E5B88"
TEAL = "#0E7490"
CYAN = "#06B6D4"
AURORA_CYAN = "#22D3EE"
AURORA_VIOLET = "#818CF8"
EMERALD = "#059669"
AMBER = "#D97706"
MUTED = "#64748B"
GRID = "#DCE7F0"


def _setup_mpl() -> None:
    plt.rcParams.update({
        "font.family": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": INK,
        "figure.dpi": 220,
        "savefig.dpi": 220,
        "savefig.transparent": True,
    })


def _gradient_bg(w: int, h: int, c0: tuple[int, int, int], c1: tuple[int, int, int], diag: float = 0.25) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    t = np.clip((yy / h) * (1.0 - diag) + (xx / w) * diag, 0.0, 1.0)[..., None]
    a0 = np.array(c0, np.float32)[None, None, :]
    a1 = np.array(c1, np.float32)[None, None, :]
    return (a0 * (1.0 - t) + a1 * t) / 255.0


def _add_glow(arr: np.ndarray, cx: float, cy: float, radius: float, color: tuple[int, int, int], strength: float) -> None:
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx / w - cx) * (w / h)) ** 2 + (yy / h - cy) ** 2)
    g = np.exp(-(d / radius) ** 2) * strength
    col = np.array(color, np.float32) / 255.0
    arr[:] = 1.0 - (1.0 - arr) * (1.0 - g[..., None] * col[None, None, :])


def _add_micro_grid(arr: np.ndarray, step: int = 56, alpha: float = 0.028, color: tuple[int, int, int] = (148, 210, 238)) -> None:
    h, w = arr.shape[:2]
    col = np.array(color, np.float32) / 255.0
    mask = np.zeros((h, w), dtype=np.float32)
    mask[::step, :] = alpha * 0.65
    mask[:, ::step] = alpha * 0.65
    # 十字交叉微点更显精密仪器质感
    ys = np.arange(0, h, step)
    xs = np.arange(0, w, step)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            yy = np.clip(ys + dy, 0, h - 1)
            xx = np.clip(xs + dx, 0, w - 1)
            mask[np.ix_(yy, xx)] = np.maximum(mask[np.ix_(yy, xx)], alpha * (2.2 if dy == 0 and dx == 0 else 0.9))
    arr[:] = np.clip(arr * (1.0 - mask[..., None]) + col[None, None, :] * mask[..., None], 0.0, 1.0)


def _apply_vignette(arr: np.ndarray, strength: float = 0.36) -> np.ndarray:
    h, w = arr.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx, ny = (xx / w - 0.5) * 2.0, (yy / h - 0.5) * 2.0
    vig = 1.0 - strength * np.clip((nx * nx + ny * ny) * 0.52, 0.0, 1.0) ** 1.35
    return arr * vig[..., None]


def _save_jpg(arr: np.ndarray, name: str, quality: int = 93) -> None:
    Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)).save(OUT / name, quality=quality)


def make_backgrounds() -> None:
    w, h = 1920, 1080
    rng = np.random.default_rng(2026)

    # 1. 封面背景：深空黑曜石 + 右侧 Blender 5.3.1 高精渲染滑块 + 极光青/靛紫边缘光
    cover = _gradient_bg(w, h, (4, 8, 18), (8, 18, 36), diag=0.30)
    _add_glow(cover, 0.14, 0.24, 0.50, (34, 211, 238), 0.22)
    _add_glow(cover, 0.08, 0.85, 0.42, (129, 140, 248), 0.18)
    poster = Image.open(BLEND / "poster.jpg").convert("RGB")
    pw = int(round(h * poster.width / poster.height))
    poster = poster.resize((pw, h), Image.LANCZOS)
    parr = np.asarray(poster).astype(np.float32) / 255.0
    shift = 390
    xx = np.arange(w)
    src_x = np.clip(xx - shift, 0, pw - 1)
    pshift = parr[:, src_x, :]
    m = np.clip((xx / w - 0.22) / 0.34, 0.0, 1.0)
    m = m * m * (3.0 - 2.0 * m)
    cover = cover * (1.0 - m[None, :, None]) + pshift * 0.94 * m[None, :, None]
    yv = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
    cover *= 1.0 - 0.28 * np.clip(yv - 0.66, 0.0, 1.0) / 0.34
    cover *= 1.0 - 0.18 * np.clip(0.16 - yv, 0.0, 1.0) / 0.16
    _add_micro_grid(cover, step=64, alpha=0.022, color=(92, 225, 255))
    cover = _apply_vignette(cover, 0.30)
    _save_jpg(cover, "cover_bg.jpg", 94)

    # 2. 结束页背景：Blender 海报柔焦 + 黑曜石极光暗幕
    bg = Image.open(BLEND / "poster.jpg").convert("RGB").resize((w, h), Image.LANCZOS)
    bg = bg.filter(ImageFilter.GaussianBlur(radius=11))
    barr = np.asarray(bg).astype(np.float32) / 255.0
    barr = barr * 0.36 + np.array([0.02, 0.04, 0.10], np.float32) * 0.64
    _add_glow(barr, 0.48, 0.36, 0.45, (34, 211, 238), 0.20)
    _add_glow(barr, 0.78, 0.74, 0.44, (129, 140, 248), 0.16)
    _add_glow(barr, 0.16, 0.80, 0.36, (245, 158, 11), 0.10)
    barr = _apply_vignette(barr, 0.42)
    _save_jpg(barr, "closing_bg.jpg", 94)

    # 3. 深色背景变体（S4 应用演示 / S13 结论）：不同光斑方位与精密点阵
    dark_specs = [
        ("bg_dark_a.jpg", (5, 9, 20), (8, 22, 42), [
            (0.86, 0.10, 0.48, (34, 211, 238), 0.30),
            (0.12, 0.90, 0.42, (129, 140, 248), 0.22),
            (0.55, 0.50, 0.65, (14, 70, 110), 0.18),
        ]),
        ("bg_dark_b.jpg", (6, 9, 22), (12, 20, 44), [
            (0.14, 0.12, 0.46, (129, 140, 248), 0.28),
            (0.86, 0.86, 0.46, (16, 185, 129), 0.20),
            (0.72, 0.18, 0.36, (245, 158, 11), 0.13),
        ]),
        ("bg_dark_c.jpg", (5, 10, 22), (9, 24, 38), [
            (0.50, 0.08, 0.52, (34, 211, 238), 0.24),
            (0.88, 0.78, 0.44, (245, 158, 11), 0.16),
            (0.10, 0.70, 0.42, (129, 140, 248), 0.18),
        ]),
    ]
    for name, c0, c1, glows in dark_specs:
        d = _gradient_bg(w, h, c0, c1, diag=0.35)
        for cx, cy, rad, col, st in glows:
            _add_glow(d, cx, cy, rad, col, st)
        _add_micro_grid(d, step=60, alpha=0.025, color=(110, 205, 245))
        d += rng.normal(0.0, 1.0, (h, w, 1)).astype(np.float32) * 0.0045
        _save_jpg(_apply_vignette(d, 0.34), name, 93)

    # 4. 浅色杂志级背景变体（4 种微色调与光影方向，各章各节错落变化，绝不单调）
    light_specs = [
        # 冰川冷白（问题与方案）
        ("bg_light_a.jpg", (249, 252, 255), (235, 244, 251), [
            (0.90, 0.06, 0.44, (34, 211, 238), 0.11),
            (0.06, 0.94, 0.38, (129, 140, 248), 0.07),
        ]),
        # 云雾靛青（模型与数据）
        ("bg_light_b.jpg", (248, 250, 255), (236, 240, 252), [
            (0.08, 0.08, 0.42, (129, 140, 248), 0.10),
            (0.92, 0.88, 0.42, (14, 165, 233), 0.08),
        ]),
        # 琥珀暖光（消融与误差洞察）
        ("bg_light_c.jpg", (252, 252, 250), (242, 244, 249), [
            (0.90, 0.14, 0.40, (245, 158, 11), 0.08),
            (0.10, 0.86, 0.44, (6, 182, 212), 0.09),
        ]),
        # 翡翠清透（质量与工程价值）
        ("bg_light_d.jpg", (248, 253, 252), (234, 245, 246), [
            (0.84, 0.90, 0.44, (16, 185, 129), 0.09),
            (0.16, 0.06, 0.40, (56, 189, 248), 0.09),
        ]),
    ]
    for name, c0, c1, glows in light_specs:
        l_arr = _gradient_bg(w, h, c0, c1, diag=0.22)
        for cx, cy, rad, col, st in glows:
            _add_glow(l_arr, cx, cy, rad, col, st)
        _add_micro_grid(l_arr, step=72, alpha=0.016, color=(120, 152, 186))
        l_arr += rng.normal(0.0, 1.0, (h, w, 1)).astype(np.float32) * 0.0028
        _save_jpg(l_arr, name, 93)

    # 兼容旧名
    Image.open(OUT / "bg_light_a.jpg").save(OUT / "bg_light.jpg", quality=93)
    Image.open(OUT / "bg_dark_a.jpg").save(OUT / "bg_dark.jpg", quality=93)
    print("[ppt assets] backgrounds done (cover, closing, 3 dark, 4 light)")


def _rounded_shadow(
    im: Image.Image,
    radius: int = 30,
    pad: int = 44,
    shadow_alpha: int = 128,
    blur: int = 20,
    offset: tuple[int, int] = (0, 12),
    glow: tuple[int, int, int] | None = None,
    edge_rgba: tuple[int, int, int, int] = (120, 225, 255, 115),
) -> Image.Image:
    im = im.convert("RGB")
    w, h = im.size
    canvas = Image.new("RGBA", (w + pad * 2, h + pad * 2), (0, 0, 0, 0))
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=255)

    sp = Image.new("L", canvas.size, 0)
    sp.paste(mask, (pad + offset[0], pad + offset[1]))
    sp = sp.filter(ImageFilter.GaussianBlur(blur))
    s_col = Image.new("RGBA", canvas.size, (3, 10, 22, shadow_alpha))
    canvas = Image.alpha_composite(canvas, Image.composite(s_col, Image.new("RGBA", canvas.size, (0, 0, 0, 0)), sp))

    if glow is not None:
        gp = Image.new("L", canvas.size, 0)
        gp.paste(mask, (pad, pad))
        gp = gp.filter(ImageFilter.GaussianBlur(blur + 8))
        g_col = Image.new("RGBA", canvas.size, (*glow, 105))
        canvas = Image.alpha_composite(canvas, Image.composite(g_col, Image.new("RGBA", canvas.size, (0, 0, 0, 0)), gp))

    layer = im.convert("RGBA")
    layer.putalpha(mask)
    canvas.alpha_composite(layer, (pad, pad))

    edge = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ImageDraw.Draw(edge).rounded_rectangle(
        [pad, pad, pad + w - 1, pad + h - 1], radius=radius, outline=edge_rgba, width=2
    )
    canvas = Image.alpha_composite(canvas, edge)
    return canvas


def make_screenshots() -> None:
    mapping = {
        "shot_predict.png": ("01_智能读数.png", (34, 211, 238), (96, 226, 255, 130)),
        "shot_batch.png": ("02_批量分析.png", (129, 140, 248), (160, 170, 255, 105)),
        "shot_overview.png": ("03_数据总览.png", (16, 185, 129), (110, 231, 183, 105)),
        "shot_model.png": ("04_模型与说明.png", (245, 158, 11), (251, 191, 36, 105)),
    }
    for out_name, (src, glow, edge) in mapping.items():
        im = Image.open(SHOT / src).convert("RGB")
        # 统一等比缩放到 1600 宽，保留原始纵横比以免任何压缩变形
        tw = 1600
        th = int(round(tw * im.height / im.width))
        im = im.resize((tw, th), Image.LANCZOS)
        _rounded_shadow(im, radius=26, pad=44, shadow_alpha=125 if glow else 95, blur=20, glow=glow, edge_rgba=edge).save(
            OUT / out_name, optimize=True
        )

    # 3D 视口特写：直接使用新版 docs/assets/viewport.png，严禁硬编码旧坐标裁剪
    vp_src = DOCS_ASSET / "viewport.png"
    if not vp_src.exists():
        vp_src = BLEND / "poster.jpg"
    vp = Image.open(vp_src).convert("RGB")
    vtw = 1120
    vth = int(round(vtw * vp.height / vp.width))
    vp = vp.resize((vtw, vth), Image.LANCZOS)
    _rounded_shadow(
        vp,
        radius=22,
        pad=32,
        shadow_alpha=130,
        blur=16,
        offset=(0, 8),
        glow=(34, 211, 238),
        edge_rgba=(125, 230, 255, 125),
    ).save(OUT / "shot_viewport.png", optimize=True)

    Image.open(BLEND / "poster.jpg").convert("RGB").save(OUT / "film_frame.jpg", quality=92)
    print(f"[ppt assets] screenshots done (viewport={vtw}x{vth})")


def make_e1_chart() -> None:
    _setup_mpl()
    df = pd.read_csv(MET / "e1_all_models.csv")
    short = {
        "集成(Physics-Huber 0.4 + GBR-力58 0.6)": "集成（0.4 PH + 0.6 GBR-力58）",
        "集成(Physics-Huber 0.6 + GBR-Huber 0.4)": "集成（0.6 PH + 0.4 GBR）",
        "GBR-Huber(力58维)": "GBR-Huber（力58维）",
        "HistGradientBoosting": "HistGBDT",
        "PGAP-Net": "PGAP-Net v3（89.6k 注意力）",
        "物理基线(B0-simple 全段均值)": "物理基线 B0-simple",
    }
    df["label"] = [short.get(m, m) for m in df["model"]]
    df = df.sort_values("MAE_mean", ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.8, 6.5))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    y = np.arange(len(df))
    colors = []
    for i, row in df.iterrows():
        m = str(row["model"])
        if i == 0:
            colors.append(TEAL)
        elif "PGAP" in m:
            colors.append(AMBER)
        elif "深度时序" in str(row["family"]):
            colors.append("#E09F3E")
        elif "B0-simple" in m:
            colors.append("#B8C7D6")
        elif m in ("GBR-Huber(力58维)", "Physics-Huber", "GBR-Huber"):
            colors.append(INDIGO if "力58" in m else STEEL)
        else:
            colors.append("#93B4CC")

    ax.axhspan(-0.52, 0.52, color=AURORA_CYAN, alpha=0.14, zorder=0)
    ax.barh(
        y,
        df["MAE_mean"],
        height=0.62,
        color=colors,
        zorder=3,
        xerr=df["MAE_std"].fillna(0),
        error_kw=dict(ecolor="#334E68", elinewidth=1.1, capsize=2.2, alpha=0.6),
    )
    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels(df["label"], fontsize=17.5)
    for i, lbl in enumerate(ax.get_yticklabels()):
        if i == 0:
            lbl.set_fontweight("bold")
            lbl.set_color(TEAL)
        elif "PGAP" in str(df.loc[i, "model"]):
            lbl.set_fontweight("bold")
            lbl.set_color("#B45309")
        else:
            lbl.set_color(INK)
    for i, v in enumerate(df["MAE_mean"]):
        err = float(df.loc[i, "MAE_std"]) if pd.notna(df.loc[i, "MAE_std"]) else 0.0
        ax.text(
            v + err + 0.0011,
            i,
            f"{v:.4f}",
            va="center",
            ha="left",
            fontsize=15.2,
            color=TEAL if i == 0 else ("#B45309" if "PGAP" in str(df.loc[i, "model"]) else INK),
            fontweight="bold" if i == 0 or "PGAP" in str(df.loc[i, "model"]) else "normal",
            zorder=5,
        )
    ax.set_xlim(0, 0.064)
    ax.set_xticks([0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06])
    ax.set_xticklabels(["0", "0.01", "0.02", "0.03", "0.04", "0.05", "0.06"], fontsize=15.5)
    ax.set_xlabel("MAE（越低越好）", fontsize=16.2, labelpad=7)
    ax.grid(axis="x", color=GRID, linewidth=0.9, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#C2D3E2")
    ax.tick_params(axis="both", length=0, pad=6)
    legend = [
        Patch(facecolor=TEAL, label="最优主集成"),
        Patch(facecolor=INDIGO, label="GBR-力58（分量核心）"),
        Patch(facecolor=STEEL, label="物理 / 经典模型"),
        Patch(facecolor=AMBER, label="PGAP-Net v3 / 深度"),
        Patch(facecolor="#B8C7D6", label="物理基线"),
    ]
    ax.legend(handles=legend, loc="upper right", bbox_to_anchor=(1.0, 0.99), frameon=False, fontsize=13.8, handlelength=1.1)
    fig.tight_layout(pad=0.35)
    fig.savefig(OUT / "e1_models.png", transparent=True)
    plt.close(fig)
    print("[ppt assets] e1 chart done")


def make_e5_chart() -> None:
    _setup_mpl()
    df = pd.read_csv(MET / "e5_quality_summary.csv")
    df = df.sort_values("ROC_AUC_mean", ascending=False).reset_index(drop=True)
    short = {
        "LR+GBDT校准集成": "LR+GBDT 校准集成 ★",
        "GradientBoosting": "GradientBoosting",
        "RandomForest": "RandomForest",
        "LogisticRegression": "LogisticRegression",
        "ExtraTrees": "ExtraTrees",
        "HistGradientBoosting": "HistGBDT",
        "IsolationForest(无监督)": "IsolationForest*",
    }
    names = [short.get(m, m) for m in df["model"].astype(str)]
    y = np.arange(len(df))
    best_auc = int(df["ROC_AUC_mean"].idxmax())
    best_f1 = int(df["F1_pos_mean"].idxmax())

    fig, ax = plt.subplots(figsize=(9.5, 4.7))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    h = 0.35
    ax.axhspan(-0.5, 0.5, color=EMERALD, alpha=0.09, zorder=0)
    ax.barh(y - h / 2, df["ROC_AUC_mean"], height=h, color=TEAL, label="ROC-AUC", zorder=3)
    ax.barh(y + h / 2, df["F1_pos_mean"], height=h, color=AMBER, label="正类 F1", zorder=3)
    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=16.5)
    for i, lbl in enumerate(ax.get_yticklabels()):
        if i == best_auc:
            lbl.set_fontweight("bold")
            lbl.set_color(TEAL)
    for i in range(len(df)):
        v1, v2 = df.loc[i, "ROC_AUC_mean"], df.loc[i, "F1_pos_mean"]
        ax.text(v1 + 0.010, i - h / 2, f"{v1:.3f}", va="center", fontsize=14.2, color=TEAL, fontweight="bold" if i == best_auc else "normal")
        ax.text(v2 + 0.010, i + h / 2, f"{v2:.3f}", va="center", fontsize=14.2, color="#B45309", fontweight="bold" if i == best_f1 else "normal")
    ax.set_xlim(0, 0.94)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xticklabels(["0", "0.20", "0.40", "0.60", "0.80"], fontsize=15.0)
    ax.grid(axis="x", color=GRID, linewidth=0.9, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#C2D3E2")
    ax.tick_params(axis="both", length=0, pad=5)
    ax.legend(loc="lower right", frameon=False, fontsize=14.6, ncol=1, handlelength=1.1)
    fig.tight_layout(pad=0.35)
    fig.savefig(OUT / "e5_quality.png", transparent=True)
    plt.close(fig)
    print("[ppt assets] e5 chart done")


def make_e6_chart() -> None:
    _setup_mpl()
    df = pd.read_csv(MET / "e6_error_by_family.csv")
    df = df[df["n"] >= 9].sort_values("MAE", ascending=True).reset_index(drop=True)
    labels = [f"{r['实验族']}（n={int(r['n'])}）" for _, r in df.iterrows()]
    y = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(9.5, 4.55))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    colors = [AMBER if v >= 0.045 else (INDIGO if v >= 0.030 else TEAL) for v in df["MAE"]]
    ax.barh(y, df["MAE"], height=0.58, color=colors, zorder=3)
    ax.invert_yaxis()
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=16.5)
    for i, v in enumerate(df["MAE"]):
        ax.text(v + 0.0012, i, f"{v:.4f}", va="center", fontsize=14.6, color=INK, fontweight="bold" if v >= 0.045 else "normal")
    ax.set_xlim(0, 0.068)
    ax.set_xticks([0, 0.015, 0.03, 0.045, 0.06])
    ax.set_xticklabels(["0", "0.015", "0.030", "0.045", "0.060"], fontsize=14.8)
    ax.grid(axis="x", color=GRID, linewidth=0.9, zorder=0)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#C2D3E2")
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
