# -*- coding: utf-8 -*-
"""把 Blender 渲染的视口原始素材加工为桌面端可直接绘制的图层。

流程：
  blender -b --factory-startup -P src/blender_scene.py -- --mode viewport --res 2000x900 --samples 128
  python src/make_viewport_assets.py

产出（assets/blender/）：
  viewport_plate.jpg        辉光/分级/暗角处理后的冰面背景板
  viewport_slider.png       裁切到滑块包围盒的 RGBA 精灵（Cycles 金属/冰面反射）
  viewport_reflection.png   冰面倒影图层（垂直镜像 + 高斯模糊 + 距离衰减）
  viewport_meta.json        轨道投影、精灵锚点、光点位置等 Qt 绘制元数据
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
BDIR = ROOT / "assets" / "blender"


def postprocess_plate(img: Image.Image) -> Image.Image:
    """高光 Bloom + 冷阴影/暖高光轻微分级 + 暗角，让背景板更有电影感。"""
    arr = np.asarray(img.convert("RGB")).astype(np.float32) / 255.0
    h, w = arr.shape[:2]
    s = w / 2000.0
    lum = arr.max(axis=2)
    mask = np.clip((lum - 0.66) / 0.34, 0.0, 1.0) ** 1.45
    hi = arr * mask[..., None]
    b1 = gaussian_filter(hi, sigma=(7.0 * s, 7.0 * s, 0))
    b2 = gaussian_filter(hi, sigma=(26.0 * s, 26.0 * s, 0))
    out = 1.0 - (1.0 - arr) * (1.0 - 0.40 * b1) * (1.0 - 0.30 * b2)
    # 冷调暗部 + 暖调高光
    lum2 = out.mean(axis=2, keepdims=True)
    out = out + (1.0 - lum2) * np.array([-0.010, 0.004, 0.020], np.float32) * 0.8
    # 顶部压暗一点，便于 HUD 胶囊悬浮其上的可读性
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(w - 1, 1) - 0.5) * 2.0
    ny = (yy / max(h - 1, 1) - 0.5) * 2.0
    top_fade = 1.0 - 0.22 * np.clip(1.0 - yy / (0.30 * h), 0.0, 1.0) ** 1.6
    r2 = np.clip((nx * nx + ny * ny) * 0.52, 0.0, 1.0)
    vig = 1.0 - 0.34 * (r2 ** 1.35)
    out = out * (top_fade * vig)[..., None]
    return Image.fromarray((np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), "RGB")


def make_reflection(crop: np.ndarray, anchor_x: int, anchor_y: int) -> tuple[np.ndarray, int]:
    """以接触线为镜面生成倒影图层：锚点位于图层顶部。"""
    ch, cw = crop.shape[:2]
    rh = max(8, int(round((ch - anchor_y) * 0.92 + anchor_y * 0.55)))
    rh = min(rh, ch)
    refl = np.zeros((rh, cw, 4), np.float32)
    for dy in range(rh):
        sy = anchor_y - 1 - dy
        if 0 <= sy < ch:
            refl[dy] = crop[sy]
    # 距离衰减 + 预乘模糊，避免黑边
    fade = np.exp(-np.arange(rh, dtype=np.float32) / max(rh * 0.30, 1.0)) * 0.56
    refl[..., 3] *= fade[:, None]
    sa = max(1.1, rh * 0.011)
    prem = refl[..., :3] * refl[..., 3:4]
    for c in range(3):
        prem[..., c] = gaussian_filter(prem[..., c], sigma=sa)
    alpha = gaussian_filter(refl[..., 3], sigma=sa)
    rgb = prem / np.maximum(alpha[..., None], 1e-4)
    out = np.concatenate([np.clip(rgb, 0.0, 1.0), np.clip(alpha, 0.0, 1.0)[..., None]], axis=2)
    return (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), rh


def main() -> None:
    raw_img = Image.open(BDIR / "viewport_plate_raw.jpg") if (BDIR / "viewport_plate_raw.jpg").exists() \
        else Image.open(BDIR / "viewport_plate.jpg")
    plate = postprocess_plate(raw_img)
    plate.save(BDIR / "viewport_plate.jpg", quality=92, optimize=True)
    print("[assets] plate", plate.size)

    raw = Image.open(BDIR / "viewport_slider_raw.png").convert("RGBA")
    W, H = raw.size
    meta_raw = json.loads((BDIR / "viewport_meta_raw.json").read_text(encoding="utf-8"))
    arr = np.asarray(raw)
    alpha = arr[..., 3]
    ys, xs = np.where(alpha > 6)
    if len(xs) == 0:
        raise RuntimeError("slider sprite is empty")
    pad = int(round(0.013 * W))
    left = max(0, int(xs.min()) - pad)
    right = min(W, int(xs.max()) + 1 + pad)
    top = max(0, int(ys.min()) - pad)
    bottom = min(H, int(ys.max()) + 1 + pad)
    crop_img = raw.crop((left, top, right, bottom))
    crop_img.save(BDIR / "viewport_slider.png", optimize=True)
    cw, ch = crop_img.size
    print("[assets] slider sprite", (cw, ch), "from", (left, top, right, bottom))

    anchor_full = meta_raw["ref_anchor"]
    anchor_x = float(anchor_full[0]) * W - left
    anchor_y = float(anchor_full[1]) * H - top
    ax, ay = int(round(anchor_x)), int(round(anchor_y))

    crop = np.asarray(crop_img).astype(np.float32) / 255.0
    refl_u8, rh = make_reflection(crop, ax, ay)
    Image.fromarray(refl_u8, "RGBA").save(BDIR / "viewport_reflection.png", optimize=True)
    print("[assets] reflection", (cw, rh), "anchor", (ax, ay))

    meta = dict(meta_raw)
    meta["plate"] = "viewport_plate.jpg"
    meta["sprite"] = {
        "file": "viewport_slider.png", "size_px": [int(cw), int(ch)],
        "anchor_px": [int(ax), int(ay)], "rect_px": [int(left), int(top), int(right), int(bottom)],
    }
    meta["reflection"] = {
        "file": "viewport_reflection.png", "size_px": [int(cw), int(rh)],
        "anchor_px": [int(ax), 0],
    }
    (BDIR / "viewport_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[assets] meta ->", BDIR / "viewport_meta.json")

    for raw_name in ("viewport_slider_raw.png", "viewport_meta_raw.json", "viewport_plate_raw.jpg"):
        p = BDIR / raw_name
        if p.exists():
            p.unlink()


if __name__ == "__main__":
    main()
