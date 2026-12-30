# -*- coding: utf-8 -*-
"""把 Blender 渲染的视口背景板与 17 帧多视角透明滑块序列加工为桌面端可直接绘制的图层与图集。

产出（assets/blender/）：
  viewport_plate.jpg          辉光/分级/暗角处理后的冰面轨道背景板
  viewport_sprites.png        17 帧等宽等高对齐的多视角金属滑块精灵图集（真实 3D 透视 + 高光流转）
  viewport_reflections.png    对应的 17 帧冰面倒影图集
  viewport_slider.png         中点单帧精灵（向后兼容旧接口与单测）
  viewport_reflection.png     中点单帧倒影（向后兼容旧接口与单测）
  viewport_meta.json          轨道投影、图集帧参数、精确牵引挂钩与光点坐标
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
BDIR = ROOT / "assets" / "blender"
UIDIR = ROOT / "assets" / "ui"


def postprocess_plate(img: Image.Image) -> Image.Image:
    """高光 Bloom + 冷阴影/暖高光电影感分级 + 柔和暗角。"""
    arr = np.asarray(img.convert("RGB")).astype(np.float32) / 255.0
    h, w = arr.shape[:2]
    s = w / 2000.0
    lum = arr.max(axis=2)
    mask = np.clip((lum - 0.64) / 0.36, 0.0, 1.0) ** 1.45
    hi = arr * mask[..., None]
    b1 = gaussian_filter(hi, sigma=(7.5 * s, 7.5 * s, 0))
    b2 = gaussian_filter(hi, sigma=(28.0 * s, 28.0 * s, 0))
    out = 1.0 - (1.0 - arr) * (1.0 - 0.42 * b1) * (1.0 - 0.32 * b2)
    lum2 = out.mean(axis=2, keepdims=True)
    out = out + (1.0 - lum2) * np.array([-0.012, 0.005, 0.024], np.float32) * 0.85
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    nx = (xx / max(w - 1, 1) - 0.5) * 2.0
    ny = (yy / max(h - 1, 1) - 0.5) * 2.0
    top_fade = 1.0 - 0.24 * np.clip(1.0 - yy / (0.30 * h), 0.0, 1.0) ** 1.6
    r2 = np.clip((nx * nx + ny * ny) * 0.50, 0.0, 1.0)
    vig = 1.0 - 0.36 * (r2 ** 1.35)
    out = out * (top_fade * vig)[..., None]
    return Image.fromarray((np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), "RGB")


def make_reflection(crop: np.ndarray, anchor_x: int, anchor_y: int) -> tuple[np.ndarray, int]:
    """以滑块接触线为镜面生成倒影图层：锚点位于图层顶部。"""
    ch, cw = crop.shape[:2]
    rh = max(8, int(round((ch - anchor_y) * 0.90 + anchor_y * 0.56)))
    rh = min(rh, ch)
    refl = np.zeros((rh, cw, 4), np.float32)
    for dy in range(rh):
        sy = anchor_y - 1 - dy
        if 0 <= sy < ch:
            refl[dy] = crop[sy]
    fade = np.exp(-np.arange(rh, dtype=np.float32) / max(rh * 0.30, 1.0)) * 0.58
    refl[..., 3] *= fade[:, None]
    sa = max(1.1, rh * 0.011)
    prem = refl[..., :3] * refl[..., 3:4]
    for c in range(3):
        prem[..., c] = gaussian_filter(prem[..., c], sigma=sa)
    alpha = gaussian_filter(refl[..., 3], sigma=sa)
    rgb = prem / np.maximum(alpha[..., None], 1e-4)
    out = np.concatenate([np.clip(rgb, 0.0, 1.0), np.clip(alpha, 0.0, 1.0)[..., None]], axis=2)
    return (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), rh


def make_backdrop_from_poster() -> None:
    """由新版高精度 poster.jpg 生成极地暗夜蓝金模糊氛围背景。"""
    poster = BDIR / "poster.jpg"
    if not poster.exists():
        return
    UIDIR.mkdir(parents=True, exist_ok=True)
    im = Image.open(poster).convert("RGB").resize((1920, 1080), Image.LANCZOS)
    from PIL import ImageFilter
    im = im.filter(ImageFilter.GaussianBlur(radius=34))
    arr = np.asarray(im).astype(np.float32) / 255.0
    # 压暗并注入极地深蓝底色，突出前景液态玻璃层次与琥珀高光
    base = np.array([0.016, 0.056, 0.098], np.float32)
    arr = arr * 0.52 + base * 0.48
    out = Image.fromarray((np.clip(arr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8), "RGB")
    out.save(UIDIR / "backdrop.jpg", quality=92, optimize=True)
    print("[assets] backdrop updated ->", UIDIR / "backdrop.jpg")


def main() -> None:
    if not (BDIR / "viewport_meta_raw.json").exists():
        print("[assets] viewport_meta_raw.json not found (already processed), skipping to avoid double Bloom.")
        return
    raw_img = Image.open(BDIR / "viewport_plate_raw.jpg") if (BDIR / "viewport_plate_raw.jpg").exists() \
        else Image.open(BDIR / "viewport_plate.jpg")
    plate = postprocess_plate(raw_img)
    plate.save(BDIR / "viewport_plate.jpg", quality=93, optimize=True)
    print("[assets] plate", plate.size)

    meta_raw = json.loads((BDIR / "viewport_meta_raw.json").read_text(encoding="utf-8"))
    W, H = int(meta_raw["width"]), int(meta_raw["height"])
    seq_dir = BDIR / "_seq_tmp"
    sprites_raw = meta_raw.get("sprites_raw", [])

    # 1) 处理多视角精灵序列（统一锚点居中到同一 cell 尺寸，打包为横向图集）
    atlas_info = None
    if sprites_raw and seq_dir.exists():
        # 先测算所有帧相对于锚点的最大包围范围，保证双帧淡融像素级对齐
        min_dx, max_dx, min_dy, max_dy = 0, 0, 0, 0
        loaded = []
        for s in sprites_raw:
            p = seq_dir / s["file"]
            if not p.exists():
                continue
            im = Image.open(p).convert("RGBA")
            arr = np.asarray(im)
            ys, xs = np.where(arr[..., 3] > 6)
            if len(xs) == 0:
                continue
            ax = float(s["anchor_norm"][0]) * W
            ay = float(s["anchor_norm"][1]) * H
            min_dx = min(min_dx, int(xs.min() - ax))
            max_dx = max(max_dx, int(xs.max() - ax))
            min_dy = min(min_dy, int(ys.min() - ay))
            max_dy = max(max_dy, int(ys.max() - ay))
            loaded.append((s, arr, ax, ay))

        pad = int(round(0.010 * W))
        cell_ax = -min_dx + pad
        cell_ay = -min_dy + pad
        cell_w = max_dx - min_dx + 1 + 2 * pad
        cell_h = max_dy - min_dy + 1 + 2 * pad
        # 缩小到合理高清尺寸以兼顾打包体积与 60fps 流畅渲染（单帧约 400px 宽）
        scale = min(1.0, 420.0 / max(cell_w, 1))
        out_cw = max(64, int(round(cell_w * scale)))
        out_ch = max(64, int(round(cell_h * scale)))
        out_ax = int(round(cell_ax * scale))
        out_ay = int(round(cell_ay * scale))
        n_sp = len(loaded)

        sp_atlas = Image.new("RGBA", (out_cw * n_sp, out_ch), (0, 0, 0, 0))
        rf_h_target = max(16, int(round(out_ch * 0.56)))
        rf_atlas = Image.new("RGBA", (out_cw * n_sp, rf_h_target), (0, 0, 0, 0))

        frames_out = []
        for idx, (s, arr, ax, ay) in enumerate(loaded):
            canvas = np.zeros((cell_h, cell_w, 4), dtype=np.uint8)
            x_off = int(round(cell_ax - ax))
            y_off = int(round(cell_ay - ay))
            # 拷贝重叠区域
            sx0, sy0 = max(0, -x_off), max(0, -y_off)
            dx0, dy0 = max(0, x_off), max(0, y_off)
            cw_c = min(W - sx0, cell_w - dx0)
            ch_c = min(H - sy0, cell_h - dy0)
            canvas[dy0:dy0 + ch_c, dx0:dx0 + cw_c] = arr[sy0:sy0 + ch_c, sx0:sx0 + cw_c]
            cell_im = Image.fromarray(canvas, "RGBA").resize((out_cw, out_ch), Image.LANCZOS)
            sp_atlas.paste(cell_im, (idx * out_cw, 0))

            # 倒影
            c_f = np.asarray(cell_im).astype(np.float32) / 255.0
            refl_u8, rh = make_reflection(c_f, out_ax, out_ay)
            rim = Image.fromarray(refl_u8, "RGBA")
            if rh > rf_h_target:
                rim = rim.crop((0, 0, out_cw, rf_h_target))
            rf_atlas.paste(rim, (idx * out_cw, 0))

            # 记录挂钩与光点相对当前锚点的像素偏移（缩放后基于原视口比例）
            frames_out.append({
                "k": idx,
                "t": s["t"],
                "anchor_norm": s["anchor_norm"],
                "hook_norm": s["hook_norm"],
                "front_led": s["front_led"],
                "top_slot": s["top_slot"],
                "port_core": s["port_core"],
            })

            if idx == n_sp // 2:
                # 同步保存单帧兼容文件
                cell_im.save(BDIR / "viewport_slider.png", optimize=True)
                rim.save(BDIR / "viewport_reflection.png", optimize=True)
                compat_sprite = {
                    "file": "viewport_slider.png", "size_px": [int(out_cw), int(out_ch)],
                    "anchor_px": [int(out_ax), int(out_ay)],
                    "scale_from_plate": round(scale, 6),
                }
                compat_refl = {
                    "file": "viewport_reflection.png", "size_px": [int(out_cw), int(min(rh, rf_h_target))],
                    "anchor_px": [int(out_ax), 0],
                }

        sp_atlas.save(BDIR / "viewport_sprites.png", optimize=True)
        rf_atlas.save(BDIR / "viewport_reflections.png", optimize=True)
        atlas_info = {
            "count": n_sp,
            "file": "viewport_sprites.png",
            "reflection_file": "viewport_reflections.png",
            "cell_size": [int(out_cw), int(out_ch)],
            "refl_height": int(rf_h_target),
            "anchor_px": [int(out_ax), int(out_ay)],
            "scale_from_plate": round(scale, 6),
            "frames": frames_out,
        }
        print(f"[assets] sprite atlas {sp_atlas.size} ({n_sp} frames), refl {rf_atlas.size}")
    else:
        raw = Image.open(BDIR / "viewport_slider_raw.png").convert("RGBA")
        arr = np.asarray(raw)
        ys, xs = np.where(arr[..., 3] > 6)
        pad = int(round(0.013 * W))
        left, right = max(0, int(xs.min()) - pad), min(W, int(xs.max()) + 1 + pad)
        top, bottom = max(0, int(ys.min()) - pad), min(H, int(ys.max()) + 1 + pad)
        crop_img = raw.crop((left, top, right, bottom))
        crop_img.save(BDIR / "viewport_slider.png", optimize=True)
        cw, ch = crop_img.size
        ax = int(round(float(meta_raw["ref_anchor"][0]) * W - left))
        ay = int(round(float(meta_raw["ref_anchor"][1]) * H - top))
        refl_u8, rh = make_reflection(np.asarray(crop_img).astype(np.float32) / 255.0, ax, ay)
        Image.fromarray(refl_u8, "RGBA").save(BDIR / "viewport_reflection.png", optimize=True)
        compat_sprite = {"file": "viewport_slider.png", "size_px": [cw, ch], "anchor_px": [ax, ay], "scale_from_plate": 1.0}
        compat_refl = {"file": "viewport_reflection.png", "size_px": [cw, rh], "anchor_px": [ax, 0]}

    meta = {k: v for k, v in meta_raw.items() if k != "sprites_raw"}
    meta["plate"] = "viewport_plate.jpg"
    meta["sprite"] = compat_sprite
    meta["reflection"] = compat_refl
    if atlas_info is not None:
        meta["atlas"] = atlas_info
    (BDIR / "viewport_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[assets] meta ->", BDIR / "viewport_meta.json")

    for raw_name in ("viewport_slider_raw.png", "viewport_meta_raw.json", "viewport_plate_raw.jpg"):
        p = BDIR / raw_name
        if p.exists():
            p.unlink()
    if seq_dir.exists():
        shutil.rmtree(seq_dir, ignore_errors=True)
    make_backdrop_from_poster()


if __name__ == "__main__":
    main()
