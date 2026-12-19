# -*- coding: utf-8 -*-
"""Blender 5.x 场景脚本：金属滑块在冰面滑动的 3D 影片（Cycles GPU / OptiX）。

用法示例：
  blender -b --factory-startup -P src/blender_scene.py -- --mode preview --frame 70 --out 07_临时文件/bl_preview.png
  blender -b --factory-startup -P src/blender_scene.py -- --mode anim --frames-dir 07_临时文件/bl_frames --samples 64
  blender -b --factory-startup -P src/blender_scene.py -- --mode save --blend assets/blender/frictionlab_ice_slide.blend

运动学来自 `prepare_blender_motion.py` 输出的 `outputs/blender/motion_020.json`（由样例 020 的
力/加速度/角速度重建的名义位移与微动），仅用于直观展示牵引过程，不替代真实位移计量。
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from math import radians, sin, cos, pi
from pathlib import Path

import bpy
from mathutils import Vector

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
DEFAULT_MOTION = ROOT / "outputs" / "blender" / "motion_020.json"
ASSETS = ROOT / "assets" / "blender"
PBR = ROOT / "assets" / "pbr"
ICEDIR = PBR / "ice"
METALDIR = PBR / "metal"
HDRI_PATH = ROOT / "assets" / "hdri" / "studio_kontrast_04_4k.hdr"


# ----------------------------------------------------------------------------- 参数
def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    opt = {"mode": "preview", "frame": 70, "out": "", "frames_dir": "", "samples": 64,
           "res": "1280x720", "blend": "", "motion": str(DEFAULT_MOTION), "out_dir": ""}
    i = 0
    while i < len(argv):
        k = argv[i].lstrip("-").replace("-", "_")
        if k in opt and i + 1 < len(argv):
            opt[k] = argv[i + 1]
            i += 2
        else:
            i += 1
    return opt


OPT = parse_args()
MOTION_PATH = Path(OPT["motion"])
MOTION = json.loads(MOTION_PATH.read_text(encoding="utf-8"))
N_FRAMES = int(MOTION.get("n_frames", 150))
FPS = int(MOTION.get("fps", 30))
PROG = MOTION["progress"]
LIFT = MOTION["lift"]
LATERAL = MOTION["lateral"]
FORCE = MOTION["force_norm01"]
VEL = MOTION["velocity"]
RES_X, RES_Y = [int(v) for v in OPT["res"].split("x")]


# ----------------------------------------------------------------------------- 工具
def pick_output(node, *names):
    for n in names:
        if n in node.outputs:
            return node.outputs[n]
    return node.outputs[0]


def sset(node, name, value):
    if name in node.inputs:
        try:
            node.inputs[name].default_value = value
            return True
        except Exception:
            return False
    return False


def new_principled(name):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    out = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"][0]
    bsdf = [n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"][0]
    return mat, nt, bsdf, out


def load_img(path, noncolor=False):
    img = bpy.data.images.load(str(path), check_existing=True)
    if noncolor:
        img.colorspace_settings.name = "Non-Color"
    return img


def image_node(nt, img, vec=None, box=True, blend=0.25):
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    if box:
        tex.projection = "BOX"
        tex.projection_blend = blend
    if vec is not None:
        nt.links.new(vec, tex.inputs["Vector"])
    return tex


def obj_mapping(nt, scale):
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = scale
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    return mp.outputs["Vector"]


def hsv_shift(nt, color_out, hue=0.5, sat=1.0, val=1.0):
    n = nt.nodes.new("ShaderNodeHueSaturation")
    n.inputs["Hue"].default_value = hue
    n.inputs["Saturation"].default_value = sat
    n.inputs["Value"].default_value = val
    nt.links.new(color_out, n.inputs["Color"])
    return n.outputs["Color"]


def mix_color(nt, a, b, fac=0.5, blend="MIX"):
    n = nt.nodes.new("ShaderNodeMixRGB")
    n.blend_type = blend
    n.inputs["Fac"].default_value = fac
    if isinstance(a, tuple):
        n.inputs["Color1"].default_value = a
    else:
        nt.links.new(a, n.inputs["Color1"])
    if isinstance(b, tuple):
        n.inputs["Color2"].default_value = b
    else:
        nt.links.new(b, n.inputs["Color2"])
    return n.outputs["Color"]


def math_op(nt, op, a, b=None, clamp=False):
    n = nt.nodes.new("ShaderNodeMath")
    n.operation = op
    n.use_clamp = clamp
    if isinstance(a, (int, float)):
        n.inputs[0].default_value = a
    else:
        nt.links.new(a, n.inputs[0])
    if b is not None:
        if isinstance(b, (int, float)):
            n.inputs[1].default_value = b
        else:
            nt.links.new(b, n.inputs[1])
    return n.outputs[0]


def make_metal_pbr(name, prefix, value=1.0, sat=0.7, hue=0.5, rough_mul=1.0, rough_add=0.02,
                   metallic=1.0, normal_strength=0.45, tile=1.15, coat=0.0, color_mix=None, fallback=(0.6, 0.65, 0.72)):
    """基于 ambientCG Metal011（CC0）的拉丝金属材质。"""
    color_f = METALDIR / f"{prefix}_Color.jpg"
    rough_f = METALDIR / f"{prefix}_Roughness.jpg"
    normal_f = METALDIR / f"{prefix}_NormalGL.jpg"
    if not (color_f.exists() and rough_f.exists() and normal_f.exists()):
        return make_brushed_metal(name, fallback, 0.12, 0.28, aniso=0.55)
    mat, nt, bsdf, out = new_principled(name)
    vec = obj_mapping(nt, (tile, tile, tile))
    ct = image_node(nt, load_img(color_f), vec)
    c = hsv_shift(nt, ct.outputs["Color"], hue=hue, sat=sat, val=value)
    if color_mix is not None:
        c = mix_color(nt, c, (color_mix[0][0], color_mix[0][1], color_mix[0][2], 1.0), fac=color_mix[1])
    nt.links.new(c, bsdf.inputs["Base Color"])
    rt = image_node(nt, load_img(rough_f, True), vec)
    r = math_op(nt, "MULTIPLY", rt.outputs["Color"], rough_mul)
    r = math_op(nt, "ADD", r, rough_add, clamp=True)
    nt.links.new(r, bsdf.inputs["Roughness"])
    ntex = image_node(nt, load_img(normal_f, True), vec)
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = normal_strength
    nt.links.new(ntex.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], bsdf.inputs["Normal"])
    sset(bsdf, "Metallic", metallic)
    if coat > 0:
        sset(bsdf, "Coat Weight", coat)
        sset(bsdf, "Coat Roughness", 0.03)
    return mat


def make_brushed_metal(name, color, r_lo, r_hi, aniso=0.55, bump=0.03, stretch=(1.0, 26.0, 3.0)):
    mat, nt, bsdf, out = new_principled(name)
    sset(bsdf, "Base Color", (*color, 1.0))
    sset(bsdf, "Metallic", 1.0)
    sset(bsdf, "Roughness", (r_lo + r_hi) * 0.5)
    sset(bsdf, "Anisotropic", aniso)
    sset(bsdf, "Anisotropic Rotation", 0.25)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = stretch
    nt.links.new(tc.outputs["Object"], mp.inputs["Vector"])
    nz = nt.nodes.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 3.0
    nz.inputs["Detail"].default_value = 7.0
    nz.inputs["Roughness"].default_value = 0.62
    nt.links.new(mp.outputs["Vector"], nz.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    e = ramp.color_ramp.elements
    e[0].position = 0.28
    e[0].color = (r_lo, r_lo, r_lo, 1.0)
    e[1].position = 0.74
    e[1].color = (r_hi, r_hi, r_hi, 1.0)
    nt.links.new(pick_output(nz, "Fac", "Factor"), ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bsdf.inputs["Roughness"])
    if bump > 0:
        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump
        bp.inputs["Distance"].default_value = 0.004
        nt.links.new(pick_output(nz, "Fac", "Factor"), bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_simple(name, color, rough=0.5, metallic=0.0, coat=0.0):
    mat, nt, bsdf, out = new_principled(name)
    sset(bsdf, "Base Color", (*color, 1.0))
    sset(bsdf, "Roughness", rough)
    sset(bsdf, "Metallic", metallic)
    if coat > 0:
        sset(bsdf, "Coat Weight", coat)
        sset(bsdf, "Coat Roughness", 0.04)
    return mat


def make_emission(name, color, strength):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    out = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"][0]
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (*color, 1.0)
    em.inputs["Strength"].default_value = strength
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return mat


def make_ice(name="Ice"):
    """冰面：ambientCG Ice003（CC0）裂纹/粗糙度/法线贴图 + SSS/透射/清漆，叠加霜粒细微凹凸。"""
    color_f = ICEDIR / "Ice003_Color.jpg"
    rough_f = ICEDIR / "Ice003_Roughness.jpg"
    normal_f = ICEDIR / "Ice003_NormalGL.jpg"
    disp_f = ICEDIR / "Ice003_Displacement.jpg"
    mat, nt, bsdf, out = new_principled(name)
    sset(bsdf, "Metallic", 0.0)
    sset(bsdf, "IOR", 1.31)
    sset(bsdf, "Roughness", 0.08)
    sset(bsdf, "Transmission Weight", 0.30)
    sset(bsdf, "Subsurface Weight", 0.50)
    sset(bsdf, "Subsurface Radius", (0.36, 0.66, 1.0))
    sset(bsdf, "Subsurface Scale", 0.28)
    sset(bsdf, "Coat Weight", 0.80)
    sset(bsdf, "Coat Roughness", 0.02)

    vec = obj_mapping(nt, (0.24, 0.40, 0.40))
    if color_f.exists() and rough_f.exists() and normal_f.exists():
        ct = image_node(nt, load_img(color_f), vec)
        bc = nt.nodes.new("ShaderNodeBrightContrast")
        bc.inputs["Bright"].default_value = -0.04
        bc.inputs["Contrast"].default_value = 0.42
        nt.links.new(ct.outputs["Color"], bc.inputs["Color"])
        c = hsv_shift(nt, bc.outputs["Color"], hue=0.535, sat=1.0, val=0.92)
        c = mix_color(nt, c, (0.08, 0.34, 0.66, 1.0), fac=0.55)
        nt.links.new(c, bsdf.inputs["Base Color"])
        rt = image_node(nt, load_img(rough_f, True), vec)
        r = math_op(nt, "MULTIPLY", rt.outputs["Color"], 0.70)
        r = math_op(nt, "ADD", r, 0.012, clamp=True)
        nt.links.new(r, bsdf.inputs["Roughness"])
        ntex = image_node(nt, load_img(normal_f, True), vec)
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = 0.75
        nt.links.new(ntex.outputs["Color"], nm.inputs["Color"])
        prev_normal = nm.outputs["Normal"]
        if disp_f.exists():
            dt = image_node(nt, load_img(disp_f, True), vec)
            bp = nt.nodes.new("ShaderNodeBump")
            bp.inputs["Strength"].default_value = 0.20
            bp.inputs["Distance"].default_value = 0.03
            nt.links.new(dt.outputs["Color"], bp.inputs["Height"])
            nt.links.new(prev_normal, bp.inputs["Normal"])
            prev_normal = bp.outputs["Normal"]
        # 霜粒细噪声凹凸
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 24.0
        nz.inputs["Detail"].default_value = 4.0
        nz.inputs["Roughness"].default_value = 0.6
        nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
        bp2 = nt.nodes.new("ShaderNodeBump")
        bp2.inputs["Strength"].default_value = 0.06
        bp2.inputs["Distance"].default_value = 0.008
        nt.links.new(pick_output(nz, "Fac", "Factor"), bp2.inputs["Height"])
        nt.links.new(prev_normal, bp2.inputs["Normal"])
        nt.links.new(bp2.outputs["Normal"], bsdf.inputs["Normal"])
    else:
        sset(bsdf, "Base Color", (0.58, 0.84, 0.97, 1.0))
    return mat


def make_backdrop():
    mat = bpy.data.materials.new("Backdrop")
    mat.use_nodes = True
    nt = mat.node_tree
    for n in list(nt.nodes):
        if n.type != "OUTPUT_MATERIAL":
            nt.nodes.remove(n)
    out = [n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"][0]
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs[0])
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    e = ramp.color_ramp.elements
    e[0].position = 0.0
    e[0].color = (0.004, 0.011, 0.021, 1.0)
    e[1].position = 1.0
    e[1].color = (0.026, 0.105, 0.165, 1.0)
    mid = ramp.color_ramp.elements.new(0.55)
    mid.color = (0.010, 0.042, 0.074, 1.0)
    nt.links.new(sep.outputs["Y"], ramp.inputs["Fac"])
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.25
    nt.links.new(ramp.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return mat


def look_at(obj, target):
    d = Vector(target) - obj.location
    obj.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def add_box(name, size, loc=(0, 0, 0), rot=(0, 0, 0), bevel=0.0, seg=3, mat=None, smooth=True):
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc, rotation=rot)
    ob = bpy.context.object
    ob.name = name
    ob.scale = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    if bevel > 0:
        bv = ob.modifiers.new("Bevel", "BEVEL")
        bv.width = min(bevel, min(size) * 0.45)
        bv.segments = seg
        bv.limit_method = "ANGLE"
        bv.angle_limit = radians(40)
        try:
            bv.harden_normals = True
        except Exception:
            pass
    if smooth:
        for p in ob.data.polygons:
            p.use_smooth = True
        try:
            wn = ob.modifiers.new("WeightedNormal", "WEIGHTED_NORMAL")
            wn.keep_sharp = True
            wn.weight = 60
        except Exception:
            pass
    if mat is not None:
        ob.data.materials.append(mat)
    return ob


def add_cylinder(name, radius, depth, loc, rot=(0, 0, 0), verts=48, bevel=0.0, mat=None, smooth=True):
    bpy.ops.mesh.primitive_cylinder_add(vertices=verts, radius=radius, depth=depth, location=loc, rotation=rot)
    ob = bpy.context.object
    ob.name = name
    if bevel > 0:
        bv = ob.modifiers.new("Bevel", "BEVEL")
        bv.width = bevel
        bv.segments = 2
        bv.limit_method = "ANGLE"
        bv.angle_limit = radians(50)
    if smooth:
        for p in ob.data.polygons:
            p.use_smooth = True
        try:
            wn = ob.modifiers.new("WeightedNormal", "WEIGHTED_NORMAL")
            wn.keep_sharp = True
        except Exception:
            pass
    if mat is not None:
        ob.data.materials.append(mat)
    return ob


def add_torus(name, major, minor, loc, mat):
    bpy.ops.mesh.primitive_torus_add(major_radius=major, minor_radius=minor, major_segments=48, minor_segments=16,
                                     location=loc)
    ob = bpy.context.object
    ob.name = name
    for p in ob.data.polygons:
        p.use_smooth = True
    if mat is not None:
        ob.data.materials.append(mat)
    return ob


def add_chip(name, loc, scale, mat, seed):
    rnd = random.Random(seed)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=1.0, location=loc)
    ob = bpy.context.object
    ob.name = name
    ob.scale = scale
    ob.rotation_euler = (rnd.uniform(0, 3.1), rnd.uniform(0, 3.1), rnd.uniform(0, 3.1))
    for p in ob.data.polygons:
        p.use_smooth = True
    ob.data.materials.append(mat)
    return ob


# ----------------------------------------------------------------------------- 场景
def build_scene():
    random.seed(11)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.render.resolution_x = RES_X
    scene.render.resolution_y = RES_Y
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.frame_start = 1
    scene.frame_end = N_FRAMES
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.film_transparent = False
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.35

    # GPU
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "OPTIX"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type != "CPU"
        scene.cycles.device = "GPU"
    except Exception as exc:
        print("[warn] GPU setup failed:", exc)
        scene.cycles.device = "CPU"
    scene.cycles.samples = int(OPT["samples"])
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.02
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.cycles.max_bounces = 8
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 4
    scene.cycles.transmission_bounces = 8
    scene.cycles.transparent_max_bounces = 8
    scene.cycles.caustics_reflective = False
    scene.cycles.caustics_refractive = False

    # 色彩管理
    try:
        scene.view_settings.view_transform = "AgX"
    except Exception:
        pass
    for look in ("AgX - Medium High Contrast", "AgX - High Contrast", "AgX - Punchy"):
        try:
            scene.view_settings.look = look
            break
        except Exception:
            continue
    scene.view_settings.exposure = -0.28

    # 世界：Poly Haven studio_kontrast_04 HDRI（CC0）提供工作室反射与环境光，深海军蓝作底
    world = bpy.data.worlds.new("ArcticWorld")
    world.use_nodes = True
    wnt = world.node_tree
    bg = wnt.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.004, 0.012, 0.024, 1.0)
    bg.inputs["Strength"].default_value = 0.25
    if HDRI_PATH.exists():
        wnt.nodes.remove(bg)
        wbg = wnt.nodes.new("ShaderNodeBackground")
        wbg.inputs["Strength"].default_value = 0.21
        env = wnt.nodes.new("ShaderNodeTexEnvironment")
        env.image = load_img(HDRI_PATH)
        wtc = wnt.nodes.new("ShaderNodeTexCoord")
        wmp = wnt.nodes.new("ShaderNodeMapping")
        wmp.inputs["Rotation"].default_value[2] = radians(115)
        wnt.links.new(wtc.outputs["Generated"], wmp.inputs["Vector"])
        wnt.links.new(wmp.outputs["Vector"], env.inputs["Vector"])
        wnt.links.new(env.outputs["Color"], wbg.inputs["Color"])
        wout = [n for n in wnt.nodes if n.type == "OUTPUT_WORLD"][0]
        wnt.links.new(wbg.outputs[0], wout.inputs["Surface"])
    scene.world = world

    # 材质（ambientCG Metal011 / Ice003 PBR 贴图，CC0）
    m_steel = make_metal_pbr("BrushedSteel", "Metal011", value=0.98, sat=0.30, hue=0.555, rough_mul=0.62,
                             rough_add=0.015, normal_strength=0.34, tile=2.2)
    m_gun = make_metal_pbr("Gunmetal", "Metal011", value=0.30, sat=0.50, hue=0.575, rough_mul=0.85,
                           rough_add=0.05, normal_strength=0.40, tile=2.4, color_mix=((0.018, 0.026, 0.038), 0.38))
    m_copper = make_brushed_metal("Copper", (0.86, 0.44, 0.16), 0.12, 0.28, aniso=0.45, stretch=(6.0, 1.0, 3.0))
    m_base = make_metal_pbr("BasePlate", "Metal011", value=0.42, sat=0.55, hue=0.56, rough_mul=1.25,
                            rough_add=0.08, normal_strength=0.45, tile=0.72, color_mix=((0.012, 0.026, 0.048), 0.70))
    m_dark = make_simple("DarkRubber", (0.015, 0.020, 0.030), rough=0.55)
    m_ice = make_ice("Ice")
    m_floor = make_simple("Floor", (0.006, 0.014, 0.026), rough=0.22, metallic=0.45, coat=0.3)
    m_back = make_backdrop()
    m_glow = make_emission("GlowCyan", (0.03, 0.62, 1.0), 4.5)
    m_line = make_emission("GlowLine", (0.04, 0.55, 0.92), 2.0)
    m_tick = make_emission("GlowTick", (0.10, 0.62, 0.95), 1.35)
    m_dust = make_emission("IceDust", (0.45, 0.78, 1.0), 1.5)

    # 背景幕与地面
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0, 7.6, 3.0), rotation=(radians(90), 0, 0))
    back = bpy.context.object
    back.name = "Backdrop"
    back.scale = (46, 20, 1)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    back.data.materials.append(m_back)

    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0, 0, -0.185))
    floor = bpy.context.object
    floor.name = "Floor"
    floor.scale = (70, 70, 1)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    floor.data.materials.append(m_floor)

    # 基座与冰面
    add_box("BasePlate", (9.6, 3.25, 0.18), (0, 0, -0.09), bevel=0.035, seg=4, mat=m_base)
    add_box("IceSlab", (8.3, 2.2, 0.46), (0, 0, 0.23), bevel=0.075, seg=5, mat=m_ice)

    # 冰面标线与刻度（仪器风格）
    for sx in (-2.86, 2.86):
        add_box(f"EdgeLine{sx}", (0.035, 1.42, 0.006), (sx, 0, 0.463), mat=m_glow, smooth=False)
    for i in range(13):
        x = -2.6 + 0.4333 * i
        ln = 0.28 if i % 2 == 0 else 0.16
        add_box(f"Tick{i}", (0.018, ln, 0.005), (x, -0.88, 0.462), mat=m_tick, smooth=False)
    for sy in (-0.34, 0.34):
        add_box(f"TrackLine{sy}", (5.66, 0.012, 0.004), (0, sy, 0.4615), mat=m_line, smooth=False)

    # 冰屑
    for i in range(16):
        side = 1 if i % 2 == 0 else -1
        x = random.uniform(-3.8, 3.8)
        y = side * random.uniform(0.78, 1.02)
        s = random.uniform(0.6, 1.5)
        add_chip(f"Chip{i}", (x, y, 0.462 + 0.008 * s), (0.055 * s, 0.038 * s, 0.016 * s), m_ice, seed=100 + i)
    for i in range(5):
        add_chip(f"ChipEdge{i}", (random.uniform(-3.5, 3.5), random.uniform(-0.62, -0.48), 0.462),
                 (0.03, 0.022, 0.010), m_ice, seed=300 + i)

    # ------------------------------ 滑块 ------------------------------
    rig = bpy.data.objects.new("SliderRig", None)
    scene.collection.objects.link(rig)
    rig.empty_display_size = 0.2

    def attach(ob):
        ob.parent = rig
        return ob

    attach(add_box("SliderSkidL", (0.64, 0.045, 0.02), (0, 0.155, 0.010), bevel=0.006, mat=m_dark))
    attach(add_box("SliderSkidR", (0.64, 0.045, 0.02), (0, -0.155, 0.010), bevel=0.006, mat=m_dark))
    attach(add_box("SliderBody", (0.68, 0.46, 0.24), (0, 0, 0.140), bevel=0.040, seg=4, mat=m_steel))
    attach(add_box("SliderCap", (0.60, 0.39, 0.07), (0, 0, 0.295), bevel=0.022, seg=4, mat=m_gun))
    # 顶盖铜嵌条与发光指示条
    attach(add_box("CopperInlay", (0.036, 0.30, 0.012), (0.195, 0, 0.333), bevel=0.004, mat=m_copper))
    attach(add_box("GlowSlot", (0.016, 0.27, 0.010), (-0.245, 0, 0.332), mat=m_glow, smooth=False))
    # 传感器端口
    attach(add_cylinder("PortOuter", 0.088, 0.034, (0.03, 0, 0.347), bevel=0.006, mat=m_steel))
    attach(add_torus("PortRing", 0.098, 0.008, (0.03, 0, 0.335), m_copper))
    attach(add_cylinder("PortInner", 0.055, 0.014, (0.03, 0, 0.370), bevel=0.003, mat=m_gun))
    attach(add_cylinder("PortCore", 0.020, 0.010, (0.03, 0, 0.381), bevel=0.002, mat=m_glow, smooth=False))
    # 六角螺栓
    for ix, sx in enumerate((-0.238, 0.175)):
        for iy, sy in enumerate((-0.142, 0.142)):
            if sx > 0 and sy > 0:
                continue
            attach(add_cylinder(f"Bolt{ix}{iy}", 0.025, 0.018, (sx, sy, 0.337), verts=6, bevel=0.003,
                                mat=m_gun, smooth=False))
    # 侧面装饰槽与 LED 灯带
    for sy in (-0.2315, 0.2315):
        attach(add_box(f"SideGroove{sy}", (0.52, 0.010, 0.022), (0, sy, 0.175), mat=m_dark, smooth=False))
    attach(add_box("FrontLed", (0.36, 0.008, 0.016), (0.0, -0.233, 0.085), mat=m_glow, smooth=False))

    # ------------------------------ 悬浮冰尘 ------------------------------
    dust_objs = []
    for i in range(34):
        r = random.uniform(0.006, 0.020)
        loc = (random.uniform(-4.6, 4.6), random.uniform(-3.2, 1.8), random.uniform(0.75, 2.7))
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=r, location=loc)
        ob = bpy.context.object
        ob.name = f"Dust{i}"
        for p in ob.data.polygons:
            p.use_smooth = True
        ob.data.materials.append(m_dust)
        dust_objs.append(ob)

    # ------------------------------ 灯光 ------------------------------
    def area(name, loc, size, size_y, energy, color, target=(0, 0, 0.55)):
        bpy.ops.object.light_add(type="AREA", location=loc)
        ob = bpy.context.object
        ob.name = name
        ob.data.shape = "RECTANGLE"
        ob.data.size = size
        ob.data.size_y = size_y
        ob.data.energy = energy
        ob.data.color = color
        look_at(ob, target)
        return ob

    area("KeySoftbox", (-3.4, -4.3, 4.6), 3.6, 2.4, 480, (0.78, 0.90, 1.0))
    area("RimWarm", (4.8, 3.2, 1.95), 3.2, 1.0, 1900, (1.0, 0.40, 0.10), target=(0.4, 0, 0.65))
    area("RimCool", (-4.4, 2.8, 3.1), 3.6, 1.1, 2100, (0.08, 0.52, 1.0), target=(-0.3, 0, 0.6))
    area("TopStrip", (0.2, -0.25, 5.3), 5.6, 0.4, 420, (0.86, 0.95, 1.0))
    area("WarmKick", (2.7, -2.0, 1.25), 1.1, 0.7, 520, (1.0, 0.50, 0.18), target=(0.2, 0, 0.62))

    # 背景虚化光斑（景深散景，位于冰面地平线附近，增加空间层次）
    m_bok_cyan = make_emission("BokehCyan", (0.12, 0.66, 1.0), 7.0)
    m_bok_warm = make_emission("BokehWarm", (1.0, 0.50, 0.20), 6.0)
    m_bok_white = make_emission("BokehWhite", (0.72, 0.90, 1.0), 5.0)
    bokeh_specs = [
        (-5.4, 4.8, 0.85, 0.055, m_bok_cyan), (-3.8, 5.4, 0.72, 0.045, m_bok_warm), (-2.6, 4.4, 0.95, 0.04, m_bok_white),
        (2.6, 4.9, 0.92, 0.05, m_bok_cyan), (3.9, 4.3, 0.76, 0.05, m_bok_warm), (5.2, 5.5, 0.86, 0.055, m_bok_white),
        (-1.2, 5.9, 0.80, 0.04, m_bok_white), (1.0, 5.6, 0.70, 0.04, m_bok_cyan), (1.9, 5.0, 0.90, 0.035, m_bok_warm),
        (-4.4, 6.0, 0.66, 0.04, m_bok_cyan), (0.2, 6.2, 0.78, 0.035, m_bok_warm), (6.0, 5.0, 0.75, 0.045, m_bok_cyan),
    ]
    for i, (bx0, by0, bz0, br0, bm0) in enumerate(bokeh_specs):
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=br0, location=(bx0, by0, bz0))
        ob = bpy.context.object
        ob.name = f"Bokeh{i}"
        for p in ob.data.polygons:
            p.use_smooth = True
        ob.data.materials.append(bm0)

    # ------------------------------ 相机 ------------------------------
    cam_data = bpy.data.cameras.new("Camera")
    cam = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam_data.lens = 60
    cam_data.sensor_width = 36
    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = rig
    cam_data.dof.aperture_fstop = 2.9

    # ------------------------------ 动画 ------------------------------
    t0 = time.time()
    for i in range(N_FRAMES):
        f = i + 1
        p = PROG[i]
        lf = LIFT[i]
        lt = LATERAL[i]
        v = VEL[i]
        bx = -2.55 + 5.10 * p
        by = lt * 1.8
        bz = 0.46 + lf * 0.55
        rig.location = (bx, by, bz)
        rig.rotation_euler = (
            radians(lt * 8.0),
            radians(-1.4 * v),
            radians(0.5 * sin(p * 2 * pi)),
        )
        rig.keyframe_insert("location", frame=f)
        rig.keyframe_insert("rotation_euler", frame=f)

        # 相机随动：贴近跟拍 + 轻微推进，形成电影感运动镜头
        tgt = Vector((bx * 0.92 + 0.14, 0.02, 0.60))
        cpos = Vector((bx * 0.68 - 0.95, -3.25 + 0.28 * p, 1.34 + 0.12 * p))
        cam.location = cpos
        look_at(cam, tgt)
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_euler", frame=f)

        # 冰尘缓慢上浮摆动
        if i % 10 == 0 or i == N_FRAMES - 1:
            for j, ob in enumerate(dust_objs):
                ph = j * 1.7
                dx = 0.10 * math.sin(0.5 * p * 2 * pi + ph)
                dz = 0.22 * p + 0.05 * math.sin(1.2 * p * 2 * pi + ph)
                dy = 0.08 * math.sin(0.8 * p * 2 * pi + ph * 0.6)
                base = ob.get("dust_base")
                if base is None:
                    base = (ob.location.x, ob.location.y, ob.location.z)
                    ob["dust_base"] = base
                ob.location = (base[0] + dx, base[1] + dy, base[2] + dz)
                ob.keyframe_insert("location", frame=f)
    print("[anim] keyframes done in", round(time.time() - t0, 2), "s")
    return scene, rig, cam


def render_viewport_assets(scene, rig, cam):
    """渲染桌面 3D 视口用的静态背景板、透明滑块精灵与相机投影元数据。

    输出（默认 assets/blender/）：
      viewport_plate.jpg        固定机位的冰面轨道背景板（无滑块，供 Qt 视口作为底图）
      viewport_slider_raw.png   与背景板同机位的透明背景金属滑块（由 make_viewport_assets.py 裁切/生成倒影）
      viewport_meta_raw.json    轨道采样点的归一化屏幕坐标、缩放、切向角、光点位置
    这样 3D 视口可完全沿用当前 CSV 的运动学，同时具备 Cycles 光线追踪的金属/冰面光影。
    """
    from bpy_extras.object_utils import world_to_camera_view

    W, H = RES_X, RES_Y
    out_dir = Path(OPT["out_dir"]) if OPT["out_dir"] else ASSETS
    out_dir.mkdir(parents=True, exist_ok=True)

    # 清除动画（滑块 / 相机 / 冰尘），改为固定机位
    for ob in bpy.data.objects:
        if ob.animation_data:
            ob.animation_data_clear()
    scene.frame_set(1)
    rig.location = (0.0, 0.0, 0.46)
    rig.rotation_euler = (0.0, 0.0, 0.0)

    # 固定电影机位：近景 3/4 视角俯看冰面轨道，滑块约占画面宽度 20%
    cam_data = cam.data
    cam_data.lens = 52.0
    cam_data.sensor_width = 36.0
    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = rig
    cam_data.dof.aperture_fstop = 2.8
    cam.location = Vector((0.05, -4.90, 1.46))
    look_at(cam, (0.02, 0.06, 0.49))
    bpy.context.view_layer.update()

    # 追加一层背景虚化光斑（远近、大小、冷暖错落），增强景深与空间氛围
    rng = random.Random(2026)
    bokeh_mats = [m for m in bpy.data.materials if m.name.startswith("Bokeh")]
    if bokeh_mats:
        for i in range(22):
            r = rng.uniform(0.022, 0.070)
            loc = (rng.uniform(-3.4, 3.4), rng.uniform(2.8, 6.6), rng.uniform(0.30, 1.55))
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=r, location=loc)
            ob = bpy.context.object
            ob.name = f"ViewportBokeh{i}"
            for p_ in ob.data.polygons:
                p_.use_smooth = True
            ob.data.materials.append(rng.choice(bokeh_mats))

    scene.render.resolution_x = W
    scene.render.resolution_y = H
    scene.render.resolution_percentage = 100
    scene.render.use_motion_blur = False
    scene.cycles.samples = int(OPT["samples"])
    scene.cycles.use_denoising = True
    scene.use_nodes = False  # 辉光由 make_viewport_assets.py 后期叠加，避免依赖 Blender 6 变更的合成器 API

    # ---------- 1) 背景板：隐藏滑块，仅保留冰面、轨道、光斑与景深 ----------
    slider_objs = [ob for ob in rig.children_recursive]
    for ob in slider_objs:
        ob.hide_render = True
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.quality = 93
    plate_path = out_dir / "viewport_plate_raw.jpg"
    scene.render.filepath = str(plate_path.resolve())
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print("[viewport] plate", plate_path, "in", round(time.time() - t0, 2), "s")

    # ---------- 2) 投影元数据（与 CSV 运动学对接） ----------
    def px(pt):
        co = world_to_camera_view(scene, cam, Vector(pt))
        return (float(co.x) * W, (1.0 - float(co.y)) * H)

    def norm(pt):
        x, y = px(pt)
        return [x / W, y / H]

    Z = 0.46
    X_SPAN = 1.00  # 视口内滑块行程（世界坐标 ±1.00），适配约 1.6–2.2 的卡片宽高比
    track = []
    for i in range(49):
        t = i / 48.0
        xw = -X_SPAN + 2.0 * X_SPAN * t
        u, v = norm((xw, 0.0, Z))
        xl, _ = px((xw - 0.34, 0.0, Z))
        xr, _ = px((xw + 0.34, 0.0, Z))
        ax, ay = px((xw - 0.25, 0.0, Z))
        bx2, by2 = px((xw + 0.25, 0.0, Z))
        ang = math.degrees(math.atan2(by2 - ay, bx2 - ax))
        track.append({"t": round(t, 4), "u": round(u, 6), "v": round(v, 6),
                      "width_px": round(abs(xr - xl), 3), "angle_deg": round(ang, 4)})
    mid = len(track) // 2
    ref_w = track[mid]["width_px"]
    for s in track:
        s["scale"] = round(s["width_px"] / ref_w, 5)
    cam_pos = cam.matrix_world.translation.copy()
    meta = {
        "width": W, "height": H,
        "camera": {"loc": [round(v, 4) for v in cam_pos], "lens": cam_data.lens,
                   "fstop": cam_data.dof.aperture_fstop},
        "track": track,
        "ref_anchor": [track[mid]["u"], track[mid]["v"]],
        "lift_vec": [norm((0.0, 0.0, Z + 0.10))[0] - norm((0.0, 0.0, Z))[0],
                     norm((0.0, 0.0, Z + 0.10))[1] - norm((0.0, 0.0, Z))[1]],
        "lateral_vec": [norm((0.0, 0.10, Z))[0] - norm((0.0, 0.0, Z))[0],
                        norm((0.0, 0.10, Z))[1] - norm((0.0, 0.0, Z))[1]],
        "glow_points": {
            "front_led": norm((0.0, -0.233, Z + 0.085)),
            "top_slot": norm((-0.245, 0.0, Z + 0.332)),
            "port_core": norm((0.03, 0.0, Z + 0.381)),
        },
    }

    # ---------- 3) 透明滑块精灵：只保留滑块部件（世界与灯光继续参与反射） ----------
    def under_rig(ob):
        cur = ob
        while cur is not None:
            if cur is rig:
                return True
            cur = cur.parent
        return False

    for ob in scene.objects:
        if ob.type in {"LIGHT", "CAMERA"}:
            continue
        ob.hide_render = not under_rig(ob)
    scene.use_nodes = False  # 精灵不叠辉光，辉光由 Qt 实时叠加
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 70
    sprite_path = out_dir / "viewport_slider_raw.png"
    scene.render.filepath = str(sprite_path.resolve())
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print("[viewport] sprite", sprite_path, "in", round(time.time() - t0, 2), "s")

    meta_path = out_dir / "viewport_meta_raw.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[viewport] meta", meta_path)


def main():
    scene, rig, cam = build_scene()
    mode = OPT["mode"]
    if mode == "save":
        out = Path(OPT["blend"]) if OPT["blend"] else (ASSETS / "frictionlab_ice_slide.blend")
        out.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(out.resolve()))
        print("[saved]", out)
    elif mode == "preview":
        scene.frame_set(int(OPT["frame"]))
        out = Path(OPT["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(out.resolve())
        t = time.time()
        bpy.ops.render.render(write_still=True)
        print("[preview]", out, "in", round(time.time() - t, 2), "s")
    elif mode == "anim":
        fdir = Path(OPT["frames_dir"])
        fdir.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str((fdir / "frame_").resolve())
        t = time.time()
        bpy.ops.render.render(animation=True)
        print("[anim] rendered", N_FRAMES, "frames in", round(time.time() - t, 1), "s ->", fdir)
    elif mode == "viewport":
        render_viewport_assets(scene, rig, cam)


if __name__ == "__main__":
    main()
