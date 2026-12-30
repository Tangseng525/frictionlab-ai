# -*- coding: utf-8 -*-
"""Blender 5.3.1 精密实验装置 3D 场景与多视角精灵序列渲染（Cycles OptiX GPU）。

建模升级（v3.0）：
- CNC 精密冰槽冷台：阳极氧化钛灰底座、双侧散热鳍片、导冷紫铜基板、双不锈钢精密直线导轨与端块、发光毫米标尺；
- 高透光冰块：ambientCG Ice003 PBR + 次表面散射 + 薄水膜清漆高光 + 自然冰晶碎屑；
- 精密金属滑块总成：304 拉丝不锈钢倒角主体、双抛光接触滑靴、滚花黄铜配重砝码柱、沉孔内六角螺栓、
  热电偶微探头座、前端 YSC 拉力耦合头与不锈钢牵引环、嵌入式极光青状态灯条；
- 多视角精灵序列（--mode viewport）：沿轨道等距 17 个位置分别渲染透明滑块（真实 3D 透视 + 金属高光流转）
  与精确牵引挂钩屏幕坐标，彻底告别单张贴图硬平移。

用法示例：
  blender -b --factory-startup -P src/blender_scene.py -- --mode save --blend assets/blender/frictionlab_ice_slide.blend
  blender -b --factory-startup -P src/blender_scene.py -- --mode preview --frame 85 --res 1920x1080 --samples 96 --out assets/blender/poster.jpg
  blender -b --factory-startup -P src/blender_scene.py -- --mode viewport --res 2000x900 --samples 96 --sprites 17
  blender -b --factory-startup -P src/blender_scene.py -- --mode anim --res 1280x720 --samples 48 --frames-dir 07_临时文件/_tmp/bl_frames
"""
from __future__ import annotations

import json
import math
import random
import sys
import time
from math import pi, radians, sin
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


def parse_args():
    argv = sys.argv
    argv = argv[argv.index("--") + 1:] if "--" in argv else []
    opt = {
        "mode": "preview",
        "frame": 85,
        "out": "",
        "frames_dir": "",
        "samples": 64,
        "res": "1280x720",
        "blend": "",
        "motion": str(DEFAULT_MOTION),
        "out_dir": "",
        "sprites": 17,
    }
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
VEL = MOTION["velocity"]
RES_X, RES_Y = [int(v) for v in OPT["res"].split("x")]


# ----------------------------------------------------------------------------- 材质工具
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
                   metallic=1.0, normal_strength=0.45, tile=1.15, coat=0.0, color_mix=None,
                   fallback=(0.6, 0.65, 0.72)):
    color_f = METALDIR / f"{prefix}_Color.jpg"
    rough_f = METALDIR / f"{prefix}_Roughness.jpg"
    normal_f = METALDIR / f"{prefix}_NormalGL.jpg"
    if not (color_f.exists() and rough_f.exists() and normal_f.exists()):
        return make_brushed_metal(name, fallback, 0.12, 0.28, aniso=0.55)
    mat, nt, bsdf, _out = new_principled(name)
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
    mat, nt, bsdf, _out = new_principled(name)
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
    mat, _nt, bsdf, _out = new_principled(name)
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
    color_f = ICEDIR / "Ice003_Color.jpg"
    rough_f = ICEDIR / "Ice003_Roughness.jpg"
    normal_f = ICEDIR / "Ice003_NormalGL.jpg"
    disp_f = ICEDIR / "Ice003_Displacement.jpg"
    mat, nt, bsdf, _out = new_principled(name)
    sset(bsdf, "Metallic", 0.0)
    sset(bsdf, "IOR", 1.31)
    sset(bsdf, "Roughness", 0.06)
    sset(bsdf, "Transmission Weight", 0.34)
    sset(bsdf, "Subsurface Weight", 0.56)
    sset(bsdf, "Subsurface Radius", (0.32, 0.68, 1.0))
    sset(bsdf, "Subsurface Scale", 0.32)
    sset(bsdf, "Coat Weight", 0.90)
    sset(bsdf, "Coat Roughness", 0.018)

    vec = obj_mapping(nt, (0.24, 0.42, 0.42))
    if color_f.exists() and rough_f.exists() and normal_f.exists():
        ct = image_node(nt, load_img(color_f), vec)
        bc = nt.nodes.new("ShaderNodeBrightContrast")
        bc.inputs["Bright"].default_value = -0.05
        bc.inputs["Contrast"].default_value = 0.46
        nt.links.new(ct.outputs["Color"], bc.inputs["Color"])
        c = hsv_shift(nt, bc.outputs["Color"], hue=0.535, sat=1.08, val=0.90)
        c = mix_color(nt, c, (0.06, 0.32, 0.68, 1.0), fac=0.56)
        nt.links.new(c, bsdf.inputs["Base Color"])
        rt = image_node(nt, load_img(rough_f, True), vec)
        r = math_op(nt, "MULTIPLY", rt.outputs["Color"], 0.64)
        r = math_op(nt, "ADD", r, 0.010, clamp=True)
        nt.links.new(r, bsdf.inputs["Roughness"])
        ntex = image_node(nt, load_img(normal_f, True), vec)
        nm = nt.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = 0.72
        nt.links.new(ntex.outputs["Color"], nm.inputs["Color"])
        prev_normal = nm.outputs["Normal"]
        if disp_f.exists():
            dt = image_node(nt, load_img(disp_f, True), vec)
            bp = nt.nodes.new("ShaderNodeBump")
            bp.inputs["Strength"].default_value = 0.18
            bp.inputs["Distance"].default_value = 0.028
            nt.links.new(dt.outputs["Color"], bp.inputs["Height"])
            nt.links.new(prev_normal, bp.inputs["Normal"])
            prev_normal = bp.outputs["Normal"]
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nz = nt.nodes.new("ShaderNodeTexNoise")
        nz.inputs["Scale"].default_value = 28.0
        nz.inputs["Detail"].default_value = 4.0
        nz.inputs["Roughness"].default_value = 0.6
        nt.links.new(tc.outputs["Object"], nz.inputs["Vector"])
        bp2 = nt.nodes.new("ShaderNodeBump")
        bp2.inputs["Strength"].default_value = 0.055
        bp2.inputs["Distance"].default_value = 0.007
        nt.links.new(pick_output(nz, "Fac", "Factor"), bp2.inputs["Height"])
        nt.links.new(prev_normal, bp2.inputs["Normal"])
        nt.links.new(bp2.outputs["Normal"], bsdf.inputs["Normal"])
    else:
        sset(bsdf, "Base Color", (0.52, 0.84, 0.98, 1.0))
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
    e[0].color = (0.003, 0.009, 0.020, 1.0)
    e[1].position = 1.0
    e[1].color = (0.018, 0.088, 0.155, 1.0)
    mid = ramp.color_ramp.elements.new(0.50)
    mid.color = (0.008, 0.036, 0.072, 1.0)
    nt.links.new(sep.outputs["Y"], ramp.inputs["Fac"])
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Strength"].default_value = 1.15
    nt.links.new(ramp.outputs["Color"], em.inputs["Color"])
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    return mat


# ----------------------------------------------------------------------------- 几何工具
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


def add_torus(name, major, minor, loc, rot=(0, 0, 0), mat=None):
    bpy.ops.mesh.primitive_torus_add(major_radius=major, minor_radius=minor, major_segments=48, minor_segments=16,
                                     location=loc, rotation=rot)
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


# ----------------------------------------------------------------------------- 场景构建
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
    scene.render.motion_blur_shutter = 0.30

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

    try:
        scene.view_settings.view_transform = "AgX"
    except Exception:
        pass
    for look in ("AgX - High Contrast", "AgX - Medium High Contrast", "AgX - Punchy"):
        try:
            scene.view_settings.look = look
            break
        except Exception:
            continue
    scene.view_settings.exposure = -0.22

    # 世界 HDRI
    world = bpy.data.worlds.new("ArcticWorld")
    world.use_nodes = True
    wnt = world.node_tree
    bg = wnt.nodes.get("Background")
    bg.inputs["Color"].default_value = (0.004, 0.012, 0.024, 1.0)
    bg.inputs["Strength"].default_value = 0.25
    if HDRI_PATH.exists():
        wnt.nodes.remove(bg)
        wbg = wnt.nodes.new("ShaderNodeBackground")
        wbg.inputs["Strength"].default_value = 0.24
        env = wnt.nodes.new("ShaderNodeTexEnvironment")
        env.image = load_img(HDRI_PATH)
        wtc = wnt.nodes.new("ShaderNodeTexCoord")
        wmp = wnt.nodes.new("ShaderNodeMapping")
        wmp.inputs["Rotation"].default_value[2] = radians(122)
        wnt.links.new(wtc.outputs["Generated"], wmp.inputs["Vector"])
        wnt.links.new(wmp.outputs["Vector"], env.inputs["Vector"])
        wnt.links.new(env.outputs["Color"], wbg.inputs["Color"])
        wout = [n for n in wnt.nodes if n.type == "OUTPUT_WORLD"][0]
        wnt.links.new(wbg.outputs[0], wout.inputs["Surface"])
    scene.world = world

    # 材质
    m_steel = make_metal_pbr("BrushedSteel", "Metal011", value=1.02, sat=0.25, hue=0.555, rough_mul=0.58,
                             rough_add=0.012, normal_strength=0.32, tile=2.3, coat=0.15)
    m_chrome = make_brushed_metal("Chrome", (0.86, 0.90, 0.94), 0.05, 0.13, aniso=0.30, bump=0.008, stretch=(2.0, 12.0, 2.0))
    m_gun = make_metal_pbr("Gunmetal", "Metal011", value=0.28, sat=0.52, hue=0.578, rough_mul=0.82,
                           rough_add=0.045, normal_strength=0.40, tile=2.4, color_mix=((0.016, 0.028, 0.046), 0.42))
    m_brass = make_brushed_metal("Brass", (0.94, 0.72, 0.28), 0.10, 0.22, aniso=0.50, bump=0.018, stretch=(18.0, 18.0, 2.0))
    m_copper = make_brushed_metal("Copper", (0.88, 0.46, 0.18), 0.12, 0.26, aniso=0.45, stretch=(6.0, 1.0, 3.0))
    m_base = make_metal_pbr("BasePlate", "Metal011", value=0.38, sat=0.55, hue=0.56, rough_mul=1.20,
                            rough_add=0.08, normal_strength=0.42, tile=0.72, color_mix=((0.010, 0.024, 0.046), 0.72))
    m_dark = make_simple("DarkRubber", (0.014, 0.018, 0.028), rough=0.55)
    m_ice = make_ice("Ice")
    m_floor = make_simple("Floor", (0.005, 0.012, 0.024), rough=0.20, metallic=0.48, coat=0.35)
    m_back = make_backdrop()
    m_glow = make_emission("GlowCyan", (0.04, 0.72, 1.0), 5.2)
    m_glow_amber = make_emission("GlowAmber", (1.0, 0.56, 0.12), 4.6)
    m_line = make_emission("GlowLine", (0.04, 0.58, 0.96), 2.1)
    m_tick = make_emission("GlowTick", (0.12, 0.68, 1.0), 1.55)
    m_dust = make_emission("IceDust", (0.50, 0.84, 1.0), 1.8)

    # 背景幕与地面
    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0, 7.6, 3.0), rotation=(radians(90), 0, 0))
    back = bpy.context.object
    back.name = "Backdrop"
    back.scale = (48, 22, 1)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    back.data.materials.append(m_back)

    bpy.ops.mesh.primitive_plane_add(size=1.0, location=(0, 0, -0.22))
    floor = bpy.context.object
    floor.name = "Floor"
    floor.scale = (72, 72, 1)
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    floor.data.materials.append(m_floor)

    # ------------------------------ CNC 精密冰槽冷台 ------------------------------
    add_box("BasePlate", (9.8, 3.40, 0.19), (0, 0, -0.10), bevel=0.032, seg=4, mat=m_base)
    add_box("CopperThermalPlate", (8.55, 2.48, 0.045), (0, 0, 0.008), bevel=0.012, seg=2, mat=m_copper)
    # 两侧半导体制冷散热鳍片
    for side in (-1, 1):
        for i in range(13):
            fx = -3.72 + i * 0.62
            add_box(f"Fin_{side}_{i}", (0.18, 0.36, 0.12), (fx, side * 1.48, -0.10), bevel=0.012, seg=2, mat=m_gun)
    # 冰块主体
    add_box("IceSlab", (8.30, 2.20, 0.44), (0, 0, 0.24), bevel=0.068, seg=5, mat=m_ice)

    # 双精密不锈钢直线导轨与端块
    for sy in (-1.22, 1.22):
        add_cylinder(f"GuideRail_{sy}", 0.042, 8.80, (0, sy, 0.25), rot=(0, radians(90), 0), verts=32, mat=m_chrome)
        for sx in (-4.42, 4.42):
            add_box(f"RailBlock_{sy}_{sx}", (0.24, 0.18, 0.34), (sx, sy, 0.16), bevel=0.018, seg=3, mat=m_gun)
            add_cylinder(f"RailBolt_{sy}_{sx}", 0.032, 0.04, (sx, sy, 0.34), verts=6, bevel=0.004, mat=m_chrome, smooth=False)
    # 冰槽前端发光状态条（左侧起点青、右侧终点琥珀）
    for sx, mat_e, tag in ((-2.86, m_glow, "Start"), (2.86, m_glow_amber, "End")):
        add_box(f"EdgeLine_{tag}", (0.038, 1.44, 0.006), (sx, 0, 0.463), mat=mat_e, smooth=False)
    # 毫米激光刻度尺
    for i in range(17):
        x = -2.80 + 0.35 * i
        ln = 0.28 if i % 4 == 0 else (0.19 if i % 2 == 0 else 0.12)
        add_box(f"Tick{i}", (0.016, ln, 0.005), (x, -0.88, 0.462), mat=m_tick, smooth=False)
    for sy in (-0.34, 0.34):
        add_box(f"TrackLine{sy}", (5.72, 0.013, 0.004), (0, sy, 0.4615), mat=m_line, smooth=False)

    # 边缘碎冰晶
    for i in range(18):
        side = 1 if i % 2 == 0 else -1
        x = random.uniform(-3.8, 3.8)
        y = side * random.uniform(0.76, 1.02)
        s = random.uniform(0.55, 1.45)
        add_chip(f"Chip{i}", (x, y, 0.462 + 0.008 * s), (0.052 * s, 0.036 * s, 0.016 * s), m_ice, seed=100 + i)
    for i in range(6):
        add_chip(f"ChipEdge{i}", (random.uniform(-3.5, 3.5), random.uniform(-0.62, -0.48), 0.462),
                 (0.028, 0.020, 0.010), m_ice, seed=300 + i)

    # ------------------------------ 精密金属滑块总成 ------------------------------
    rig = bpy.data.objects.new("SliderRig", None)
    scene.collection.objects.link(rig)
    rig.empty_display_size = 0.2

    def attach(ob):
        ob.parent = rig
        return ob

    # 双抛光接触滑靴（紧贴冰面）
    attach(add_box("SliderSkidL", (0.68, 0.052, 0.022), (0, 0.165, 0.011), bevel=0.006, mat=m_chrome))
    attach(add_box("SliderSkidR", (0.68, 0.052, 0.022), (0, -0.165, 0.011), bevel=0.006, mat=m_chrome))
    # CNC 304 不锈钢主体
    attach(add_box("SliderBody", (0.72, 0.48, 0.235), (0, 0, 0.138), bevel=0.038, seg=4, mat=m_steel))
    # 钛灰上盖板
    attach(add_box("SliderCap", (0.64, 0.41, 0.068), (0, 0, 0.290), bevel=0.020, seg=4, mat=m_gun))
    # 顶部精密滚花黄铜配重砝码柱（代表标准正压力 N=3.85N）
    attach(add_cylinder("WeightCollar", 0.138, 0.016, (-0.06, 0, 0.332), verts=48, bevel=0.003, mat=m_copper))
    attach(add_cylinder("WeightPuck", 0.122, 0.105, (-0.06, 0, 0.390), verts=48, bevel=0.008, mat=m_brass))
    attach(add_cylinder("WeightGroove", 0.124, 0.014, (-0.06, 0, 0.405), verts=48, bevel=0.002, mat=m_gun))
    attach(add_cylinder("WeightKnob", 0.048, 0.036, (-0.06, 0, 0.456), verts=32, bevel=0.005, mat=m_chrome))
    # 热电偶测温微探头端口（偏右）
    attach(add_cylinder("PortOuter", 0.066, 0.030, (0.16, 0, 0.338), verts=36, bevel=0.005, mat=m_steel))
    attach(add_torus("PortRing", 0.072, 0.007, (0.16, 0, 0.326), mat=m_copper))
    attach(add_cylinder("PortInner", 0.040, 0.014, (0.16, 0, 0.356), verts=32, bevel=0.002, mat=m_gun))
    attach(add_cylinder("PortCore", 0.017, 0.010, (0.16, 0, 0.365), verts=24, bevel=0.002, mat=m_glow, smooth=False))
    # 四角沉孔内六角不锈钢螺栓
    for ix, sx in enumerate((-0.258, 0.258)):
        for iy, sy in enumerate((-0.148, 0.148)):
            attach(add_cylinder(f"Bolt{ix}{iy}", 0.022, 0.016, (sx, sy, 0.330), verts=6, bevel=0.003,
                                mat=m_chrome, smooth=False))
    # 顶盖铜嵌条与尾部发光指示条
    attach(add_box("GlowSlot", (0.016, 0.24, 0.010), (-0.275, 0, 0.328), mat=m_glow, smooth=False))
    # 侧面 CNC 装饰槽 + 前/侧 LED 状态条
    for sy in (-0.241, 0.241):
        attach(add_box(f"SideGroove{sy}", (0.56, 0.010, 0.022), (0, sy, 0.175), mat=m_dark, smooth=False))
    attach(add_box("FrontLed", (0.38, 0.009, 0.016), (0.0, -0.243, 0.088), mat=m_glow, smooth=False))
    # 前端（+X 方向）YSC 拉力传感器耦合头与牵引环（Qt 实时力矢光束精确锚点）
    attach(add_box("PullMount", (0.060, 0.125, 0.092), (0.382, 0, 0.138), bevel=0.012, seg=3, mat=m_gun))
    attach(add_cylinder("LoadPin", 0.026, 0.065, (0.425, 0, 0.138), rot=(0, radians(90), 0), verts=28, mat=m_copper))
    attach(add_torus("PullRing", 0.044, 0.010, (0.478, 0, 0.138), rot=(radians(90), 0, 0), mat=m_chrome))

    # ------------------------------ 悬浮冰尘 ------------------------------
    dust_objs = []
    for i in range(32):
        r = random.uniform(0.006, 0.018)
        loc = (random.uniform(-4.6, 4.6), random.uniform(-3.0, 1.8), random.uniform(0.75, 2.6))
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=r, location=loc)
        ob = bpy.context.object
        ob.name = f"Dust{i}"
        for p in ob.data.polygons:
            p.use_smooth = True
        ob.data.materials.append(m_dust)
        dust_objs.append(ob)

    # ------------------------------ 电影级三点 + 冷暖轮廓光 ------------------------------
    def area(name, loc, size, size_y, energy, color, target=(0, 0, 0.58)):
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

    area("KeySoftbox", (-3.5, -4.4, 4.6), 3.8, 2.4, 520, (0.80, 0.92, 1.0))
    area("RimWarm", (4.9, 3.1, 1.95), 3.2, 1.0, 2100, (1.0, 0.44, 0.12), target=(0.4, 0, 0.65))
    area("RimCool", (-4.4, 2.7, 3.1), 3.6, 1.1, 2200, (0.10, 0.58, 1.0), target=(-0.3, 0, 0.6))
    area("TopStrip", (0.2, -0.25, 5.2), 5.8, 0.42, 460, (0.88, 0.96, 1.0))
    area("WarmKick", (2.8, -2.1, 1.30), 1.2, 0.72, 580, (1.0, 0.56, 0.18), target=(0.2, 0, 0.62))

    # 背景散景光斑
    m_bok_cyan = make_emission("BokehCyan", (0.12, 0.72, 1.0), 7.2)
    m_bok_warm = make_emission("BokehWarm", (1.0, 0.54, 0.20), 6.4)
    m_bok_white = make_emission("BokehWhite", (0.74, 0.92, 1.0), 5.2)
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

    # 相机
    cam_data = bpy.data.cameras.new("Camera")
    cam = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam_data.lens = 58
    cam_data.sensor_width = 36
    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = rig
    cam_data.dof.aperture_fstop = 2.9

    # 动画（电影级跟拍）
    t0 = time.time()
    for i in range(N_FRAMES):
        f = i + 1
        p = PROG[i]
        lf = LIFT[i]
        lt = LATERAL[i]
        v = VEL[i]
        bx = -2.45 + 4.90 * p
        by = lt * 1.4
        bz = 0.46 + lf * 0.12  # 紧贴冰面，微小震颤真实自然
        rig.location = (bx, by, bz)
        rig.rotation_euler = (radians(lt * 3.0), radians(-0.6 * v), 0.0)
        rig.keyframe_insert("location", frame=f)
        rig.keyframe_insert("rotation_euler", frame=f)

        tgt = Vector((bx * 0.90 + 0.12, 0.02, 0.64))
        cpos = Vector((bx * 0.66 - 1.05, -3.35 + 0.24 * p, 1.38 + 0.10 * p))
        cam.location = cpos
        look_at(cam, tgt)
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_euler", frame=f)

        if i % 10 == 0 or i == N_FRAMES - 1:
            for j, ob in enumerate(dust_objs):
                ph = j * 1.7
                dx = 0.10 * math.sin(0.5 * p * 2 * pi + ph)
                dz = 0.20 * p + 0.04 * math.sin(1.2 * p * 2 * pi + ph)
                dy = 0.07 * math.sin(0.8 * p * 2 * pi + ph * 0.6)
                base = ob.get("dust_base")
                if base is None:
                    base = (ob.location.x, ob.location.y, ob.location.z)
                    ob["dust_base"] = base
                ob.location = (base[0] + dx, base[1] + dy, base[2] + dz)
                ob.keyframe_insert("location", frame=f)
    print("[anim] keyframes done in", round(time.time() - t0, 2), "s")
    return scene, rig, cam


def render_viewport_assets(scene, rig, cam):
    """渲染桌面 3D 视口素材：冰轨背景板 + 17 帧多视角透明滑块序列 + 投影元数据。"""
    from bpy_extras.object_utils import world_to_camera_view

    W, H = RES_X, RES_Y
    n_sprites = max(1, int(OPT["sprites"]))
    out_dir = Path(OPT["out_dir"]) if OPT["out_dir"] else ASSETS
    seq_dir = out_dir / "_seq_tmp"
    out_dir.mkdir(parents=True, exist_ok=True)
    seq_dir.mkdir(parents=True, exist_ok=True)

    for ob in bpy.data.objects:
        if ob.animation_data:
            ob.animation_data_clear()
    scene.frame_set(1)
    rig.location = (0.0, 0.0, 0.46)
    rig.rotation_euler = (0.0, 0.0, 0.0)

    cam_data = cam.data
    cam_data.lens = 50.0
    cam_data.sensor_width = 36.0
    cam_data.dof.use_dof = True
    cam_data.dof.focus_object = rig
    cam_data.dof.aperture_fstop = 3.2
    cam.location = Vector((0.06, -4.85, 1.48))
    look_at(cam, (0.04, 0.04, 0.56))
    bpy.context.view_layer.update()

    rng = random.Random(2026)
    bokeh_mats = [m for m in bpy.data.materials if m.name.startswith("Bokeh")]
    if bokeh_mats:
        for i in range(20):
            r = rng.uniform(0.024, 0.068)
            loc = (rng.uniform(-3.6, 3.6), rng.uniform(2.8, 6.6), rng.uniform(0.32, 1.55))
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
    scene.use_nodes = False

    def px(pt):
        co = world_to_camera_view(scene, cam, Vector(pt))
        return (float(co.x) * W, (1.0 - float(co.y)) * H)

    def norm(pt):
        x, y = px(pt)
        return [x / W, y / H]

    # 1) 背景板（无滑块）
    slider_objs = list(rig.children_recursive)
    for ob in slider_objs:
        ob.hide_render = True
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "JPEG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.quality = 94
    plate_path = out_dir / "viewport_plate_raw.jpg"
    scene.render.filepath = str(plate_path.resolve())
    t0 = time.time()
    bpy.ops.render.render(write_still=True)
    print("[viewport] plate", plate_path.name, "in", round(time.time() - t0, 1), "s")

    # 2) 轨道投影元数据
    Z = 0.46
    X_SPAN = 1.45  # 更长行程（世界坐标 ±1.45），呈现明显真实透视与滑行空间
    track = []
    for i in range(49):
        t = i / 48.0
        xw = -X_SPAN + 2.0 * X_SPAN * t
        u, v = norm((xw, 0.0, Z))
        xl, _ = px((xw - 0.36, 0.0, Z))
        xr, _ = px((xw + 0.36, 0.0, Z))
        ax, ay = px((xw - 0.25, 0.0, Z))
        bx2, by2 = px((xw + 0.25, 0.0, Z))
        ang = math.degrees(math.atan2(by2 - ay, bx2 - ax))
        hu, hv = norm((xw + 0.515, 0.0, Z + 0.138))
        track.append({
            "t": round(t, 4), "u": round(u, 6), "v": round(v, 6),
            "hook_u": round(hu, 6), "hook_v": round(hv, 6),
            "width_px": round(abs(xr - xl), 3), "angle_deg": round(ang, 4),
        })
    mid = len(track) // 2
    ref_w = track[mid]["width_px"]
    for s in track:
        s["scale"] = round(s["width_px"] / ref_w, 5)

    # 3) 多视角透明滑块序列（真实 3D 透视 + 随位置流转的金属高光反射）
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

    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.image_settings.color_depth = "8"
    scene.render.image_settings.compression = 65
    # 精灵单帧无需背景散景，略降采样保持极致锐利且提速
    scene.cycles.samples = max(48, int(OPT["samples"]) // 2)

    sprite_meta = []
    t_seq = time.time()
    for k in range(n_sprites):
        t = k / max(n_sprites - 1, 1) if n_sprites > 1 else 0.5
        xw = -X_SPAN + 2.0 * X_SPAN * t
        rig.location = (xw, 0.0, Z)
        bpy.context.view_layer.update()
        sp_path = seq_dir / f"sp_{k:02d}.png"
        scene.render.filepath = str(sp_path.resolve())
        bpy.ops.render.render(write_still=True)
        u_k, v_k = norm((xw, 0.0, Z))
        hu_k, hv_k = norm((xw + 0.515, 0.0, Z + 0.138))
        sprite_meta.append({
            "k": k, "t": round(t, 4), "x_world": round(xw, 4),
            "file": sp_path.name,
            "anchor_norm": [round(u_k, 6), round(v_k, 6)],
            "hook_norm": [round(hu_k, 6), round(hv_k, 6)],
            "front_led": norm((xw, -0.243, Z + 0.088)),
            "top_slot": norm((xw - 0.275, 0.0, Z + 0.328)),
            "port_core": norm((xw + 0.16, 0.0, Z + 0.365)),
        })
        if k == n_sprites // 2:
            import shutil
            shutil.copy2(sp_path, out_dir / "viewport_slider_raw.png")
    print(f"[viewport] {n_sprites} multi-angle sprites rendered in {time.time() - t_seq:.1f} s")

    # 还原滑块到中点记录全局锚点
    rig.location = (0.0, 0.0, Z)
    bpy.context.view_layer.update()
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
            "front_led": norm((0.0, -0.243, Z + 0.088)),
            "top_slot": norm((-0.275, 0.0, Z + 0.328)),
            "port_core": norm((0.16, 0.0, Z + 0.365)),
        },
        "sprites_raw": sprite_meta,
    }
    meta_path = out_dir / "viewport_meta_raw.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[viewport] meta ->", meta_path)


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
        scene.render.image_settings.file_format = "JPEG" if out.suffix.lower() in (".jpg", ".jpeg") else "PNG"
        if out.suffix.lower() in (".jpg", ".jpeg"):
            scene.render.image_settings.quality = 94
        scene.render.filepath = str(out.resolve())
        t = time.time()
        bpy.ops.render.render(write_still=True)
        print("[preview]", out, "in", round(time.time() - t, 1), "s")
    elif mode == "anim":
        fdir = Path(OPT["frames_dir"])
        fdir.mkdir(parents=True, exist_ok=True)
        scene.render.image_settings.file_format = "PNG"
        scene.render.filepath = str((fdir / "frame_").resolve())
        t = time.time()
        bpy.ops.render.render(animation=True)
        print("[anim] rendered", N_FRAMES, "frames in", round(time.time() - t, 1), "s ->", fdir)
    elif mode == "viewport":
        render_viewport_assets(scene, rig, cam)


if __name__ == "__main__":
    main()
