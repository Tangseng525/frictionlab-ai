# -*- coding: utf-8 -*-
"""生成 ≤175s 1080p 30fps 汇报视频：最新 16 页 PPT 1080p PNG + edge-tts 神经语音 + ffmpeg 平滑淡入淡出转场。"""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

import edge_tts
from pptx import Presentation

ROOT = Path(__file__).resolve().parents[1]          # 02_代码
HW = ROOT.parent
PPTX = HW / "04_PPT" / "FrictionLabAI_汇报PPT.pptx"
SLIDE_DIR = HW / "07_临时文件" / "_tmp" / "ppt_1080p"
TMP = HW / "07_临时文件" / "_tmp" / "video_v3"
VIDEO_DIR = HW / "05_视频"
SUBMIT_VIDEO = HW / "提交" / "04_汇报视频_FrictionLabAI.mp4"

VOICE = "zh-CN-YunxiNeural"
XFADE = 0.35
FPS = 30
MAX_TOTAL_SEC = 174.0

# 16 段完整书面语旁白（严格对应最新 v3.0 实测指标与 Aurora Telemetry Studio）
def _load_narration() -> list[str]:
    summ = json.loads((ROOT / "outputs" / "metrics" / "results_summary.json").read_text(encoding="utf-8"))
    conf = json.loads((ROOT / "outputs" / "models" / "conformal_cal.json").read_text(encoding="utf-8"))
    best_mae = float(summ["e1_best_mae"])
    best_r2 = float(summ["e1_best_r2"])
    cov_all = float(conf["all"]["coverage"]) * 100.0
    dm_map = {x["model"]: x for x in summ["deep_models"]}
    pgap_mae = float(dm_map["PGAP-Net"]["MAE_mean"])
    q_map = {x["model"]: x for x in summ["e5_quality_top"]}
    q_auc = float(q_map["LR+GBDT校准集成"]["ROC_AUC_mean"])
    q_acc = float(q_map["LR+GBDT校准集成"]["Accuracy_mean"]) * 100.0

    # 优先用精炼书面语旁白，确保总时长自然落在 155–173 秒
    return [
        "欢迎审阅 FrictionLab AI 第三版汇报。本项目面向冰与金属摩擦实验的多通道力传感时序，将单条 CSV 转化为可信读数、共形置信区间与质量结论。",
        "实际研究中，四百零八个原始文件去重后仅剩二百二十九条独立波形，历史两版标签相关系数仅零点六六一，近三成样本需要复核，人工读数成本较高。",
        "为此，我们构建了四位一体方案：共形校准的摩擦系数读数、校准质量门与诊断、十七帧多视角三维舞台，以及批量雷达筛查与归档。",
        "这是全新重构的 Aurora Telemetry Studio 第三版桌面端。样例零零零预测摩擦系数为 0.0636，与标签误差仅 0.0012，风险降至百分之二十八点六，彻底消除旧版误报。",
        "其余页面支持最多三十条 CSV 并行筛查与风险雷达定位、二百二十九条样本冰面图谱审计，以及动态指标中心与 Blender 参考片播放。",
        "系统架构将物理特征集成、PGAP-Net 第三版、校准质量门与可解释规则严格解耦，界面上每一项数值均可追溯至明确的模型或物理公式。",
        "数据工程通过 SHA256 去重剔除一百六十四条重复副本，统一采用 v5 核心重算标签，并提取八通道一百九十二点序列与九十六维特征。",
        f"五折分组交叉验证下，物理先验与力形态集成模型取得 {best_mae:.4f} 的平均绝对误差与 {best_r2:.3f} 的决定系数；PGAP-Net 第三版达 {pgap_mae:.4f}，首次超越随机森林。",
        "消融实验证实仅五十八维力信号特征优于全特征；固定物理读数公式后，学习注意力决定系数跃升至 0.489，印证稳态定位是核心瓶颈。",
        f"质量评估中，LR 与 GBDT 校准集成将 ROC-AUC 提升至 {q_auc:.3f}、准确率达 {q_acc:.1f}%；Mondrian 共形预测在百分之九十目标下实现 {cov_all:.1f}% 实测覆盖。",
        "泛化与误差分析表明去重分组后重复泄漏已受控；模型在压强温度族外推稳健，但组合 Z 族与高摩擦长尾区间仍需补充样本。",
        "与传统手工脚本流程相比，工作台将读数、质量判断、过程确认、批量排雷和归档五个步骤整合为纯本地离线的精密工具。",
        "核心结论是：物理先验保障小样本精度，共形校准提供有限样本覆盖保障，独立桌面端则完成了从研究到现场可用的工程闭环。",
        "当前仍存在样本规模偏小、规则标签带噪声及三维视口为名义重建等局限；后续将补采多金属工况、引入物理本构并加装位移编码器。",
        "全部实验指标均由脚本动态读取生成，公开仓库保持严格匿名并通过持续集成验证，提供源码、报告、演示与 Windows 独立安装包。",
        "汇报到此结束，感谢各位老师和同学的聆听，敬请批评指正。",
    ]


def ensure_slides(count: int) -> list[Path]:
    SLIDE_DIR.mkdir(parents=True, exist_ok=True)
    slides = sorted(SLIDE_DIR.glob("slide*.png"))
    if len(slides) >= count:
        return slides[:count]
    ps = f"""
$ppt = New-Object -ComObject PowerPoint.Application
$pres = $ppt.Presentations.Open("{PPTX}", $true, $false, $false)
$i = 1
foreach ($s in $pres.Slides) {{
    $out = Join-Path "{SLIDE_DIR}" ("slide{{0:D2}}.png" -f $i)
    $s.Export($out, "PNG", 1920, 1080)
    $i++
}}
$pres.Close()
$ppt.Quit()
[System.Runtime.Interopservices.Marshal]::ReleaseComObject($ppt) | Out-Null
"""
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True, timeout=180)
    return sorted(SLIDE_DIR.glob("slide*.png"))[:count]


def ffprobe_duration(path: Path) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True, check=True,
    )
    return float(r.stdout.strip())


async def synth_all(texts: list[str], rate: str, out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for i, text in enumerate(texts, 1):
        mp3 = out_dir / f"v_{i:02d}.mp3"
        comm = edge_tts.Communicate(text, VOICE, rate=rate)
        await comm.save(str(mp3))
        paths.append(mp3)
    return paths


def _srt_ts(x: float) -> str:
    ms_total = max(0, int(round(x * 1000)))
    h, rem = divmod(ms_total, 3600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build() -> None:
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    TMP.mkdir(parents=True, exist_ok=True)
    texts = _load_narration()
    slides = ensure_slides(len(texts))
    assert len(slides) == len(texts), f"slides={len(slides)} vs texts={len(texts)}"

    # 自动选择语速确保总时长 <= 174s 且自然从容
    mp3s: list[Path] = []
    raw_durs: list[float] = []
    chosen_rate = "+18%"
    for rate in ("+16%", "+20%", "+24%", "+28%", "+34%"):
        chosen_rate = rate
        sub = TMP / f"tts_{rate.replace('+', 'p').replace('%', '')}"
        mp3s = asyncio.run(synth_all(texts, rate, sub))
        raw_durs = [ffprobe_duration(p) for p in mp3s]
        pad_durs = [d + 0.55 for d in raw_durs]
        total_est = sum(pad_durs) - XFADE * (len(pad_durs) - 1)
        print(f"[tts] rate={rate} raw={sum(raw_durs):.2f}s est_with_xfade={total_est:.2f}s")
        if total_est <= MAX_TOTAL_SEC:
            break

    # 单页片段时长 = 音频长度 + 0.55s（确保淡出时不截断人声）
    durs = [d + 0.55 for d in raw_durs]
    segs: list[Path] = []
    for i, (sl, mp3, dur) in enumerate(zip(slides, mp3s, durs), 1):
        seg = TMP / f"seg_{i:02d}.mp4"
        cmd = [
            "ffmpeg", "-y", "-loop", "1", "-framerate", str(FPS), "-i", str(sl), "-i", str(mp3),
            "-filter_complex",
            "[0:v]scale=1920:1080:flags=lanczos,setsar=1,format=yuv420p[v];"
            "[1:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,apad=pad_dur=0.55[a]",
            "-map", "[v]", "-map", "[a]", "-t", f"{dur:.3f}",
            "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "19",
            "-c:a", "aac", "-b:a", "192k", str(seg),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="ignore", timeout=180)
        if r.returncode != 0:
            raise RuntimeError(f"seg {i} failed:\n{r.stderr[-600:]}")
        segs.append(seg)

    # 通过 xfade + acrossfade 链式合成平滑转场成片
    inputs: list[str] = []
    for seg in segs:
        inputs += ["-i", str(seg)]

    v_parts: list[str] = []
    a_parts: list[str] = []
    offset = durs[0] - XFADE
    v_prev = "0:v"
    a_prev = "0:a"
    for idx in range(1, len(segs)):
        v_out = f"v{idx}" if idx < len(segs) - 1 else "vout"
        a_out = f"a{idx}" if idx < len(segs) - 1 else "aout"
        v_parts.append(f"[{v_prev}][{idx}:v]xfade=transition=fade:duration={XFADE:.3f}:offset={offset:.3f}[{v_out}]")
        a_parts.append(f"[{a_prev}][{idx}:a]acrossfade=d={XFADE:.3f}:c1=tri:c2=tri[{a_out}]")
        offset += durs[idx] - XFADE
        v_prev, a_prev = v_out, a_out

    fc = ";".join(v_parts + a_parts)
    out_mp4 = VIDEO_DIR / "FrictionLabAI_汇报视频.mp4"
    cmd_final = [
        "ffmpeg", "-y", *inputs,
        "-filter_complex", fc,
        "-map", "[vout]", "-map", "[aout]",
        "-r", str(FPS), "-c:v", "libx264", "-preset", "medium", "-crf", "19",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-c:a", "aac", "-b:a", "192k",
        str(out_mp4),
    ]
    r = subprocess.run(cmd_final, capture_output=True, text=True, encoding="utf-8", errors="ignore", timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"final concat failed:\n{r.stderr[-800:]}")

    # 生成精确时间轴 SRT 字幕
    srt_lines: list[str] = []
    t = 0.0
    for i, (text, dur, raw) in enumerate(zip(texts, durs, raw_durs), 1):
        srt_lines += [str(i), f"{_srt_ts(t)} --> {_srt_ts(t + raw + 0.15)}", text, ""]
        t += dur - XFADE
    srt_path = VIDEO_DIR / "FrictionLabAI_汇报视频_字幕.srt"
    srt_path.write_text("\n".join(srt_lines), encoding="utf-8-sig")

    SUBMIT_VIDEO.parent.mkdir(parents=True, exist_ok=True)
    SUBMIT_VIDEO.write_bytes(out_mp4.read_bytes())

    final_dur = ffprobe_duration(out_mp4)
    print(f"[saved] {out_mp4}  rate={chosen_rate}  duration={final_dur:.2f}s  size={out_mp4.stat().st_size / 1e6:.2f}MB")
    print(f"[saved] {srt_path}")
    print(f"[copied] {SUBMIT_VIDEO}")
    if final_dur > 175.0:
        print(f"[warn] duration {final_dur:.2f}s > 175s!", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    build()
