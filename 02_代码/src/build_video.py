# -*- coding: utf-8 -*-
"""生成 ≤3 分钟汇报视频：PowerPoint 导出的幻灯片 PNG + Windows 中文 TTS + ffmpeg 合成。"""
from __future__ import annotations

import subprocess
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # 02_代码
HW = ROOT.parent
SLIDE_DIR = HW / "07_临时文件" / "ppt_png"
TMP = HW / "07_临时文件" / "video_tmp"
VIDEO_DIR = HW / "05_视频"
PPTX = HW / "04_PPT" / "FrictionLabAI_汇报PPT.pptx"
TMP.mkdir(parents=True, exist_ok=True)
VIDEO_DIR.mkdir(parents=True, exist_ok=True)

NARRATION = [
    "大家好，我们是 FrictionLab AI 项目组。我们的大作业是面向冰金属摩擦实验的摩擦系数智能预测与质量评估。",
    "物理竞赛的冰金属摩擦实验中，传统规则管线依赖人工阈值寻找稳态平台，换工况就要调参，也无法判断单次读数是否可信。为此我们定义了三项任务：摩擦系数回归、信号质量判别和可解释性分析。",
    "数据方面，四百零八个原始文件去重得到二百二十九条独立波形，其中二百二十七条有效。由于两版旧标签相关系数只有零点六六一，我们统一用最新 v5 核心重算标签，并构造可用一百六十二、需复核六十七的质量标签；每条记录重采样为八通道一百九十二点，提取九十六维特征。",
    "模型上，仅用三个活跃段分位特征的 Physics-Huber 只有四个参数，却超过了全部特征的随机森林；最终采用它与 GBR-Huber 的集成。我们还设计了 PGAP-Net，用弱监督稳态注意力定位平台，再按物理公式读数，并共享质量分类头。",
    "五折分组交叉验证下，集成模型平均绝对误差零点零二九一、决定系数零点六二七，优于物理基线和全部端到端深度模型；在质量可用样本上决定系数达到零点七一八。",
    "消融表明仅力信号特征最好；均匀注意力、学习注意力和理想稳态窗的决定系数分别为零点零二、零点三一和零点六九，说明选对稳态平台是核心瓶颈。",
    "质量判别中，逻辑回归正类 F1 为零点五四五，随机森林与 ExtraTrees 的 ROC AUC 分别为零点七四九和零点七四五，无监督方法仅零点五七一。",
    "可解释性上，活跃段百分之二十五分位力与摩擦系数秩相关为零点七五五；误差主要集中在组合工况和长程温度样本。",
    "我们还用 PyQt5 实现了 FrictionLab AI 本地桌面工作台（早期 Streamlit 演示已归档），支持上传 CSV，自动给出质量风险、摩擦系数预测、注意力区间和特征解释。",
    "总结：本项目完成可复现的数据工程与多任务基准，揭示小样本下物理特征优于端到端深度模型，并用消融量化稳态定位瓶颈。未来将补充多金属工况、引入物理约束并尝试边缘部署。",
    "谢谢聆听。",
]


def export_slides():
    files = sorted(SLIDE_DIR.glob("slide*.png"), key=lambda p: int(p.stem.replace("slide", "") or 0))
    if len(files) >= len(NARRATION):
        return
    SLIDE_DIR.mkdir(parents=True, exist_ok=True)
    ps = f'''
$ppt = New-Object -ComObject PowerPoint.Application
$pres = $ppt.Presentations.Open("{str(PPTX)}", $true, $false, $false)
$i = 1
foreach ($slide in $pres.Slides) {{
  $slide.Export("{str(SLIDE_DIR)}\\slide" + $i + ".png", "PNG", 1280, 720)
  $i++
}}
$pres.Close()
$ppt.Quit()
'''
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, timeout=180)


def synth_audio():
    tx_dir = TMP / "txt"
    tx_dir.mkdir(parents=True, exist_ok=True)
    for i, text in enumerate(NARRATION, 1):
        (tx_dir / f"voice_{i}.txt").write_text(text, encoding="utf-8")
    ps1 = TMP / "tts.ps1"
    lines = ["Add-Type -AssemblyName System.Speech",
             "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer",
             '$s.SelectVoice("Microsoft Huihui Desktop")',
             "$s.Rate = 2",
             "$s.Volume = 100"]
    for i in range(1, len(NARRATION) + 1):
        txt = str(tx_dir / f"voice_{i}.txt")
        wav = str(TMP / f"voice_{i}.wav")
        lines.append(f'$s.SetOutputToWaveFile("{wav}")')
        lines.append(f'$t = Get-Content -Raw -Encoding UTF8 "{txt}"')
        lines.append("$s.Speak($t)")
        lines.append("$s.SetOutputToNull()")
    lines.append("$s.Dispose()")
    ps1.write_text("\n".join(lines), encoding="utf-8-sig")
    r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps1)],
                       capture_output=True, timeout=300)
    print("tts rc", r.returncode, r.stderr.decode("gbk", errors="ignore")[:200])


def wav_duration(p: Path) -> float:
    with wave.open(str(p), "rb") as w:
        return w.getnframes() / float(w.getframerate())


def build():
    export_slides()
    if not (TMP / "voice_1.wav").exists():
        synth_audio()
    durations = []
    for i, text in enumerate(NARRATION, 1):
        wav = TMP / f"voice_{i}.wav"
        dur = wav_duration(wav)
        durations.append(dur + 0.55)  # 尾部留白
    total = sum(durations)
    print("total duration %.1f s (%d:%02d)" % (total, int(total // 60), int(total % 60)))
    if total > 178:
        print("[warn] 总时长超过 3 分钟，请缩短讲稿")

    # 逐页合成片段
    segs = []
    for i, dur in enumerate(durations, 1):
        seg = TMP / f"seg_{i}.mp4"
        slide = SLIDE_DIR / f"slide{i}.png"
        wav = TMP / f"voice_{i}.wav"
        cmd = ["ffmpeg", "-y", "-loop", "1", "-framerate", "25", "-i", str(slide), "-i", str(wav),
               "-filter_complex", "[1:a]apad=pad_dur=0.55[a];[0:v]scale=1280:720:flags=lanczos,format=yuv420p[v]",
               "-map", "[v]", "-map", "[a]", "-t", f"{dur:.3f}", "-r", "25",
               "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-c:a", "aac", "-b:a", "160k", str(seg)]
        r = subprocess.run(cmd, capture_output=True, timeout=120)
        if r.returncode != 0:
            print("ffmpeg seg err", i, r.stderr.decode("utf-8", errors="ignore")[-300:])
        segs.append(seg)
    listfile = TMP / "concat.txt"
    with open(listfile, "w", encoding="utf-8") as f:
        for s in segs:
            f.write(f"file '{s.as_posix()}'\n")
    out = VIDEO_DIR / "FrictionLabAI_汇报视频.mp4"
    r = subprocess.run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", str(listfile), "-c", "copy", str(out)],
                       capture_output=True, timeout=180)
    print("concat rc", r.returncode, out.exists(), out.stat().st_size if out.exists() else 0)
    # 生成同步字幕 SRT
    t = 0.0
    lines = []
    for i, (text, dur) in enumerate(zip(NARRATION, durations), 1):
        def ts(x):
            h = int(x // 3600); m = int((x % 3600) // 60); s = int(x % 60); ms = int((x - int(x)) * 1000)
            return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"
        lines += [str(i), f"{ts(t)} --> {ts(t + dur)}", text, ""]
        t += dur
    (VIDEO_DIR / "FrictionLabAI_汇报视频_字幕.srt").write_text("\n".join(lines), encoding="utf-8-sig")
    print("[saved]", out)


if __name__ == "__main__":
    build()
