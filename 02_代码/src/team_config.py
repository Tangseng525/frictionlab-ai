# -*- coding: utf-8 -*-
"""团队署名配置。

公开仓库不保存任何个人身份信息：本地 `02_代码/team_local.json`（已加入 .gitignore）
存在时才用于生成带署名的提交版报告与 PPT；缺失时一律输出匿名的“FrictionLab AI 项目组”。
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # 02_代码
HW = ROOT.parent
TEAM_FILE = ROOT / "team_local.json"

GENERIC_NAME = "FrictionLab AI 项目组"
GENERIC_ROLES = [
    ("数据与实验", "实验装置调试与数据采集；原始数据核对、清洗、标签版本审计与质量标签规则验证"),
    ("建模与评估", "数据工程与特征工程；模型训练、消融与评估；可解释性分析与稳态注意力研究"),
    ("系统与文档", "文献与开源工作调研；图表与可视化设计；桌面工作台开发与测试；报告与 PPT 整理"),
]


def load_team(allow_local: bool = True) -> dict:
    """返回团队信息；personal=False 表示未找到本地署名文件（公开版本）。

    allow_local=False 时强制匿名，用于生成可安全公开到 GitHub 的版本。
    """
    if allow_local and TEAM_FILE.exists():
        try:
            data = json.loads(TEAM_FILE.read_text(encoding="utf-8"))
            members = [m for m in data.get("members", []) if m.get("name")]
            if members:
                names = "、".join(str(m["name"]) for m in members)
                display = " · ".join(
                    f"{m['name']}（{m.get('id', '')}）" if m.get("id") else str(m["name"])
                    for m in members
                )
                return {
                    "personal": True,
                    "members": members,
                    "names": names,
                    "file_names": "_".join(str(m["name"]) for m in members),
                    "display": display,
                    "pdf_author": "、".join(str(m["name"]) for m in members),
                }
        except Exception:
            pass
    return {
        "personal": False,
        "members": [{"name": r, "id": "", "role": d} for r, d in GENERIC_ROLES],
        "names": GENERIC_NAME,
        "file_names": GENERIC_NAME,
        "display": GENERIC_NAME,
        "pdf_author": GENERIC_NAME,
    }
