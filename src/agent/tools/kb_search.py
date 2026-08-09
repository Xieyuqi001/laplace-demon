"""
工具：知识库检索
===============
从已有结构化知识库（knowledge_base/structured/）中查找专家判断。
"""

import json
import glob
import os
from typing import Optional

from ..tool_base import tool


def _load_all_judgments() -> list[dict]:
    """加载所有案例中的专家判断。"""
    kb_dir = os.path.join(os.path.dirname(__file__), "..", "..", "..", "knowledge_base", "structured")
    judgments = []
    for f in sorted(glob.glob(os.path.join(kb_dir, "*.json"))):
        try:
            with open(f, "r", encoding="utf-8") as fp:
                case = json.load(fp)
        except (json.JSONDecodeError, IOError) as e:
            print(f"警告: 跳过文件 {os.path.basename(f)}, JSON/IO 错误: {e}")
            continue

        for j in case.get("expert_judgments", []):
            if not isinstance(j, dict):
                continue
            judgments.append({
                "case_id": case.get("case_id", ""),
                "source": case.get("source", {}).get("application_library_path", ""),
                "factor": j.get("factor", ""),
                "judgment": j.get("judgment", ""),
                "applicability_condition": j.get("applicability_condition", ""),
                "not_applicable_when": j.get("not_applicable_when", []),
                "alternative_suggestions": j.get("alternative_suggestions", []),
                "criticality": j.get("criticality", "medium"),
                "methodology_tag": j.get("methodology_tag", ""),
            })
    return judgments


@tool(
    name="search_kb",
    description="在 COMSOL 案例知识库中搜索专家判断。当你需要知道某个物理场景下边界条件怎么设置、用什么物理接口时使用。返回匹配的专家判断列表，含适用条件和反例。",
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索关键词，如 '皮肤传热' '血流灌注' '边界条件' '初始温度'"
            },
            "top_k": {
                "type": "integer",
                "description": "返回最多几条结果",
                "default": 5
            }
        },
        "required": ["query"]
    }
)
def search_kb(query: str, top_k: int = 5) -> list[dict]:
    """
    按关键词检索知识库中的专家判断。
    支持中英文关键词。自动将查询拆分为有意义的词元进行多词匹配。
    """
    all_js = _load_all_judgments()

    # 将查询拆分为词元：中文按字拆（每个有意义的字作为一个词元），英文按空格分词
    tokens = []
    for token in query.split():
        # 对每个片段，拆成连续的汉字或英文单词
        current = ""
        for ch in token:
            if '一' <= ch <= '鿿' or 'A' <= ch <= 'Z' or 'a' <= ch <= 'z':
                current += ch
            else:
                if current:
                    tokens.append(current.lower())
                    current = ""
        if current:
            tokens.append(current.lower())

    # 对中文：也尝试按单个有意义的字匹配（去掉通用字）
    chinese_chars = [ch for ch in query if '一' <= ch <= '鿿']

    scored = []
    for j in all_js:
        text = (j["judgment"] + " " + j["factor"] + " " + j["applicability_condition"]).lower()
        na_text = " ".join(j["not_applicable_when"]).lower()
        score = 0

        # 1) 完整查询串匹配（最高权重）
        if query.lower() in text:
            score += 20

        # 2) 每个词元分别匹配
        for token in tokens:
            if token in text:
                score += 3

        # 3) 对中文字：每个有意义的字匹配 +1
        # 跳过常用于搜索的"的、了、是、在、用、和、或、与、为、等、可、以"等
        skip_chars = set("的了是在用和或与为等可以对此之其及被由入于到不也还但如从将把对")
        for ch in chinese_chars:
            if ch not in skip_chars and ch in text:
                score += 1

        # 4) not_applicable 中匹配（负向信号，权重低）
        for token in tokens:
            if token in na_text:
                score += 1

        if score > 0:
            scored.append((score, j))

    scored.sort(key=lambda x: -x[0])
    return [s[1] for s in scored[:top_k]]
