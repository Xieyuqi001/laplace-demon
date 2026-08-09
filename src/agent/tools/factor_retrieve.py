"""
工具: 因子判断检索 (retrieve_factor_judgments)
==============================================
在结构化知识库中搜索专家判断链,匹配用户的物理场景描述。

每个判断包含:
  - factor: 因子名 (如 "blood_perfusion_parameters")
  - judgment: 专家判断文本
  - applicability_condition: 适用条件
  - not_applicable_when: 不适用场景
  - criticality: 重要程度 (high/medium/low)
"""

import json
import glob
import os
from typing import Any

from ..tool_base import tool


# ── 数据加载 ─────────────────────────────────────────────

def _load_all_judgments() -> list[dict[str, Any]]:
    """
    加载 knowledge_base/structured/ 下所有 JSON 案例中的专家判断。
    返回扁平化列表,每条含 case_id, factor, judgment, criticality 等字段。
    """
    kb_dir = os.path.join(
        os.path.dirname(__file__), "..", "..", "..",
        "knowledge_base", "structured",
    )
    judgments: list[dict[str, Any]] = []
    for fpath in sorted(glob.glob(os.path.join(kb_dir, "*.json"))):
        try:
            with open(fpath, "r", encoding="utf-8") as fp:
                case = json.load(fp)
        except (json.JSONDecodeError, IOError) as e:
            # 跳过损坏的文件,不中断检索
            continue

        case_id = case.get("case_id", "unknown")
        source = case.get("source", {}).get("application_library_path", "")

        for j in case.get("expert_judgments", []):
            judgments.append({
                "case_id": case_id,
                "source": source,
                "factor": j.get("factor", ""),
                "judgment": j.get("judgment", ""),
                "applicability_condition": j.get("applicability_condition", ""),
                "not_applicable_when": j.get("not_applicable_when", []),
                "alternative_suggestions": j.get("alternative_suggestions", []),
                "criticality": j.get("criticality", "medium"),
                "methodology_tag": j.get("methodology_tag", ""),
            })
    return judgments


# ── 关键词分词工具 ──────────────────────────────────────

_SKIP_CHARS = set("的了是在用和或与为等可以对此之其及被由入于到不也还但如从将把对")


def _tokenize(query: str) -> list[str]:
    """将查询字符串拆分为有意义的词元 (中英文)。"""
    tokens: list[str] = []
    for segment in query.split():
        current = ""
        for ch in segment:
            if "一" <= ch <= "鿿" or "A" <= ch <= "Z" or "a" <= ch <= "z":
                current += ch
            else:
                if current:
                    tokens.append(current.lower())
                    current = ""
        if current:
            tokens.append(current.lower())
    return tokens


def _has_chinese(text: str) -> bool:
    """判断字符串是否包含中文字符。"""
    return any("一" <= ch <= "鿿" for ch in text)


# ── 关键程度打分 ────────────────────────────────────────

_CRITICALITY_WEIGHT: dict[str, int] = {"high": 3, "medium": 2, "low": 1}


# ── 工具注册 ─────────────────────────────────────────────

@tool(
    name="retrieve_factor_judgments",
    description=(
        "在 COMSOL 案例知识库中搜索与当前物理场景相关的专家判断链。"
        "每个判断都标注了适用条件、反例场景和推荐替代方案。"
        "当你需要确认某个边界条件/物理接口/参数设置的正确做法时使用。"
        "返回结果按关键词匹配度排序,含病例来源和可信度标记。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "搜索关键词,描述当前物理场景中的因子。如 '皮肤传热 血流灌注 热敷' '芯片散热 共轭传热 入口边界' '生物组织 损伤 Arrhenius'",
            },
            "top_k": {
                "type": "integer",
                "description": "返回最多多少条结果 (默认 5, 最大 10)",
                "default": 5,
            },
        },
        "required": ["query"],
    },
)
def retrieve_factor_judgments(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """
    按关键词检索专家判断链。

    匹配策略:
      1. 完整查询串出现在 factor/judgment/applicability_condition 中 (权重最高)
      2. 各词元 (token) 分别匹配
      3. 有意义的中文单字匹配

    排序: 关键词匹配分 > criticality (high > medium > low)
    """
    # 参数合理性
    top_k = max(1, min(top_k, 10))

    try:
        all_js = _load_all_judgments()
    except Exception:
        return [{"error": "知识库加载失败,请检查 knowledge_base/structured/ 目录"}]

    if not all_js:
        return [{"error": "知识库为空,未找到任何专家判断"}]

    tokens = _tokenize(query)
    chinese_chars = [ch for ch in query if "一" <= ch <= "鿿"]
    query_lower = query.lower()

    scored: list[tuple[int, dict]] = []
    for j in all_js:
        text = " ".join([
            j.get("judgment", ""),
            j.get("factor", ""),
            j.get("applicability_condition", ""),
        ]).lower()
        na_text = " ".join(j.get("not_applicable_when", [])).lower()

        score = 0

        # 1) 完整查询串命中 (最高权重)
        if query_lower in text:
            score += 20

        # 2) 各词元命中
        for token in tokens:
            if token in text:
                score += 3

        # 3) 中文字命中 (跳过通用字)
        for ch in chinese_chars:
            if ch not in _SKIP_CHARS and ch in text:
                score += 1

        # 4) 反例文本命中 (弱正信号 — 说明该判断和场景有关)
        for token in tokens:
            if token in na_text:
                score += 1

        if score > 0:
            scored.append((score, j))

    # 按分数降序,相同分数按 criticality 降序
    scored.sort(key=lambda x: (-x[0], -_CRITICALITY_WEIGHT.get(x[1].get("criticality", "medium"), 0)))

    results = [s[1] for s in scored[:top_k]]

    # 附上匹配分数 (调试用)
    return results
