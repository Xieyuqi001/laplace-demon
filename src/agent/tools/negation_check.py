"""
工具: 反例知识检索 (retrieve_negation_knowledge)
================================================
扫描所有结构化案例库中的 "not_applicable_when" 和 "alternative_suggestions",
构建反例预警,帮助 Agent 判断用户的设置是否踩到了已知的"坑"。
"""

import json
import glob
import os
from typing import Any

from ..tool_base import tool


# ── 全局索引 (懒加载,首次调用时构建) ──────────────────

_INDEX_CACHE: dict[str, list[dict[str, Any]]] | None = None
"""格式: {"not_applicable": [...], "alternatives": [...]}"""


def _build_index() -> dict[str, list[dict[str, Any]]]:
    """
    扫描所有结构化 JSON,提取:
      - not_applicable_when 条目 → 警告
      - alternative_suggestions → 替代方案
    """
    global _INDEX_CACHE
    if _INDEX_CACHE is not None:
        return _INDEX_CACHE

    kb_dir = os.path.join(
        os.path.dirname(__file__), "..", "..", "..",
        "knowledge_base", "structured",
    )

    not_applicable: list[dict[str, Any]] = []
    alternatives: list[dict[str, Any]] = []

    for fpath in sorted(glob.glob(os.path.join(kb_dir, "*.json"))):
        try:
            with open(fpath, "r", encoding="utf-8") as fp:
                case = json.load(fp)
        except (json.JSONDecodeError, IOError):
            continue

        case_id = case.get("case_id", "unknown")
        source = case.get("source", {}).get("application_library_path", "")

        for j in case.get("expert_judgments", []):
            factor = j.get("factor", "")
            criticality = j.get("criticality", "medium")

            # not_applicable_when
            for na_item in j.get("not_applicable_when", []):
                if isinstance(na_item, str) and na_item.strip():
                    not_applicable.append({
                        "case_id": case_id,
                        "source": source,
                        "factor": factor,
                        "warning": na_item.strip(),
                        "criticality": criticality,
                        "type": "not_applicable",
                    })

            # alternative_suggestions
            for alt in j.get("alternative_suggestions", []):
                scenario = alt.get("scenario", "")
                suggestion = alt.get("suggestion", "")
                if scenario or suggestion:
                    alternatives.append({
                        "case_id": case_id,
                        "source": source,
                        "factor": factor,
                        "scenario": scenario,
                        "suggestion": suggestion,
                        "criticality": criticality,
                        "type": "alternative",
                    })

    _INDEX_CACHE = {
        "not_applicable": not_applicable,
        "alternatives": alternatives,
    }
    return _INDEX_CACHE


# ── 关键词匹配 ──────────────────────────────────────────

_SKIP_CHARS = set("的了是在用和或与为等可以对此之其及被由入于到不也还但如从将把对")


def _tokenize(query: str) -> list[str]:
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


# ── 严重程度映射 ────────────────────────────────────────

_SEVERITY: dict[str, str] = {
    "high": "严重 (high) — 可能导致结果完全错误",
    "medium": "中等 (medium) — 需要用户确认是否适用",
    "low": "轻微 (low) — 仅在特定条件下需要注意",
}


# ── 工具注册 ─────────────────────────────────────────────

@tool(
    name="retrieve_negation_knowledge",
    description=(
        "检查当前物理场景/参数设置是否触发了知识库中已知的反例 (not_applicable_when)。"
        "当你需要确认用户提供的边界条件或物理假设是否踩到了已有案例的注意事项时使用。"
        "返回匹配的反例警告和替代方案建议,含严重程度和来源病例。"
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "要检查的物理场景或参数描述,如 '皮肤表面固定37°C' '芯片散热仅用固体传热' '自然对流 h=100'",
            },
            "top_k": {
                "type": "integer",
                "description": "返回最多几条预警 (默认 5, 最大 10)",
                "default": 5,
            },
        },
        "required": ["query"],
    },
)
def retrieve_negation_knowledge(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    """
    检索与查询相关的反例预警和替代方案。

    返回格式:
      [
        {
          "type": "not_applicable" | "alternative",
          "warning/scenario": "...",
          "case_id": "...",
          "factor": "...",
          "severity": "...",
          "suggestion": "..."   (仅 alternative 类型)
        },
        ...
      ]
    """
    top_k = max(1, min(top_k, 10))

    try:
        index = _build_index()
    except Exception:
        return [{"error": "反例索引构建失败,请检查 knowledge_base/structured/ 目录"}]

    if not index["not_applicable"] and not index["alternatives"]:
        return [{"info": "知识库中未找到任何反例或替代方案记录"}]

    tokens = _tokenize(query)
    chinese_chars = [ch for ch in query if "一" <= ch <= "鿿"]
    query_lower = query.lower()

    scored_warnings: list[tuple[int, dict]] = []

    # 1) 扫描 not_applicable 警告
    for item in index["not_applicable"]:
        text = (item["warning"] + " " + item["factor"]).lower()
        score = _match_score(query_lower, tokens, chinese_chars, text)
        if score > 0:
            scored_warnings.append((score, item))

    # 2) 扫描替代方案
    for item in index["alternatives"]:
        text = (item["scenario"] + " " + item["suggestion"] + " " + item["factor"]).lower()
        score = _match_score(query_lower, tokens, chinese_chars, text)
        if score > 0:
            # 替代方案的匹配权重略低
            scored_warnings.append((score * 0.8, {**item, "type": "alternative"}))

    # 排序: 分数降序, criticality 降序
    _crit_weight = {"high": 3, "medium": 2, "low": 1}
    scored_warnings.sort(key=lambda x: (-x[0], -_crit_weight.get(x[1].get("criticality", "medium"), 0)))

    results = []
    for score, item in scored_warnings[:top_k]:
        entry: dict[str, Any] = {
            "case_id": item["case_id"],
            "source": item.get("source", ""),
            "factor": item["factor"],
            "severity": _SEVERITY.get(item.get("criticality", "medium"), item.get("criticality", "medium")),
        }
        if item.get("type") == "alternative":
            entry["type"] = "alternative"
            entry["scenario"] = item.get("scenario", "")
            entry["suggestion"] = item.get("suggestion", "")
        else:
            entry["type"] = "not_applicable"
            entry["warning"] = item.get("warning", "")
            entry["suggestion"] = ""
        results.append(entry)

    return results


def _match_score(
    query_lower: str,
    tokens: list[str],
    chinese_chars: list[str],
    text: str,
) -> int:
    """计算一条文本与查询的匹配分数。"""
    score = 0
    if query_lower in text:
        score += 20
    for token in tokens:
        if token in text:
            score += 3
    for ch in chinese_chars:
        if ch not in _SKIP_CHARS and ch in text:
            score += 1
    return score
