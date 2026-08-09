"""
挑战分级门控 (Challenge Gating)
================================
确定性判定代码: 根据反例检索结果 + 量级验证结果,计算对用户的"挑战等级"。

挑战等级 (四档):
  accept     — 无冲突 / 仅 low 级警告 → 直接采纳,继续
  prompt     — medium 级警告 / 量级 warning → 温和提醒确认,不强迫
  challenge  — high 级反例 / 量级 error → 明确反对 + 替代建议 + 说明后果
  block      — 量级严重错误 (数值超出建议范围 10 倍以上) → 暂停对话,要求修正

设计原则:
  - 判定是确定性 if/else 代码, 不依赖 LLM 临场发挥
  - 本模块负责 "什么时候说" (决策门控)
  - Agent 文档 (SYSTEM_PROMPT) 负责 "怎么说" (表达方式)
"""

from __future__ import annotations

from typing import Any, Optional

# ── 挑战等级常量 ─────────────────────────────────────────

CHALLENGE_ACCEPT = "accept"
CHALLENGE_PROMPT = "prompt"
CHALLENGE_CHALLENGE = "challenge"
CHALLENGE_BLOCK = "block"

CHALLENGE_LEVELS = (
    CHALLENGE_ACCEPT,
    CHALLENGE_PROMPT,
    CHALLENGE_CHALLENGE,
    CHALLENGE_BLOCK,
)

# ── 反例严重程度关键词 ───────────────────────────────────

# negation_check 返回的 severity 形如: "严重 (high) — ..." / "中等 (medium) — ..." / "轻微 (low) — ..."
_SEVERE_MARKERS = ("严重", "high")
_MEDIUM_MARKERS = ("中等", "medium")
_LOW_MARKERS = ("轻微", "low")

# ── 严重偏离阈值 ─────────────────────────────────────────

# 数值超出建议范围 10 倍以上 → 判定为 block
SEVERE_DEVIATION_RATIO = 10.0


# ── 内部判定函数 ─────────────────────────────────────────

def _normalize_severity(warning: dict[str, Any]) -> str:
    """
    从反例条目中提取严重程度,归一化为 high/medium/low。
    若缺失或无法识别,视为 low (最宽松,不触发挑战)。
    """
    severity = str(warning.get("severity", "") or warning.get("criticality", "") or "").lower()
    for markers, key in (
        (_SEVERE_MARKERS, "high"),
        (_MEDIUM_MARKERS, "medium"),
        (_LOW_MARKERS, "low"),
    ):
        for marker in markers:
            if marker in severity:
                return key
    return "low"


def _deviation_ratio(value: float, low: float, high: float) -> float:
    """
    计算数值与建议范围的偏离倍数。

    - 值在范围内: 返回 1.0 (不偏离)
    - 值高于上限: 返回 value / high
    - 值低于下限: 返回 low / value
    - 无法计算有效倍数 (除零 / 符号异常): 返回 inf (视为极端偏离)

    例: 自然对流 h=1e6, 建议范围 [2, 25] → 1e6/25 = 40000 → block
    """
    if low <= value <= high:
        return 1.0
    if value > high:
        if high > 0:
            return value / high
        return float("inf")
    # value < low
    if value > 0 and low > 0:
        return low / value
    return float("inf")


def _is_severe_deviation(result: dict[str, Any]) -> bool:
    """
    判断量级验证结果是否"严重偏离" (数值超出建议范围 10 倍以上)。
    result 为 validate_magnitude 的返回 dict (含 value 与 suggested_range)。
    """
    value = result.get("value")
    suggested = result.get("suggested_range") or {}
    low = suggested.get("low")
    high = suggested.get("high")
    if value is None or low is None or high is None:
        return False
    try:
        value = float(value)
    except (TypeError, ValueError):
        return False
    try:
        ratio = _deviation_ratio(value, float(low), float(high))
    except (TypeError, ValueError):
        return False
    return ratio >= SEVERE_DEVIATION_RATIO


def _suggestion_from_magnitude(result: dict[str, Any]) -> str:
    """从量级验证结果构造可读的替代建议。"""
    param = result.get("param_name", "")
    suggested = result.get("suggested_range") or {}
    low = suggested.get("low")
    high = suggested.get("high")
    key = suggested.get("key", "")
    parts: list[str] = []
    if param:
        parts.append(f"参数 '{param}'")
    if low is not None and high is not None:
        parts.append(f"建议量级 {key}: [{low}, {high}]")
    body = "，".join(parts) if parts else "该参数"
    return f"{body} 不合理,请修正到合理量级后再继续。"


# ── 对外主函数 ───────────────────────────────────────────

def compute_challenge_level(
    retrieved_warnings: Optional[list[dict[str, Any]]] = None,
    magnitude_results: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """
    根据工具检索结果计算挑战等级 (确定性判定,不依赖 LLM)。

    参数:
      retrieved_warnings: retrieve_negation_knowledge 的返回 (list[dict])
      magnitude_results:  validate_magnitude 的返回 (list[dict])

    判定规则:
      block     — 任一量级结果严重偏离 (数值超出建议范围 10 倍以上)
      challenge — 任一反例 severity=high, 或量级验证 status=error
      prompt    — 任一反例 severity=medium, 或量级验证 status=warning
      accept    — 其余情况 (无警告 / 只有 low 级)

    返回:
      {
        "level":            "accept"|"prompt"|"challenge"|"block",
        "reason":           "触发依据 (人类可读)",
        "affected_factors": ["受影响因子..."],
        "suggestions":      ["替代建议..."],
        "triggers":         [{"kind": ..., "detail": ...}],   # 命中的判定依据
      }
    """
    warnings = list(retrieved_warnings or [])
    mag_results = list(magnitude_results or [])

    triggers: list[dict[str, Any]] = []
    affected: set[str] = set()
    suggestions: list[str] = []

    # ── 1) 量级校验结果判定 ────────────────────────────
    for res in mag_results:
        status = res.get("status", "ok")
        factor = res.get("param_name", "")
        if factor:
            affected.add(factor)

        if _is_severe_deviation(res):
            # 严重偏离 (无论 status 是 warning 还是 error) → block 依据
            triggers.append({
                "kind": "magnitude_block",
                "detail": res.get("message", ""),
            })
            suggestions.append(_suggestion_from_magnitude(res))
        elif status == "error":
            triggers.append({
                "kind": "magnitude_error",
                "detail": res.get("message", ""),
            })
            suggestions.append(_suggestion_from_magnitude(res))
        elif status == "warning":
            triggers.append({
                "kind": "magnitude_warning",
                "detail": res.get("message", ""),
            })

    # ── 2) 反例检索结果判定 ────────────────────────────
    for w in warnings:
        sev = _normalize_severity(w)
        factor = w.get("factor", "")
        if factor:
            affected.add(factor)

        if sev == "high":
            triggers.append({
                "kind": "negation_high",
                "detail": w.get("warning") or w.get("scenario") or w.get("suggestion") or "",
            })
            if w.get("suggestion"):
                suggestions.append(w["suggestion"])
        elif sev == "medium":
            triggers.append({
                "kind": "negation_medium",
                "detail": w.get("warning") or w.get("scenario") or w.get("suggestion") or "",
            })
            if w.get("suggestion"):
                suggestions.append(w["suggestion"])
        # low → 不触发任何挑战

    # ── 3) 等级合成 (取最高严重程度) ───────────────────
    kinds = {t["kind"] for t in triggers}

    if "magnitude_block" in kinds:
        level = CHALLENGE_BLOCK
        reason = "量级严重偏离: 数值超出建议范围 10 倍以上,结果不可信,必须修正后才能继续。"
    elif "magnitude_error" in kinds or "negation_high" in kinds:
        level = CHALLENGE_CHALLENGE
        reason = "检测到严重反例冲突或量级错误,需要向用户明确说明风险并要求确认。"
    elif "magnitude_warning" in kinds or "negation_medium" in kinds:
        level = CHALLENGE_PROMPT
        reason = "检测到中等警告,建议温和提醒用户确认设置是否合理。"
    else:
        level = CHALLENGE_ACCEPT
        reason = "未检测到需要挑战的反例或量级异常。"

    return {
        "level": level,
        "reason": reason,
        "affected_factors": sorted(f for f in affected if f),
        "suggestions": suggestions,
        "triggers": triggers,
    }
