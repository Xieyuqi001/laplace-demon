"""Step 4：LLM 阅读 top-k 案例 → 整合出按层组织的建模建议（LayeredSuggestion）。

LLM 负责"理解 + 整合"（读案例、按物理判断组织）。代码侧做幻觉防护硬约束：
  - 每个叶子值必须标注 source_case / source / confidence / evidence
  - source_case 不在 top-k 案例集合 → 降级为 agent_inferred（防编造）
  - 坏 JSON → 回退代码侧字段骨架（不崩溃）
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..guidance import LAYERS
from .prompts import build_integrate_prompt, fields_by_layer_text
from .understand import parse_llm_json


@dataclass
class LayeredSuggestion:
    """建模建议（Step 4 LLM 决策 + 代码填充的合并产物）。

    LLM 只输出"决策框架"（decision/refinements/missing_info/selected_case）；
    标准参数值由 pipeline 用代码从知识库填充到 fields_by_layer（骨架）。
    """
    summary: str = ""
    selected_case: str = ""                             # LLM 选择的基准案例
    layers: dict = field(default_factory=dict)          # 按 6 层组织的值对象（合并后）
    decision: dict = field(default_factory=dict)        # LLM 整合决策（键值，非值对象）
    refinements: dict = field(default_factory=dict)     # LLM 对用户模型的个性化调整
    missing_info: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"summary": self.summary, "selected_case": self.selected_case,
                "layers": self.layers, "decision": self.decision,
                "refinements": self.refinements, "missing_info": self.missing_info}


# ── 决策框架归一化（来源硬约束）────────────────────────────

def normalize_decision(obj: dict | None, top_ids: set[str]) -> dict:
    """归一化 LLM 决策框架：selected_case 合法性 + 返回 {decision, selected_case, refinements}。"""
    warnings: list[str] = []
    if not isinstance(obj, dict):
        return {"decision": {}, "selected_case": "", "refinements": {},
                "warnings": ["LLM 整合返回非 JSON"]}
    sel = str(obj.get("selected_case") or "").strip()
    if sel and sel not in top_ids:
        warnings.append(f"selected_case '{sel}' 不在检索案例内 → 置空（由代码选 top-1）")
        sel = ""
    decision = obj.get("decision")
    refinements = obj.get("refinements")
    return {
        "decision": decision if isinstance(decision, dict) else {},
        "selected_case": sel,
        "refinements": refinements if isinstance(refinements, dict) else {},
        "warnings": warnings,
    }


# ── 回退：字段骨架 → 分层建议（坏 JSON 兜底）───────────────

def suggestion_from_fields(fields_by_layer: dict[str, list],
                           summary: str = "（LLM 决策框架生成失败，已回退为知识库标准方案）",
                           warning: str = "LLM 决策框架失败 → 回退代码侧字段骨架") -> LayeredSuggestion:
    """代码侧字段骨架直接产出建议（LLM 失败/不可用时的保底，来源全为 kb）。"""
    layers: dict[str, dict] = {}
    for ls in LAYERS:
        fields = fields_by_layer.get(ls.key, []) or []
        layer: dict[str, dict] = {}
        for f in fields:
            layer[f.key] = {
                "label": f.label,
                "value": f.suggested_value,
                "source_case": f.source_case,
                "source": "kb",
                "confidence": f.confidence,
                "evidence": f"案例 {f.source_case} 标准设置",
            }
        layers[ls.key] = layer
    return LayeredSuggestion(summary=summary, layers=layers, warnings=[warning])


# ── 主流程 ─────────────────────────────────────────────────

def integrate(intent: dict, cases, fields_by_layer: dict[str, list],
              brain, verbose: bool = True) -> LayeredSuggestion:
    """Step 4：LLM 读案例 → 输出决策框架（不是全量复述）。

    LLM 只输出: selected_case(选哪个案例) + decision(按6层的整合决策) +
    refinements(针对用户模型的个性化调整) + missing_info。
    标准参数值由 pipeline 代码从 fields_by_layer 填充。
    """
    top_ids = set()
    for c in (cases or []):
        cid = c.get("case_id", "?") if isinstance(c, dict) else c.case_id
        top_ids.add(cid)
    prompt = build_integrate_prompt(intent, cases, fields_by_layer)
    user = (f"建模意图：{json.dumps(intent, ensure_ascii=False)}\n"
            f"请按上述输出 JSON。")
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": user},
    ]
    try:
        resp = brain.chat(messages)
        content = (resp or {}).get("content")
        obj = parse_llm_json(content)
    except Exception:
        obj = None
    if obj is None:
        if verbose:
            print("  [Step4 决策] LLM 返回非 JSON → 回退代码侧字段骨架")
        return suggestion_from_fields(fields_by_layer)

    norm = normalize_decision(obj, top_ids)
    if verbose:
        for w in norm["warnings"]:
            print(f"  [Step4 决策] {w}")
        print(f"  [Step4 决策] selected_case={norm['selected_case'] or '（代码选 top-1）'}"
              f", decision 层 {list(norm['decision'].keys())}"
              f", refinements {len(norm['refinements'])} 项")
    sug = LayeredSuggestion(
        summary=str(obj.get("summary") or "").strip(),
        selected_case=norm["selected_case"],
        decision=norm["decision"],
        refinements=norm["refinements"],
        missing_info=[str(m) for m in obj.get("missing_info", [])][:5]
        if isinstance(obj.get("missing_info"), list) else [],
        warnings=norm["warnings"],
    )
    return sug
