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
    """按层组织的建模建议（Step 4 产出）。"""
    summary: str = ""
    layers: dict = field(default_factory=dict)      # {"overall": {...}, ...}
    missing_info: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)  # 幻觉降级等提示

    def to_dict(self) -> dict:
        return {"summary": self.summary, "layers": self.layers,
                "missing_info": self.missing_info}


# ── 来源标注归一化（幻觉防护硬约束）──────────────────────

def _is_value_object(obj) -> bool:
    """判断是否为一个"值对象"：含 value 键的 dict（叶子值）。"""
    return isinstance(obj, dict) and "value" in obj


def _normalize_value_object(vobj: dict, top_ids: set[str],
                            warnings: list[str], path: str) -> dict:
    """归一化单个值对象：来源合法性校验。

    规则：
      - source_case 不在 top_ids → 降级 agent_inferred（防编造案例）
      - source=kb 但无 source_case → 降级 agent_inferred
      - agent_inferred 的 confidence 上限 medium
    """
    sc = vobj.get("source_case")
    src = vobj.get("source", "kb")
    if sc and sc not in top_ids:
        warnings.append(f"{path}: source_case '{sc}' 不在检索案例内 → 降级 agent_inferred")
        sc = None
        src = "agent_inferred"
    if src == "kb" and not sc:
        warnings.append(f"{path}: 标注 kb 但无 source_case → 降级 agent_inferred")
        src = "agent_inferred"
    conf = vobj.get("confidence", "medium")
    if src == "agent_inferred" and conf == "high":
        conf = "medium"
    out = dict(vobj)
    out["source_case"] = sc
    out["source"] = src
    out["confidence"] = conf
    return out


def _normalize_leaves(node, top_ids: set[str], warnings: list[str],
                      path: str = "layers") -> object:
    """递归扫描，归一化所有叶子值对象的来源标注。"""
    if _is_value_object(node):
        return _normalize_value_object(node, top_ids, warnings, path)
    if isinstance(node, dict):
        return {k: _normalize_leaves(v, top_ids, warnings, f"{path}.{k}")
                for k, v in node.items()}
    if isinstance(node, list):
        return [_normalize_leaves(v, top_ids, warnings, f"{path}[{i}]")
                for i, v in enumerate(node)]
    return node


# ── 归一化入口 ─────────────────────────────────────────────

def normalize_suggestion(obj: dict | None, top_ids: set[str]) -> LayeredSuggestion:
    """把 LLM 整合 JSON 归一化为 LayeredSuggestion（来源硬约束）。"""
    if not isinstance(obj, dict):
        return LayeredSuggestion(warnings=["LLM 整合返回非 JSON"])
    layers_raw = obj.get("layers")
    layers = layers_raw if isinstance(layers_raw, dict) else {}
    warnings: list[str] = []
    layers = _normalize_leaves(layers, top_ids, warnings) if layers else {}
    missing = obj.get("missing_info")
    return LayeredSuggestion(
        summary=str(obj.get("summary") or "").strip(),
        layers=layers if isinstance(layers, dict) else {},
        missing_info=[str(m) for m in missing][:5] if isinstance(missing, list) else [],
        warnings=warnings,
    )


# ── 回退：字段骨架 → 分层建议（坏 JSON 兜底）───────────────

def suggestion_from_fields(fields_by_layer: dict[str, list]) -> LayeredSuggestion:
    """代码侧字段骨架直接产出建议（LLM 失败/不可用时的保底，来源全为 kb）。"""
    layers: dict[str, dict] = {}
    for ls in LAYERS:
        fields = fields_by_layer.get(ls.key, []) or []
        layer: dict[str, dict] = {}
        for f in fields:
            layer[f.key] = {
                "value": f.suggested_value,
                "source_case": f.source_case,
                "source": "kb",
                "confidence": f.confidence,
                "evidence": f"案例 {f.source_case} 标准设置",
            }
        layers[ls.key] = layer
    return LayeredSuggestion(
        summary="（LLM 整合失败，已回退为知识库字段骨架，可逐项修改）",
        layers=layers,
        warnings=["LLM 整合失败 → 回退代码侧字段骨架"],
    )


# ── 主流程 ─────────────────────────────────────────────────

def integrate(intent: dict, cases, fields_by_layer: dict[str, list],
              brain, verbose: bool = True) -> LayeredSuggestion:
    """Step 4：LLM 读案例整合 → LayeredSuggestion。

    容错：坏 JSON / 异常 → 回退字段骨架。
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
            print("  [Step4 整合] LLM 返回非 JSON → 回退代码侧字段骨架")
        return suggestion_from_fields(fields_by_layer)
    sug = normalize_suggestion(obj, top_ids)
    if verbose:
        for w in sug.warnings:
            print(f"  [Step4 整合] 幻觉防护: {w}")
        print(f"  [Step4 整合] 建议已生成: 层 {list(sug.layers.keys())}")
    return sug
