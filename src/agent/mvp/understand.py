"""Step 1：LLM 理解物理模型 → 结构化建模意图（ModelingIntent）。

LLM 以 COMSOL 专家身份理解物理世界，输出意图 + 检索方向词。
代码侧做归一化与容错：坏 JSON / 非法枚举 / 方向词落空 → 降级为安全默认。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from ..guidance import detect_focus
from .prompts import build_understand_prompt, kb_retrievable_words

# schema 权威枚举（bc_schema.json）
_DOMAIN_ENUM = {"heat_transfer", "structural_mechanics", "fluid_dynamics",
                "electromagnetics", "multiphysics"}
_STUDY_ENUM = {"stationary", "time_dependent", "frequency_transient",
               "frequency_stationary", "parametric"}
_DIMENSION_ENUM = {"0D", "1D", "2D", "2D_axisymmetric", "3D"}

# 默认值（LLM 失败时的安全兜底）
_DEFAULTS = {
    "physics_domain": "heat_transfer",
    "study_type": "stationary",
    "dimension": "3D",
}


@dataclass
class ModelingIntent:
    """结构化建模意图（Step 1 产出）。"""
    physics_domain: str = "heat_transfer"
    sub_domain: str = ""
    study_type: str = "stationary"
    geometry_type: str = ""
    dimension: str = "3D"
    key_physics: list[str] = field(default_factory=list)
    search_directions: list[str] = field(default_factory=list)
    missing_info: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "physics_domain": self.physics_domain,
            "sub_domain": self.sub_domain,
            "study_type": self.study_type,
            "geometry_type": self.geometry_type,
            "dimension": self.dimension,
            "key_physics": self.key_physics,
            "search_directions": self.search_directions,
            "missing_info": self.missing_info,
        }


# ── JSON 容错解析 ──────────────────────────────────────────

def parse_llm_json(content) -> dict | None:
    """容错解析 LLM 返回的 JSON：直接解析 → ```json 代码块 → 首 { 到末 } 跨度。"""
    if not content or not str(content).strip():
        return None
    raw = str(content).strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            return obj
    except (json.JSONDecodeError, ValueError):
        pass
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.S)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, ValueError):
            pass
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(raw[start:end + 1])
            if isinstance(obj, dict):
                return obj
        except (json.JSONDecodeError, ValueError):
            pass
    return None


# ── 归一化 ─────────────────────────────────────────────────

def _pick_enum(val, enum: set, default: str) -> str:
    v = str(val or "").strip()
    if v in enum:
        return v
    # 容错：大小写不敏感 + 空格/下划线变体（如 "2d" → "2D"、"time dependent" → time_dependent）
    low = v.lower().replace(" ", "_")
    for e in enum:
        if low == e.lower():
            return e  # 返回枚举原值（保留大小写，如 2D / 2D_axisymmetric）
    return default


def _clean_list(raw, max_items: int = 4) -> list[str]:
    if not isinstance(raw, list):
        return []
    out = []
    for v in raw:
        s = str(v or "").strip()
        if s and s not in out:
            out.append(s)
        if len(out) >= max_items:
            break
    return out


def normalize_intent(obj: dict | None, cases: list[dict]) -> ModelingIntent:
    """把 LLM 返回的意图 JSON 归一化为 ModelingIntent（枚举校验 + 方向词过滤）。"""
    if not isinstance(obj, dict):
        return ModelingIntent()
    allowed = set(kb_retrievable_words(cases))
    directions = _clean_list(obj.get("search_directions"), max_items=3)
    # 方向词过滤：只在可检索词表中出现过的才保留（防落空）
    if allowed:
        directions = [d for d in directions if d in allowed or any(
            d.lower() in w.lower() for w in allowed)][:3]
    return ModelingIntent(
        physics_domain=_pick_enum(obj.get("physics_domain"), _DOMAIN_ENUM,
                                  _DEFAULTS["physics_domain"]),
        sub_domain=str(obj.get("sub_domain") or "").strip(),
        study_type=_pick_enum(obj.get("study_type"), _STUDY_ENUM,
                              _DEFAULTS["study_type"]),
        geometry_type=str(obj.get("geometry_type") or "").strip(),
        dimension=_pick_enum(obj.get("dimension"), _DIMENSION_ENUM,
                             _DEFAULTS["dimension"]),
        key_physics=_clean_list(obj.get("key_physics")),
        search_directions=directions,
        missing_info=_clean_list(obj.get("missing_info"), max_items=5),
    )


# ── 主流程 ─────────────────────────────────────────────────

def understand(user_input: str, brain, cases: list[dict],
               verbose: bool = True) -> ModelingIntent:
    """Step 1：LLM 理解物理模型 → ModelingIntent。

    brain 注入（dry_run 走 mock）。容错：坏 JSON / 异常 → 默认意图，
    并尝试用 detect_focus 补 study_type（代码锚定，双保险）。
    """
    prompt = build_understand_prompt(user_input, cases)
    messages = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": user_input},
    ]
    try:
        resp = brain.chat(messages)
        content = (resp or {}).get("content")
        obj = parse_llm_json(content)
    except Exception:
        obj = None
    intent = normalize_intent(obj, cases)

    # 双保险：若 LLM 没给有效 study_type（或 LLM 失败），用代码 detect_focus 锚定
    if obj is None or not _pick_enum(intent.study_type, _STUDY_ENUM, ""):
        from ..guidance import retrieve_cases
        acc = {"_initial_input": user_input, "_conversation": user_input}
        cases_m = retrieve_cases(acc, top_k=3)
        if cases_m:
            focus = detect_focus(user_input, cases_m)
            if focus and getattr(focus, "study_type", None):
                intent.study_type = focus.study_type
    if verbose:
        print("  [Step1 理解] 意图:", json.dumps(intent.to_dict(), ensure_ascii=False))
        print(f"  [Step1 理解] 方向词: {intent.search_directions or '（空→默认检索）'}")
    return intent
