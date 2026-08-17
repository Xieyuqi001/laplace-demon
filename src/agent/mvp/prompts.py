"""MVP 提示词构造：6 层骨架序列化 + 案例索引 + 理解/整合两段 prompt。

确定性框架（代码侧）：
  - 层级结构 = 输出组织框架（context），告诉 LLM "按 COMSOL 建模顺序组织输出"。
  - 知识库案例 = 事实锚点（source_case 必须来自检索返回的 top-k 案例）。
LLM 负责两处需要理解的缝隙：入口物理理解（Step 1）与 案例整合成建议（Step 4）。
"""

from __future__ import annotations

import json
from typing import Any

from ..guidance import LAYERS, LAYER_SPEC

# ── 层级骨架序列化 ─────────────────────────────────────────

def layer_blueprint() -> str:
    """6 层骨架 → 文本（输出组织框架，顺序 = COMSOL 建模顺序）。"""
    lines = ["COMSOL 建模顺序（6 层 + 整体），输出必须按此顺序组织："]
    for ls in LAYERS:
        lines.append(f"  [{ls.index}] {ls.key} — {ls.title}：{ls.goal}")
    return "\n".join(lines)


# ── 案例索引 ───────────────────────────────────────────────

def kb_retrievable_words(cases: list[dict]) -> list[str]:
    """从知识库 scene_tags 提取"可检索词"（search_directions 的候选词表）。

    LLM 的 search_directions 必须从这些词中选，防检索落空。
    """
    words: list[str] = []
    seen: set[str] = set()
    for c in cases or []:
        st = c.get("scene_tags", {}) or {}
        for k in ("physics_domain", "sub_domain", "coupling", "geometry_type",
                  "application", "medical_application"):
            v = str(st.get(k, "") or "").strip()
            if v and v not in seen:
                seen.add(v)
                words.append(v)
    return words


def case_index(cases: list[dict]) -> str:
    """案例索引 → 文本（每个案例一行：case_id | scene_tags 精简）。

    供 Step 1 LLM 理解参考：知道知识库覆盖了哪些方向。
    """
    if not cases:
        return "（知识库为空）"
    lines = ["知识库案例索引（参考覆盖范围，不要照抄）："]
    for c in cases or []:
        cid = c.get("case_id", "?")
        st = c.get("scene_tags", {}) or {}
        tags = {k: st.get(k) for k in
                ("physics_domain", "sub_domain", "coupling", "geometry_type",
                 "dimension", "study_type", "application", "medical_application")
                if st.get(k)}
        lines.append(f"  - {cid} | {json.dumps(tags, ensure_ascii=False)}")
    return "\n".join(lines)


def _case_bc_schema(case: dict) -> dict:
    """提取案例的 bc_schema_mapping（整合时只喂这块，不喂 expert_judgments 全文）。"""
    return case.get("bc_schema_mapping", {}) or {}


def case_bc_schemas(cases) -> str:
    """top-k 案例的 bc_schema_mapping 精简 → 文本（Step 4 LLM 整合的事实锚点）。"""
    if not cases:
        return "（无匹配案例）"
    blocks = []
    for i, c in enumerate(cases, 1):
        cid = c.get("case_id", "?") if isinstance(c, dict) else c.case_id
        mapping = _case_bc_schema(c) if isinstance(c, dict) else \
            (c.bc_schema_mapping or {})
        blocks.append(f"### 案例 {i}: {cid}\n"
                      f"{json.dumps(mapping, ensure_ascii=False, indent=1)}")
    return "\n".join(blocks)


def fields_by_layer_text(fields_by_layer: dict[str, list]) -> str:
    """每层字段建议（Step 3 骨架）→ 文本。

    GuidanceField 精简：key | label | kind | suggested_value | source_case | required。
    作为 Step 4 整合时的"代码侧保底骨架"，LLM 可参考但按物理判断组织。
    """
    if not fields_by_layer:
        return "（无字段骨架）"
    lines = ["代码侧字段骨架（参考，LLM 可按物理判断组织最终输出）："]
    for ls in LAYERS:
        fields = fields_by_layer.get(ls.key, []) or []
        if not fields:
            continue
        lines.append(f"[{ls.key}]")
        for f in fields:
            star = "*" if f.required else " "
            lines.append(f"  {star} {f.key} | {f.label} | {f.kind.value if hasattr(f.kind, 'value') else f.kind}"
                         f" | 建议: {f.suggested_value or '—'}"
                         f" | 来源: {f.source_case}"
                         f" | 置信度: {f.confidence}")
    return "\n".join(lines)


# ── Step 1: LLM 理解 prompt ────────────────────────────────

_INTENT_JSON_SCHEMA = """{
  "physics_domain": "heat_transfer",      // schema 枚举: heat_transfer|structural_mechanics|fluid_dynamics|electromagnetics|multiphysics
  "sub_domain": "anisotropic_conduction", // 自由字符串，贴近知识库风格（如 conjugate_heat_transfer）
  "study_type": "time_dependent",         // schema 枚举: stationary|time_dependent|frequency_transient|frequency_stationary|parametric
  "geometry_type": "layered_stack",       // 自由字符串，贴近知识库风格
  "dimension": "2D",                      // schema 枚举: 0D|1D|2D|2D_axisymmetric|3D
  "key_physics": ["各向异性导热", "瞬态热响应"],
  "search_directions": ["layered_stack"], // 1-3 个英文方向词，必须从下方"可检索词表"中选
  "missing_info": ["石墨烯面内/垂直导热系数"]  // 你判断的、需要用户后续确认的关键未知量
}"""


def build_understand_prompt(user_input: str, cases: list[dict]) -> str:
    """Step 1 理解 prompt：用户描述 → 结构化建模意图 + 检索方向词。

    角色：COMSOL 仿真专家（理解物理世界）。
    输入：用户描述 + 层级骨架 + 案例索引 + 可检索词表。
    输出：严格 JSON（ModelingIntent）。
    """
    words = kb_retrievable_words(cases)
    L = [
        "[SYSTEM] 你是 COMSOL 有限元仿真专家，理解物理世界。",
        "用户给出一段物理模型描述。你的任务：理解物理，转成 COMSOL 建模的结构化意图。",
        "只输出一个 JSON 对象，不要任何其他文字、解释或代码块标记。",
        "",
        "输出 JSON 格式（字段说明）：",
        _INTENT_JSON_SCHEMA,
        "",
        "约束：",
        "  - physics_domain / study_type / dimension 必须用给定枚举值；无法确定时选最接近的并标注。",
        "  - search_directions 用于引导案例库检索，必须从下列'可检索词表'中选（可组合 1-3 个）：",
        "      " + ("、".join(words) if words else "（无）"),
        "  - missing_info：你判断模型还需要用户补充的关键物理量（如材料导热系数、热源功率、环境温度）。",
        "",
        layer_blueprint(),
    ]
    user = f"用户模型描述：\n{user_input}"
    return "\n".join(L) + "\n\n" + user


# ── Step 4: LLM 整合 prompt ────────────────────────────────

_SUGGESTION_VALUE_SCHEMA = """每个值字段统一为对象:
  {"value": 值, "source_case": "来自下方案例的 case_id（无依据时为 null）",
   "source": "kb | agent_inferred | user_specified",
   "confidence": "high | medium | low", "evidence": "该值的依据说明（中文）"}"""


def build_integrate_prompt(intent: dict, cases, fields_by_layer: dict[str, list]) -> str:
    """Step 4 整合 prompt：意图 + top-k 案例 bc_schema_mapping → 按层建模建议 JSON。

    角色：COMSOL 仿真专家（读案例分析整合）。
    输入：建模意图 + 检索返回的 top-k 案例（bc_schema_mapping）+ 代码侧字段骨架。
    输出：按 6 层组织的建模建议 JSON（每叶子值带来源标注）。
    """
    case_ids = []
    for c in (cases or []):
        cid = c.get("case_id", "?") if isinstance(c, dict) else c.case_id
        case_ids.append(cid)
    case_ids_txt = "、".join(case_ids) if case_ids else "（无）"

    L = [
        "[SYSTEM] 你是 COMSOL 有限元仿真专家。",
        "下面给出：1) 建模意图（LLM 已理解的物理方向）；2) 从知识库检索到的匹配案例"
        "（含 bc_schema_mapping）；3) 代码侧的字段骨架。",
        "你的任务：阅读这些案例，**整合**出适合用户模型的完整建模建议，按 COMSOL 建模顺序"
        "（overall→geometry→physics→material→boundary→solver）组织成 JSON。",
        "",
        "输出 JSON 格式：",
        '{"summary": "建模思路一句话（中文）",',
        ' "layers": {"overall": {...}, "geometry": {...}, "physics": {...}, "material": {...}, "boundary": {...}, "solver": {...}},',
        ' "missing_info": ["还需要用户确认的项"]}',
        "",
        _SUGGESTION_VALUE_SCHEMA,
        "",
        "每层内容自由组织（键名由你按物理判断取），但每个叶子值必须用上面的值对象结构：",
        "  - layers.overall: physics_domain / sub_domain / study_type / 关键物理描述",
        "  - layers.geometry: 几何类型 / 维度 / 关键尺寸与装配",
        "  - layers.physics: 物理接口（comsol_interface / equation_form / 耦合）",
        "  - layers.material: 各域材料 / 关键物性参数（k / rho / Cp 等）",
        "  - layers.boundary: 边界/域条件（feature_name / 作用边界 / 参数值）",
        "  - layers.solver: study_type / 时间设置 / 求解器 / 关注结果",
        "",
        "【幻觉防护·硬约束】",
        f"  1. source_case 必须来自下方案例之一：{case_ids_txt}。",
        "  2. 案例里有的值 → source='kb'，source_case=对应 case_id，可直接采纳。",
        "  3. 案例里没有、但物理上必要的值（如用户模型的特殊材料/尺寸）→ "
        "source='agent_inferred'，source_case=null，confidence 只能是 medium 或 low，"
        "必须附 evidence（为什么这样推断）。",
        "  4. 用户描述里明确给出的值 → source='user_specified'，source_case=null，evidence='用户提供'。",
        "  5. 严禁编造案例没有且无物理依据的参数值；不确定就放进 missing_info。",
        "",
        layer_blueprint(),
    ]
    user = [
        f"建模意图（Step 1 理解结果）：\n{json.dumps(intent, ensure_ascii=False, indent=1)}",
        f"检索到的匹配案例（bc_schema_mapping）：\n{case_bc_schemas(cases)}",
        f"代码侧字段骨架：\n{fields_by_layer_text(fields_by_layer)}",
    ]
    return "\n".join(L) + "\n\n" + "\n\n".join(user)
