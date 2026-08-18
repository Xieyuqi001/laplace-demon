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
    """top-k 案例的 bc_schema_mapping 精简 → 文本（Step 4 LLM 整合的事实锚点）。

    工业 RAG 分层信息密度：只给"决策所需"的要点，不给全量参数。
      - 接口: tag | comsol_interface | equation_form | domain | 耦合
      - 每接口 BC: feature_name | type | 作用(selections) | 关键参数名(前3)
    标准参数值由代码从案例/模型树填充，LLM 只需判断方向与取舍。
    """
    if not cases:
        return "（无匹配案例）"
    blocks = []
    for i, c in enumerate(cases, 1):
        cid = c.get("case_id", "?") if isinstance(c, dict) else c.case_id
        mapping = _case_bc_schema(c) if isinstance(c, dict) else \
            (c.bc_schema_mapping or {})
        lines = [f"### 案例 {i}: {cid}"]
        st = (c.get("scene_tags", {}) if isinstance(c, dict) else
              (c.scene_tags or {}))
        tags = {k: st.get(k) for k in ("physics_domain", "sub_domain", "study_type",
                                       "geometry_type", "application")
                if st.get(k)}
        if tags:
            lines.append(f"场景: {json.dumps(tags, ensure_ascii=False)}")
        # 接口精简
        for pi in mapping.get("physics_interfaces", []):
            tag = pi.get("tag", "?")
            line = (f"  接口 {tag}: {pi.get('comsol_interface', '?')}"
                    f" | {pi.get('equation_form', '?')} | {pi.get('domain', '?')}")
            if pi.get("sub_domain"):
                line += f" | {pi['sub_domain']}"
            lines.append(line)
            # BC 精简：feature_name | type | 关键参数名(前3)
            for bc in pi.get("boundary_conditions", [])[:8]:
                fname = bc.get("feature_name", "?")
                btype = bc.get("type", "?")
                sel = bc.get("selections", {}) or {}
                names = sel.get("names") if isinstance(sel, dict) else None
                sel_txt = ("/" + ",".join(names[:2])) if names else ""
                params = bc.get("parameters", {}) or {}
                pkeys = list(params.keys())[:3]
                p_txt = ", ".join(pkeys) if pkeys else "无参数"
                lines.append(f"      - {fname} ({btype}{sel_txt}): 参数 {p_txt}")
        # 耦合精简
        for cp in mapping.get("couplings", [])[:3]:
            lines.append(f"  耦合: {cp.get('from_tag')}→{cp.get('to_tag')}"
                         f" [{cp.get('coupling_type', '?')} {cp.get('direction', '')}]".strip())
        # 求解精简
        gss = mapping.get("global_solver_settings", {}) or {}
        if gss.get("study_type"):
            lines.append(f"  求解: {gss.get('study_type')}"
                         + (f" | {gss.get('solver')}" if gss.get("solver") else ""))
        blocks.append("\n".join(lines))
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
        "【仿真要素自查清单】一个完整 COMSOL 仿真通常需要以下维度信息：",
        "  - 物理域（传热/流体/结构/电磁）与求解类型（稳态/瞬态/频域/参数扫描）",
        "  - 几何形状与尺寸（几维、形状、各部件尺寸、装配关系）",
        "  - 材料与物性参数（各域材料、导热系数/密度/热容等）",
        "  - 热源/载荷/激励（位置、类型、功率或数值）",
        "  - 边界条件（对流/恒温/绝缘/辐射等）与初始条件",
        "  - 关注结果（最高温度/温度场/热流/时间响应等）",
        "逐项对照用户描述自查：缺的项 → 放进 missing_info，让用户补充；",
        "**不要猜测补全**（尤其几何形状、材料、热源数值，猜错会误导用户）。",
        "只把描述里能合理确定的填进 JSON 字段。",
        "",
        layer_blueprint(),
    ]
    user = f"用户模型描述：\n{user_input}"
    return "\n".join(L) + "\n\n" + user


# ── Step 4: LLM 决策框架 prompt ────────────────────────────

_DECISION_SCHEMA = """{
  "summary": "建模思路一句话（中文）",
  "selected_case": "case_id",       // 你判断最贴合用户模型的案例（必须是下方案例之一；无则 null）
  "decision": {                     // 按 6 层的整合决策（每键 1-2 条要点，中文）
    "overall":  {"physics_domain": "...", "study_type": "...", "物理要点": "..."},
    "geometry": {"geometry_type": "...", "关键尺寸/装配": "..."},
    "physics":  {"interfaces": "...", "equation_form": "...", "耦合": "..."},
    "material": {"各域材料与关键物性": "..."},
    "boundary": {"关键边界条件": "...", "热源/载荷": "..."},
    "solver":   {"study_type": "...", "时间/频率设置": "...", "关注结果": "..."}
  },
  "refinements": {                  // 针对用户模型的个性化调整（区别于案例标准方案的差异）
    "key_or_参数": {"value": 值, "reason": "为什么针对该用户模型这样调整"},
    ...
  },
  "missing_info": ["还需要用户确认/补充的项"]
}"""


def build_integrate_prompt(intent: dict, cases, fields_by_layer: dict[str, list]) -> str:
    """Step 4 决策框架 prompt：意图 + 案例要点 + 字段骨架 → LLM 输出决策。

    角色：COMSOL 仿真专家（读案例做取舍判断）。
    输出：决策框架（selected_case + decision + refinements + missing_info）。
    注意：**不要求 LLM 复述参数值**——标准参数值由代码从知识库填充，
    LLM 的价值在"选哪个案例方向 + 针对用户模型的个性化调整 + 缺什么"。
    """
    case_ids = []
    for c in (cases or []):
        cid = c.get("case_id", "?") if isinstance(c, dict) else c.case_id
        case_ids.append(cid)
    case_ids_txt = "、".join(case_ids) if case_ids else "（无）"

    L = [
        "[SYSTEM] 你是 COMSOL 有限元仿真专家。",
        "下面给出：1) 建模意图（LLM 已理解的物理方向）；2) 检索到的匹配案例要点；"
        "3) 代码侧的字段骨架（标准参数值已由代码从知识库生成）。",
        "你的任务：阅读案例，**做取舍决策**——判断哪个案例方向最贴合用户模型、"
        "针对用户模型有哪些个性化调整、还缺什么信息。",
        "",
        "输出 JSON 格式（决策框架，不要复述所有参数值）：",
        _DECISION_SCHEMA,
        "",
        "要点：",
        "  - decision 每层给 1-2 条关键决策即可（选什么、为什么），用中文简述。",
        "  - refinements 只列**与案例标准方案不同的**调整（用户特有材料/尺寸/热源等）。",
        "    每个 value 可给出建议值，但不确定时写'待用户提供'，别编数值。",
        "  - selected_case 必须来自下方案例：{case_ids_txt}；没有贴合的就 null。",
        "  - missing_info：用户还没提供、但建模必需的项（如材料导热系数、几何尺寸、热源数值）。",
        "",
        "【幻觉防护】参数值标准由代码从案例填充，你只需判断方向与差异；"
        "不要编造案例里没有的数值，不确定的写'待用户提供'或进 missing_info。",
        "",
        layer_blueprint(),
    ]
    user = [
        f"建模意图（Step 1 理解结果）：\n{json.dumps(intent, ensure_ascii=False, indent=1)}",
        f"检索到的匹配案例（要点）：\n{case_bc_schemas(cases)}",
        f"代码侧字段骨架（标准参数值来源）：\n{fields_by_layer_text(fields_by_layer)}",
    ]
    return "\n".join(L) + "\n\n" + "\n\n".join(user)
