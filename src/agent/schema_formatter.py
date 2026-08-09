"""
BC Schema 格式化器 — Agent A converging 阶段输出合法 JSON 实例
=================================================================
纯函数模块 (不 import scaffold, 避免循环依赖)。

职责:
  1. build_base_from_state : 从 SessionState 组装基础结构 (metadata / 空物理接口骨架)
  2. extract_llm_draft      : 从 LLM 方案文本中容错提取 JSON 草稿
  3. merge_draft            : 把 LLM 草稿中的 physics_interfaces / couplings / solver_settings
                             合并进 base
  4. validate_schema        : 用 schemas/bc_schema.json 校验实例, 返回 (valid, errors)
  5. finalize               : 补全缺失字段 (必填缺省 / annotated_parameter 补 source=default)
  6. build_bc_schema        : 主入口 — extract → build_base → merge → validate → finalize,
                             返回 (json_dict, warnings列表)

设计原则:
  - 校验失败不崩溃: 任何错误都收敛为 warnings 列表, 不抛异常
  - 保留 Agent A 的文字方案 (本模块只做附加产出, 不替代方案文本)
  - 顶层 required 字段 (schema_version, metadata, physics_interfaces) 始终补齐
"""

import copy
import datetime
import json
import re
from pathlib import Path
from typing import Any

import jsonschema

# ── 常量 ─────────────────────────────────────────────────

_SCHEMA_PATH = Path(__file__).resolve().parent.parent.parent / "schemas" / "bc_schema.json"
SCHEMA_VERSION = "1.0"
DEFAULT_TITLE = "COMSOL 边界条件配置"

_schema_cache: dict | None = None


# ── 1) build_base_from_state ─────────────────────────────

def build_base_from_state(state: Any) -> dict:
    """从 SessionState 组装基础结构。

    填充:
      - metadata.title / description   (从 _initial_input 推断场景)
      - metadata.user_query           (_initial_input)
      - metadata.matched_cases        (从 retrieved_judgments 提取来源案例去重)
      - metadata.reasoning_summary    (用户决策 + 检索/跳过摘要)
      - metadata.tags / generated_at  (schema 必填)
      - physics_interfaces            (空骨架, 物理判断由 LLM 草稿填充)

    参数:
      state: SessionState 或任何鸭子类型对象 (仅需 mentioned_factors,
             retrieved_judgments, user_choices, skipped_factors)
    """
    user_query = str(state.mentioned_factors.get("_initial_input", "") or "")

    # matched_cases: 从检索结果去重提取来源案例
    matched: list[str] = []
    for j in (state.retrieved_judgments or []):
        cid = (j.get("case_id") or "").strip()
        if cid and cid not in matched:
            matched.append(cid)

    # reasoning_summary: 简要推理路径
    parts: list[str] = []
    if matched:
        parts.append("参考案例: " + ", ".join(matched))
    choices = [c for c in (state.user_choices or []) if isinstance(c, dict)]
    if choices:
        choice_text = "; ".join(
            f"{c.get('factor','')}={c.get('choice','')}" for c in choices
        )
        parts.append("用户决策: " + choice_text)
    skipped = sorted(getattr(state, "skipped_factors", None) or set())
    if skipped:
        parts.append("用户跳过因子: " + ", ".join(skipped))
    if not parts:
        parts.append("Agent 结合用户描述与知识库检索结果生成 BC 方案")
    reasoning_summary = "；".join(parts)

    return {
        "schema_version": SCHEMA_VERSION,
        "metadata": {
            "title": _infer_title(user_query),
            "description": _infer_description(user_query),
            "tags": _infer_tags(user_query),
            "generated_at": _now_iso(),
            "user_query": user_query,
            "matched_cases": matched,
            "reasoning_summary": reasoning_summary,
        },
        "physics_interfaces": [],
    }


# ── 2) extract_llm_draft ────────────────────────────────

_JSON_FENCE_RE = re.compile(r"```(?:json|JSON)?[ \t]*\n?(.*?)```", re.DOTALL)
_ANY_FENCE_RE = re.compile(r"```.*?\n?(.*?)```", re.DOTALL)


def extract_llm_draft(text: str) -> dict | None:
    """从 LLM 方案文本中提取 JSON 草稿。

    容错策略 (依次尝试):
      1. ```json ... ``` 代码块
      2. 任意语言 ``` ... ``` 代码块
      3. 全文首尾花括号平衡扫描
      4. json.loads 失败时逐级修复 (去尾逗号 / 单引号 / None|True|False)

    返回解析出的 dict, 或 None (无任何可解析的 JSON 对象)。
    """
    if not text or not isinstance(text, str):
        return None

    candidates: list[str] = []
    for m in _JSON_FENCE_RE.finditer(text):
        candidates.append(m.group(1).strip())
    if not candidates:
        for m in _ANY_FENCE_RE.finditer(text):
            candidates.append(m.group(1).strip())
    candidates.append(_extract_balanced_json(text))

    for cand in candidates:
        if not cand:
            continue
        parsed = _parse_json_lenient(cand)
        if isinstance(parsed, dict):
            return parsed
    return None


def _extract_balanced_json(text: str) -> str:
    """从全文截取第一个 '{' 到与之配平的 '}' 的片段 (忽略字符串内花括号)。"""
    start = text.find("{")
    if start == -1:
        return ""
    depth = 0
    in_str = False
    esc = False
    for i in range(start, len(text)):
        ch = text[i]
        if esc:
            esc = False
            continue
        if ch == "\\":
            esc = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return text[start:]


def _parse_json_lenient(s: str) -> Any:
    """逐步降级解析 JSON: 原始 → 去尾逗号 → 单引号转双引号 → None/True/False 归一。"""
    attempts = [s]
    no_trailing = re.sub(r",\s*([}\]])", r"\1", s)
    attempts.append(no_trailing)
    attempts.append(re.sub(r"'", '"', no_trailing))
    normalized = (
        attempts[-1]
        .replace("None", "null")
        .replace("True", "true")
        .replace("False", "false")
    )
    attempts.append(normalized)

    for a in attempts:
        try:
            obj = json.loads(a)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            return obj
    return None


# ── 3) merge_draft ──────────────────────────────────────

def merge_draft(base: dict, draft: dict | None) -> dict:
    """把 LLM 草稿中的内容合并进 base。

    合并规则:
      - metadata 字段 (title/description/user_query/matched_cases/reasoning_summary)
        若草稿提供了非空值则覆盖
      - physics_interfaces / couplings / global_solver_settings / global_mesh_hints
        若草稿提供了则覆盖 base 的对应字段

    返回合并后的新 dict (不修改入参)。
    """
    merged = copy.deepcopy(base)
    d = draft or {}
    if not isinstance(d, dict):
        return merged

    # metadata 覆盖
    dmd = d.get("metadata") or {}
    if isinstance(dmd, dict):
        md = merged["metadata"]
        for key in ("title", "description", "user_query", "matched_cases", "reasoning_summary"):
            val = dmd.get(key)
            if val not in (None, ""):
                md[key] = val
        d_tags = dmd.get("tags")
        if isinstance(d_tags, dict) and d_tags:
            md["tags"] = {**md.get("tags", {}), **d_tags}

    # 结构字段覆盖 (草稿提供的优先)
    for key in ("physics_interfaces", "couplings", "global_solver_settings", "global_mesh_hints"):
        val = d.get(key)
        if isinstance(val, (list, dict)) and val:
            merged[key] = copy.deepcopy(val)

    return merged


# ── 4) validate_schema ──────────────────────────────────

def _load_schema() -> dict:
    """加载 schemas/bc_schema.json (缓存, 只读一次)。"""
    global _schema_cache
    if _schema_cache is None:
        with open(_SCHEMA_PATH, "r", encoding="utf-8") as fp:
            _schema_cache = json.load(fp)
    return _schema_cache


def validate_schema(instance: dict) -> tuple[bool, list[str]]:
    """用 jsonschema (draft-07) 校验实例。

    返回:
      (valid, errors) — valid 为 True 时 errors 为空列表。
      失败不抛异常: 所有校验错误收集为字符串列表。
    """
    if not isinstance(instance, dict):
        return False, ["实例不是 JSON 对象"]
    schema = _load_schema()
    validator = jsonschema.Draft7Validator(schema)
    errors = [f"{e.json_path}: {e.message}" for e in validator.iter_errors(instance)]
    return (len(errors) == 0, errors)


# ── 5) finalize ─────────────────────────────────────────

def finalize(instance: dict, warnings: list[str] | None = None) -> dict:
    """补全缺失字段, 使实例尽量满足 schema。

    - 顶层 required (schema_version / metadata / physics_interfaces) 补齐
    - metadata 必填 (title / tags / generated_at) 填默认
    - physics_interfaces 为空时插入一个空接口骨架 (满足 minItems:1)
    - 每个 physics_interface 的 required (tag/comsol_interface/domain/boundary_conditions) 补齐
    - 每个 boundary_condition 的 required (feature_name/selections/parameters) 补齐,
      selections.names 至少 1 项
    - 每个 annotated_parameter (含 expression 的字典) 缺 source → 补 "default";
      有 numeric_value/value+unit 但缺 expression → 合成 COMSOL 表达式
    - couplings 各 required 字段 / global_solver_settings.study_type 补齐

    返回补全后的 dict (原地修改并返回)。
    """
    if warnings is None:
        warnings = []
    inst = instance if isinstance(instance, dict) else {}

    # 顶层
    inst.setdefault("schema_version", SCHEMA_VERSION)

    md = inst.setdefault("metadata", {})
    if not isinstance(md, dict):
        md = inst["metadata"] = {}
    md.setdefault("title", DEFAULT_TITLE)
    md.setdefault("description", "")
    md.setdefault("tags", {})
    md.setdefault("generated_at", _now_iso())
    md.setdefault("user_query", "")
    md.setdefault("matched_cases", [])
    md.setdefault("reasoning_summary", "")
    if not isinstance(md["tags"], dict):
        md["tags"] = {}

    # physics_interfaces
    if "physics_interfaces" not in inst or not isinstance(inst["physics_interfaces"], list):
        inst["physics_interfaces"] = []
    if not inst["physics_interfaces"]:
        inst["physics_interfaces"].append(_empty_interface())
        warnings.append("physics_interfaces 为空, 已插入空接口骨架 (comsol_interface 需人工补填)")

    for pi in inst["physics_interfaces"]:
        if not isinstance(pi, dict):
            continue
        pi.setdefault("tag", "p1")
        pi.setdefault("comsol_interface", "")
        pi.setdefault("domain", "heat_transfer")
        if "boundary_conditions" not in pi or not isinstance(pi["boundary_conditions"], list):
            pi["boundary_conditions"] = []
        for bc in pi["boundary_conditions"]:
            if not isinstance(bc, dict):
                continue
            bc.setdefault("feature_name", "")
            sel = bc.setdefault("selections", {})
            if not isinstance(sel, dict):
                sel = bc["selections"] = {}
            if "names" not in sel or not isinstance(sel["names"], list) or not sel["names"]:
                sel["names"] = [""]  # 满足 minItems:1
            if "parameters" not in bc or not isinstance(bc["parameters"], dict):
                bc["parameters"] = {}
        _synthesize_expressions(pi)
        _ensure_sources(pi, warnings)

    # couplings
    if isinstance(inst.get("couplings"), list):
        for c in inst["couplings"]:
            if not isinstance(c, dict):
                continue
            c.setdefault("from_tag", "")
            c.setdefault("to_tag", "")
            c.setdefault("coupling_type", "")
            c.setdefault("direction", "one_way")
            _ensure_sources(c, warnings)

    # global_solver_settings
    gss = inst.get("global_solver_settings")
    if isinstance(gss, dict):
        gss.setdefault("study_type", "stationary")

    return inst


def _empty_interface() -> dict:
    """最小可用的空物理接口骨架。"""
    return {
        "tag": "p1",
        "comsol_interface": "",
        "domain": "heat_transfer",
        "boundary_conditions": [],
    }


def _synthesize_expressions(obj: Any) -> None:
    """为"参数值字典"合成 expression 字段。

    若字典含 numeric_value/value 且可配 unit, 但没有 expression,
    则按 COMSOL 表达式惯例合成, 如 {22, 'V'} → '22[V]'。
    """
    if isinstance(obj, dict):
        if "expression" not in obj and ("numeric_value" in obj or "value" in obj):
            unit = obj.get("unit") or ""
            nv = obj.get("numeric_value", obj.get("value", ""))
            obj["expression"] = f"{nv}[{unit}]" if unit else str(nv)
        for v in obj.values():
            _synthesize_expressions(v)
    elif isinstance(obj, list):
        for v in obj:
            _synthesize_expressions(v)


def _ensure_sources(obj: Any, warnings: list[str]) -> None:
    """为缺失 source 的 annotated_parameter 补 source=default。

    判定依据: 含 "expression" 键的字典即为 annotated_parameter
    (source_info / mode_selector 等均无 expression, 不会被误改)。
    """
    if isinstance(obj, dict):
        if "expression" in obj:
            if "source" not in obj:
                obj["source"] = "default"
                warnings.append(f"参数 {obj.get('expression', '')!r} 缺少 source, 已补为 default")
            if not isinstance(obj.get("expression"), str):
                obj["expression"] = ""
        for v in obj.values():
            _ensure_sources(v, warnings)
    elif isinstance(obj, list):
        for v in obj:
            _ensure_sources(v, warnings)


# ── 6) build_bc_schema (主入口) ─────────────────────────

def build_bc_schema(text: str, state: Any) -> tuple[dict, list[str]]:
    """主入口: 把 LLM 方案文本 + SessionState 组装成符合 bc_schema 的 JSON 实例。

    流程: extract → build_base → merge → validate (预) → finalize → validate (后)

    参数:
      text:  Agent A converging 阶段的方案文本 (含可选的 ```json 代码块草稿)
      state: SessionState (提供 metadata 信息与检索/决策记录)

    返回:
      (json_dict, warnings)
        json_dict: 已补全的 BC Schema 实例 (字典)
        warnings:  字符串列表 — 提取失败 / schema 校验错误 / 补全说明。
                   校验失败不抛异常, 所有问题都收敛为 warnings。
    """
    warnings: list[str] = []

    # 1) 提取草稿
    draft = extract_llm_draft(text)
    if draft is None:
        warnings.append("LLM 方案文本中未找到可解析的 JSON 草稿, 已用空草稿构建骨架")
        draft = {}

    # 2) 组装基础 + 合并
    base = build_base_from_state(state)
    merged = merge_draft(base, draft)

    # 3) 预校验 (报告草稿自身的错误, 不阻断)
    pre_valid, pre_errors = validate_schema(merged)
    if not pre_valid:
        for err in pre_errors[:10]:
            warnings.append(f"JSON 校验 (补全前): {err}")

    # 4) 补全
    finalized = finalize(merged, warnings)

    # 5) 后校验 (报告补全后仍存在的问题)
    post_valid, post_errors = validate_schema(finalized)
    if not post_valid:
        for err in post_errors[:10]:
            warnings.append(f"JSON 校验 (补全后仍): {err}")

    return finalized, warnings


# ── 内部推断辅助 ───────────────────────────────────────

def _infer_title(user_query: str) -> str:
    """从用户描述推断模型标题。"""
    q = (user_query or "").strip()
    if not q:
        return DEFAULT_TITLE
    short = q if len(q) <= 40 else q[:40] + "…"
    return f"{short} 边界条件配置"


def _infer_description(user_query: str) -> str:
    """从用户描述生成模型说明。"""
    q = (user_query or "").strip()
    if not q:
        return "Agent A 生成的 COMSOL 边界条件配置。"
    return f"用户场景: {q}。由 Agent A 根据知识库检索与用户确认生成的边界条件方案。"


def _infer_tags(user_query: str) -> dict:
    """根据用户描述关键词推断场景标签 (physics_domain 等)。"""
    q = (user_query or "").lower()
    domains: set[str] = set()
    if any(k in q for k in ("热", "温", "加热", "散热", "冷却", "消融", "热敷", "凝固")):
        domains.add("heat_transfer")
    if any(k in q for k in ("流体", "流场", "入口", "出口", "流速", "层流", "湍流", "风", "水冷")):
        domains.add("fluid_dynamics")
    if any(k in q for k in ("结构", "应力", "应变", "变形", "力学", "载荷")):
        domains.add("structural_mechanics")
    if any(k in q for k in ("电磁", "微波", "天线", "频域", "射频", "介电", "静电场", "电压")):
        domains.add("electromagnetics")

    if len(domains) >= 2:
        physics_domain = "multiphysics"
    elif len(domains) == 1:
        physics_domain = next(iter(domains))
    else:
        physics_domain = "multiphysics"
    return {"physics_domain": physics_domain}


def _now_iso() -> str:
    """当前 UTC 时间, ISO 8601 (Z 结尾, 满足 format: date-time)。"""
    return (
        datetime.datetime.now(datetime.timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )
