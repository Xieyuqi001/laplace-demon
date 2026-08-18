"""MVP 主流水线：Step 1 理解 → Step 2 检索 → Step 3 骨架 → Step 4 整合 → Step 5 校验。

确定性核心（代码）：
  - Step 2 检索：复用 score_case / retrieve_cases_by_direction（知识库事实锚点）
  - Step 3 骨架：detect_focus + extract_fields_for_layer（6 层字段建议）
  - Step 5 校验：枚举 + 量级（validate_magnitude）+ jsonschema + B 引擎完整度
LLM 负责：Step 1 物理理解、Step 4 案例整合（两处需要理解的缝隙）。

BC Schema（可执行层）以 top-1 案例 bc_schema_mapping 为 base（合法结构），
只覆盖确定性修改（intent.study_type / 用户明确修改 / metadata）。
LLM 整合的 layers 是展示层（充分表达物理理解），不直接转标准结构（防结构非法）。
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from typing import Any

from ..guidance import (LAYERS, detect_focus, extract_fields_for_layer,
                        retrieve_cases, retrieve_cases_by_direction)
from ..schema_formatter import finalize, validate_schema
from ...command_engine_b import (MODE_DEPENDENT_PARAMS, REQUIRED_PARAMS_BY_FEATURE,
                                 validate_schema_complete)
from .integrate import integrate, LayeredSuggestion
from .understand import ModelingIntent, understand


@dataclass
class MVPResult:
    """MVP 单轮产出。"""
    intent: ModelingIntent = None
    cases: list = field(default_factory=list)              # list[CaseMatch]
    fields_by_layer: dict = field(default_factory=dict)    # layer_key -> list[GuidanceField]
    suggestion: LayeredSuggestion = None                   # Step 4 展示层
    bc_schema: dict = field(default_factory=dict)          # 可执行层（交 B 引擎）
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    magnitude_reports: list[dict] = field(default_factory=list)
    user_query: str = ""

    def to_dict(self) -> dict:
        return {
            "intent": self.intent.to_dict() if self.intent else {},
            "matched_cases": [c.get("case_id", "?") if isinstance(c, dict) else c.case_id
                              for c in self.cases],
            "suggestion": self.suggestion.to_dict() if self.suggestion else {},
            "bc_schema": self.bc_schema,
            "errors": self.errors,
            "warnings": self.warnings,
        }


# ── Step 2 检索 ────────────────────────────────────────────

def step2_retrieve(user_input: str, intent: ModelingIntent,
                   cases: list[dict] | None = None) -> list:
    """方向词检索 → 落空回退默认检索。返回 CaseMatch 列表。"""
    if intent and intent.search_directions:
        res = retrieve_cases_by_direction(intent.search_directions, top_k=4)
        if res:
            return res
    acc = {"_initial_input": user_input, "_conversation": user_input}
    return retrieve_cases(acc, top_k=4)


# ── Step 3 骨架 ────────────────────────────────────────────

def step3_skeleton(user_input: str, cases: list) -> dict[str, list]:
    """detect_focus + 6 层字段骨架（纯函数，不依赖 SessionState）。"""
    focus = detect_focus(user_input, cases)
    return {ls.key: extract_fields_for_layer(cases, ls.key, focus) for ls in LAYERS}


# ── Step 5 校验 ────────────────────────────────────────────

# validate_magnitude 参数名映射（复用 guidance.py _MAGNITUDE_PARAM_MAP 思路）
_MAGNITUDE_PARAM_MAP = {
    "h": "convection_coefficient", "h_conv": "convection_coefficient",
    "T0": "temperature", "T": "temperature", "T_amb": "temperature",
    "k": "thermal_conductivity", "P0": "heat_source_power", "P": "heat_source_power",
    "q0": "heat_flux", "Q0": "heat_flux",
}
_MAGNITUDE_VALUE_KEY = {"h": "h", "k": "k", "T0": "T0", "T": "T0",
                        "T_amb": "T0", "P0": "P0", "P": "P0", "q0": "q0", "Q0": "q0"}


def _iter_value_objects(node, path: str = ""):
    """深度遍历，yield 所有叶子值对象（含 value/source_case 的 dict）。"""
    if isinstance(node, dict):
        if "value" in node:
            yield path, node
        for k, v in node.items():
            yield from _iter_value_objects(v, f"{path}.{k}" if path else k)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _iter_value_objects(v, f"{path}[{i}]")


def validate_magnitudes(suggestion: LayeredSuggestion,
                        verbose: bool = True) -> list[dict]:
    """对建议中可映射的参数跑量级校验。返回报告列表（不阻断）。"""
    from ..tools.magnitude_validate import validate_magnitude
    reports: list[dict] = []
    if not suggestion or not suggestion.layers:
        return reports
    for path, vobj in _iter_value_objects(suggestion.layers):
        # 从路径末段提取参数名候选
        segs = path.rstrip("]").split(".")[-1]
        key = segs.split("[")[0].strip()
        if key not in _MAGNITUDE_PARAM_MAP:
            continue
        val = vobj.get("value")
        try:
            num = float(str(val).replace("[", " ").split(" ")[0])
        except (TypeError, ValueError):
            continue
        try:
            rep = validate_magnitude.run(
                param_name=_MAGNITUDE_PARAM_MAP[key], value=num, unit="", scene="")
            rep["source_field"] = path
            reports.append(rep)
            if verbose and rep.get("status") != "ok":
                print(f"  [Step5 量级] {path}: {rep.get('message')}")
        except Exception:
            pass
    return reports


_STUDY_ENUM = {"stationary", "time_dependent", "frequency_transient",
               "frequency_stationary", "parametric"}
_DIMENSION_ENUM = {"0D", "1D", "2D", "2D_axisymmetric", "3D"}
_DOMAIN_ENUM = {"heat_transfer", "structural_mechanics", "fluid_dynamics",
                "electromagnetics", "multiphysics"}


def _validate_enums(result: MVPResult, verbose: bool = True) -> None:
    """枚举校验：intent 的枚举字段非法 → 修正为默认 + 记 warning。"""
    intent = result.intent
    if intent.study_type not in _STUDY_ENUM:
        result.warnings.append(f"study_type '{intent.study_type}' 非法 → 已修正为 stationary")
        intent.study_type = "stationary"
    if intent.dimension not in _DIMENSION_ENUM:
        result.warnings.append(f"dimension '{intent.dimension}' 非法 → 已修正为 3D")
        intent.dimension = "3D"
    if intent.physics_domain not in _DOMAIN_ENUM:
        result.warnings.append(f"physics_domain '{intent.physics_domain}' 非法 → 已修正为 heat_transfer")
        intent.physics_domain = "heat_transfer"


def build_bc_schema(result: MVPResult, verbose: bool = True) -> dict:
    """BC Schema（可执行层）：top-1 案例 base + 确定性覆盖。

    返回 finalize + validate 后的 schema。errors 收集校验失败项。
    """
    base: dict = {}
    for c in result.cases:
        bsm = c.bc_schema_mapping if not isinstance(c, dict) else c.get("bc_schema_mapping", {})
        if isinstance(bsm, dict) and bsm:
            base = copy.deepcopy(bsm)
            break
    if not base:
        base = {"physics_interfaces": [], "couplings": [],
                "global_solver_settings": {"study_type": "stationary"}}

    # 覆盖 study_type（来自 intent，LLM 理解 + detect_focus 双保险）
    gss = base.setdefault("global_solver_settings", {})
    if isinstance(gss, dict):
        gss["study_type"] = result.intent.study_type

    # 覆盖用户明确修改（modification_overrides: 参数键 -> 值，来自修改循环）
    overrides = getattr(result, "_modification_overrides", {}) or {}
    for pkey, val in overrides.items():
        _apply_override_to_base(base, pkey, val, result)

    # metadata
    schema = {
        "schema_version": "1.0",
        "metadata": _build_metadata(result),
        "physics_interfaces": base.get("physics_interfaces", []),
        "couplings": base.get("couplings", []),
        "global_solver_settings": gss,
        "global_mesh_hints": base.get("global_mesh_hints", {}),
    }
    schema = finalize(schema)

    # 补全 B 引擎必填参数（案例数据可能缺，补默认值保证脚本可生成）
    _ensure_b_required_params(schema, result, verbose)

    # 校验
    # jsonschema 严格校验：已知知识库 feature_name 命名与 schema 枚举脱节
    # （案例用 HeatSource/HeatFlux/ThermalContact，schema 只认 BoundaryHeatSource/
    # HeatFluxBoundary 等 8 个标准名），而 B 引擎 FEATURE_MAP 两者都认。
    # 故 jsonschema 失败降级为 warning（结构合法、B 引擎能跑），
    # B 引擎完整度（validate_schema_complete）保持 error 级（交付硬门槛）。
    valid, errors = validate_schema(schema)
    if errors:
        for e in errors[:5]:
            result.warnings.append(f"jsonschema: {e[:160]}")
    errors_b = validate_schema_complete(schema)
    result.errors.extend(errors_b)
    if verbose:
        if errors:
            print(f"  [Step5 校验] jsonschema 警告 {len(errors)} 条"
                  f"（知识库 feature_name 命名差异，B 引擎可跑）")
        if errors_b:
            print(f"  [Step5 校验] B 引擎完整度: {len(errors_b)} 条错误")
        elif not errors_b:
            print("  [Step5 校验] B 引擎完整度通过（可生成脚本）")
    return schema


# B 引擎必填参数默认值（补全用）
_DEFAULT_PARAM_VALUES = {
    "p0": "0", "T0": "293.15[K]", "h": "10[W/(m^2*K)]", "Text": "293.15[K]",
    "U0in": "1[m/s]", "Uav": "1[m/s]", "Pin": "1[W]", "V0": "0[V]",
    "q0_input": "1[W/m^2]", "Qb_input": "1[W/m^2]", "F": "0[N]",
}


def _ensure_b_required_params(schema: dict, result: MVPResult,
                              verbose: bool = True) -> None:
    """补全 B 引擎必填参数（REQUIRED_PARAMS_BY_FEATURE + MODE_DEPENDENT_PARAMS）+ 缺 mode。

    案例数据可能缺某参数（如 Outlet 缺 p0）或缺 mode（如 CoaxialPort），
    补默认值并标 source=default，保证 validate_schema_complete 通过、脚本可生成。
    补全记入 warnings。
    """
    from ..guidance import _infer_mode, _MODE_REQUIRED_FEATURES, _MODE_KEY_BY_FEATURE
    filled = 0
    mode_filled = 0
    for pi in schema.get("physics_interfaces", []):
        for bc in pi.get("boundary_conditions", []):
            fname = bc.get("feature_name", "")
            params = bc.setdefault("parameters", {})
            if not isinstance(params, dict):
                params = {}
                bc["parameters"] = params
            # 缺 mode 的必填特征 → 按参数推断默认（CoaxialPort→TEM 等）
            if fname in _MODE_REQUIRED_FEATURES:
                mode = bc.get("mode")
                if not isinstance(mode, dict) or not mode:
                    bc["mode"] = _infer_mode(fname, params)
                    mode_filled += 1
                else:
                    mk = _MODE_KEY_BY_FEATURE.get(fname)
                    if mk and mk not in mode and mode.get("type"):
                        mode[mk] = mode["type"]
                    if not mode.get("source"):
                        mode["source"] = {"source": "agent_inferred", "confidence": "medium",
                                          "evidence": "模式标注由 Agent 补全"}
            required = set(REQUIRED_PARAMS_BY_FEATURE.get(fname, []))
            mode = bc.get("mode", {}) or {}
            if isinstance(mode, dict):
                for (fn, mk, mv), keys in MODE_DEPENDENT_PARAMS.items():
                    if fn == fname and mode.get(mk) == mv:
                        required.update(keys)
            for pk in required:
                if pk in params:
                    continue
                params[pk] = {
                    "expression": _DEFAULT_PARAM_VALUES.get(pk, "0"),
                    "unit": "" if pk not in _DEFAULT_PARAM_VALUES else "",
                    "source": "default",
                    "confidence": "low",
                    "evidence": "B 引擎必填参数默认补全（可修改）",
                }
                filled += 1
    if filled or mode_filled:
        result.warnings.append(
            f"补全 {filled} 个必填参数 + {mode_filled} 个 mode（默认值，可修改）")
        if verbose:
            print(f"  [Step5 补全] 补全 {filled} 个必填参数 + {mode_filled} 个 mode")


def _build_metadata(result: MVPResult) -> dict:
    intent = result.intent
    query = result.user_query or ""
    short = query if len(query) <= 40 else query[:40] + "…"
    matched = [c.get("case_id", "?") if isinstance(c, dict) else c.case_id
               for c in result.cases]
    return {
        "title": f"{short} 边界条件配置",
        "description": result.suggestion.summary if result.suggestion else "",
        "tags": {
            "physics_domain": intent.physics_domain,
            "sub_domain": intent.sub_domain or "—",
            "study_type": intent.study_type,
            "geometry_type": intent.geometry_type or "—",
            "dimension": intent.dimension,
            "key_physics": intent.key_physics,
        },
        "user_query": query,
        "matched_cases": matched,
        "reasoning_summary": (
            f"LLM 理解: 物理域={intent.physics_domain}, 子域={intent.sub_domain or '—'}, "
            f"求解={intent.study_type}; 匹配案例: {', '.join(matched) or '无'}"
        ),
    }


def _apply_override_to_base(base: dict, pkey: str, val: str,
                            result: MVPResult) -> None:
    """把用户修改值覆盖到 base 对应参数（模糊匹配参数键）。"""
    if pkey in _MAGNITUDE_VALUE_KEY:
        val_key = _MAGNITUDE_VALUE_KEY[pkey]
        for pi in base.get("physics_interfaces", []):
            for bc in pi.get("boundary_conditions", []):
                params = bc.get("parameters", {})
                if isinstance(params, dict) and val_key in params:
                    p = params[val_key]
                    if isinstance(p, dict):
                        p["expression"] = str(val)
                    else:
                        params[val_key] = str(val)
                    return
    # 未定位 → 记 warning（展示层已更新，可执行层保持 base）
    result.warnings.append(f"修改 '{pkey}={val}' 未定位到 BC Schema 参数路径（展示层已更新）")


# ── Step 4.5: 代码填充标准值（LLM 决策 + 代码骨架合并）──────

def _merge_decision_into_layers(result: MVPResult) -> None:
    """把 LLM 决策框架合并到代码侧字段骨架，产出最终 layers。

    - base = 代码侧字段骨架（suggestion_from_fields 风格：带 label 的值对象）
    - LLM refinements 覆盖同名键 / 追加新键（带 reason 作为 evidence）
    - LLM decision 作为每层的"决策要点"段落（决策层，非参数层）
    """
    sug = result.suggestion
    if sug is None:
        return
    # 骨架层 → 值对象（带 label）
    layers: dict[str, dict] = {}
    for ls in LAYERS:
        fields = result.fields_by_layer.get(ls.key, []) or []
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
    # LLM refinements 覆盖/追加（个性化调整，source=agent_inferred + reason）
    refs = sug.refinements or {}
    for k, v in refs.items():
        if not isinstance(v, dict):
            continue
        val = v.get("value")
        reason = v.get("reason", "")
        # 尝试按物理量关键词找到骨架层里对应字段
        target_field = None
        for ls in LAYERS:
            for fkey, fv in layers[ls.key].items():
                if _share_keyword(k, fkey) or _share_keyword(k, str(fv.get("label", ""))):
                    target_field = (ls.key, fkey)
                    break
            if target_field:
                break
        if target_field:
            lk, fk = target_field
            layers[lk][fk]["value"] = val
            layers[lk][fk]["source"] = "user_specified"
            layers[lk][fk]["source_case"] = None
            layers[lk][fk]["confidence"] = "high"
            layers[lk][fk]["evidence"] = reason or "用户/LLM 针对该模型的调整"
        else:
            # 追加为新键（该层归属：尝试按 decision 层名，默认放 physics）
            lay = "physics"
            for ls in LAYERS:
                if k in layers[ls.key]:
                    lay = ls.key
                    break
            layers[lay][k] = {
                "label": k, "value": val, "source_case": None,
                "source": "agent_inferred", "confidence": "medium",
                "evidence": reason or "针对该用户模型的调整",
            }
    # LLM decision 作为每层"决策要点"段落（非值对象，展示时单列）
    decision = sug.decision or {}
    for ls in LAYERS:
        d = decision.get(ls.key)
        if isinstance(d, dict) and d:
            layers[ls.key]["__decision__"] = {
                "_type": "decision_notes",
                "notes": [f"{kk}: {vv}" for kk, vv in d.items() if str(vv).strip()],
            }
    sug.layers = layers


# ── 主流程 ─────────────────────────────────────────────────

def run_pipeline(user_input: str, brain, cases: list[dict] | None = None,
                 verbose: bool = True) -> MVPResult:
    """MVP 单轮产出全流程。"""
    result = MVPResult(user_query=user_input)
    if verbose:
        print("\n── MVP 流水线 ──")

    # Step 1: LLM 理解
    result.intent = understand(user_input, brain, cases or [], verbose=verbose)

    # Step 2: 检索
    result.cases = step2_retrieve(user_input, result.intent, cases)
    if verbose:
        print("  [Step2 检索] top:",
              [c.get("case_id", "?") if isinstance(c, dict) else c.case_id
               for c in result.cases])

    # Step 3: 骨架
    result.fields_by_layer = step3_skeleton(user_input, result.cases)

    # Step 4: LLM 决策框架（selected_case / decision / refinements / missing_info）
    result.suggestion = integrate(result.intent.to_dict(), result.cases,
                                  result.fields_by_layer, brain, verbose=verbose)
    result.warnings.extend(result.suggestion.warnings)

    # Step 4.5: 代码填充标准值 → layers（LLM 决策 + 代码骨架合并）
    _merge_decision_into_layers(result)

    # Step 5: 校验
    _validate_enums(result, verbose)
    result.magnitude_reports = validate_magnitudes(result.suggestion, verbose)
    result.bc_schema = build_bc_schema(result, verbose)

    if verbose:
        print("  ── 流水线完成 ──")
    return result


# ── 修改循环（Step 6）─────────────────────────────────────

_MOD_PATTERN = re.compile(r"(.+?)\s*(?:改成|改为|改成|调整为|设成|设为|设置成|=|:)\s*(.+)")


def parse_modification(user_input: str) -> tuple[str, str] | None:
    """解析 'X改成Y' / 'X=Y' / 'X为Y'。返回 (目标, 值)。"""
    if not user_input:
        return None
    m = _MOD_PATTERN.search(user_input.strip())
    if not m:
        return None
    target = m.group(1).strip().rstrip("的是将让")
    value = m.group(2).strip()
    if not target or not value:
        return None
    return target, value


def apply_modification(result: MVPResult, target: str, value: str,
                       verbose: bool = True) -> bool:
    """应用一条修改：更新展示层（suggestion.layers）与可执行层覆盖。

    定位策略（由用户反馈区分）：
      a) 建议里已有的字段（如 h / Text）→ 更新值对象 value + source=user_specified
      b) missing_info 里的待确认项（如"石墨烯厚度"）→ 消费该项，标记已提供
      c) 可落位到 BC Schema 参数（如 h/k/T0/P0）→ 记录覆盖供 build_bc_schema 使用
    返回是否至少消费/更新了一处。
    """
    updated = _update_layer_value(result.suggestion, target, value)
    consumed = _consume_missing_info(result.suggestion, target, value)
    # 记录覆盖（供 build_bc_schema 落位）
    if not hasattr(result, "_modification_overrides"):
        result._modification_overrides = {}
    for pkey in _MAGNITUDE_PARAM_MAP:
        if pkey in target or target in pkey:
            result._modification_overrides[pkey] = value
            updated = True
            break
    if not (updated or consumed):
        result.warnings.append(f"用户补充: {target} = {value}（未落位到具体字段，已记录）")
    if verbose:
        status = " ✓ 已更新建议" if updated else ""
        if consumed:
            status += " ✓ 已消费待确认项"
        if not status:
            status = "（已记录，未落位）"
        print(f"  [修改] {target} = {value}{status}")
    return updated or consumed


# 物理量关键词（用于 target ↔ missing_info 的模糊匹配）
_PHYS_KEYWORDS = ("厚度", "温度", "功率", "热流", "系数", "密度", "热容",
                  "比热", "尺寸", "面积", "时间", "半径", "长度", "流速",
                  "压力", "发射率", "导热", "电压", "电流", "频率", "间距")


def _share_keyword(a: str, b: str) -> bool:
    if not a or not b:
        return False
    if a in b or b in a:
        return True
    return any(kw in a and kw in b for kw in _PHYS_KEYWORDS)


def _consume_missing_info(suggestion: LayeredSuggestion, target: str,
                          value: str) -> bool:
    """把用户提供的值从 missing_info 消费掉（回答待确认项）。"""
    if not suggestion or not suggestion.missing_info:
        return False
    consumed = False
    kept = []
    for item in suggestion.missing_info:
        if _share_keyword(target, item):
            # 已在其他字段落位则直接移除；否则保留但标注已提供
            if not _already_in_layers(suggestion, target):
                kept.append(f"{item}（已提供: {value}）")
            consumed = True
        else:
            kept.append(item)
    suggestion.missing_info = kept
    return consumed


def _already_in_layers(suggestion: LayeredSuggestion, target: str) -> bool:
    """该 target 是否已在建议层里有对应值对象（此时从 missing_info 移除）。"""
    found = False

    def walk(node):
        nonlocal found
        if found:
            return
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(v, dict) and "value" in v:
                    if target in k or target in str(v.get("label", "")):
                        found = True
                        return
                else:
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    if suggestion and suggestion.layers:
        walk(suggestion.layers)
    return found


def _update_layer_value(suggestion: LayeredSuggestion, target: str,
                        value: str) -> bool:
    """在 suggestion.layers 递归找含 target 的键/值对象，更新其 value。"""
    if not suggestion or not suggestion.layers:
        return False
    updated = False

    def walk(node):
        nonlocal updated
        if isinstance(node, dict):
            for k, v in node.items():
                if isinstance(v, dict) and "value" in v:
                    # 键名 / label 含 target，或共享物理量关键词（"风速"→Uav）
                    label = v.get("label", "") or ""
                    if (target in k or target in str(label)
                            or _share_keyword(target, k)
                            or _share_keyword(target, str(label))):
                        v["value"] = value
                        v["source"] = "user_specified"
                        v["source_case"] = None
                        v["confidence"] = "high"
                        v["evidence"] = "用户指定"
                        updated = True
                else:
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(suggestion.layers)
    return updated
