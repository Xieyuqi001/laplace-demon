"""
单元测试: BC Schema 格式化器 (schema_formatter)
================================================
覆盖:
  1. build_base_from_state  从模拟 state 生成正确的 metadata
  2. extract_llm_draft      从带 json 代码块的文本提取成功 (含容错)
  3. validate_schema        对合法实例返回 valid=True
  4. validate_schema        对缺字段实例返回 valid=False 且 errors 非空
  5. build_bc_schema        端到端: 模拟 state + LLM 草稿 → 输出合法 JSON
  6. finalize               补全缺失 source=default / 合成 expression

运行:
  python -X utf8 -m pytest src/agent/test_schema_formatter.py -v
"""

import os
import sys

# 保证项目根目录可导入
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.agent.schema_formatter import (
    build_base_from_state,
    extract_llm_draft,
    merge_draft,
    validate_schema,
    finalize,
    build_bc_schema,
)
from src.agent.state import SessionState


# ── 测试夹具 ────────────────────────────────────────────

def _make_state() -> SessionState:
    """构造一个处于 converging 后期状态的模拟 SessionState。"""
    state = SessionState("肝肿瘤射频消融,探针插入后加热")
    state.retrieved_judgments.append({"case_id": "tumor_ablation_001", "factor": "blood_perfusion"})
    state.retrieved_judgments.append({"case_id": "tumor_ablation_001", "factor": "temperature_boundary"})  # 去重测试
    state.retrieved_judgments.append({"case_id": "microwave_therapy_001", "factor": "antenna"})
    state.user_choices.append({
        "factor": "blood_perfusion_parameters",
        "choice": "5e-4[1/s]",
        "challenged": False,
        "confirmed": True,
    })
    state.skipped_factors.add("skin_thickness")
    return state


VALID_DRAFT_TEXT = """根据以上分析,建议的 BC 方案如下。

```json
{
  "physics_interfaces": [
    {
      "tag": "ht",
      "comsol_interface": "HeatTransfer",
      "domain": "heat_transfer",
      "boundary_conditions": [
        {
          "feature_name": "TemperatureBoundary",
          "selections": {"names": ["tissue_exterior"], "labels": ["组织外壁"]},
          "parameters": {
            "T0": {
              "expression": "37[degC]",
              "numeric_value": 37,
              "unit": "degC",
              "source": "agent_inferred",
              "evidence": "人体核心体温",
              "confidence": "high"
            }
          }
        }
      ]
    }
  ],
  "global_solver_settings": {"study_type": "stationary"}
}
```
"""


def _valid_instance() -> dict:
    """一个完整合法的 BC Schema 实例 (直接构造, 用于 validate_schema 正向测试)。"""
    return {
        "schema_version": "1.0",
        "metadata": {
            "title": "肝肿瘤射频消融边界条件配置",
            "description": "Bioheat 传热 + 电磁加热耦合",
            "tags": {"physics_domain": "multiphysics"},
            "generated_at": "2026-07-17T10:30:00Z",
            "user_query": "肝肿瘤射频消融,探针插入后加热",
            "matched_cases": ["tumor_ablation_001"],
            "reasoning_summary": "匹配案例 tumor_ablation_001",
        },
        "physics_interfaces": [
            {
                "tag": "ht",
                "comsol_interface": "HeatTransfer",
                "domain": "heat_transfer",
                "boundary_conditions": [
                    {
                        "feature_name": "TemperatureBoundary",
                        "selections": {"names": ["tissue_exterior"], "labels": ["组织外壁"]},
                        "rationale": "组织外壁固定体温",
                        "parameters": {
                            "T0": {
                                "expression": "37[degC]",
                                "numeric_value": 37,
                                "unit": "degC",
                                "source": "agent_inferred",
                                "evidence": "人体核心体温",
                                "confidence": "high",
                            }
                        },
                    }
                ],
            }
        ],
    }


# ── 1) build_base_from_state ─────────────────────────────

def test_build_base_from_state_metadata():
    state = _make_state()
    base = build_base_from_state(state)

    md = base["metadata"]
    assert md["user_query"] == "肝肿瘤射频消融,探针插入后加热"
    assert md["matched_cases"] == ["tumor_ablation_001", "microwave_therapy_001"]
    assert md["title"].endswith("边界条件配置")
    assert md["title"].startswith("肝肿瘤射频消融")
    assert md["tags"]["physics_domain"] == "multiphysics"  # 传热 + 电磁 → 多物理场
    assert "参考案例" in md["reasoning_summary"]
    assert "用户决策" in md["reasoning_summary"]
    assert "用户跳过因子" in md["reasoning_summary"]

    # schema 顶层必填字段齐全; physics_interfaces 是空骨架 (物理判断由 LLM 草稿填充)
    assert base["schema_version"] == "1.0"
    assert base["physics_interfaces"] == []


def test_build_base_from_state_empty_input():
    state = _make_state()
    base = build_base_from_state(state)
    assert base["metadata"]["title"]  # 不崩溃


# ── 2) extract_llm_draft ────────────────────────────────

def test_extract_llm_draft_from_json_fence():
    draft = extract_llm_draft(VALID_DRAFT_TEXT)
    assert draft is not None
    assert len(draft["physics_interfaces"]) == 1
    assert draft["physics_interfaces"][0]["tag"] == "ht"
    assert draft["physics_interfaces"][0]["comsol_interface"] == "HeatTransfer"


def test_extract_llm_draft_lenient_trailing_comma():
    # 尾逗号容错
    text = '```json\n{"physics_interfaces": [{"tag": "ht",},],}\n```'
    draft = extract_llm_draft(text)
    assert draft is not None
    assert draft["physics_interfaces"] == [{"tag": "ht"}]


def test_extract_llm_draft_lenient_single_quotes():
    # 单引号容错 (常见 LLM 输出)
    text = "```json\n{'physics_interfaces': [{'tag': 'ht'}]}\n```"
    draft = extract_llm_draft(text)
    assert draft is not None
    assert draft["physics_interfaces"][0]["tag"] == "ht"


def test_extract_llm_draft_no_block_balanced_braces():
    # 无代码块, 靠首尾花括号平衡扫描
    text = '其余说明 { "physics_interfaces": [ {"tag":"ht"} ] } 以上'
    draft = extract_llm_draft(text)
    assert draft is not None
    assert draft["physics_interfaces"][0]["tag"] == "ht"


def test_extract_llm_draft_none_for_plain_text():
    assert extract_llm_draft("纯文字方案,没有 JSON 内容") is None
    assert extract_llm_draft("") is None
    assert extract_llm_draft(None) is None


# ── 3/4) validate_schema ────────────────────────────────

def test_validate_schema_valid_instance():
    valid, errors = validate_schema(_valid_instance())
    assert valid is True
    assert errors == []


def test_validate_schema_missing_fields():
    invalid = {"schema_version": "1.0"}  # 缺 metadata / physics_interfaces
    valid, errors = validate_schema(invalid)
    assert valid is False
    assert errors  # 非空


def test_validate_schema_non_dict():
    valid, errors = validate_schema(["not", "a", "dict"])
    assert valid is False
    assert errors


# ── 5) build_bc_schema 端到端 ───────────────────────────

def test_build_bc_schema_end_to_end_valid():
    state = _make_state()
    json_dict, warnings = build_bc_schema(VALID_DRAFT_TEXT, state)

    assert isinstance(json_dict, dict)
    assert json_dict["schema_version"] == "1.0"
    assert json_dict["metadata"]["user_query"] == "肝肿瘤射频消融,探针插入后加热"
    assert len(json_dict["physics_interfaces"]) == 1
    assert json_dict["physics_interfaces"][0]["tag"] == "ht"
    assert json_dict["global_solver_settings"]["study_type"] == "stationary"

    # 输出必须通过 schema 校验
    valid, errors = validate_schema(json_dict)
    assert valid is True, f"build_bc_schema 输出未通过校验: {errors}"


def test_build_bc_schema_no_draft_falls_back_to_skeleton():
    state = _make_state()
    json_dict, warnings = build_bc_schema("只有文字方案, 没有 JSON 代码块", state)

    # 未找到草稿 → 提示警告, 但返回的实例仍结构完整、可通过校验 (空接口骨架)
    assert any("未找到可解析的 JSON 草稿" in w for w in warnings)
    assert len(json_dict["physics_interfaces"]) == 1  # finalize 插入的骨架
    valid, errors = validate_schema(json_dict)
    assert valid is True, f"骨架实例未通过校验: {errors}"


def test_build_bc_schema_returns_warnings_not_exception():
    # 草稿有非法 feature_name → 校验失败收敛为 warnings, 不抛异常
    bad_text = '```json\n{"physics_interfaces": [{"tag": "ht", "comsol_interface": "HeatTransfer", "domain": "heat_transfer", "boundary_conditions": [{"feature_name": "NotARealFeature", "selections": {"names": ["x"]}, "parameters": {}}]}]}\n```'
    state = _make_state()
    json_dict, warnings = build_bc_schema(bad_text, state)
    assert isinstance(warnings, list)
    assert isinstance(json_dict, dict)  # 不崩溃
    assert any("校验" in w for w in warnings)


# ── 6) finalize ─────────────────────────────────────────

def test_finalize_fills_missing_source_default():
    inst = {
        "schema_version": "1.0",
        "metadata": {"title": "t", "tags": {}, "generated_at": "2026-01-01T00:00:00Z"},
        "physics_interfaces": [
            {
                "tag": "ht",
                "comsol_interface": "HeatTransfer",
                "domain": "heat_transfer",
                "boundary_conditions": [
                    {
                        "feature_name": "TemperatureBoundary",
                        "selections": {"names": ["tissue"]},
                        "parameters": {"T0": {"expression": "37[degC]"}},
                    }
                ],
            }
        ],
    }
    out = finalize(inst)
    param = out["physics_interfaces"][0]["boundary_conditions"][0]["parameters"]["T0"]
    assert param["source"] == "default"


def test_finalize_synthesizes_expression():
    inst = {
        "schema_version": "1.0",
        "metadata": {},
        "physics_interfaces": [
            {
                "tag": "ht",
                "comsol_interface": "HeatTransfer",
                "domain": "heat_transfer",
                "boundary_conditions": [
                    {
                        "feature_name": "TemperatureBoundary",
                        "selections": {},
                        "parameters": {"T0": {"value": 22, "unit": "V", "source": "default"}},
                    }
                ],
            }
        ],
    }
    out = finalize(inst)
    param = out["physics_interfaces"][0]["boundary_conditions"][0]["parameters"]["T0"]
    assert param["expression"] == "22[V]"
    # 必填元数据补齐
    assert out["metadata"]["title"]
    assert out["metadata"]["generated_at"]


def test_finalize_empty_instance():
    out = finalize({})
    assert out["schema_version"] == "1.0"
    assert out["metadata"]["title"]
    assert out["metadata"]["generated_at"]
    assert out["physics_interfaces"]  # 骨架非空
    valid, errors = validate_schema(out)
    assert valid is True, "finalize(空 dict) 应产生合法骨架: " + ", ".join(errors)


# ── merge_draft 补充 ────────────────────────────────────

def test_merge_draft_overrides_and_preserves_metadata():
    base = build_base_from_state(_make_state())
    draft = {
        "metadata": {"title": "自定义标题"},
        "physics_interfaces": [{"tag": "ht", "comsol_interface": "HeatTransfer", "domain": "heat_transfer", "boundary_conditions": []}],
        "global_solver_settings": {"study_type": "time_dependent"},
    }
    merged = merge_draft(base, draft)
    assert merged["metadata"]["title"] == "自定义标题"  # 草稿覆盖
    assert merged["metadata"]["user_query"] == "肝肿瘤射频消融,探针插入后加热"  # base 保留
    assert merged["physics_interfaces"][0]["tag"] == "ht"
    assert merged["global_solver_settings"]["study_type"] == "time_dependent"
