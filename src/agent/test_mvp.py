"""MVP Agent 单测：JSON 容错 / 枚举校验 / 来源标注降级 / 检索回退 / 修改解析。

运行: python -m pytest src/agent/test_mvp.py -v
"""

import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.agent.mvp.understand import (ModelingIntent, normalize_intent,
                                      parse_llm_json)
from src.agent.mvp.integrate import normalize_decision, suggestion_from_fields
from src.agent.mvp.pipeline import (MVPResult, _validate_enums,
                                    parse_modification, step2_retrieve,
                                    _consume_missing_info, _share_keyword,
                                    _merge_decision_into_layers)
from src.agent.mvp.integrate import LayeredSuggestion


# ── 1. LLM JSON 容错解析 ──────────────────────────────────

def test_parse_llm_json_direct():
    obj = parse_llm_json('{"a": 1, "b": "x"}')
    assert obj == {"a": 1, "b": "x"}


def test_parse_llm_json_codeblock():
    obj = parse_llm_json('```json\n{"a": 1}\n```')
    assert obj == {"a": 1}


def test_parse_llm_json_braces():
    obj = parse_llm_json('解释如下：{"a": 1} 完毕')
    assert obj == {"a": 1}


def test_parse_llm_json_bad():
    assert parse_llm_json(None) is None
    assert parse_llm_json("") is None
    assert parse_llm_json("这不是 JSON") is None
    assert parse_llm_json('{"a": 1') is None


# ── 2. 意图归一化（枚举校验 + 方向词过滤）──────────────────

def test_normalize_intent_enum_invalid():
    intent = normalize_intent({"study_type": "nonsense",
                               "dimension": "4D",
                               "physics_domain": "magic"}, cases=[])
    assert intent.study_type == "stationary"   # 非法 → 默认
    assert intent.dimension == "3D"
    assert intent.physics_domain == "heat_transfer"


def test_normalize_intent_valid_kept():
    intent = normalize_intent({"study_type": "time_dependent",
                               "dimension": "2D",
                               "physics_domain": "heat_transfer",
                               "sub_domain": "anisotropic_conduction",
                               "search_directions": ["heat_transfer", "thermal_contact_resistance"],
                               "missing_info": ["石墨烯导热系数"]}, cases=[])
    assert intent.study_type == "time_dependent"
    assert intent.dimension == "2D"
    assert intent.sub_domain == "anisotropic_conduction"
    assert "石墨烯导热系数" in intent.missing_info


def test_normalize_intent_none():
    intent = normalize_intent(None, cases=[])
    assert isinstance(intent, ModelingIntent)
    assert intent.study_type == "stationary"


# ── 3. 决策框架归一化（selected_case 合法性）────────────────

def test_decision_selected_case_not_in_top():
    norm = normalize_decision(
        {"summary": "t", "selected_case": "made_up_case_999",
         "decision": {"overall": {"physics_domain": "heat"}},
         "refinements": {}, "missing_info": []},
        {"chip_cooling_001"})
    assert norm["selected_case"] == ""           # 非法 → 置空
    assert norm["warnings"]                      # 记 warning


def test_decision_valid_selected_case():
    norm = normalize_decision(
        {"summary": "t", "selected_case": "chip_cooling_001",
         "decision": {"overall": {"physics_domain": "heat"}},
         "refinements": {}, "missing_info": []},
        {"chip_cooling_001"})
    assert norm["selected_case"] == "chip_cooling_001"


def test_decision_bad_json():
    norm = normalize_decision(None, {"a"})
    assert norm["warnings"]
    assert norm["decision"] == {}


# ── 3.5 代码填充标准值（骨架 + LLM 决策合并）────────────────

def test_merge_decision_into_layers():
    from src.agent.guidance import LAYERS
    from src.agent.mvp.integrate import LayeredSuggestion
    r = MVPResult(intent=ModelingIntent())
    r.fields_by_layer = {ls.key: [] for ls in LAYERS}
    # 造一个骨架字段
    from src.agent.guidance import GuidanceField, FieldKind, FieldStatus
    f = GuidanceField(key="boundary.ht.Inlet.0.Uav", label="入口平均流速",
                      layer="boundary", kind=FieldKind.VALUE,
                      path="physics_interfaces[0].boundary_conditions[0].parameters.Uav",
                      source_case="chip_cooling_001", suggested_value="1.5[m/s]",
                      confidence="high", required=True)
    r.fields_by_layer["boundary"] = [f]
    r.suggestion = LayeredSuggestion(
        summary="t", selected_case="chip_cooling_001",
        decision={"boundary": {"关键边界": "入口流速控制"}},
        refinements={"入口平均流速": {"value": "0.8[m/s]", "reason": "用户改风速"}},
    )
    _merge_decision_into_layers(r)
    layers = r.suggestion.layers
    assert layers["boundary"]["boundary.ht.Inlet.0.Uav"]["value"] == "0.8[m/s]"
    assert layers["boundary"]["boundary.ht.Inlet.0.Uav"]["source"] == "user_specified"
    # decision 要点段落
    assert layers["boundary"]["__decision__"]["_type"] == "decision_notes"


def test_suggestion_from_fields_has_label():
    from src.agent.guidance import LAYERS, GuidanceField, FieldKind
    f = GuidanceField(key="boundary.h", label="对流系数", layer="boundary",
                      kind=FieldKind.VALUE, path="x", source_case="chip_cooling_001",
                      suggested_value="10", confidence="high")
    sug = suggestion_from_fields({"boundary": [f]})
    v = sug.layers["boundary"]["boundary.h"]
    assert v["label"] == "对流系数"
    assert v["source"] == "kb"


# ── 4. 检索回退 ────────────────────────────────────────────

def test_step2_retrieve_fallback():
    intent = ModelingIntent(search_directions=["no_such_word_zzz"])
    res = step2_retrieve("芯片散热", intent)
    assert res, "方向词落空应回退默认检索"
    assert res[0].case_id  # 有实际案例返回


def test_step2_retrieve_direction():
    intent = ModelingIntent(search_directions=["chip_cooling"])
    res = step2_retrieve("芯片散热", intent)
    assert res


# ── 5. 枚举校验（修正 + warning）──────────────────────────

def test_validate_enums_fixes_invalid():
    r = MVPResult(intent=ModelingIntent(study_type="nonsense", dimension="4D"))
    _validate_enums(r)
    assert r.intent.study_type == "stationary"
    assert r.intent.dimension == "3D"
    assert any("非法" in w for w in r.warnings)


# ── 6. 修改解析与缺失项消费 ───────────────────────────────

def test_parse_modification():
    assert parse_modification("石墨烯厚度改成0.1mm") == ("石墨烯厚度", "0.1mm")
    assert parse_modification("h=10") == ("h", "10")
    assert parse_modification("没有修改内容") is None


def test_share_keyword():
    assert _share_keyword("石墨烯厚度", "各层厚度")
    assert _share_keyword("环境温度", "初始温度")
    assert _share_keyword("热源功率", "热源功率 P0")
    assert not _share_keyword("厚度", "发射率")


def test_consume_missing_info():
    sug = LayeredSuggestion(missing_info=["各层厚度 (m)", "初始温度 (K)"])
    assert _consume_missing_info(sug, "石墨烯厚度", "0.1mm")
    kept = [m for m in sug.missing_info if "已提供" in m]
    assert len(kept) == 1
    assert "0.1mm" in kept[0]


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-v"]))
