"""MVP Agent 单测：JSON 容错 / 枚举校验 / 来源标注降级 / 检索回退 / 修改解析。

运行: python -m pytest src/agent/test_mvp.py -v
"""

import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.agent.mvp.understand import (ModelingIntent, normalize_intent,
                                      parse_llm_json)
from src.agent.mvp.integrate import normalize_suggestion
from src.agent.mvp.pipeline import (MVPResult, _validate_enums,
                                    parse_modification, step2_retrieve,
                                    _consume_missing_info, _share_keyword)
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


# ── 3. 来源标注降级（幻觉防护）─────────────────────────────

def test_suggestion_source_case_not_in_top_k():
    top_ids = {"chip_cooling_001", "heat_sink_conjugate_001"}
    obj = {
        "summary": "t",
        "layers": {
            "boundary": {
                "h": {"value": 10, "source_case": "made_up_case_999",
                      "source": "kb", "confidence": "high", "evidence": "e"}
            }
        },
    }
    sug = normalize_suggestion(obj, top_ids)
    h = sug.layers["boundary"]["h"]
    assert h["source"] == "agent_inferred"      # 降级
    assert h["source_case"] is None
    assert h["confidence"] == "medium"          # high → medium 上限


def test_suggestion_kb_without_case():
    obj = {"layers": {"solver": {"study_type": {
        "value": "stationary", "source_case": None,
        "source": "kb", "confidence": "high", "evidence": "e"}}}}
    sug = normalize_suggestion(obj, {"x"})
    assert sug.layers["solver"]["study_type"]["source"] == "agent_inferred"


def test_suggestion_valid_kb_kept():
    obj = {"layers": {"boundary": {"h": {
        "value": 10, "source_case": "chip_cooling_001",
        "source": "kb", "confidence": "high", "evidence": "e"}}}}
    sug = normalize_suggestion(obj, {"chip_cooling_001"})
    assert sug.layers["boundary"]["h"]["source"] == "kb"
    assert sug.layers["boundary"]["h"]["source_case"] == "chip_cooling_001"


def test_suggestion_bad_json():
    sug = normalize_suggestion(None, {"a"})
    assert sug.warnings
    assert sug.layers == {}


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
