"""
单元测试: 分层引导 (guidance.py)
=================================
覆盖:
  1. 分层骨架固定顺序 (6 层 + 整体)
  2. retrieve_cases 对 chip 场景命中 chip_cooling_001
  3. detect_focus 关注点识别 (关键词 → study_type 锚定)
  4. extract_fields_for_layer 到参数级字段清单生成
  5. begin_layer / next_question (待问队列, 跳过已覆盖)
  6. parse_answer 白话 → 字段 (数值 / mode / 多字段)
  7. fallback_suggestion 保底 (知识库建议 + 来源标注)
  8. confirm_layer 层确认报告
  9. assemble_plan 汇总方案通过 B 引擎校验
  10. 端到端 dry-run 走完 6 层 → verifying → converging → output

运行:
  python -X utf8 -m pytest src/agent/test_guidance.py -v
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.agent import guidance
from src.agent.state import SessionState
from src.agent.schema_formatter import validate_schema
from src.command_engine_b import validate_schema_complete, generate_script

# ── 场景 ────────────────────────────────────────────────

CHIP_SCENE = "芯片散热 空气自然对流 环境25度 结温85度"
SKIN_SCENE = "我要做皮肤热敷贴的仿真,皮肤表面贴了一个 45°C 的发热贴,想知道皮肤内部温度分布"


def _acc():
    return {"_initial_input": CHIP_SCENE, "_conversation": CHIP_SCENE}


def _chip_cases():
    return guidance.retrieve_cases(_acc(), top_k=3)


def _chip_manual():
    cases = _chip_cases()
    focus = guidance.detect_focus(CHIP_SCENE, cases)
    return guidance.build_manual(_acc(), focus, cases, round_=0)


def _fill_all_layers_fallback(state):
    """用 fallback 建议值填满全部 6 层（模拟用户全程委托 KB 建议）。"""
    guidance.begin_session(state)
    for ls in guidance.LAYERS:
        ctx = guidance.begin_layer(state.manual, ls.key)
        state.layer_contexts[ctx.key] = ctx
        state.current_layer = ctx.key
        for key in guidance.pending_fields(ctx):
            f = ctx.field_map[key]
            sug = guidance.fallback_suggestion(f)
            state.field_values[key] = sug["value"]
            state.field_source[key] = {
                "source_case": f.source_case,
                "confidence": sug["confidence"],
                "evidence": sug["evidence"],
                "source": "agent_inferred",
            }
            guidance.mark_field_kb_suggested(ctx, key)
        guidance.confirm_layer(ctx, state)
        state.layer_done.append(ctx.key)
    return state


# ── 1) 分层骨架固定顺序 ─────────────────────────────────

def test_layers_fixed_order():
    assert [ls.key for ls in guidance.LAYERS] == [
        "overall", "geometry", "physics", "material", "boundary", "solver",
    ]
    # 索引连续 0..5
    assert [ls.index for ls in guidance.LAYERS] == [0, 1, 2, 3, 4, 5]


def test_layer_spec_metadata():
    assert guidance.LAYER_SPEC["overall"].title == "整体模型理解"
    assert guidance.LAYER_SPEC["solver"].goal  # 非空


# ── 2) 案例匹配 ─────────────────────────────────────────

def test_retrieve_cases_chip_hits_chip_cooling():
    cases = _chip_cases()
    assert cases, "chip 场景应命中至少一个案例"
    ids = [c.case_id for c in cases]
    assert "chip_cooling_001" in ids, f"chip 场景应命中 chip_cooling_001, 得到 {ids}"
    assert cases[0].score > 0


def test_score_case_increases_with_more_info():
    base = guidance.score_case(guidance.load_cases()[0], {"_initial_input": "芯片"})
    richer = guidance.score_case(
        guidance.load_cases()[0],
        {"_initial_input": "芯片 散热 翅片 空气 自然对流", "boundary.ht.P0": "5[W]"},
    )
    assert richer >= base


def test_domain_anchor_keeps_bioheat_on_top():
    """已确认子域 (bioheat_transfer) 锚定：皮肤场景不会被通用词带跑到芯片案例。"""
    acc = {"_initial_input": "皮肤热敷贴 温度分布", "overall.sub_domain": "bioheat_transfer"}
    cases = guidance.retrieve_cases(acc, top_k=3)
    assert cases[0].case_id in ("dielectric_probe_001", "microwave_therapy_001",
                                "tumor_ablation_001")
    # 芯片案例 (conjugate_heat_transfer) 不应因热/温度等通用词反超生物传热案例
    assert "chip_cooling_001" not in cases[0].case_id


def test_physics_extraction_for_top_case():
    """最高分案例的物理场接口结构应被抽取（含 tag / comsol_interface）。"""
    acc = {"_initial_input": "皮肤热敷贴 温度分布", "overall.sub_domain": "bioheat_transfer"}
    cases = guidance.retrieve_cases(acc, top_k=3)
    manual = guidance.build_manual(acc, None, cases)
    pfields = manual.fields_by_layer["physics"]
    assert pfields, "物理场层应至少抽到接口字段"
    keys = [f.key for f in pfields]
    assert any(k.startswith("physics.interface.") for k in keys)
    assert any(k.endswith(".tag") for k in keys)
    # 每个接口有落位路径
    for f in pfields:
        assert f.path


# ── 3) 关注点识别 ───────────────────────────────────────

def test_detect_focus_stationary():
    fp = guidance.detect_focus("芯片散热 最终温度会不会超过85度", _chip_cases())
    assert fp.study_type == "stationary"
    assert "最终温度" in fp.driver


def test_detect_focus_time_dependent():
    fp = guidance.detect_focus("长期运行 温度循环 会不会坏", _chip_cases())
    assert fp.study_type == "time_dependent"
    assert fp.concern


def test_detect_focus_frequency_transient():
    fp = guidance.detect_focus("2.45GHz 微波治疗", _chip_cases())
    assert fp.study_type == "frequency_transient"


def test_detect_focus_parametric():
    fp = guidance.detect_focus("扫描不同风速对比温度", _chip_cases())
    assert fp.study_type == "parametric"


def test_detect_focus_default_stationary():
    fp = guidance.detect_focus("一个普通的热传导问题", _chip_cases())
    assert fp.study_type == "stationary"
    assert "无关键词命中" in fp.driver


# ── 4) 字段清单 (到参数级) ───────────────────────────────

def test_extract_fields_boundary_to_parameter_level():
    manual = _chip_manual()
    bfields = manual.fields_by_layer["boundary"]
    keys = [f.key for f in bfields]
    # 到参数级: P0 / h / Text / ds 等都是独立字段项
    assert "boundary.ht.HeatSource.0.P0" in keys
    assert "boundary.ht.ConvectiveHeatFlux.1.h" in keys
    assert "boundary.ht.ConvectiveHeatFlux.1.Text" in keys
    # 每个 BC 有 feature_name 字段 (plan 结构必填)
    assert "boundary.ht.HeatSource.0.feature" in keys
    # 来源标注
    p0 = next(f for f in bfields if f.key == "boundary.ht.HeatSource.0.P0")
    assert p0.suggested_value == "5[W]"
    assert p0.source_case == "chip_cooling_001"
    assert p0.path == "physics_interfaces[0].boundary_conditions[0].parameters.P0"


def test_extract_fields_physics_has_interfaces():
    manual = _chip_manual()
    pfields = manual.fields_by_layer["physics"]
    keys = [f.key for f in pfields]
    assert "physics.interface.ht" in keys
    assert "physics.interface.spf" in keys
    assert "physics.ht.tag" in keys          # tag 字段 (plan 结构必填)


def test_extract_fields_overall_and_solver():
    manual = _chip_manual()
    ofields = manual.fields_by_layer["overall"]
    assert any(f.key == "overall.study_type" for f in ofields)
    assert any(f.key == "overall.physics_domain" for f in ofields)
    sfields = manual.fields_by_layer["solver"]
    assert any(f.key == "solver.study_type" for f in sfields)


# ── 5) begin_layer / next_question ──────────────────────

def test_begin_layer_sets_pending_all_fields():
    manual = _chip_manual()
    ctx = guidance.begin_layer(manual, "boundary")
    assert ctx.status == guidance.LayerStatus.GATHERING
    assert ctx.pending == [f.key for f in ctx.fields]
    assert len(ctx.pending) > 0


def test_next_question_returns_up_to_three_and_skips_covered():
    manual = _chip_manual()
    ctx = guidance.begin_layer(manual, "boundary")
    q = guidance.next_question(ctx, _acc())
    assert 0 < len(q) <= 3
    # 已确认字段不再出现在待问队列
    acc = dict(_acc())
    acc["boundary.ht.HeatSource.0.P0"] = "3[W]"
    q2 = guidance.next_question(ctx, acc)
    assert "boundary.ht.HeatSource.0.P0" not in q2


def test_mark_field_confirmed_removes_from_pending():
    manual = _chip_manual()
    ctx = guidance.begin_layer(manual, "boundary")
    key = "boundary.ht.HeatSource.0.P0"
    guidance.mark_field_confirmed(ctx, key)
    assert key not in ctx.pending
    assert ctx.field_map[key].status == guidance.FieldStatus.USER_VALUE


# ── 6) parse_answer ─────────────────────────────────────

def test_parse_answer_fills_numeric_value():
    manual = _chip_manual()
    ctx = guidance.begin_layer(manual, "boundary")
    result = guidance.parse_answer(ctx, "芯片发热功率 3W")
    p0 = [f for f in result.fills if f.key == "boundary.ht.HeatSource.0.P0"]
    assert p0 and p0[0].value == "3[W]"


def test_parse_answer_fills_mode():
    manual = _chip_manual()
    ctx = guidance.begin_layer(manual, "overall")
    result = guidance.parse_answer(ctx, "稳态就行")
    st = [f for f in result.fills if f.key == "overall.study_type"]
    assert st and st[0].value == "stationary"


def test_parse_answer_multiple_fields():
    manual = _chip_manual()
    ctx = guidance.begin_layer(manual, "boundary")
    result = guidance.parse_answer(ctx, "芯片发热功率 3W，环境温度 25 度")
    vals = {f.key: f.value for f in result.fills}
    assert vals.get("boundary.ht.HeatSource.0.P0") == "3[W]"
    assert vals.get("boundary.ht.ConvectiveHeatFlux.1.Text") == "25[degC]"


def test_parse_answer_empty_for_irrelevant_text():
    manual = _chip_manual()
    ctx = guidance.begin_layer(manual, "boundary")
    result = guidance.parse_answer(ctx, "嗯好的")
    assert result.fills == []


def test_resolve_covered_fields_backfills_from_conversation():
    """用户初始描述已含的值（如环境25度）被回溯补填，避免层卡死在 gathering。"""
    state = SessionState(CHIP_SCENE)
    cases = _chip_cases()
    manual = guidance.build_manual(_acc(), guidance.detect_focus(CHIP_SCENE, cases), cases)
    state.manual = manual
    ctx = guidance.begin_layer(manual, "boundary")
    state.layer_contexts[ctx.key] = ctx
    state.current_layer = ctx.key

    n = guidance.resolve_covered_fields(ctx, state)
    assert n > 0
    # "环境25度" 回溯成 Text 值
    assert state.field_values["boundary.ht.ConvectiveHeatFlux.1.Text"] == "25[degC]"
    assert "boundary.ht.ConvectiveHeatFlux.1.Text" not in ctx.pending


# ── 7) fallback_suggestion ──────────────────────────────

def test_fallback_suggestion_uses_case_value():
    manual = _chip_manual()
    ctx = guidance.begin_layer(manual, "boundary")
    p0 = ctx.field_map["boundary.ht.HeatSource.0.P0"]
    sug = guidance.fallback_suggestion(p0)
    assert sug["value"] == "5[W]"
    assert sug["source"] == "agent_inferred"
    assert "chip_cooling_001" in sug["evidence"]
    assert sug["confidence"]


# ── 8) confirm_layer ────────────────────────────────────

def test_confirm_layer_report_distinguishes_sources():
    state = SessionState(CHIP_SCENE)
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "overall")
    state.layer_contexts[ctx.key] = ctx
    # 用户提供 study_type → confirmed; 其余委托 KB → kb_suggested
    result = guidance.parse_answer(ctx, "稳态")
    for f in result.fills:
        state.field_values[f.key] = f.value
        state.field_source[f.key] = {"source_case": ctx.field_map[f.key].source_case,
                                     "confidence": "high", "source": "user_specified"}
        guidance.mark_field_confirmed(ctx, f.key)
    for key in guidance.pending_fields(ctx):
        f = ctx.field_map[key]
        sug = guidance.fallback_suggestion(f)
        state.field_values[key] = sug["value"]
        state.field_source[key] = {"source_case": f.source_case, "confidence": sug["confidence"],
                                   "source": "agent_inferred"}
        guidance.mark_field_kb_suggested(ctx, key)
    report = guidance.confirm_layer(ctx, state)
    assert report.layer == "overall"
    assert any(e["key"] == "overall.study_type" for e in report.confirmed)
    assert report.kb_suggested
    assert ctx.status == guidance.LayerStatus.DONE


# ── 9) assemble_plan 汇总方案通过 B 引擎校验 ───────────

def test_assemble_plan_passes_b_engine_validation():
    state = _fill_all_layers_fallback(SessionState(CHIP_SCENE))
    assert state.all_layers_done()
    plan = guidance.assemble_plan(state)
    assert validate_schema_complete(plan) == [], "分层引导产出的方案应通过 B 引擎校验"
    # 三个物理接口
    tags = [pi["tag"] for pi in plan["physics_interfaces"]]
    assert tags == ["ht", "spf", "rad"]
    # 参数到值: 芯片功率 / 对流 h
    bcs = plan["physics_interfaces"][0]["boundary_conditions"]
    p0 = bcs[0]["parameters"]["P0"]["expression"]
    assert p0 == "5[W]"
    assert bcs[1]["parameters"]["h"]["expression"] == "10[W/(m^2*K)]"
    # metadata 带分层路径摘要 + 匹配案例
    assert plan["metadata"]["reasoning_summary"]
    assert "chip_cooling_001" in plan["metadata"]["matched_cases"]
    # 生成的脚本可编译且含真实参数
    script, errs, _ = generate_script(plan)
    assert errs == []
    assert 'set("P0", "5[W]")' in script


def test_assemble_plan_geometry_metadata():
    state = _fill_all_layers_fallback(SessionState(CHIP_SCENE))
    plan = guidance.assemble_plan(state)
    tags = plan["metadata"]["tags"]
    assert tags.get("geometry_type")
    assert tags.get("dimension") == "3D"


# ── 10) 端到端 dry-run ──────────────────────────────────

def test_guidance_dry_run_end_to_end():
    from src.agent.brain import Brain
    from src.agent.scaffold import Scaffold
    from src.agent.main import SYSTEM_PROMPT, get_tools

    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    scaffold = Scaffold(Brain(dry_run=True), get_tools(), max_steps=8,
                        state=state, dry_run=True)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": CHIP_SCENE},
    ]
    result = scaffold.run(messages, verbose=False)

    assert state.converged and state.stage == "output"
    assert state.layer_done == ["overall", "geometry", "physics", "material", "boundary", "solver"]
    assert state.plan_draft is not None
    assert state.final_schema is not None
    # 最终 schema 通过 B 引擎校验
    assert validate_schema_complete(state.final_schema) == []
    assert result  # 有最终方案文本


def test_skin_dry_run_coherent_plan():
    """皮肤场景 dry-run → 生物传热案例结构 (es/ec/emw + ht)，不混入芯片流场接口。"""
    from src.agent.brain import Brain
    from src.agent.scaffold import Scaffold
    from src.agent.main import SYSTEM_PROMPT, get_tools

    scene = "我要做皮肤热敷贴的仿真,皮肤表面贴了一个 45°C 的发热贴,想知道皮肤内部温度分布"
    state = SessionState(scene)
    state.guidance_mode = True
    scaffold = Scaffold(Brain(dry_run=True), get_tools(), max_steps=8,
                        state=state, dry_run=True)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": scene},
    ]
    import io
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        scaffold.run(messages, verbose=False)
    tags = [pi["tag"] for pi in state.final_schema["physics_interfaces"]]
    assert "ht" in tags
    # 芯片流场接口 (spf/rad) 不应混入皮肤生物传热方案
    assert "spf" not in tags and "rad" not in tags
    assert validate_schema_complete(state.final_schema) == []
    assert "chip_cooling_001" not in state.final_schema["metadata"]["matched_cases"]


def test_multi_scene_dry_runs_produce_valid_plans():
    """多个场景 dry-run 都产出通过 B 引擎校验的完整方案。"""
    from src.agent.brain import Brain
    from src.agent.scaffold import Scaffold
    from src.agent.main import SYSTEM_PROMPT, get_tools

    scenes = [
        "芯片散热 空气自然对流 环境25度 结温85度",
        "我要模拟肝脏肿瘤射频消融,探针插入加热,想知道组织温度",
    ]
    for scene in scenes:
        state = SessionState(scene)
        state.guidance_mode = True
        scaffold = Scaffold(Brain(dry_run=True), get_tools(), max_steps=8,
                            state=state, dry_run=True)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": scene},
        ]
        import io
        import contextlib
        with contextlib.redirect_stdout(io.StringIO()):
            scaffold.run(messages, verbose=False)
        assert state.converged and state.stage == "output"
        assert validate_schema_complete(state.final_schema) == [], scene


def test_guidance_mode_off_uses_flat_eliciting():
    """guidance_mode=False 时走旧 flat eliciting（向后兼容，行为不变）。"""
    state = SessionState("测试")
    assert not state.guidance_mode
    assert state.manual is None
    assert state.plan_draft is None


def test_state_guidance_methods():
    state = SessionState(CHIP_SCENE)
    assert not state.all_layers_done()
    assert state.current_layer_ctx() is None
    # 推进层
    from src.agent import guidance as g
    g.begin_session(state)
    ctx = g.begin_layer(state.manual, "overall")
    state.layer_contexts[ctx.key] = ctx
    state.current_layer = ctx.key
    assert state.current_layer_ctx() is ctx
    state.advance_layer()
    assert state.current_layer == "geometry"


# ── 11) 缺陷修复回归测试 (D1-D4) ─────────────────────────

def _state_all_layers_filled(scene=CHIP_SCENE):
    """填满全部 6 层并汇总方案, 进入 converging（模拟全层 done 后）。"""
    state = _fill_all_layers_fallback(SessionState(scene))
    state.guidance_mode = True
    state.plan_draft = guidance.assemble_plan(state)
    state.current_layer = None
    state.stage = "converging"
    state.draft_shown = False
    return state


def _scaffold_for(state):
    from src.agent.brain import Brain
    from src.agent.scaffold import Scaffold
    from src.agent.main import get_tools
    return Scaffold(Brain(dry_run=True), get_tools(), max_steps=8,
                    state=state, dry_run=True)


def _layer_prompts(messages):
    return [m["content"] for m in messages
            if m.get("role") == "system" and "[LAYER-" in (m.get("content") or "")]


# ── D1: converging 用户补充 → 重开引导, 不僵尸死锁 ────────

def test_d1_converging_supplement_resumes_guidance_not_deadlock():
    """D1: converging 用户补充 → 重开最相关层 gathering, _run_guidance 不再空操作。"""
    state = _state_all_layers_filled()
    scaffold = _scaffold_for(state)
    supplement = "补充：芯片功率改成 10W"
    state.update_mentioned("_last_input", supplement)
    guidance.resume_guidance(state, supplement)
    assert state.stage == "eliciting"
    assert state.current_layer is not None
    assert state.current_layer not in state.layer_done  # 重开的层移出 done
    ctx = state.current_layer_ctx()
    assert ctx.status == guidance.LayerStatus.GATHERING
    # 此前 bug: _run_guidance 空操作不注入任何提示 → 僵尸死锁
    out = scaffold._run_guidance([{"role": "user", "content": supplement}])
    assert _layer_prompts(out), "resume 后 _run_guidance 必须注入 [LAYER-*] 提示"


def test_d1_supplement_parses_into_reopened_layer_and_reconverges():
    """D1: 补充数值被解析进重开的层（即使字段已确认）→ 重新确认 → 方案更新 → verifying。"""
    state = _state_all_layers_filled()
    scaffold = _scaffold_for(state)
    supplement = "补充：芯片功率改成 10W"
    guidance.resume_guidance(state, supplement)
    scaffold._handle_guidance_user_input(supplement)
    ctx = state.current_layer_ctx()
    assert state.field_values["boundary.ht.HeatSource.0.P0"] == "10[W]"
    assert ctx.status == guidance.LayerStatus.CONFIRMING
    scaffold._handle_guidance_user_input("确认")
    assert state.stage == "verifying"
    assert state.all_layers_done()
    assert (state.plan_draft["physics_interfaces"][0]["boundary_conditions"][0]
            ["parameters"]["P0"]["expression"]) == "10[W]"


def test_d1_run_guidance_fallback_when_current_layer_none():
    """D1 兜底: current_layer=None 且全层 done 时 _run_guidance 自动重开, 不空操作。"""
    state = _state_all_layers_filled()
    state.stage = "eliciting"
    state.current_layer = None
    state.update_mentioned("_last_input", "补充：芯片功率改成 10W")
    scaffold = _scaffold_for(state)
    out = scaffold._run_guidance([{"role": "user", "content": "补充：芯片功率改成 10W"}])
    assert _layer_prompts(out), "兜底路径也必须注入 [LAYER-*] 提示"
    assert state.current_layer is not None


# ── D2: 关注点识别传导到 solver 层 / 最终方案 ─────────────

def _fill_all_layers_for_state(state):
    for ls in guidance.LAYERS:
        ctx = guidance.begin_layer(state.manual, ls.key)
        state.layer_contexts[ctx.key] = ctx
        state.current_layer = ctx.key
        for key in guidance.pending_fields(ctx):
            f = ctx.field_map[key]
            sug = guidance.fallback_suggestion(f)
            state.field_values[key] = sug["value"]
            state.field_source[key] = {"source_case": f.source_case,
                                       "confidence": sug["confidence"],
                                       "evidence": sug["evidence"],
                                       "source": "agent_inferred"}
            guidance.mark_field_kb_suggested(ctx, key)
        guidance.confirm_layer(ctx, state)
        state.layer_done.append(ctx.key)
    return state


def test_d2_focus_study_type_propagates_to_solver_and_plan():
    """D2: 用户关心寿命/温度循环 → detect_focus=time_dependent → solver 层字段 + 最终方案。"""
    state = SessionState("芯片散热 长期运行 温度循环 寿命 会不会坏")
    state.guidance_mode = True
    guidance.begin_session(state)
    assert state.focus_profile["study_type"] == "time_dependent"
    # solver 层"求解类型"字段建议值传导
    st = next(f for f in state.manual.fields_by_layer["solver"]
              if f.key == "solver.study_type")
    assert st.suggested_value == "time_dependent"
    # 瞬态补"时间范围"字段（案例为稳态没给时间范围）
    assert any(f.key == "solver.time_range" for f in state.manual.fields_by_layer["solver"])
    # 填满全部层 → 最终方案 study_type 应为 time_dependent（含时间设置）
    _fill_all_layers_for_state(state)
    plan = guidance.assemble_plan(state)
    assert plan["global_solver_settings"]["study_type"] == "time_dependent"
    assert plan["global_solver_settings"]["time_settings"]["time_range"]
    assert plan["metadata"]["tags"]["study_type"] == "time_dependent"


def test_d2_user_can_still_choose_stationary_over_focus():
    """D2 兼容: 即使 focus=time_dependent, 用户说'稳态'仍解析为 stationary。"""
    state = SessionState("芯片散热 长期运行 温度循环 寿命 会不会坏")
    state.guidance_mode = True
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "solver")
    result = guidance.parse_answer(ctx, "稳态就行")
    st = [f for f in result.fills if f.key == "solver.study_type"]
    assert st and st[0].value == "stationary"
    # 用户说瞬态/温度循环 → time_dependent
    result2 = guidance.parse_answer(ctx, "按温度循环瞬态来算")
    assert any(f.key == "solver.study_type" and f.value == "time_dependent"
               for f in result2.fills)


# ── D3: 旗舰芯片场景材料层不再为空 ───────────────────────

def test_d3_material_layer_populated_for_chip_scene():
    """D3: 芯片场景材料层生成字段（Silicon / Aluminum / Air / Thermal grease）。"""
    manual = _chip_manual()
    mfields = manual.fields_by_layer["material"]
    assert mfields, "芯片场景材料层应生成字段 (D3)"
    names = {f.suggested_value for f in mfields if f.key.endswith(".name")}
    assert "Silicon" in names
    assert "Aluminum" in names
    assert "Thermal grease" in names
    # 材料参数到参数级
    assert any(f.key == "material.ht.0.k" for f in mfields)
    assert any(f.key == "material.ht.2.k" for f in mfields)  # Air 导热系数


def test_d3_material_fallback_reads_next_case():
    """D3 降级: 最高分案例无材料数据时, 读下一个有材料的案例。"""
    all_cases = guidance.load_cases()
    by_id = {c["case_id"]: c for c in all_cases}

    def mk(cid, score):
        c = by_id[cid]
        return guidance.CaseMatch(case_id=cid, score=score,
                                  scene_tags=c.get("scene_tags", {}),
                                  bc_schema_mapping=c.get("bc_schema_mapping", {}),
                                  raw=c)

    cases = [mk("tumor_ablation_001", 100.0), mk("thermal_contact_package_001", 50.0)]
    fields = guidance._extract_material(cases)
    assert fields, "top 案例无材料数据时应降级读取次高案例"
    assert fields[0].source_case == "thermal_contact_package_001"


# ── D4: gathering 无强制推进 → 卡死逃生 ─────────────────

def test_d4_gathering_stall_force_advances_to_confirming():
    """D4: gathering 连续 2 轮无解析值 → 强制补填 → 层进入 confirming。"""
    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    guidance.begin_session(state)
    scaffold = _scaffold_for(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    state.layer_contexts[ctx.key] = ctx
    state.current_layer = ctx.key
    assert len(ctx.pending) > 10  # 多字段层
    for _ in range(2):
        fills_n = scaffold._apply_guidance_fills(ctx, "嗯好的", verbose=False)
        scaffold._post_guidance_fills(verbose=False)
        scaffold._check_gathering_stall("嗯好的", fills_n, verbose=False)
        if ctx.status != guidance.LayerStatus.GATHERING:
            break
    assert ctx.status == guidance.LayerStatus.CONFIRMING
    assert guidance.layer_pending_empty(ctx)


def test_d4_force_fill_stalled_clears_pending():
    """D4: force_fill_stalled 用 KB 建议值清空剩余 pending。"""
    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    n = guidance.force_fill_stalled(ctx, state)
    assert n == len(ctx.fields) > 0
    assert guidance.layer_pending_empty(ctx)
    assert all(f.status == guidance.FieldStatus.KB_SUGGESTED for f in ctx.fields)


def test_d4_post_guidance_fills_force_fill_when_ask_queue_empty(monkeypatch):
    """D4: pending 非空但 ask_queue 为空 → _post_guidance_fills 强制补填推进。"""
    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    guidance.begin_session(state)
    scaffold = _scaffold_for(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    state.layer_contexts[ctx.key] = ctx
    state.current_layer = ctx.key
    assert ctx.pending
    # 模拟 refresh 后 next_question 仍返回空（pending 均已覆盖但回溯不出数值）
    monkeypatch.setattr(guidance, "refresh_with_retrieval", lambda *a, **k: None)
    ctx.ask_queue = []
    scaffold._post_guidance_fills(verbose=False)
    assert guidance.layer_pending_empty(ctx), "ask_queue 为空时应收尾补填, 不卡死"
    assert ctx.status == guidance.LayerStatus.CONFIRMING


# ── 12) 产出 schema 合规性 (bc_schema.json jsonschema) ──

def test_skin_plan_passes_json_schema_conformance():
    """皮肤场景 assemble_plan 应通过 bc_schema.json jsonschema 校验（此前 domain/
    mode.source/InitialValues 落位三处不合规）。"""
    state = _fill_all_layers_fallback(SessionState(SKIN_SCENE))
    plan = guidance.assemble_plan(state)
    valid, errors = validate_schema(plan)
    assert valid, f"皮肤场景方案不合规: {errors}"


def test_initial_values_relocated_to_initial_conditions():
    """InitialValues 应落在 initial_conditions（bc_schema 不允许其在 boundary_conditions）。"""
    state = _fill_all_layers_fallback(SessionState(SKIN_SCENE))
    plan = guidance.assemble_plan(state)
    for pi in plan["physics_interfaces"]:
        bcs = [b.get("feature_name") for b in pi.get("boundary_conditions", [])]
        assert "InitialValues" not in bcs, "InitialValues 不应出现在 boundary_conditions"
        if pi.get("tag") == "ht":
            ics = [i.get("feature_name") for i in pi.get("initial_conditions", [])]
            assert "InitialValues" in ics, "InitialValues 应挪到 ht 的 initial_conditions"


def test_domain_normalized_to_electromagnetics():
    """物理域枚举规范化: 'electromagnetic' → 'electromagnetics'（对齐 schema 枚举）。"""
    state = _fill_all_layers_fallback(SessionState(SKIN_SCENE))
    plan = guidance.assemble_plan(state)
    domains = [pi.get("domain") for pi in plan["physics_interfaces"]]
    assert "electromagnetic" not in domains
    assert "electromagnetics" in domains


def test_mode_has_source_for_required_features():
    """mode 必填特征（如 HeatFluxBoundary）的 mode 对象必须带 source 标注。"""
    state = _fill_all_layers_fallback(SessionState(SKIN_SCENE))
    plan = guidance.assemble_plan(state)
    for pi in plan["physics_interfaces"]:
        for bc in pi.get("boundary_conditions", []):
            if bc.get("feature_name") in guidance._MODE_REQUIRED_FEATURES:
                mode = bc.get("mode")
                assert isinstance(mode, dict) and mode.get("source"), \
                    f"{bc.get('feature_name')} 的 mode 缺 source: {mode}"


def test_material_assignments_always_have_selections():
    """D3 材料层: 每个 material_assignment 必须带 selections（schema required）。"""
    state = _fill_all_layers_fallback(SessionState(CHIP_SCENE))
    plan = guidance.assemble_plan(state)
    mas = [ma for pi in plan["physics_interfaces"]
           for ma in pi.get("material_assignments", [])]
    assert mas, "芯片场景应有材料指派"
    for ma in mas:
        sel = ma.get("selections")
        assert isinstance(sel, dict) and sel.get("names"), \
            f"material_assignment 缺 selections: {ma.get('material', {}).get('name')}"


# ── 13) 阶段 1a: LLM 抽取/归位 (llm_extract_fill / parse_answer 升级) ──

class _MockBrain:
    """Mock Brain：chat 返回固定 content，用于测试 LLM 抽取路径（不联网）。"""

    def __init__(self, content):
        self.content = content

    def chat(self, messages, tools=None):
        return {"role": "assistant", "content": self.content, "tool_calls": None}


def _brain_with_json(obj) -> _MockBrain:
    return _MockBrain(json.dumps(obj, ensure_ascii=False))


class _ScenePipelineBrain:
    """按系统提示词区分行为（模拟真实 LLM 双提示）：

    - 场景理解提示（含'场景理解模块'）→ 返回物理方向
    - 字段抽取提示 + 用户给了数值/功率 → 返回字段抽取
    - 字段抽取提示 + 无字段信息（如'加了散热器还是烫'）→ 返回空抽取
    """

    def chat(self, messages, tools=None):
        sys_text = " ".join(m.get("content") or "" for m in messages
                             if m.get("role") == "system")
        user_text = (messages[-1].get("content") or "") \
            if messages and messages[-1].get("role") == "user" else ""
        if "场景理解模块" in sys_text:
            content = _SCENE_JSON
        elif any(ch.isdigit() for ch in user_text) or "功率" in user_text:
            content = {"fills": [{"field_key": "boundary.ht.HeatSource.0.P0",
                                  "value": "5[W]"}],
                       "layer_hint": "boundary",
                       "intent": "answer",
                       "confirm_fields": []}
        else:
            content = {"fills": [], "layer_hint": None,
                       "intent": "answer", "confirm_fields": []}
        return {"role": "assistant",
                "content": json.dumps(content, ensure_ascii=False),
                "tool_calls": None}

    def has_tool_call(self, response):
        return bool(response.get("tool_calls"))

    def has_text(self, response):
        content = response.get("content")
        return bool(content and content.strip())


def test_llm_extract_fill_returns_structured_dict():
    """llm_extract_fill 返回含 fills/layer_hint/intent/confirm_fields 的结构化 dict。"""
    state = SessionState(CHIP_SCENE)
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "geometry")
    brain = _brain_with_json({
        "fills": [{"field_key": "geometry.dim_x", "value": "10mm"},
                  {"field_key": "geometry.thickness", "value": "1mm"}],
        "layer_hint": "geometry",
        "intent": "answer",
        "confirm_fields": [],
    })
    result = guidance.llm_extract_fill(ctx, "芯片10mm见方厚1mm", ctx.fields,
                                       state.retrieved_cases, brain)
    assert isinstance(result, dict)
    assert [f["field_key"] for f in result["fills"]] == [
        "geometry.dim_x", "geometry.thickness"]
    assert result["layer_hint"] == "geometry"
    assert result["intent"] == "answer"


def test_parse_answer_llm_fills_geometry_fields():
    """用户'芯片10mm见方厚1mm' → LLM 抽取填 geometry 字段（mock brain）。"""
    state = SessionState(CHIP_SCENE)
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "geometry")
    brain = _brain_with_json({
        "fills": [{"field_key": "geometry.dim_x", "value": "10mm"},
                  {"field_key": "geometry.thickness", "value": "1mm"}],
        "layer_hint": "geometry",
        "intent": "answer",
        "confirm_fields": [],
    })
    result = guidance.parse_answer(ctx, "芯片10mm见方厚1mm", brain=brain)
    assert result.intent == "answer"
    vals = {f.key: f.value for f in result.fills}
    assert vals.get("geometry.dim_x") == "10mm"
    assert vals.get("geometry.thickness") == "1mm"
    assert result.layer_hint == "geometry"


def test_parse_answer_llm_intent_confirm():
    """用户'确认' → intent=confirm（LLM 给出，fills 为空）。"""
    state = SessionState(CHIP_SCENE)
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "overall")
    brain = _brain_with_json({
        "fills": [],
        "layer_hint": None,
        "intent": "confirm",
        "confirm_fields": [],
    })
    result = guidance.parse_answer(ctx, "确认", brain=brain)
    assert result.intent == "confirm"
    assert result.fills == []


def test_parse_answer_llm_bad_json_falls_back_to_deterministic():
    """LLM 返回坏 JSON → 确定性兜底不崩溃，仍能填对字段。"""
    state = SessionState(CHIP_SCENE)
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    brain = _MockBrain("这不是JSON{{{，请确认吧")
    result = guidance.parse_answer(ctx, "芯片发热功率 3W", brain=brain)
    p0 = [f for f in result.fills if f.key == "boundary.ht.HeatSource.0.P0"]
    assert p0 and p0[0].value == "3[W]"


def test_parse_answer_llm_bad_json_no_fills_no_crash():
    """LLM 返回坏 JSON 且文本无匹配 → 返回空 fills，不抛异常。"""
    state = SessionState(CHIP_SCENE)
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    brain = _MockBrain("啊哈哈完全不相关")
    result = guidance.parse_answer(ctx, "随便", brain=brain)
    assert result.fills == []


def test_rules_first_modify_only_that_field_without_llm():
    """规则优先: '风速改1m/s' → 规则直接解析 Uav=1[m/s]（intent=modify），不调 LLM。"""
    state = SessionState(CHIP_SCENE)
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    brain = _RecordingBrain()
    result = guidance.parse_answer(ctx, "风速改1m/s", brain=brain)
    assert result.intent == "modify"
    assert len(result.fills) == 1
    assert result.fills[0].key == "boundary.spf.Inlet.0.Uav"
    assert result.fills[0].value == "1[m/s]"
    assert result.fills[0].source == "user_specified"
    assert brain.chat_calls == [], "规则能解析 → 不应调 LLM"


def test_parse_answer_llm_keeps_unknown_cross_layer_fills_out():
    """LLM 给出的跨层 field_key（非当前层、无法归位）应被过滤，不混入当前层。"""
    state = SessionState(CHIP_SCENE)
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    brain = _brain_with_json({
        "fills": [{"field_key": "geometry.dim_x", "value": "10mm"},
                  {"field_key": "boundary.ht.HeatSource.0.P0", "value": "3[W]"}],
        "layer_hint": "geometry",
        "intent": "answer",
        "confirm_fields": [],
    })
    result = guidance.parse_answer(ctx, "芯片功率3W", brain=brain)
    keys = [f.key for f in result.fills]
    assert "boundary.ht.HeatSource.0.P0" in keys
    assert "geometry.dim_x" not in keys


def test_parse_answer_llm_layer_hint_only_merges_partial_rules():
    """缝隙路径: 规则只命中 mode/selection（数值没归位）→ LLM 只给层提示 → 合并规则结果。"""
    state = SessionState(CHIP_SCENE)
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    brain = _brain_with_json({
        "fills": [],
        "layer_hint": "boundary",
        "intent": "answer",
        "confirm_fields": [],
    })
    # "用辐射" 规则命中 DiffuseSurface mode/selection，但 "2.45GHz" 数值无字段归位 → 缝隙
    result = guidance.parse_answer(ctx, "2.45GHz 用辐射", brain=brain)
    # 层提示/意图保留 LLM 结果
    assert result.layer_hint == "boundary"
    assert result.intent == "answer"
    # 用户明确的 mode/selection 规则结果合并保留，数值落空部分不误填
    keys = [f.key for f in result.fills]
    assert any(k.startswith("boundary.rad.DiffuseSurface") for k in keys)


def test_parse_answer_llm_confirm_empty_fills_stays_empty():
    """纯确认（intent=confirm, fills=[]）不触发确定性合并，仍返回空 fills。"""
    state = SessionState(CHIP_SCENE)
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "overall")
    brain = _brain_with_json({
        "fills": [],
        "layer_hint": None,
        "intent": "confirm",
        "confirm_fields": [],
    })
    result = guidance.parse_answer(ctx, "确认", brain=brain)
    assert result.intent == "confirm"
    assert result.fills == []


# ── 13b) 触发策略改造: 规则优先, 缝隙才 LLM ────────────────

def test_rules_first_wind_speed_parses_without_llm():
    """规则能解析（'风速0.5'）→ 直接用规则结果，不调 LLM。"""
    state = SessionState(CHIP_SCENE)
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    brain = _RecordingBrain()
    result = guidance.parse_answer(ctx, "风速0.5", brain=brain)
    uav = [f for f in result.fills if f.key == "boundary.spf.Inlet.0.Uav"]
    assert uav and uav[0].value == "0.5"
    assert uav[0].source == "user_specified"
    assert brain.chat_calls == [], "规则能解析 → 不应调 LLM"


def test_rules_first_gap_triggers_llm():
    """规则解析空（'加了散热器还是烫'）→ 缝隙 → 才触发 LLM 兜底理解。"""
    state = SessionState(CHIP_SCENE)
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    brain = _brain_with_json({
        "fills": [{"field_key": "boundary.ht.HeatSource.0.P0", "value": "5[W]"}],
        "layer_hint": "boundary",
        "intent": "answer",
        "confirm_fields": [],
    })
    result = guidance.parse_answer(ctx, "加了散热器还是烫", brain=brain)
    assert result.layer_hint == "boundary"
    p0 = [f for f in result.fills if f.key == "boundary.ht.HeatSource.0.P0"]
    assert p0 and p0[0].value == "5[W]" and p0[0].source == "llm_extract"


def test_rules_first_unsure_no_llm_case_fallback():
    """'你帮我定' → 不调 LLM，返回空 fills，案例兜底（fallback_suggestion）处理。"""
    state = SessionState(CHIP_SCENE)
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    brain = _RecordingBrain()
    result = guidance.parse_answer(ctx, "你帮我定", brain=brain)
    assert result.intent == "unsure"
    assert result.fills == []
    assert brain.chat_calls == [], "'你帮我定' → 不应调 LLM"
    # 案例兜底照常给建议值，不留空洞（下游 _adopt_pending_suggestions 消费）
    sug = guidance.fallback_suggestion(ctx.field_map["boundary.ht.HeatSource.0.P0"])
    assert sug["value"] == "5[W]"
    assert sug["source"] == "agent_inferred"


def test_rules_first_low_confidence_partial_hit_triggers_llm():
    """命中但置信低（数值没归位到任何 value 字段）→ 缝隙 → 触发 LLM。"""
    state = SessionState(CHIP_SCENE)
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    brain = _RecordingBrain()
    # "2.45GHz 用辐射": 规则命中 DiffuseSurface mode/selection, 但 GHz 数值无 value 字段归位
    result = guidance.parse_answer(ctx, "2.45GHz 用辐射", brain=brain)
    assert brain.chat_calls, "数值未归位 → 缝隙 → 应调 LLM"
    keys = [f.key for f in result.fills]
    assert any(k.startswith("boundary.rad.DiffuseSurface") for k in keys)


def test_rules_first_colloquial_confirmation_no_llm():
    """口语确认（'可以/嗯可以/好/是的'等）→ 归 confirm，不是缝隙，不调 LLM。

    P1-1 触发机制回归：确认语与 scaffold._is_confirmation 口径一致，避免纯确认
    误走缝隙路径触发 LLM（口语化流程里"嗯可以/可以，就这样"每轮都可能出现）。
    """
    state = SessionState(CHIP_SCENE)
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    for text in ("可以", "嗯可以", "可以，就这样", "好", "嗯好", "确认，方案没问题"):
        brain = _RecordingBrain()
        result = guidance.parse_answer(ctx, text, brain=brain)
        assert result.intent == "confirm", f"{text!r} 应为 confirm, 实际 {result.intent}"
        assert result.fills == []
        assert brain.chat_calls == [], f"{text!r} 纯确认 → 不应调 LLM"


def test_rules_first_delegation_phrases_no_llm():
    """委托/含糊（'你看着办/说了算'）→ 归 unsure，不调 LLM，案例兜底。"""
    state = SessionState(CHIP_SCENE)
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    for text in ("行，你看着办", "求解方式你看着办，就关心最高温度", "你说了算",
                 "材料也按你说的吧", "听你的", "按你的来"):
        brain = _RecordingBrain()
        result = guidance.parse_answer(ctx, text, brain=brain)
        assert result.intent == "unsure", f"{text!r} 应为 unsure, 实际 {result.intent}"
        assert result.fills == []
        assert brain.chat_calls == [], f"{text!r} 委托 → 不应调 LLM"


def test_rules_first_unsure_keeps_rule_extracted_value():
    """委托 + 具体值混合（'你定吧，功率按5W'）→ 不调 LLM，且规则抽到的 5W 不能丢。

    用户明确给出的具体值应保留为 user_specified，其余字段由案例建议兜底，
    而不是被 unsure 分支整体丢弃。
    """
    state = SessionState(CHIP_SCENE)
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    brain = _RecordingBrain()
    result = guidance.parse_answer(ctx, "风速我不知道，你定吧。发热功率就按 5W 来", brain=brain)
    assert result.intent == "unsure"
    assert brain.chat_calls == [], "委托 → 不应调 LLM"
    p0 = [f for f in result.fills if f.key == "boundary.ht.HeatSource.0.P0"]
    assert p0 and p0[0].value == "5[W]" and p0[0].source == "user_specified", \
        "规则抽到的具体值必须保留, 不能被 unsure 分支丢弃"


def test_rules_first_modify_precedes_confirm_without_llm():
    """'可以，风速改成1m/s' → 修改优先于确认，规则直接解析 Uav，不调 LLM。"""
    state = SessionState(CHIP_SCENE)
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    brain = _RecordingBrain()
    result = guidance.parse_answer(ctx, "可以，风速改成1m/s", brain=brain)
    assert result.intent == "modify"
    uav = [f for f in result.fills if f.key == "boundary.spf.Inlet.0.Uav"]
    assert uav and uav[0].value == "1[m/s]" and uav[0].source == "user_specified"
    assert brain.chat_calls == [], "规则能解析 → 不应调 LLM"


# ── 13c) 入口场景理解: 缝隙 → LLM 推断物理方向 ─────────────

_SCENE_JSON = {
    "physical_clues": ["可能是接触热阻问题", "可能散热器外部自然对流不足"],
    "suggested_questions": ["芯片和散热器之间用了导热硅脂吗？"],
    "case_direction": ["thermal_contact", "heat_sink_conjugate"],
}


def test_llm_scene_understanding_returns_direction():
    """llm_scene_understanding 返回含 physical_clues / suggested_questions /
    case_direction 的结构化 dict（不填字段，只理解方向）。"""
    state = SessionState(CHIP_SCENE)
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    brain = _brain_with_json(_SCENE_JSON)
    result = guidance.llm_scene_understanding(ctx, "加了散热器还是烫",
                                              state.retrieved_cases, brain)
    assert isinstance(result, dict)
    assert "可能是接触热阻问题" in result["physical_clues"]
    assert "芯片和散热器之间用了导热硅脂吗？" in result["suggested_questions"]
    assert "thermal_contact" in result["case_direction"]
    assert "heat_sink_conjugate" in result["case_direction"]


def test_parse_answer_gap_infers_physical_direction():
    """缝隙路径: '加了散热器还是烫' → 字段抽不上（extract 空）→ 场景理解给方向，
    结果经 FillResult 透出（physical_clues / suggested_questions / case_direction）。"""
    state = SessionState(CHIP_SCENE)
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    brain = _brain_with_json(_SCENE_JSON)
    result = guidance.parse_answer(ctx, "加了散热器还是烫", brain=brain)
    assert result.fills == [], "字段抽不上 → 场景理解不填字段"
    assert "可能是接触热阻问题" in result.physical_clues
    assert "芯片和散热器之间用了导热硅脂吗？" in result.suggested_questions
    assert "thermal_contact" in result.case_direction
    assert result.layer_hint is None


def test_parse_answer_scene_bad_json_no_crash():
    """LLM 返回坏 JSON → 场景理解返回空结构，不崩溃，退回规则结果。"""
    state = SessionState(CHIP_SCENE)
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    brain = _MockBrain("啊哈哈完全没有场景理解")
    result = guidance.parse_answer(ctx, "加了散热器还是烫", brain=brain)
    assert result.physical_clues == []
    assert result.suggested_questions == []
    assert result.case_direction == []
    assert result.fills == []


def test_parse_answer_extract_wins_over_scene_when_fills_exist():
    """分工: 字段抽得到（extract fills）→ 用字段，不触发场景理解。"""
    state = SessionState(CHIP_SCENE)
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    brain = _brain_with_json({
        "fills": [{"field_key": "boundary.ht.HeatSource.0.P0", "value": "5[W]"}],
        "layer_hint": "boundary",
        "intent": "answer",
        "confirm_fields": [],
    })
    result = guidance.parse_answer(ctx, "芯片发热功率 5W", brain=brain)
    p0 = [f for f in result.fills if f.key == "boundary.ht.HeatSource.0.P0"]
    assert p0 and p0[0].value == "5[W]"
    assert result.physical_clues == [] and result.case_direction == []


def test_retrieve_cases_by_direction_finds_contact_cases():
    """case_direction 补充检索: 方向词驱动 score_case，热接触/散热器案例上浮。"""
    cases = guidance.retrieve_cases_by_direction(
        ["thermal_contact", "heat_sink_conjugate"], top_k=4)
    ids = [c.case_id for c in cases]
    assert cases, "方向词检索不应为空（有回退）"
    assert "chip_cooling_001" in ids
    assert "thermal_contact_package_001" in ids
    # 方向词使热接触案例得分上升（补充信号，不减分）
    base_ids = [c.case_id for c in
                guidance.retrieve_cases({"_initial_input": "", "_conversation": ""}, top_k=4)]
    assert len(ids) >= len(base_ids)


def test_scene_understanding_recorded_and_refreshes():
    """scaffold 消费场景理解: physical_clues 进 state、suggested_questions 进
    ask_queue、case_direction 触发补充检索（案例刷新）。"""
    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    scaffold = _scaffold_for(state)
    scaffold.brain = _brain_with_json(_SCENE_JSON)
    ctx = _enter_layer_code(state, "boundary")
    old_top = state.retrieved_cases[0].case_id if state.retrieved_cases else None
    scaffold._handle_guidance_user_input("加了散热器还是烫", verbose=False)
    # physical_clues → state.scene_clues（供后续引导参考）
    assert "可能是接触热阻问题" in state.scene_clues
    assert "可能散热器外部自然对流不足" in state.scene_clues
    # suggested_questions → ask_queue（引导转向，先问该追问的）
    assert ctx.ask_queue and ctx.ask_queue[0] == "芯片和散热器之间用了导热硅脂吗？"
    # case_direction → 补充检索刷新 retrieved_cases（top 变化 或 热接触案例进入）
    ids = [c.case_id for c in state.retrieved_cases]
    assert "thermal_contact_package_001" in ids or \
        (state.retrieved_cases and state.retrieved_cases[0].case_id != old_top)


def test_code_present_scene_round_asks_then_fills(monkeypatch):
    """代码转述场景追问: 转述澄清问题 → 收取回答 → 解析进引导（第二轮可填字段）。"""
    import io
    import contextlib

    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    scaffold = _scaffold_for(state)
    scaffold.brain = _ScenePipelineBrain()
    ctx = _enter_layer_code(state, "boundary")
    scaffold._handle_guidance_user_input("加了散热器还是烫", verbose=False)
    assert state.pending_scene, "缝隙 → 待代码转述的澄清问题已记下"

    monkeypatch.setattr(scaffold, "_guidance_dry_input", lambda s: "用了硅脂，功率5W")
    msgs = []
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = scaffold._code_present_scene_round(msgs, verbose=False)
    assert result == "handled"
    out = buf.getvalue()
    assert "可能是接触热阻问题" in out
    assert "芯片和散热器之间用了导热硅脂吗？" in out
    assert state.pending_scene is None, "追问回答后清空待转述标记"
    # 回答已解析进引导: 回答含数值 → 第二轮字段抽取填上 P0
    assert state.field_values.get("boundary.ht.HeatSource.0.P0") == "5[W]"
    assert msgs and msgs[-1]["role"] == "user"


def test_full_loop_scene_round_fires_in_eliciting(monkeypatch):
    """主循环集成: 真实对话中用户给缝隙描述（'加了散热器还是烫'）→ 场景理解记下
    待转述问题 → 主循环 eliciting 先转述追问（场景轮优先于常规展示）→ 消费后
    dry-run 正常推进并收敛，不阻塞不崩溃。"""
    import io
    import contextlib

    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    scaffold = _scaffold_for(state)
    scaffold.brain = _ScenePipelineBrain()

    # 在进入 boundary 层时注入一次缝隙描述（模拟用户对话中途给症状），
    # 其余时刻用 dry-run 默认委托/确认回答。
    injected = {"done": False}
    real_dry = scaffold._guidance_dry_input

    def dry_input(state):
        if state.current_layer == "boundary" and not injected["done"]:
            injected["done"] = True
            return "加了散热器还是烫"
        return real_dry(state)

    monkeypatch.setattr(scaffold, "_guidance_dry_input", dry_input)
    msgs = [{"role": "system", "content": "s"},
            {"role": "user", "content": CHIP_SCENE}]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = scaffold.run(msgs, verbose=False)
    out = buf.getvalue()
    assert injected["done"], "缝隙描述应被注入"
    assert "可能是接触热阻问题" in out, "场景理解线索应被转述"
    assert "芯片和散热器之间用了导热硅脂吗？" in out, "澄清问题应在主循环中被代码转述"
    assert state.scene_clues, "物理线索应记录进 state"
    assert state.converged and state.stage == "output", "dry-run 应收敛（场景轮不阻塞推进）"


# ── 14) 阶段 1b: 引导建议方案 (Agent 先给方案, 用户确认/微调) ──

def test_1b_prompt_is_proposal_not_field_listing():
    """阶段 1b: 每层提示是'建议方案 + 请确认'，不再逼用户逐项填字段。"""
    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    prompt = guidance.build_guidance_prompt(ctx, state, entry=True)
    # 建议方案 + 请确认模板（案例兜底，标注来源）
    assert "根据知识库" in prompt
    assert "建议方案" in prompt
    assert "请确认" in prompt
    assert "告诉我要调整" in prompt
    assert "[来源:" in prompt
    # 不再是"本轮请先向用户询问以下字段"的填字段式提问
    assert "本轮请先向用户询问" not in prompt
    # 建议值来自匹配案例字段值
    assert ("5[W]" in prompt or "10[W/(m^2*K)]" in prompt)


def test_1b_layers_1_5_first_entry_injects_proposal():
    """每层首次进入 _run_guidance 用 entry=True（建议方案 + 实际字段值），
    后续 gathering 用 entry=False（不重复整表）。

    修复: 此前 LAYER-1..5 进入时 begin_layer 后走 gathering 分支用 entry=False，
    LLM 只回'已确认'壳。proposal_shown 标记保证每层首次进入呈现建议方案。
    """
    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    scaffold = _scaffold_for(state)
    messages = [{"role": "user", "content": CHIP_SCENE}]

    # 首轮 overall: 呈现建议方案
    out = scaffold._run_guidance(messages, verbose=False)
    hint = _layer_prompts(out)[-1]
    assert "建议方案" in hint

    # 用户确认 overall → 进入 LAYER-1 (geometry)
    scaffold._handle_guidance_user_input("确认", verbose=False)
    scaffold._handle_guidance_user_input("确认", verbose=False)
    assert state.current_layer == "geometry"

    # LAYER-1 首次 gathering → 必须 entry=True：含建议方案 + 实际字段值（来自案例）
    out = scaffold._run_guidance(messages, verbose=False)
    hint = _layer_prompts(out)[-1]
    assert "建议方案" in hint
    assert "根据知识库" in hint
    ctx = state.current_layer_ctx()
    assert ctx.proposal_shown is True
    assert "几何类型" in hint
    assert "3D_heat_sink_with_channel" in hint
    assert "维度" in hint and "3D" in hint

    # 用户答非所问（无解析值、无跳过/确认）→ 仍 gathering → 第二次 entry=False，不重复整表
    scaffold._handle_guidance_user_input("这个我不太明白你们是怎么弄的", verbose=False)
    ctx = state.current_layer_ctx()
    assert ctx.status == guidance.LayerStatus.GATHERING
    out = scaffold._run_guidance(messages, verbose=False)
    hint2 = _layer_prompts(out)[-1]
    # entry=False: 不再整表重发建议方案（无"根据知识库"表头、无 [来源: 案例] 条目）
    assert "根据知识库" not in hint2
    assert "[来源:" not in hint2
    assert "继续按交互语义引导" in hint2


def test_1b_confirm_adopts_layer_suggestions():
    """用户'确认' → 采纳该层全部案例建议，字段填上（mock brain, intent=confirm）。"""
    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    guidance.begin_session(state)
    scaffold = _scaffold_for(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    state.layer_contexts[ctx.key] = ctx
    state.current_layer = ctx.key
    ctx.ask_queue = guidance.next_question(ctx, guidance.build_accumulated(state))
    assert len(ctx.pending) == len(ctx.fields) > 0

    scaffold.brain = _brain_with_json({
        "fills": [], "layer_hint": None, "intent": "confirm", "confirm_fields": [],
    })
    scaffold._apply_guidance_fills(ctx, "确认", verbose=False)

    # 全部字段采纳案例建议（标注来源案例）
    for key, f in ctx.field_map.items():
        assert key in state.field_values, f"{key} 应被建议填上"
        assert state.field_source[key]["source_case"] == f.source_case
        assert state.field_source[key]["source"] == "agent_inferred"
        assert f.status == guidance.FieldStatus.KB_SUGGESTED
        assert state.field_values[key] == guidance.fallback_suggestion(f)["value"]
    assert guidance.layer_pending_empty(ctx)
    # 收尾 → 层进入 confirming（再确认一次即收尾进入下一层）
    scaffold._post_guidance_fills(verbose=False)
    assert ctx.status == guidance.LayerStatus.CONFIRMING
    report = guidance.confirm_layer(ctx, state)
    assert len(report.kb_suggested) == len(ctx.fields)


def test_1b_modify_only_that_field():
    """用户'风速改1m/s' → 只改该字段，其余字段采纳案例建议。"""
    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    guidance.begin_session(state)
    scaffold = _scaffold_for(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    state.layer_contexts[ctx.key] = ctx
    state.current_layer = ctx.key
    ctx.ask_queue = guidance.next_question(ctx, guidance.build_accumulated(state))
    key = "boundary.spf.Inlet.0.Uav"
    assert key in ctx.field_map, "chip 场景 boundary 层应有入口速度字段"

    scaffold._apply_guidance_fills(ctx, "风速改1m/s", verbose=False)

    # 只改该字段（规则优先直接解析 Uav），不误填其他字段
    assert state.field_values[key] == "1[m/s]"
    assert state.field_source[key]["source"] == "user_specified"
    # 其余字段采纳案例建议（已填上，非空，来源标注）
    others = [k for k in ctx.field_map if k != key]
    assert others
    for k in others:
        assert k in state.field_values, f"{k} 应被建议方案覆盖"
        assert state.field_source[k]["source_case"] == ctx.field_map[k].source_case
    assert guidance.layer_pending_empty(ctx)


def test_1b_unsure_adopts_case_suggestions_with_source():
    """用户'你帮我定' → 直接采纳案例建议（标注来源），不留空洞。"""
    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    guidance.begin_session(state)
    scaffold = _scaffold_for(state)
    ctx = guidance.begin_layer(state.manual, "overall")
    state.layer_contexts[ctx.key] = ctx
    state.current_layer = ctx.key
    ctx.ask_queue = guidance.next_question(ctx, guidance.build_accumulated(state))

    scaffold._apply_guidance_fills(ctx, "你帮我定吧", verbose=False)
    assert guidance.layer_pending_empty(ctx)
    for key, f in ctx.field_map.items():
        assert key in state.field_values
        assert state.field_source[key]["source"] == "agent_inferred"
        assert state.field_source[key]["source_case"] == f.source_case
        assert f.status == guidance.FieldStatus.KB_SUGGESTED


def test_1b_minimal_input_layers_still_give_suggestions():
    """用户极简'芯片老过热加风扇' → 检索案例 → 各层仍能给出建议方案（案例兜底）。"""
    scene = "芯片老过热加风扇"
    state = SessionState(scene)
    state.guidance_mode = True
    guidance.begin_session(state)
    assert state.manual is not None
    assert state.retrieved_cases, "极简描述也应检索到匹配案例"
    assert state.retrieved_cases[0].case_id == "chip_cooling_001"

    for ls in guidance.LAYERS:
        ctx = guidance.begin_layer(state.manual, ls.key)
        prompt = guidance.build_guidance_prompt(ctx, state, entry=True)
        assert "[LAYER-" in prompt
        if ctx.fields:
            proposal = guidance.build_layer_proposal(ctx, state)
            assert proposal, f"{ls.key} 层应有建议方案"
            for p in proposal:
                assert p["value"], f"{ls.key}.{p['key']} 建议值不应为空"
                assert p["source_case"], f"{ls.key}.{p['key']} 应标注来源案例"
            assert "根据知识库" in prompt
            assert "请确认" in prompt
        else:
            assert "暂无建议字段" in prompt


def test_1b_minimal_input_full_run_adopts_suggestions():
    """极简输入跑完整 dry-run → 每层建议被采纳 → 6 层完成 → 输出通过 B 引擎校验。"""
    from src.agent.brain import Brain
    from src.agent.scaffold import Scaffold
    from src.agent.main import SYSTEM_PROMPT, get_tools

    scene = "芯片老过热加风扇"
    state = SessionState(scene)
    state.guidance_mode = True
    scaffold = Scaffold(Brain(dry_run=True), get_tools(), max_steps=8,
                        state=state, dry_run=True)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": scene},
    ]
    result = scaffold.run(messages, verbose=False)
    assert state.converged and state.stage == "output"
    assert state.layer_done == ["overall", "geometry", "physics", "material", "boundary", "solver"]
    assert state.plan_draft is not None
    assert validate_schema_complete(state.final_schema) == []
    assert result


# ── 15) 方案 A: 建议方案数据存储 (proposal_data) ─────────

def _enter_layer_proposal(state, layer):
    """进入某层并生成/展示建议方案（entry=True），返回 (ctx, entry prompt)。"""
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, layer)
    state.layer_contexts[ctx.key] = ctx
    state.current_layer = ctx.key
    ctx.ask_queue = guidance.next_question(ctx, guidance.build_accumulated(state))
    prompt = guidance.build_guidance_prompt(ctx, state, entry=True)
    return ctx, prompt


def test_proposal_data_generated_complete_on_layer_entry():
    """方案 A: 每层进入（build_layer_proposal）→ proposal_data 生成且完整（含解释）。"""
    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    guidance.begin_session(state)
    for ls in guidance.LAYERS:
        ctx = guidance.begin_layer(state.manual, ls.key)
        state.layer_contexts[ctx.key] = ctx
        state.current_layer = ctx.key
        guidance.build_guidance_prompt(ctx, state, entry=True)
        pd = state.proposal_data[ls.key]
        assert pd, f"{ls.key} 层应生成 proposal_data"
        assert set(pd) == {"fields", "explanations", "shown", "proposal_asked"}
        assert len(pd["fields"]) == len(ctx.fields)
        # explanations 按 label 键索引：同名 label（如材料层 4 个 "ht 材料"）会合并，
        # fields 列表才是权威完整数据（每条含解释）
        assert len(pd["explanations"]) <= len(pd["fields"])
        assert set(pd["explanations"].keys()) <= {f["label"] for f in pd["fields"]}
        if pd["fields"]:
            for f in pd["fields"]:
                assert f["label"], f"{ls.key} 字段缺 label"
                assert f["value"], f"{ls.key}.{f['label']} 字段缺 value"
                assert f["source_case"], f"{ls.key}.{f['label']} 缺来源案例"
                assert f["required"] in (True, False)
                assert "explanation" in f and f["explanation"], \
                    f"{ls.key}.{f['label']} 缺解释"
                assert len(f["explanation"]) > 10, f"{ls.key} 解释过短"
        assert pd["shown"] is True, f"{ls.key} entry=True 展示后 shown 应为 True"
        assert pd["proposal_asked"] is False


def test_proposal_prompt_is_compact_no_explanations():
    """方案 A: entry=True 对话展示精简清单（label = value [来源]），不含大段解释。"""
    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    _, prompt = _enter_layer_proposal(state, "boundary")
    pd = state.proposal_data["boundary"]
    # 精简清单: 一行一条, 字段=值 + 来源
    assert "[来源: chip_cooling_001]" in prompt
    assert "= 5[W]  [来源: chip_cooling_001]" in prompt
    # 解释不泄漏进对话: 所有存储解释均非 prompt 子串; 无"建议值"引导语/冗长物理说明
    for expl in pd["explanations"].values():
        assert expl not in prompt, f"解释泄漏进对话: {expl[:40]}"
    assert "建议值" not in prompt
    assert "发热总功率" not in prompt
    assert "散热器外边界对流冷却" not in prompt


def test_get_proposal_detail_field_and_layer():
    """方案 A: 用户追问 → get_proposal_detail 从存储调出完整解释（不重新生成）。"""
    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    _, _ = _enter_layer_proposal(state, "boundary")
    # 整层解释: 含所有字段的 label=value 与解释
    detail_all = guidance.get_proposal_detail(state, "boundary")
    assert "域热源 P0" in detail_all
    assert "发热总功率" in detail_all
    # 单字段（按 label 精确命中）: 只返回该字段
    detail_field = guidance.get_proposal_detail(state, "boundary", "域热源 P0")
    assert "域热源 P0 = 5[W]" in detail_field
    assert "发热总功率" in detail_field
    assert "对流热通量" not in detail_field
    # 按 value 命中（用户说"5[W]"）
    detail_value = guidance.get_proposal_detail(state, "boundary", "5[W]")
    assert "域热源 P0" in detail_value
    # 未命中 → 回退整层解释，不崩溃
    detail_fallback = guidance.get_proposal_detail(state, "boundary", "不存在的字段")
    assert "未找到字段" in detail_fallback


def test_proposal_followup_injects_detail_not_treated_as_answer():
    """方案 A: 用户问'为什么' → scaffold 注入完整解释，不当作普通回答填字段。"""
    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    guidance.begin_session(state)
    scaffold = _scaffold_for(state)
    ctx = guidance.begin_layer(state.manual, "boundary")
    state.layer_contexts[ctx.key] = ctx
    state.current_layer = ctx.key
    guidance.build_guidance_prompt(ctx, state, entry=True)  # 生成 proposal_data
    before = len(state.field_values)
    msgs = [{"role": "user", "content": "为什么发热功率用5W"}]
    scaffold._handle_guidance_user_input("为什么发热功率用5W", verbose=False, messages=msgs)
    injected = [m for m in msgs if "PROPOSAL-DETAIL" in (m.get("content") or "")]
    assert injected, "追问应注入 [PROPOSAL-DETAIL] 完整解释"
    assert "发热总功率" in injected[0]["content"]
    # 不当作普通回答: 不填字段、不推进、不进入 confirming
    assert len(state.field_values) == before
    assert ctx.status == guidance.LayerStatus.GATHERING
    assert state.proposal_data["boundary"]["proposal_asked"] is True
    # 追问标记不影响后续正常回答
    scaffold._handle_guidance_user_input("确认", verbose=False, messages=msgs)
    assert len(state.field_values) >= before


def test_proposal_data_not_redisplayed_after_confirm():
    """方案 A: 层确认后 entry=False 不重复整表；proposal_data 仍完整保留。"""
    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    ctx, _ = _enter_layer_proposal(state, "boundary")
    pd = state.proposal_data["boundary"]
    # 层确认（采纳全部建议 → confirm_layer）
    scaffold = _scaffold_for(state)
    scaffold._adopt_pending_suggestions(ctx, verbose=False)
    report = guidance.confirm_layer(ctx, state)
    assert report.layer == "boundary"
    assert ctx.status == guidance.LayerStatus.DONE
    # 再进入引导 → entry=False，不重复整张建议方案表
    prompt2 = guidance.build_guidance_prompt(ctx, state, entry=False)
    assert "根据知识库" not in prompt2
    assert "[来源:" not in prompt2
    assert "继续按交互语义引导" in prompt2
    # proposal_data 不被清除, shown 保持 True, 解释完整
    assert state.proposal_data["boundary"]["shown"] is True
    assert len(state.proposal_data["boundary"]["fields"]) == len(ctx.fields)
    assert all(f["explanation"] for f in state.proposal_data["boundary"]["fields"])


def test_proposal_data_populated_across_full_guidance_run():
    """方案 A: 完整 dry-run 6 层 → 每层 proposal_data 生成且完整（含解释）。"""
    from src.agent.brain import Brain
    from src.agent.scaffold import Scaffold
    from src.agent.main import SYSTEM_PROMPT, get_tools

    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    scaffold = Scaffold(Brain(dry_run=True), get_tools(), max_steps=8,
                        state=state, dry_run=True)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": CHIP_SCENE},
    ]
    scaffold.run(messages, verbose=False)
    assert state.converged and state.stage == "output"
    assert set(state.proposal_data.keys()) == set(guidance.LAYER_KEYS)
    for ls in guidance.LAYERS:
        pd = state.proposal_data[ls.key]
        assert pd, f"{ls.key} 层应生成 proposal_data"
        assert pd["shown"] is True
        ctx = state.layer_contexts[ls.key]
        assert len(pd["fields"]) == len(ctx.fields)
        if pd["fields"]:
            assert all(f["explanation"] for f in pd["fields"])


# ── 16) 展示/追问/工具调用收归代码 (LLM 不再转述建议方案 / 不自主追问 / 不调工具) ──

class _RecordingBrain:
    """记录 brain.chat 调用（含 tools 参数），用于验证 LLM 不再转述/不再被授权工具。"""

    def __init__(self, content="（LLM 响应）"):
        self.chat_calls = []
        self.content = content

    def chat(self, messages, tools=None):
        self.chat_calls.append({"tools": tools, "content": self.content})
        return {"role": "assistant", "content": self.content, "tool_calls": None}

    def has_tool_call(self, response):
        return bool(response.get("tool_calls"))

    def has_text(self, response):
        content = response.get("content")
        return bool(content and content.strip())


class _RaisingBrain:
    """chat 直接抛异常 → 证明展示/采纳/推进不依赖 LLM（parse_answer 走确定性兜底）。"""

    def chat(self, messages, tools=None):
        raise RuntimeError("LLM 不应被用于展示/推进决策")

    def has_tool_call(self, response):
        return False

    def has_text(self, response):
        return False


def _enter_layer_code(state, layer="boundary"):
    """构建 manual 并进入指定层（gathering, proposal 未展示）。"""
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, layer)
    state.layer_contexts[ctx.key] = ctx
    state.current_layer = ctx.key
    return ctx


def test_enter_layer_code_presents_proposal_without_llm():
    """展示收归代码：进入某层 → 代码直接输出精简建议方案（字段=值 [来源]），LLM 不转述。"""
    import io
    import contextlib
    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    scaffold = _scaffold_for(state)
    brain = _RecordingBrain()
    scaffold.brain = brain
    _enter_layer_code(state, "boundary")

    msgs = []
    scaffold._run_guidance(msgs, verbose=False)  # entry=True → 代码展示建议方案
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = scaffold._code_present_guidance_round(msgs, verbose=False)
    assert result == "handled"
    out = buf.getvalue()
    # 建议方案由代码直接输出：字段=值 + [来源]
    assert "建议方案" in out
    assert "[来源: chip_cooling_001]" in out
    assert "= 5[W]" in out
    # 展示不经 LLM：任何 chat 响应都不含建议方案文本，且 LLM 不被授予工具
    for call in brain.chat_calls:
        content = call.get("content") or ""
        assert "建议方案" not in content
        assert "5[W]" not in content
        assert not call.get("tools")


def test_missing_required_fields_only_required_without_suggestion():
    """追问收归代码：每层只问'必填但没建议值'的字段（有建议值的不追问）。"""
    manual = _chip_manual()
    ctx = guidance.begin_layer(manual, "boundary")
    # chip 场景边界层必填字段均有案例建议值 → 缺失必填为空（不追问）
    assert guidance.missing_required_fields(ctx) == []
    # 有建议值的必填字段（如 feature 类型）不在追问里
    assert "boundary.ht.HeatSource.0.feature" not in guidance.missing_required_fields(ctx)
    # 注入一个'必填但没建议值'的字段 → 出现在缺失必填追问里
    f = guidance.GuidanceField(
        key="boundary.ht.FakeBC.0.power_no_suggestion", label="缺建议必填功率",
        layer="boundary", kind=guidance.FieldKind.VALUE,
        path="physics_interfaces[0].boundary_conditions[0].parameters.power_no_suggestion",
        source_case="", suggested_value="", required=True)
    ctx.field_map[f.key] = f
    ctx.fields.append(f)
    ctx.pending.append(f.key)
    missing = guidance.missing_required_fields(ctx)
    assert f.key in missing
    assert "boundary.ht.HeatSource.0.feature" not in missing


def test_code_present_round_asks_only_missing_required():
    """追问收归代码：代码展示建议方案时，只追问缺失必填字段（有建议值的不出现）。"""
    import io
    import contextlib
    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    scaffold = _scaffold_for(state)
    scaffold.brain = _RecordingBrain()
    _enter_layer_code(state, "boundary")
    # 注入一个'必填但没建议值'的字段
    f = guidance.GuidanceField(
        key="boundary.ht.FakeBC.0.power_no_suggestion", label="缺建议必填功率",
        layer="boundary", kind=guidance.FieldKind.VALUE,
        path="physics_interfaces[0].boundary_conditions[0].parameters.power_no_suggestion",
        source_case="", suggested_value="", required=True)
    ctx = state.current_layer_ctx()
    ctx.field_map[f.key] = f
    ctx.fields.append(f)
    ctx.pending.append(f.key)

    scaffold._run_guidance([], verbose=False)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        result = scaffold._code_present_guidance_round([], verbose=False)
    assert result == "handled"
    out = buf.getvalue()
    assert "建议方案" in out
    assert "（待补充）" in out            # 缺失必填字段标待补充，不伪造建议值
    assert "缺建议必填功率" in out        # 缺失必填字段被代码追问
    assert "以下必填项没有可参考的建议值" in out


def test_confirm_advances_layer_without_llm(monkeypatch):
    """推进收归代码：用户'确认' → 代码采纳建议 → 确认清单 → 推进下一层，全程不依赖 LLM。"""
    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    scaffold = _scaffold_for(state)
    scaffold.brain = _RaisingBrain()   # LLM 不可用 → 展示/采纳/推进必须由代码完成
    msgs = [{"role": "user", "content": CHIP_SCENE}]

    # 首层 overall：代码展示建议方案（dry input 委托 KB）→ 进入 confirming
    scaffold._run_guidance(msgs, verbose=False)
    assert scaffold._code_present_guidance_round(msgs, verbose=False) == "handled"
    assert state.current_layer_ctx().status == guidance.LayerStatus.CONFIRMING

    # 用户'确认' → 代码推进到下一层
    monkeypatch.setattr(scaffold, "_guidance_dry_input", lambda s: "确认")
    scaffold._run_guidance(msgs, verbose=False)
    assert scaffold._code_present_guidance_round(msgs, verbose=False) == "handled"
    assert state.current_layer == "geometry"
    assert "overall" in state.layer_done


def test_llm_never_granted_tools_in_enhanced_mode():
    """工具调用收归代码：增强模式 brain.chat 不传工具列表（LLM 无工具可调）。"""
    from src.agent.main import SYSTEM_PROMPT
    import io
    import contextlib
    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    scaffold = _scaffold_for(state)
    brain = _RecordingBrain()
    scaffold.brain = brain
    msgs = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": CHIP_SCENE},
    ]
    with contextlib.redirect_stdout(io.StringIO()):
        scaffold.run(msgs, verbose=False)
    assert state.converged and state.stage == "output"
    assert brain.chat_calls, "运行过程应调用 LLM（抽取/出口翻译）"
    for call in brain.chat_calls:
        assert not call.get("tools"), "LLM 不应被授予任何工具"
    # 代码侧工具仍在（检索/验证/量级校验由代码驱动，但不传给 LLM）
    assert scaffold.tool_map, "工具应在 scaffold 内供代码调用，而非 LLM"
