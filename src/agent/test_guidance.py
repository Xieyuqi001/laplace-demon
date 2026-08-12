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
    fills = guidance.parse_answer(ctx, "芯片发热功率 3W")
    p0 = [f for f in fills if f.key == "boundary.ht.HeatSource.0.P0"]
    assert p0 and p0[0].value == "3[W]"


def test_parse_answer_fills_mode():
    manual = _chip_manual()
    ctx = guidance.begin_layer(manual, "overall")
    fills = guidance.parse_answer(ctx, "稳态就行")
    st = [f for f in fills if f.key == "overall.study_type"]
    assert st and st[0].value == "stationary"


def test_parse_answer_multiple_fields():
    manual = _chip_manual()
    ctx = guidance.begin_layer(manual, "boundary")
    fills = guidance.parse_answer(ctx, "芯片发热功率 3W，环境温度 25 度")
    vals = {f.key: f.value for f in fills}
    assert vals.get("boundary.ht.HeatSource.0.P0") == "3[W]"
    assert vals.get("boundary.ht.ConvectiveHeatFlux.1.Text") == "25[degC]"


def test_parse_answer_empty_for_irrelevant_text():
    manual = _chip_manual()
    ctx = guidance.begin_layer(manual, "boundary")
    fills = guidance.parse_answer(ctx, "嗯好的")
    assert fills == []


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
    fills = guidance.parse_answer(ctx, "稳态")
    for f in fills:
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
    fills = guidance.parse_answer(ctx, "稳态就行")
    st = [f for f in fills if f.key == "solver.study_type"]
    assert st and st[0].value == "stationary"
    # 用户说瞬态/温度循环 → time_dependent
    fills2 = guidance.parse_answer(ctx, "按温度循环瞬态来算")
    assert any(f.key == "solver.study_type" and f.value == "time_dependent" for f in fills2)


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
