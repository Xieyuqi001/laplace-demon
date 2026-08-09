"""
单元测试: 挑战分级门控 (challenge gating)
=========================================
覆盖:
  1. challenge.compute_challenge_level 的四个等级判定逻辑
  2. scaffold 在 verifying 阶段对不同等级注入不同的系统提示
  3. SessionState.challenge_level 记录正确

运行:
  python -X utf8 -m pytest src/agent/test_challenge.py -v
"""

import os
import sys

# 保证项目根目录可导入 (src 目录没有 __init__.py, 各导入模式都可靠)
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.agent.challenge import (
    compute_challenge_level,
    CHALLENGE_ACCEPT,
    CHALLENGE_PROMPT,
    CHALLENGE_CHALLENGE,
    CHALLENGE_BLOCK,
)
from src.agent.scaffold import Scaffold
from src.agent.state import SessionState
from src.agent.tools.magnitude_validate import validate_magnitude
from src.agent.tools.factor_retrieve import retrieve_factor_judgments


# ── 测试夹具 ────────────────────────────────────────────

class _DummyBrain:
    """只满足 Scaffold 构造要求的最小假大脑 (测试不触发真实 LLM)。"""

    def chat(self, messages, tools=None):
        raise AssertionError("测试中不应调用真实大脑")


# 反例条目 (negation_check 返回格式)
NEG_HIGH = {
    "type": "not_applicable",
    "warning": "皮肤表面固定温度会阻止血液灌注换热,结果可能完全错误",
    "factor": "皮肤表面温度",
    "severity": "严重 (high) — 可能导致结果完全错误",
    "case_id": "01_chip_cooling",
    "source": "apps/chip_cooling",
}
NEG_MEDIUM = {
    "type": "not_applicable",
    "warning": "该设置需要确认是否适用于当前场景",
    "factor": "自然对流",
    "severity": "中等 (medium) — 需要用户确认是否适用",
    "case_id": "backstep_laminar_001",
    "source": "apps/backstep",
}
NEG_LOW = {
    "type": "alternative",
    "scenario": "轻微条件",
    "suggestion": "仅在特定条件下需要注意",
    "factor": "接触热阻",
    "severity": "轻微 (low) — 仅在特定条件下需要注意",
    "case_id": "heat_sink_conjugate_001",
    "source": "apps/heat_sink",
}


def _magnitude(param_name, value, scene="自然对流"):
    """调用真实 validate_magnitude 工具,拿到带 param_name/value 的返回 dict。"""
    return validate_magnitude.run(
        param_name=param_name, value=value, unit="W/(m^2*K)", scene=scene
    )


MAG_OK = _magnitude("convection_coefficient", 10)           # 范围内
MAG_WARN_MILD = _magnitude("convection_coefficient", 30)    # 30 vs [2,25], 1.2 倍 → prompt
MAG_BLOCK = _magnitude("convection_coefficient", 1_000_000)  # 1e6 vs 25, 40000 倍 → block
MAG_ERROR = _magnitude("no_such_param", 5)                  # 未知参数 → error → challenge


def _scaffold():
    """构造一个可测试的 Scaffold + SessionState。"""
    state = SessionState("测试")
    scaffold = Scaffold(_DummyBrain(), [], state=state)
    return scaffold, state


# ── 1. 等级判定逻辑 ─────────────────────────────────────

def test_accept_empty():
    r = compute_challenge_level([], [])
    assert r["level"] == CHALLENGE_ACCEPT
    assert r["affected_factors"] == []


def test_accept_low_severity_only():
    r = compute_challenge_level([NEG_LOW], [])
    assert r["level"] == CHALLENGE_ACCEPT


def test_accept_ok_magnitude():
    r = compute_challenge_level([], [MAG_OK])
    assert r["level"] == CHALLENGE_ACCEPT


def test_prompt_medium_negation():
    r = compute_challenge_level([NEG_MEDIUM], [])
    assert r["level"] == CHALLENGE_PROMPT
    assert "自然对流" in r["affected_factors"]
    assert r["reason"]


def test_prompt_mild_magnitude_warning():
    r = compute_challenge_level([], [MAG_WARN_MILD])
    assert r["level"] == CHALLENGE_PROMPT
    # 轻微偏离不升级为 challenge/block
    assert r["level"] != CHALLENGE_CHALLENGE


def test_challenge_high_negation():
    r = compute_challenge_level([NEG_HIGH], [])
    assert r["level"] == CHALLENGE_CHALLENGE
    assert "皮肤表面温度" in r["affected_factors"]
    assert any("negation_high" == t["kind"] for t in r["triggers"])


def test_challenge_magnitude_error_unknown_param():
    r = compute_challenge_level([], [MAG_ERROR])
    assert r["level"] == CHALLENGE_CHALLENGE
    assert any("magnitude_error" == t["kind"] for t in r["triggers"])


def test_block_severe_deviation():
    r = compute_challenge_level([], [MAG_BLOCK])
    assert r["level"] == CHALLENGE_BLOCK
    assert any("magnitude_block" == t["kind"] for t in r["triggers"])


def test_higher_level_wins():
    # medium + high → challenge
    assert compute_challenge_level([NEG_MEDIUM, NEG_HIGH], [])["level"] == CHALLENGE_CHALLENGE
    # high 反例 + 轻微 warning → challenge (high 优先)
    assert compute_challenge_level([NEG_HIGH], [MAG_WARN_MILD])["level"] == CHALLENGE_CHALLENGE
    # 任何反例 + block 量级 → block (block 最高)
    assert compute_challenge_level([NEG_HIGH], [MAG_BLOCK])["level"] == CHALLENGE_BLOCK


def test_suggestions_present_when_needed():
    r = compute_challenge_level([NEG_HIGH], [MAG_BLOCK])
    assert r["suggestions"], "challenge/block 等级应给出替代建议"


# ── 2. Scaffold 注入不同等级的提示 ──────────────────────

def _base_messages():
    return [{"role": "system", "content": "SYSTEM_PROMPT"}, {"role": "user", "content": "测试输入"}]


def test_scaffold_injects_challenge_hint():
    scaffold, state = _scaffold()
    state.retrieved_warnings = [NEG_HIGH]
    out = scaffold._inject_challenge_gate(_base_messages(), verbose=False)
    assert state.challenge_level == CHALLENGE_CHALLENGE
    system_contents = [m["content"] for m in out if m["role"] == "system"]
    assert any("等级: challenge" in c for c in system_contents)


def test_scaffold_injects_block_hint():
    scaffold, state = _scaffold()
    state.magnitude_results = [MAG_BLOCK]
    out = scaffold._inject_challenge_gate(_base_messages(), verbose=False)
    assert state.challenge_level == CHALLENGE_BLOCK
    system_contents = [m["content"] for m in out if m["role"] == "system"]
    assert any("等级: block" in c for c in system_contents)


def test_scaffold_injects_prompt_hint():
    scaffold, state = _scaffold()
    state.retrieved_warnings = [NEG_MEDIUM]
    out = scaffold._inject_challenge_gate(_base_messages(), verbose=False)
    assert state.challenge_level == CHALLENGE_PROMPT
    system_contents = [m["content"] for m in out if m["role"] == "system"]
    assert any("等级: prompt" in c for c in system_contents)


def test_scaffold_accept_injects_nothing():
    scaffold, state = _scaffold()
    messages = _base_messages()
    out = scaffold._inject_challenge_gate(messages, verbose=False)
    assert state.challenge_level == CHALLENGE_ACCEPT
    # 不注入任何提示,消息列表不变
    assert len(out) == len(messages)


def test_scaffold_hint_injected_only_once():
    scaffold, state = _scaffold()
    state.retrieved_warnings = [NEG_HIGH]
    out = scaffold._inject_challenge_gate(_base_messages(), verbose=False)
    out = scaffold._inject_challenge_gate(out, verbose=False)
    count = sum(1 for m in out if m["role"] == "system" and "等级: challenge" in m.get("content", ""))
    assert count == 1


def test_scaffold_caches_magnitude_results():
    # 验证 _handle_tool_calls 会把 validate_magnitude 结果缓存到 state
    state = SessionState("测试")
    scaffold = Scaffold(_DummyBrain(), [validate_magnitude], state=state)
    response = {
        "role": "assistant",
        "content": None,
        "tool_calls": [{
            "id": "call_1",
            "name": "validate_magnitude",
            "arguments": {
                "param_name": "convection_coefficient",
                "value": 1_000_000,
                "unit": "W/(m^2*K)",
                "scene": "自然对流",
            },
        }],
    }
    messages = []
    scaffold._handle_tool_calls(response, messages, verbose=False)
    assert len(state.magnitude_results) == 1
    assert state.magnitude_results[0]["param_name"] == "convection_coefficient"
    assert state.magnitude_results[0]["value"] == 1_000_000


# ── 3. SessionState.challenge_level 记录 ────────────────

def test_state_challenge_level_default_none():
    assert SessionState("测试").challenge_level is None


def test_state_summary_includes_challenge_level():
    state = SessionState("测试")
    state.challenge_level = CHALLENGE_BLOCK
    s = state.summary()
    assert s["challenge_level"] == CHALLENGE_BLOCK
    assert s["magnitude_count"] == 0
    assert "revalidation_pending" in s


# ── 4. block 门控端到端行为 (scaffold._run_enhanced) ──────

class _ScriptedBrain:
    """按预设剧本逐次返回响应的假大脑, 用于端到端驱动 _run_enhanced。"""

    def __init__(self, turns):
        self.turns = list(turns)
        self.i = 0

    def chat(self, messages, tools=None):
        if self.i < len(self.turns):
            r = self.turns[self.i]
            self.i += 1
            return dict(r)
        # 剧本用尽: 返回一段文字, 避免循环卡死在无输出
        return {"role": "assistant", "content": "继续。", "tool_calls": None}

    def has_tool_call(self, response):
        return bool(response.get("tool_calls"))

    def has_text(self, response):
        content = response.get("content")
        return bool(content and content.strip())


def _turn_text(text):
    return {"role": "assistant", "content": text, "tool_calls": None}


def _turn_tool(name, args, call_id="call_1"):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": call_id, "name": name, "arguments": args}],
    }


BAD_MAG_ARGS = {
    "param_name": "convection_coefficient",
    "value": 1_000_000,   # 1e6 vs 上限 25 → 40000 倍 → block
    "unit": "W/(m^2*K)",
    "scene": "自然对流",
}
GOOD_MAG_ARGS = {
    "param_name": "convection_coefficient",
    "value": 10,          # 在 [2, 25] 范围内 → accept
    "unit": "W/(m^2*K)",
    "scene": "自然对流",
}


def _enhanced_msgs():
    return [
        {"role": "system", "content": "SYSTEM_PROMPT"},
        {"role": "user", "content": "测试输入"},
    ]


def test_block_holds_verifying_until_revalidated():
    """block 档: 暂停对话等待修正; 修正值重新通过量级校验后才推进到 output。"""
    state = SessionState("测试")
    scaffold = Scaffold(
        _ScriptedBrain([
            _turn_tool("validate_magnitude", BAD_MAG_ARGS, "c1"),
            _turn_text("数值异常，请确认。"),
            _turn_text("这个数值严重不合理，请修正。"),
            _turn_tool("validate_magnitude", GOOD_MAG_ARGS, "c2"),
            _turn_text("已修正，验证通过。"),
            _turn_text("整合输出完成。"),
        ]),
        [validate_magnitude],
        state=state,
        dry_run=True,
    )
    msgs = _enhanced_msgs()
    result = scaffold._run_enhanced(msgs, verbose=False)

    assert result == "整合输出完成。"
    assert state.stage == "output"
    assert state.converged
    # block 档确实暂停了对话: 挑战提示注入 + 修正回应被追加为用户消息
    # (工具调用消息 content 为 None, 需兜底为空串)
    all_content = " ".join((m.get("content") or "") for m in msgs)
    assert "等级: block" in all_content
    assert "我修正数值后再继续" in all_content


def test_block_does_not_advance_without_revalidation():
    """用户修正后若修正值未重新通过量级校验, 流程停留在 verifying, 不推进。"""
    state = SessionState("测试")
    scaffold = Scaffold(
        _ScriptedBrain([
            _turn_tool("validate_magnitude", BAD_MAG_ARGS, "c1"),
            _turn_text("数值异常，请确认。"),
            _turn_text("这个数值严重不合理，请修正。"),
            # 剧本用尽 → 之后每次都只返回 "继续。", 不再重新校验修正值
        ]),
        [validate_magnitude],
        state=state,
        dry_run=True,
        max_steps=3,
    )
    msgs = _enhanced_msgs()
    result = scaffold._run_enhanced(msgs, verbose=False)

    assert "已达到最大步数" in result
    assert state.stage == "verifying"
    assert not state.converged
    assert state.revalidation_pending


def test_verifying_text_without_tool_does_not_break():
    """verifying 阶段 LLM 仅输出文字 (不主动调验证工具) 不应终止循环。

    新架构: 进入 verifying 时 scaffold 自动执行反例检索 (auto_verified),
    推进到 converging 不依赖 LLM 是否主动调用验证工具。
    剧本: eliciting 文字 → verifying 文字 → converging 文字 (收敛返回)。
    """
    state = SessionState("测试")
    scaffold = Scaffold(
        _ScriptedBrain([
            _turn_text("开始核查。"),
            _turn_text("正在检查反例。"),
            _turn_text("整合输出完成。"),
        ]),
        [validate_magnitude],
        state=state,
        dry_run=True,
    )
    msgs = _enhanced_msgs()
    result = scaffold._run_enhanced(msgs, verbose=False)

    assert result == "整合输出完成。"
    assert state.stage == "output"
    assert state.converged
    # 自动验证已执行 (推进不依赖 LLM 主动调验证工具)
    assert state.auto_verified


def test_supplement_returns_to_eliciting():
    """converging 阶段用户补充信息 → 回到 eliciting 继续收集, 而非直接收敛。

    用 monkeypatch 覆盖 input(), 让 dry_run=False 下也能自定义用户回复。

    剧本: eliciting → verifying → converging(草案) → 用户补充 → 回到 eliciting
          → verifying → converging(新方案) → 用户确认 → 收敛。
    """
    import builtins

    state = SessionState("测试")
    scaffold = Scaffold(
        _ScriptedBrain([
            _turn_text("开始收集。"),
            _turn_text("开始核查。"),
            _turn_text("这是方案草案。"),
            _turn_text("请问环境温度是多少？"),
            _turn_text("开始核查。"),
            _turn_text("最终方案完成。"),
        ]),
        [validate_magnitude],
        state=state,
        dry_run=False,  # 关闭 dry-run, 走真实 input()
    )

    # 4 次 input():
    #   1) eliciting 回答风速
    #   2) converging 输出草案后: 用户补充信息 (触发 reset_elicit)
    #   3) 回到 eliciting 后回答环境温度
    #   4) 第二次 converging 输出新方案后: 用户确认
    user_responses = iter(["风速是 2 m/s", "补充：环境温度 25°C", "温度 37°C", "确认"])

    def fake_input(prompt="", *args, **kwargs):
        try:
            return next(user_responses)
        except StopIteration:
            return "确认"

    original_input = builtins.input
    builtins.input = fake_input
    try:
        msgs = _enhanced_msgs()
        result = scaffold._run_enhanced(msgs, verbose=False)
    finally:
        builtins.input = original_input

    # 用户补充后回到 eliciting, 最终确认后收敛
    assert state.converged
    assert state.stage == "output"
    # 返回的是最终方案文本 (第二次 converging 被确认的方案)
    assert result == "最终方案完成。"
    # 确实经历了"回到 eliciting" (重新初始化被重置)
    assert state.elicit_initialized


# ── 5. 状态机驱动信息收集 (eliciting) ──────────────────

# 用于触发知识库检索的场景描述 (命中皮肤/生物传热相关案例)
_SKIN_SCENE = "皮肤热敷贴 发热贴 皮肤表面 温度分布"


def test_eliciting_populates_missing_factors():
    """进入 eliciting 时自动检索知识库, missing_factors 被真实赋值 (非空)。"""
    state = SessionState(_SKIN_SCENE)
    scaffold = Scaffold(_DummyBrain(), [retrieve_factor_judgments], state=state)
    out = scaffold._init_eliciting(_enhanced_msgs(), verbose=False)

    assert state.elicit_initialized, "eliciting 应已初始化 (知识库因子集)"
    assert state.retrieved_judgments, "应自动调用 retrieve_factor_judgments"
    assert state.missing_factors, "missing_factors 应从知识库因子集中真实赋值, 不能为空"
    # 缺失因子应来自知识库判断链的 factor 字段
    kb_factors = {j.get("factor") for j in state.retrieved_judgments}
    assert set(state.missing_factors) <= kb_factors
    # 缺失因子清单已注入上下文
    assert any("[ELICIT-MISSING]" in (m.get("content") or "") for m in out)


def test_eliciting_drives_questioning_of_missing_factors():
    """eliciting 阶段状态机注入缺失因子清单 (批量模式, 非逐轮追问)。

    批量模式: 首次进入时注入 [ELICIT-MISSING] 完整清单, 请用户一次答完;
    不再注入逐轮 [ELICIT-TARGET]。清单注入后进入 eliciting 交互。
    dry-run 下用户委托"其他参数你帮我定吧" → 未被关键词命中的缺失因子按跳过
    处理 (取知识库默认值), 全部识别出的缺失因子最终都被覆盖或跳过, 流程推进到
    output。因此运行结束后 missing_factors 为空是预期的收敛态; 对"缺失因子曾被
    真实识别"的验证改为: 检索已执行 + 批量清单已注入 + 全部知识库因子都被覆盖
    或跳过。
    """
    state = SessionState(_SKIN_SCENE)
    scaffold = Scaffold(
        _ScriptedBrain([_turn_text("请提供该因子。")]),
        [retrieve_factor_judgments],
        state=state,
        dry_run=True,
    )
    msgs = _enhanced_msgs()
    scaffold._run_enhanced(msgs, verbose=False)

    assert state.elicit_initialized
    # 知识库检索真实执行 (因子判断链已装入)
    assert state.retrieved_judgments, "应自动调用 retrieve_factor_judgments"
    kb_factors = {j.get("factor") for j in state.retrieved_judgments if j.get("factor")}
    assert kb_factors, "知识库应返回因子判断链"
    # 注入完整批量清单 (不再有逐轮 [ELICIT-TARGET])
    all_content = " ".join((m.get("content") or "") for m in msgs)
    assert "[ELICIT-MISSING]" in all_content, "应注入缺失因子批量清单"
    assert "[ELICIT-TARGET]" not in all_content, "批量模式不应注入逐轮追问提示"
    # 缺失因子曾被真实识别: 全部知识库因子都被覆盖或跳过 (处理集 ⊆ 知识库因子集)
    handled = state.covered_factors | state.skipped_factors
    assert handled, "缺失因子应被识别并处理 (至少覆盖/跳过一项)"
    assert handled <= kb_factors, "被处理因子应来自知识库因子集"
    # dry-run 下用户回答 + 委托 → 缺失因子清空, 流程收敛到 output
    assert not state.missing_factors
    assert state.converged and state.stage == "output"


def test_update_mentioned_auto_removes_covered_factor():
    """update_mentioned 时若用户文本包含缺失因子的关键词, 自动移除该因子。"""
    state = SessionState("测试")
    state.set_missing(["blood_perfusion_parameters", "convective_boundary_approximation"])
    state.update_mentioned("_last_input", "血流灌注率是 2e-4 每秒")
    # 中文别名命中 blood_perfusion_parameters
    assert "blood_perfusion_parameters" not in state.missing_factors
    assert "blood_perfusion_parameters" in state.covered_factors
    # 未提及的因子仍缺失
    assert "convective_boundary_approximation" in state.missing_factors


def test_mark_factor_skipped_on_dont_know():
    """用户明确表示不知道/跳过 → 该因子不再作为缺失因子 (记录跳过)。"""
    state = SessionState("测试")
    state.set_missing(["inlet_velocity_profile"])
    state.mark_factor_skipped("inlet_velocity_profile")
    assert "inlet_velocity_profile" not in state.missing_factors
    assert "inlet_velocity_profile" in state.skipped_factors
    assert "inlet_velocity_profile" in state.covered_factors


def test_scaffold_is_skip_answer():
    """_is_skip_answer 识别"不知道/跳过"类回答。"""
    assert Scaffold._is_skip_answer("不知道")
    assert Scaffold._is_skip_answer("这个我跳过吧")
    assert Scaffold._is_skip_answer("不太确定")
    assert not Scaffold._is_skip_answer("风速是 2 m/s")
    assert not Scaffold._is_skip_answer("45 度")


def test_reset_elicit_clears_initialization():
    """reset_elicit 清空 elicit_initialized / pending_factor, 供补充信息后重新评估。"""
    state = SessionState("测试")
    state.elicit_initialized = True
    state.pending_factor = "some_factor"
    state.reset_elicit()
    assert state.stage == "eliciting"
    assert not state.elicit_initialized
    assert state.pending_factor is None
    assert not state.converged
