"""
单元测试: 任务指令卡 (task_card.py)
====================================
覆盖:
  1. 不同层状态 → 不同任务卡（查表确定性, 不是 LLM 生成）
  2. 任务卡含"你的任务 / 你不要做"结构
  3. card_to_message 格式化（当前在哪 / 任务 / 禁止清单 / 参考内容）
  4. determine_mode 判定逻辑（entry / proposal_shown / confirming）
  5. scaffold._run_guidance 每轮注入 [TASK-CARD]，包装原建议方案/确认清单
  6. 用户追问依据 → 注入 [PROPOSAL-DETAIL] 副卡（不与主卡互相覆盖）
  7. guidance_mode 不再注入模糊的 GUIDANCE_STAGE_HINT（任务卡为准）

运行:
  python -X utf8 -m pytest src/agent/test_task_card.py -v
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.agent import guidance, task_card
from src.agent.state import SessionState
from src.agent.scaffold import Scaffold
from src.agent.task_card import (
    build_task_card,
    build_followup_card,
    card_to_message,
    determine_mode,
    TASK_CARD_MARKER,
    PROPOSAL_FOLLOWUP_MARKER,
)

CHIP_SCENE = "芯片散热 空气自然对流 环境25度 结温85度"


def _state_at_layer(layer="overall", status="gathering", proposal_shown=False):
    """构造已进入指定层的状态（manual 就绪）。"""
    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    guidance.begin_session(state)
    ctx = guidance.begin_layer(state.manual, layer)
    state.layer_contexts[ctx.key] = ctx
    state.current_layer = ctx.key
    ctx.proposal_shown = proposal_shown
    if status == "confirming":
        ctx.status = guidance.LayerStatus.CONFIRMING
    return state


def _scaffold_for(state):
    from src.agent.brain import Brain
    from src.agent.main import get_tools
    return Scaffold(Brain(dry_run=True), get_tools(), max_steps=8,
                    state=state, dry_run=True)


def _task_card_msgs(messages, marker=TASK_CARD_MARKER):
    return [m["content"] for m in messages
            if m.get("role") == "system" and marker in (m.get("content") or "")]


# ── 1) 不同层状态 → 不同任务卡 ─────────────────────────────

def test_different_states_generate_different_cards():
    # 首次呈现建议方案 → proposal_present
    c1 = build_task_card(_state_at_layer("overall", "gathering", proposal_shown=False))
    # 建议方案已呈现过 → respond
    c2 = build_task_card(_state_at_layer("overall", "gathering", proposal_shown=True))
    # 层确认中 → confirm_list
    c3 = build_task_card(_state_at_layer("overall", "confirming"))
    # 用户追问依据 → proposal_followup
    c4 = build_followup_card(_state_at_layer("overall", "gathering"))

    assert c1.mode == "proposal_present"
    assert c2.mode == "respond"
    assert c3.mode == "confirm_list"
    assert c4.mode == "proposal_followup"
    # 四种模式互不相同
    assert len({c1.mode, c2.mode, c3.mode, c4.mode}) == 4


def test_same_state_same_card_deterministic():
    """状态定了卡就定了（查表确定性）。"""
    s1 = _state_at_layer("boundary", "gathering", proposal_shown=True)
    s2 = _state_at_layer("boundary", "gathering", proposal_shown=True)
    c1, c2 = build_task_card(s1), build_task_card(s2)
    assert c1.mode == c2.mode == "respond"
    assert c1.task == c2.task
    assert c1.prohibitions == c2.prohibitions


def test_card_mode_specific_tasks():
    # 首次展示建议：把建议方案翻译给用户, 请确认
    assert "请用户确认" in build_task_card(
        _state_at_layer("overall", "gathering", proposal_shown=False)).task
    # gathering 等待回答：回应用户, 处理修改/追问
    r = build_task_card(_state_at_layer("overall", "gathering", proposal_shown=True))
    assert "回应用户" in r.task
    assert "不要追问新参数" in r.prohibitions
    # confirming：把确认清单给用户, 请最终确认
    assert "确认清单" in build_task_card(_state_at_layer("overall", "confirming")).task
    assert "最终确认" in build_task_card(_state_at_layer("overall", "confirming")).task
    # 用户追问解释：用提供的解释回应, 不展开新建议
    f = build_followup_card(_state_at_layer("overall", "gathering"))
    assert "用下方已存储的解释回应" in f.task
    assert "不要展开新的建议方案" in f.prohibitions


# ── 2) 任务卡含"你的任务 / 你不要做" ──────────────────────

def test_card_message_has_task_and_prohibitions():
    for card in (
        build_task_card(_state_at_layer("overall", "gathering", proposal_shown=False)),
        build_task_card(_state_at_layer("overall", "gathering", proposal_shown=True)),
        build_task_card(_state_at_layer("overall", "confirming")),
        build_followup_card(_state_at_layer("overall", "gathering")),
    ):
        msg = card_to_message(card)
        assert "你的任务：" in msg
        assert "你不要做：" in msg
        assert "当前在哪：" in msg
        # 每条禁止都是明确的"不要..."
        assert card.prohibitions
        assert all(p.startswith("不要") for p in card.prohibitions)
        assert card.status in ("gathering", "confirming")


def test_card_embeds_reference_content():
    """建议方案 / 确认清单 / 解释作为'参考内容'随卡注入（展示由代码控制）。"""
    state = _state_at_layer("boundary", "gathering", proposal_shown=True)
    card = build_task_card(state)
    msg = card_to_message(card, content="【建议方案参考文本】")
    assert "[参考内容" in msg
    assert "【建议方案参考文本】" in msg
    # 不传 content → 不含参考内容段
    assert "[参考内容" not in card_to_message(card)


def test_card_contains_current_location():
    state = _state_at_layer("geometry", "confirming")
    card = build_task_card(state)
    assert card.layer_key == "geometry"
    assert card.layer_title == "几何"
    assert card.layer_index == 1
    assert card.status == "confirming"
    msg = card_to_message(card)
    assert "第 1 层" in msg
    assert "几何" in msg


# ── 4) determine_mode 判定逻辑 ────────────────────────────

def test_determine_mode_inference():
    s = _state_at_layer("overall", "gathering", proposal_shown=False)
    assert determine_mode(s) == "proposal_present"
    s2 = _state_at_layer("overall", "gathering", proposal_shown=True)
    assert determine_mode(s2) == "respond"
    # 显式 entry 覆盖 proposal_shown
    assert determine_mode(s, entry=True) == "proposal_present"
    assert determine_mode(s2, entry=True) == "proposal_present"
    assert determine_mode(s2, entry=False) == "respond"
    # confirming 优先于 entry
    s3 = _state_at_layer("overall", "confirming")
    assert determine_mode(s3, entry=True) == "confirm_list"


# ── 5) scaffold._run_guidance 每轮注入 [TASK-CARD] ───────

def test_first_round_injects_proposal_present_card():
    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    scaffold = _scaffold_for(state)
    messages = [{"role": "user", "content": CHIP_SCENE}]
    out = scaffold._run_guidance(messages, verbose=False)
    latest = _task_card_msgs(out)[-1]
    assert "首次呈现建议方案" in latest
    assert "请用户确认" in latest


def test_gathering_injects_task_card_and_switches_to_respond():
    state = _state_at_layer("boundary", "gathering", proposal_shown=False)
    scaffold = _scaffold_for(state)
    messages = [{"role": "user", "content": CHIP_SCENE}]

    # 首次进入该层 → 建议方案卡
    out = scaffold._run_guidance(messages, verbose=False)
    first = _task_card_msgs(out)[-1]
    assert "你的任务：" in first
    assert "你不要做：" in first
    assert "建议方案" in first

    # 同一层第二次进入（建议方案已呈现）→ respond 卡，不再整表重发
    out2 = scaffold._run_guidance(messages, verbose=False)
    second = _task_card_msgs(out2)[-1]
    assert "等待用户回答" in second
    assert "根据知识库" not in second  # 不含 entry=True 的建议方案表头


def test_confirming_injects_confirm_list_card():
    state = _state_at_layer("overall", "confirming")
    state.layer_confirm_asked = False
    scaffold = _scaffold_for(state)
    messages = [{"role": "user", "content": CHIP_SCENE}]
    out = scaffold._run_guidance(messages, verbose=False)
    latest = _task_card_msgs(out)[-1]
    assert "confirming" in latest
    assert "确认清单" in latest
    assert "最终确认" in latest


# ── 6) 用户追问依据 → [PROPOSAL-DETAIL] 副卡 ─────────────

def test_followup_injects_proposal_detail_card():
    state = _state_at_layer("boundary", "gathering", proposal_shown=True)
    scaffold = _scaffold_for(state)
    msgs = [{"role": "user", "content": "为什么发热功率用5W"}]
    scaffold._handle_guidance_user_input("为什么发热功率用5W", verbose=False, messages=msgs)
    cards = _task_card_msgs(msgs, marker=PROPOSAL_FOLLOWUP_MARKER)
    assert cards, "追问应注入 [PROPOSAL-DETAIL] 任务卡"
    assert "你的任务：" in cards[0]
    assert "你不要做：" in cards[0]
    assert "不要展开新的建议方案" in cards[0]
    assert "发热总功率" in cards[0]  # 已存储解释随卡注入


# ── 7) guidance_mode 不再注入模糊阶段提示 ─────────────────

def test_inject_stage_hint_skipped_in_guidance_eliciting():
    """分层引导: 任务卡为准, 不再叠加模糊的 GUIDANCE_STAGE_HINT。"""
    state = SessionState(CHIP_SCENE)
    state.guidance_mode = True
    scaffold = _scaffold_for(state)
    messages = [{"role": "user", "content": CHIP_SCENE}]
    scaffold._inject_stage_hint(messages)
    assert all("STAGE:" not in (m.get("content") or "") for m in messages)


def test_inject_stage_hint_normal_mode_still_works():
    """非分层引导（旧 flat eliciting）仍注入阶段提示（向后兼容）。"""
    state = SessionState(CHIP_SCENE)
    scaffold = _scaffold_for(state)
    messages = [{"role": "user", "content": CHIP_SCENE}]
    scaffold._inject_stage_hint(messages)
    assert any("STAGE: ELICITING" in (m.get("content") or "") for m in messages)
