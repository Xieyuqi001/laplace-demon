"""
任务指令卡 (Task Instruction Card)
==================================
每轮给 LLM 注入一张确定性的"任务指令卡"（一条 system 消息），替代多提示堆叠
（SYSTEM_PROMPT + GUIDANCE_STAGE_HINT + LAYER-ELICIT 一堆提示让 LLM 自己"猜"该做什么）。

卡片明确告知 LLM：
  1. 当前在哪 — 第几层、层名、层 key、层状态（gathering / confirming）
  2. 你的任务 — 这一轮具体做什么
  3. 你不要做 — 明确禁止清单，防止越权（重复展示建议方案、追问新参数、调用工具、推进层）

生成逻辑是**查表**，不是 LLM 生成：
  - 状态定了 → 卡就定了（代码确定性）
  - 判定依据：state.current_layer + 层状态（gathering/confirming）+ 是否首次呈现建议方案

四种卡（对应不同状态）：
  - proposal_present   首次展示建议方案：把建议方案翻译成用户能懂的话，请用户确认
  - respond            gathering 等待回答：回应用户，处理修改/追问，不新问参数
  - confirm_list       confirming：把确认清单给用户，请最终确认
  - proposal_followup  用户追问建议方案依据：用已存储的解释回应，不展开新建议

纯逻辑模块：只鸭子类型访问 state，不 import scaffold（避免循环依赖）。
"""

from dataclasses import dataclass

from .guidance import LAYER_INDEX, LAYER_SPEC, LayerStatus


# ── 标记（供 scaffold 的 _replace_guidance_hint 按标记替换/追加） ──
TASK_CARD_MARKER = "[TASK-CARD]"             # 每轮主任务卡（每轮只保留最新一张）
PROPOSAL_FOLLOWUP_MARKER = "[PROPOSAL-DETAIL]"  # 用户追问依据的副卡（与主卡并存）


# ── 任务卡结构 ─────────────────────────────────────────────

@dataclass(frozen=True)
class TaskCard:
    layer_index: int
    layer_key: str
    layer_title: str
    status: str                    # gathering | confirming
    status_desc: str               # 人类可读的状态描述
    mode: str                      # proposal_present | respond | confirm_list | proposal_followup
    task: str                      # 你的任务
    prohibitions: tuple[str, ...]  # 你不要做


# ── 查表：模式 → 卡内容 ────────────────────────────────────
# 卡内容由代码确定（状态定了卡就定了），LLM 不参与生成。

_TASK_TABLE: dict[str, dict] = {
    "proposal_present": {
        "status": "gathering",
        "status_desc": "gathering（本层首次呈现建议方案）",
        "task": "本层建议方案已由系统代码直接呈现给用户，请用户确认，或告诉你要调整的项；"
                "若用户追问依据，用下方参考内容（已存储的解释）回应。",
        "prohibitions": (
            "不要重复展示代码已呈现的建议方案（展示由系统代码完成，你只做语言回应）",
            "不要新增、删改或重排建议方案条目（采纳/修改由系统代码处理）",
            "不要追问建议方案以外的新参数",
            "不要调用任何工具",
            "不要自行推进层或阶段",
        ),
    },
    "respond": {
        "status": "gathering",
        "status_desc": "gathering（建议方案已呈现，等待用户回答）",
        "task": "回应用户本轮的话：确认 → 简短确认；给修改/数值 → 复述收到的修改；"
                "追问依据 → 从下方参考内容调出解释说明。",
        "prohibitions": (
            "不要重复展示本层建议方案整表",
            "不要追问新参数",
            "不要调用任何工具",
            "不要自行推进层或阶段（采纳、补填、推进由系统代码处理）",
        ),
    },
    "confirm_list": {
        "status": "confirming",
        "status_desc": "confirming（本层信息已收集完毕，等待用户最终确认）",
        "task": "本层确认清单已由系统代码直接呈现给用户，请用户做最终确认"
                "（确认本层 / 指出要修改的项）。",
        "prohibitions": (
            "不要重复展示代码已呈现的确认清单（展示由系统代码完成）",
            "不要重复展示之前的建议方案",
            "不要追问新参数",
            "不要调用任何工具",
            "不要自行推进到下一层（须用户明确确认后由系统代码推进）",
        ),
    },
    "proposal_followup": {
        "status": "gathering",
        "status_desc": "gathering（用户正在追问本层建议方案的依据）",
        "task": "用户正在追问本层建议方案的依据。用下方已存储的解释回应用户"
                "（自然语言转述，不要照抄格式）。",
        "prohibitions": (
            "不要展开新的建议方案",
            "不要追问新参数",
            "不要把这次追问当作字段回答去填参数",
            "不要调用任何工具",
            "不要推进层或阶段",
        ),
    },
}


def determine_mode(state, entry: bool | None = None) -> str:
    """确定性判定本轮任务卡模式（查表 key）。

    判定依据（代码确定性，不依赖 LLM）：
      1. 层状态 = confirming → confirm_list
      2. gathering + 首次呈现建议方案（entry=True / proposal_shown=False）→ proposal_present
      3. gathering + 建议方案已呈现过（entry=False / proposal_shown=True）→ respond
    无当前层 → respond（保守兜底，避免越权动作）。
    """
    ctx = state.current_layer_ctx()
    if ctx is None:
        return "respond"
    if getattr(ctx, "status", LayerStatus.GATHERING) == LayerStatus.CONFIRMING:
        return "confirm_list"
    if entry is None:
        entry = not getattr(ctx, "proposal_shown", True)
    return "proposal_present" if entry else "respond"


def _make_card(state, mode: str) -> TaskCard:
    """按模式查表 + 从 state 取层定位信息，组装任务卡。"""
    ctx = state.current_layer_ctx()
    if ctx is not None:
        layer_index = ctx.index
        layer_key = ctx.key
        layer_title = ctx.title
    else:
        layer_key = state.current_layer or "?"
        layer_index = LAYER_INDEX.get(layer_key, 0)
        spec = LAYER_SPEC.get(layer_key)
        layer_title = spec.title if spec else "?"
    t = _TASK_TABLE[mode]
    return TaskCard(
        layer_index=layer_index,
        layer_key=layer_key,
        layer_title=layer_title,
        status=t["status"],
        status_desc=t["status_desc"],
        mode=mode,
        task=t["task"],
        prohibitions=t["prohibitions"],
    )


def build_task_card(state, entry: bool | None = None) -> TaskCard:
    """按层状态 + 是否首次呈现建议方案，查表生成主任务卡。"""
    return _make_card(state, determine_mode(state, entry))


def build_followup_card(state) -> TaskCard:
    """用户追问建议方案依据 → 固定 proposal_followup 任务卡。"""
    return _make_card(state, "proposal_followup")


def card_to_message(card: TaskCard, content: str = "",
                    marker: str = TASK_CARD_MARKER) -> str:
    """把任务卡（+ 代码提供的参考内容）格式化为一条 system 消息文本。

    content 是代码生成/存储的参考内容（建议方案 / 确认清单 / 已存储的解释），
    随卡注入；LLM 只做翻译与呈现，不自行生成新建议。
    """
    lines = [
        f"[SYSTEM] {marker}",
        f"当前在哪：第 {card.layer_index} 层 {card.layer_title}"
        f"（{card.layer_key}），状态：{card.status_desc}",
        f"你的任务：{card.task}",
        "你不要做：",
    ]
    for p in card.prohibitions:
        lines.append(f"  - {p}")
    if content:
        lines.append("────────────────────")
        lines.append("[参考内容（由系统代码提供，据此翻译/呈现）]")
        lines.append(content)
    return "\n".join(lines)
