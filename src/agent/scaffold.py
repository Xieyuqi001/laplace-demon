"""
脚手架 — Agent 执行循环 (带 SessionState 支持)
================================================
这是 agent 最核心的"发动机"。

ReAct 循环:
  1. 把所有消息 (历史+工具结果) 发给大脑
  2. 大脑决定下一步:
     a. 回复文字 → 输出给用户/继续交互
     b. 调用工具 → 脚手架执行工具,结果追加到消息列表,回到步骤 1
  3. 达到最大步数则终止

SessionState 集成:
  - 提供 state 参数时启用增强循环
  - 自动管理 eliciting → verifying → converging → output 阶段
  - 在 eliciting 阶段自动注入追问提示,处理用户输入
  - 向后兼容: 不传 state 时行为与之前完全一致
"""

import copy
import json
from typing import Optional

from . import guidance
from . import task_card
from .task_card import (
    build_task_card,
    build_followup_card,
    card_to_message,
    TASK_CARD_MARKER,
    PROPOSAL_FOLLOWUP_MARKER,
)
from .challenge import (
    compute_challenge_level,
    CHALLENGE_ACCEPT,
    CHALLENGE_BLOCK,
)
from .tool_base import Tool
from .state import SessionState
from .schema_formatter import (
    build_bc_schema,
    extract_llm_draft,
    merge_draft,
    finalize,
    validate_schema,
)


# ── 阶段系统提示模板 ─────────────────────────────────────

STAGE_HINTS = {
    "eliciting": (
        "[SYSTEM STAGE: ELICITING]\n"
        "当前阶段: 信息收集。系统已按知识库因子集识别缺失因子并注入 [ELICIT-MISSING] 清单,"
        "检索/验证由系统代码自动执行。你需要:\n"
        " - 一次性把缺失因子清单完整呈现给用户, 请用户逐项回答 (不要一次只问一个)\n"
        " - 用户可在一条回复里给出多个因子值, 也可能分批补充\n"
        " - 用户说'不知道'/'你帮我定'时, 从知识库判断的 implication 字段取默认值并标注来源+可信度, 不要留下空洞\n"
        " - 你没有工具可调用, 不要尝试调用任何工具\n"
        " - 只有所有缺失因子都被确认(或用户明确授权用默认值)后,才进入 VERIFYING 阶段"
    ),
    "verifying": (
        "[SYSTEM STAGE: VERIFYING]\n"
        "当前阶段: 核查验证。系统已自动执行反例检索与量级验证并注入结果, 你没有工具可调用。你需要:\n"
        " - 根据注入的反例/量级结果判断是否存在风险, 向用户确认\n"
        " - 如果发现反例或量级异常, 明确说明并给出替代建议\n"
        " - 如果一切正常或已处理所有问题,进入 CONVERGING 阶段"
    ),
    "converging": (
        "[SYSTEM STAGE: CONVERGING]\n"
        "当前阶段: 整合输出。请:\n"
        " - 整合所有已确认的因子和专家判断\n"
        " - 生成结构化的 BC Schema 建议\n"
        " - 标注每条建议的可信度: [OK] 可靠 / [!] 推测 / [X] 不确定\n"
        " - 输出完整的 BC 设置方案"
    ),
    "output": (
        "[SYSTEM STAGE: OUTPUT]\n"
        "你已经输出了完整的 BC Schema。无需进一步操作。"
    ),
}

# 分层引导模式下的 eliciting 阶段提示 (替代扁平批量清单)
# 阶段 1b: 引导产出 = 建议方案给用户确认，不是逼用户填字段。
#
# 已废弃 (由 task_card 取代)：分层引导每轮注入一张精确的 [TASK-CARD] 任务指令卡
# （当前在哪 / 你的任务 / 你不要做），不再需要这条模糊的阶段提示让 LLM 猜该做什么。
# 保留常量仅供阅读与回退参考，_inject_stage_hint 在 guidance_mode+eliciting 不再注入。
GUIDANCE_STAGE_HINT = (
    "[SYSTEM STAGE: ELICITING (分层引导)]\n"
    "当前阶段: 分层方案引导。系统按固定分层骨架 (整体→几何→物理场→材料→边界条件→求解) "
    "逐层引导，每层由知识库匹配案例生成建议方案 (到参数级)。你需要:\n"
    " - 按注入的 [LAYER-*] 提示，把该层建议方案整体呈现给用户，请用户确认或调整\n"
    " - 用户说'确认/同意/可以' → 采纳该层建议方案 (标注'基于案例 X 的建议')\n"
    " - 用户说'X改成Y'/'X是Y' (如'风速改1m/s') → 只改该字段，其余保留建议方案\n"
    " - 用户说'你帮我定'/含糊 → 直接采用建议方案并标注来源+置信度, 不留空洞\n"
    " - 每层方案确认后, 系统会注入 [LAYER-CONFIRM] 提示, 你负责陈列确认值请用户确认\n"
    " - 全部 6 层确认后自动进入 VERIFYING 阶段"
)


# ── 挑战分级系统提示模板 ────────────────────────────────
# 决策时机在代码 (challenge.py 确定性判定), 表达方式在提示文本。
# 等级由 compute_challenge_level 计算并写入 state.challenge_level。

CHALLENGE_HINTS = {
    # accept: 不注入提示,直接继续
    "prompt": (
        "[SYSTEM] 检测到轻微偏差（等级: prompt）。"
        "请温和提醒用户确认这些设置是否合理,给出依据,不强迫更改。"
    ),
    "challenge": (
        "[SYSTEM] 检测到严重反例冲突（等级: challenge）。"
        "必须向用户明确说明风险、引用来源案例、给出替代方案。请用户确认后再继续。"
    ),
    "block": (
        "[SYSTEM] 检测到严重量级错误（等级: block）。"
        "必须暂停流程,向用户明确说明数值不合理,要求修正后才能继续。"
    ),
}

# block 修正后: 用户已回应, 但修正值尚未重新通过量级校验
# 注入该提示, 促使 agent 重新调用 validate_magnitude 验证修正值
REVALIDATION_HINT = (
    "[SYSTEM] 用户已修正数值（block 已解除）。"
    "请重新调用 validate_magnitude 验证修正后的值,"
    "确认量级合理后才能推进到 CONVERGING 阶段。"
)


class Scaffold:
    """
    脚手架的职责只有一个: 让"大脑-工具-大脑-工具-..."的循环跑起来。

    参数:
      brain:     Brain 实例 (LLM 调用接口)
      tools:     Tool 列表 (大脑可用的所有工具)
      max_steps: 最大循环步数
      state:     SessionState 实例 (启用增强交互模式), 为 None 时使用基础模式
    """

    def __init__(
        self,
        brain,
        tools: list[Tool],
        max_steps: int = 10,
        state: Optional[SessionState] = None,
        dry_run: bool = False,
    ):
        self.brain = brain
        self.tool_map = {t.name: t for t in tools}
        self.tool_defs = [t.to_openai_tool() for t in tools]
        self.max_steps = max_steps
        self.state = state
        self.dry_run = dry_run

    def run(self, messages: list[dict], verbose: bool = True) -> str:
        """
        启动 agent 循环。

        参数:
          messages: 初始消息列表 [{"role": "system", "content": "..."},
                                   {"role": "user", "content": "..."}]
          verbose:  是否打印思考过程

        返回:
          最终文字回复
        """
        if self.state is None:
            return self._run_legacy(messages, verbose)
        return self._run_enhanced(messages, verbose)

    # ── 基础模式 (完全向后兼容) ─────────────────────────

    def _run_legacy(self, messages: list[dict], verbose: bool = True) -> str:
        """原始 ReAct 循环, 不涉及 SessionState。"""
        if verbose:
            print(f"\n{'='*60}")
            print(f"Agent 启动 | 可用工具: {list(self.tool_map.keys())}")
            print(f"{'='*60}\n")

        for step in range(1, self.max_steps + 1):
            if verbose:
                print(f"── Step {step}/{self.max_steps} ──")

            response = self.brain.chat(messages, self.tool_defs)

            if self.brain.has_tool_call(response):
                full_msg = {"role": "assistant", "content": response.get("content")}
                full_msg["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                        },
                        "type": "function",
                    }
                    for tc in response["tool_calls"]
                ]
                messages.append(full_msg)

                if verbose:
                    thought = response.get("content", "")
                    if thought:
                        print(f"\n[Agent] 大脑:\n{thought}\n")

                for tc in response["tool_calls"]:
                    name = tc["name"]
                    args = tc["arguments"]
                    if verbose:
                        print(f"[Tool] 调用工具: {name}({args})")

                    tool = self.tool_map.get(name)
                    if not tool:
                        error_msg = f"未知工具: {name}"
                        if verbose:
                            print(f"  [Error] {error_msg}")
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": f"错误: {error_msg}",
                        })
                        continue

                    try:
                        result = tool.run(**args)
                        result_str = str(result)[:3000]
                        if verbose:
                            print(f"  [OK] 结果 (前200字): {str(result)[:200]}")
                    except Exception as e:
                        result_str = f"工具执行出错: {e}"
                        if verbose:
                            print(f"  [Error] 异常: {e}")

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": result_str,
                    })

                continue

            if self.brain.has_text(response):
                thought = response["content"]
                if verbose:
                    print(f"\n[Agent] 大脑:\n{thought}\n")
                messages.append({"role": "assistant", "content": thought})

            if verbose:
                print(f"[OK] 大脑决定完成")
            return thought if self.brain.has_text(response) else ""

        return ""

    # ── 增强模式 (带 SessionState) ──────────────────────

    def _run_enhanced(self, messages: list[dict], verbose: bool = True) -> str:
        """
        增强 ReAct 循环, 集成 SessionState 阶段管理。

        阶段流程:
          eliciting  →  Agent 收集信息,追问缺失因子
          verifying  →  核查反例和参数量级
          converging →  整合输出 BC Schema
          output     →  完成
        """
        state = self.state
        max_iterations = self.max_steps + 50  # 交互模式需要更多步

        if verbose:
            print(f"\n{'='*60}")
            print(f"Agent (增强模式) 启动")
            print(f"可用工具: {list(self.tool_map.keys())}")
            print(f"初始阶段: {state.stage}")
            print(f"{'='*60}\n")

        # 注入阶段提示
        self._inject_stage_hint(messages)

        for step in range(1, max_iterations + 1):
            if verbose:
                print(f"\n── Step {step} | Stage: {state.stage} ──")

            # ── 阶段 1: Eliciting — 状态机驱动信息收集 ────
            if state.stage == "eliciting":
                if state.guidance_mode:
                    # 分层引导循环 (确定性编排, 边聊边检索)
                    messages = self._run_guidance(messages, verbose)
                    # 入口场景理解优先：上轮用户描述是缝隙（字段抽不上），LLM 推断的
                    # 物理方向 → 代码直接转述澄清问题并收取回答（转向追问，不重复 LLM），
                    # 先于常规展示，避免常规建议方案再次抢走本轮。
                    if state.pending_scene:
                        scene_result = self._code_present_scene_round(messages, verbose)
                        if scene_result == "exit":
                            return "对话已终止。"
                        if scene_result == "handled":
                            continue
                    # 展示/追问收归代码: 进入某层 → 代码直接输出建议方案 (字段=值 [来源]),
                    # 追问只覆盖"必填但没建议值"的字段, 确认/推进全由代码完成。
                    # LLM 不再转述建议方案、不自主追问、不调工具。
                    code_result = self._code_present_guidance_round(messages, verbose)
                    if code_result == "exit":
                        return "对话已终止。"
                    if code_result == "handled":
                        continue
                else:
                    # 首次进入 eliciting: 用知识库检索结果确定缺失因子集
                    # 并注入单轮批量清单 (一次性列出所有缺失因子, 不逐轮追问)
                    if not state.elicit_initialized:
                        messages = self._init_eliciting(messages, verbose)

            # ── 阶段 2: Verifying — 自动验证 + 挑战门控 ──
            if state.stage == "verifying":
                # 自动执行反例检索 + 计算挑战等级 (确定性门控, 不依赖 LLM 自觉)
                messages = self._run_verification(messages, verbose)

            # ── 阶段 3: Converging — 注入整合提示 ─────
            if state.stage == "converging":
                self._inject_stage_hint(messages)

            # ── 调用大脑 ───────────────────────────────
            # 工具调用收归代码: LLM 不再被授予工具 (检索/验证/量级校验全由代码驱动),
            # 增强模式下不传 tool_defs, LLM 无工具可调。
            response = self.brain.chat(messages)

            # ── 工具调用 ───────────────────────────────
            if self.brain.has_tool_call(response):
                self._handle_tool_calls(response, messages, verbose)
                # 工具结果会追加到消息中,继续循环
                continue

            # ── 文字输出 ───────────────────────────────
            if self.brain.has_text(response):
                text = response["content"]
                messages.append({"role": "assistant", "content": text})

                if verbose:
                    print(f"\n[Agent] Agent:\n{text}\n")

                # eliciting 阶段: 输出 = 追问 → 等待用户回答
                if state.stage == "eliciting":
                    # 把问题展示给用户
                    print(f"\n{text}")

                    if self.dry_run:
                        if state.guidance_mode:
                            user_input = self._guidance_dry_input(state)
                        else:
                            user_input = "好的，我明白了"
                            # 批量模式 dry-run: 若缺失因子未覆盖且尚未尝试过, 补一条能覆盖多个因子的回答。
                            # 显式给出核心因子值 (触发关键词匹配) + 尾部"其他参数你帮我定吧" (触发 _is_skip_answer,
                            # 把 KB 返回的其余缺失因子全部标记为跳过), 避免因个别因子未命中关键词而卡在 eliciting。
                            if state.missing_factors and not state._dry_answered:
                                user_input = "我提供这些：初始温度37度，血流灌注率5e-4每秒，表面热流10瓦每平米，环境温度25度；其他参数你帮我定吧"
                                state._dry_answered = True
                        if verbose:
                            print(f">>> {user_input} (dry-run)")
                    else:
                        user_input = input(">>> ").strip()

                    if user_input.lower() in ("q", "quit", "exit", "退出"):
                        return "对话已终止。"

                    messages.append({"role": "user", "content": user_input})
                    # 记录用户回答; update_mentioned 自动按关键词把已覆盖的缺失因子移除
                    state.update_mentioned("_last_input", user_input)

                    if state.guidance_mode:
                        # 分层引导: 白话→字段 + 保底 + 边聊边检索 + 层确认
                        self._handle_guidance_user_input(user_input, verbose, messages=messages)
                        continue

                    # 批量模式: 扫描整条回答, 覆盖所有命中关键词的缺失因子
                    # (不再只处理单一 pending_factor, 用户可一次回答多个因子)
                    for factor in list(state.missing_factors):
                        if state.factor_covered_by(factor, user_input) or state.factor_covered_by(factor, str(state.mentioned_factors.values())):
                            state.mark_factor_covered(factor)
                            if verbose:
                                print(f"  [Eliciting] 因子已覆盖: {factor}")
                        elif Scaffold._is_skip_answer(user_input):
                            state.mark_factor_skipped(factor)
                            if verbose:
                                print(f"  [Eliciting] 用户跳过因子: {factor}")

                    # 检查所有缺失因子是否都已处理 → 推进到 verifying
                    state.check_convergence()
                    continue

                # verifying 阶段: 自动验证已完成 → 确定性推进到 converging
                if state.stage == "verifying":
                    # 挑战等级 (由 _run_verification 确定性计算并写入 state)
                    level = state.challenge_level or CHALLENGE_ACCEPT

                    # block 档: 暂停对话, 等待用户修正数值后再继续
                    # 用户修正后清空旧量级结果并标记 revalidation_pending,
                    # 只有修正值重新通过量级校验才能推进到 converging。
                    if level == CHALLENGE_BLOCK:
                        if verbose:
                            print(f"  → 挑战等级=block, 暂停对话, 要求用户修正数值")
                        if self.dry_run:
                            user_input = "好的，我修正数值后再继续"
                            if verbose:
                                print(f">>> {user_input} (dry-run)")
                        else:
                            user_input = input(">>> ").strip()
                        if user_input.lower() in ("q", "quit", "exit", "退出"):
                            return "对话已终止。"
                        messages.append({"role": "user", "content": user_input})
                        state.update_mentioned("_last_input", user_input)
                        # 修正后: 旧量级结果作废, 等待重新校验
                        state.magnitude_results = []
                        state.revalidation_pending = True
                        continue

                    # 自动验证已完成且非 block → 推进到 converging
                    # (验证由 _run_verification 确定性执行, 不再依赖 LLM 是否主动调工具)
                    if state.auto_verified and not state.revalidation_pending:
                        state.mark_verified()
                        if verbose:
                            print(f"  → 自动验证完成,推进到 CONVERGING 阶段")
                        self._inject_stage_hint(messages)
                        continue

                # converging 阶段: 展示方案草案 → 用户显式确认才收敛
                if state.stage == "converging":
                    # 输出方案草案给用户
                    print(f"\n{text}")
                    # 要求用户确认, 而不是无条件推进
                    if self.dry_run:
                        user_input = "确认，方案没问题" if not state.draft_shown else "确认"
                        if verbose:
                            print(f">>> {user_input} (dry-run)")
                    else:
                        user_input = input(
                            "\n[方案确认] 以上是完整 BC 方案。输入 '确认' 采纳，或补充/修改信息: "
                        ).strip()
                    if user_input.lower() in ("q", "quit", "exit", "退出"):
                        return "对话已终止。"

                    messages.append({"role": "user", "content": user_input})
                    state.update_mentioned("_last_input", user_input)
                    state.draft_shown = True

                    # 用户确认 → 收敛; 用户补充信息 → 回到 eliciting 继续收集
                    if Scaffold._is_confirmation(user_input):
                        state.check_convergence()
                        if state.converged:
                            if verbose:
                                print(f"\n[OK] 用户已确认方案,输出最终结果")
                            # 把方案文本组装成符合 bc_schema.json 的 JSON (A→B 闭环的桥梁)
                            # 分层引导: 优先以 plan_draft 为 base (到参数级), LLM 草稿仅作覆盖
                            plan_text = Scaffold._last_substantive(messages)
                            final_json, schema_warnings = self._build_final_schema(plan_text)
                            state.final_schema = final_json
                            if verbose:
                                print(f"\n{'='*60}")
                                print("BC Schema JSON (可审阅 / 交给 Command Engine B):")
                                print(f"{'='*60}")
                                print(json.dumps(final_json, ensure_ascii=False, indent=2))
                                if schema_warnings:
                                    print(f"\n[!] JSON 生成警告 ({len(schema_warnings)}):")
                                    for w in schema_warnings:
                                        print(f"    - {w}")
                                else:
                                    print("\n[OK] JSON 已通过 bc_schema 校验")
                            # 返回最后的方案文本 (不含确认回复)
                            return plan_text
                        continue
                    else:
                        # 用户补充了信息 → 回到 eliciting 收集
                        if verbose:
                            print(f"  → 用户补充信息,回到 ELICITING 阶段继续收集")
                        if state.guidance_mode:
                            # D1: 分层引导下重开"最相关层"，避免 current_layer=None 的
                            #     僵尸死锁；并把补充文本立即解析进该层（无需用户再答一遍）。
                            guidance.resume_guidance(state, user_input, verbose)
                            self._handle_guidance_user_input(user_input, verbose, messages=messages)
                        else:
                            state.reset_elicit()
                        state.draft_shown = False
                        continue

                # output 阶段: 已收敛, 直接返回
                if state.stage == "output":
                    if state.converged:
                        if verbose:
                            print(f"\n[OK] Agent 已完成收敛,输出结果")
                        return text
                    continue

            # ── 无工具调用且无文字: LLM 拒绝回答 ──────
            elif not self.brain.has_text(response):
                if verbose:
                    print(f"  [!] 大脑没有输出也没有调工具,结束循环")
                break

        return f"已达到最大步数 ({max_iterations}), 未能完成收敛。"

    # ── 内部工具 ─────────────────────────────────────────

    def _run_verification(self, messages: list[dict], verbose: bool = True) -> list[dict]:
        """
        在 verifying 阶段自动执行验证工具 (确定性门控, 不依赖 LLM 自觉)。

        自动完成:
          1. 调用 retrieve_negation_knowledge (以初始场景描述为 query)
          2. 将反例预警摘要注入 messages (供 LLM 组织表达)
          3. 计算挑战等级并注入对应强度的提示

        返回更新后的 messages 列表 (内部可能注入新的 system/tool 消息)。
        挑战等级写入 self.state.challenge_level (block 时由调用方处理暂停)。
        """
        state = self.state

        # ── 1) 反例检索 (仅首次进入 verifying 时执行) ──
        if not state.retrieved_warnings:
            negation_tool = self.tool_map.get("retrieve_negation_knowledge")
            scene = state.mentioned_factors.get("_initial_input", "")
            # 分层引导: 用汇总方案的字段值拼接检索 query (覆盖比只用初始描述更全)
            if state.guidance_mode and state.plan_draft is not None:
                scene = guidance.build_verification_query(state) or scene
            if negation_tool and scene:
                try:
                    result = negation_tool.run(query=scene, top_k=5)
                    if isinstance(result, list):
                        state.retrieved_warnings.extend(result)
                        if verbose:
                            print(f"  [自动验证] retrieve_negation_knowledge → {len(result)} 条预警")
                except Exception as e:
                    if verbose:
                        print(f"  [自动验证] 反例检索失败: {e}")

        # ── 2) 将反例摘要注入 LLM 上下文 (组织表达用) ──
        if state.retrieved_warnings:
            warnings_summary = self._format_warnings_summary(state.retrieved_warnings)
            if warnings_summary:
                messages = self._replace_or_append(
                    messages,
                    {"role": "system", "content": (
                        "[SYSTEM] 自动反例检查完成，结果摘要：\n" + warnings_summary +
                        "\n请结合以上预警回应用户；若存在严重风险，明确说明并给出替代建议。"
                    )},
                )

        # ── 3) 计算挑战等级并注入对应提示 ──────────────
        messages = self._inject_challenge_gate(messages, verbose)

        # 标记自动验证已完成 (推进不再依赖 LLM 是否主动调验证工具)
        state.auto_verified = True

        # 返回更新后的消息列表
        return messages

    def _init_eliciting(self, messages: list[dict], verbose: bool = True) -> list[dict]:
        """
        首次进入 eliciting 阶段时自动执行 (状态机驱动信息收集, 不靠 LLM 自觉):

          1. 以初始场景描述为 query 调用 retrieve_factor_judgments
          2. 从返回判断链中提取 factor 字段 → 该场景需覆盖的因子集
          3. 与用户已提供信息 (mentioned_factors) 对比, 未覆盖 → 设为 missing_factors
          4. 注入缺失因子清单 ([ELICIT-MISSING]), 提示 LLM 逐个追问

        返回更新后的 messages (内部可能注入检索摘要与缺失清单提示)。
        补充信息后通过 reset_elicit 重新进入时, 复用已缓存的检索结果重新评估缺失。
        """
        state = self.state

        # ── 1) 因子判断检索 (仅缓存为空时执行; 重新评估时复用缓存) ──
        if not state.retrieved_judgments:
            factor_tool = self.tool_map.get("retrieve_factor_judgments")
            scene = state.mentioned_factors.get("_initial_input", "")
            if factor_tool and scene:
                try:
                    result = factor_tool.run(query=scene, top_k=5)
                    if isinstance(result, list):
                        state.retrieved_judgments.extend(result)
                        if verbose:
                            print(f"  [自动检索] retrieve_factor_judgments → {len(result)} 条判断")
                except Exception as e:
                    if verbose:
                        print(f"  [自动检索] 因子判断检索失败: {e}")

        # ── 2) 提取因子集 (去重) ──
        kb_factors: list[str] = []
        seen: set[str] = set()
        for j in state.retrieved_judgments:
            f = (j.get("factor") or "").strip()
            if f and f not in seen:
                seen.add(f)
                kb_factors.append(f)

        # ── 3) 对比用户已提供信息, 未覆盖 → 设为 missing_factors ──
        known_texts = [v for v in state.mentioned_factors.values() if v]
        missing = [
            f for f in kb_factors
            if f not in state.covered_factors
            and not any(state.factor_covered_by(f, t) for t in known_texts)
        ]
        if missing:
            state.set_missing(missing)
            if verbose:
                print(f"  [Eliciting] 缺失因子 ({len(missing)}): {missing}")
        else:
            state.set_missing([])
        state.elicit_initialized = True

        # ── 4) 注入缺失因子清单 → 驱动 LLM 逐个追问 ──
        if state.missing_factors:
            messages = self._inject_missing_list(messages)

        return messages

    # ── 分层引导 (guidance_mode) ────────────────────────

    def _run_guidance(self, messages: list[dict], verbose: bool = True) -> list[dict]:
        """分层引导每步编排（在调大脑之前执行）。

        1) begin_session（首轮）：detect_focus → retrieve_cases(全层一次) → build_manual
           → 注入 [TASK-CARD] 任务卡（proposal_present，附首层建议方案）
        2) 当前层 status 机（每轮查表生成一张任务卡，LLM 不用从多提示里猜）：
           - gathering  → 首次进入（entry=True）注入 proposal_present 卡；
                          已进入过（entry=False）注入 respond 卡
           - confirming → 若 layer_confirm_asked 未发，注入 confirm_list 卡
        3) 返回更新后的 messages（大脑据此组织自然语言提问 / 陈列）

        任务卡内容（当前在哪 / 你的任务 / 你不要做）由 task_card 模块查表生成，
        代码确定性；build_guidance_prompt / build_confirm_prompt 继续生成建议方案/
        确认清单，作为卡内"参考内容"随卡注入，展示与否由代码控制。

        每轮同时设置 state.pending_presentation（展示/追问收归代码）：
          - "proposal"    → 代码直接输出该层精简建议方案（LLM 不转述）
          - "ask_missing" → 代码只追问"必填但没建议值"的字段（有建议值的不追问）
          - "confirm"     → 代码直接输出确认清单
          - None          → 本轮交回 LLM（仅用户追问"为什么"等语言场景）
        标记由 _code_present_guidance_round 消费后清空。
        """
        state = self.state
        # 每轮重置：由下方分支按层状态决定本轮是否代码直接输出
        state.pending_presentation = None

        # 首轮: 全层一次检索 → 手册骨架 → 进入 overall 层
        if not state.manual:
            guidance.begin_session(state)
            ctx = guidance.begin_layer(state.manual, "overall")
            state.layer_contexts[ctx.key] = ctx
            state.current_layer = ctx.key
            ctx.ask_queue = guidance.next_question(ctx, guidance.build_accumulated(state))
            ctx.proposal_shown = True  # 首轮 overall 建议方案由代码直接输出
            card = build_task_card(state, entry=True)
            hint = card_to_message(card, guidance.build_guidance_prompt(ctx, state, entry=True))
            state.pending_presentation = "proposal"  # 代码直接展示建议方案
            return self._replace_guidance_hint(messages, hint, marker=TASK_CARD_MARKER)

        ctx = state.current_layer_ctx()
        if ctx is None:
            # D1 兜底: 全层 done 但 current_layer=None（如 converging 补充后未正确
            # 重开）→ 用最近一条用户输入重开最相关层, 避免 _run_guidance 空操作僵尸态。
            if state.manual is not None and state.all_layers_done():
                supplement = str(state.mentioned_factors.get("_last_input", "") or "")
                guidance.resume_guidance(state, supplement, verbose)
                ctx = state.current_layer_ctx()
                if ctx is None:
                    return messages
            else:
                return messages

        if ctx.status == "confirming":
            if not state.layer_confirm_asked:
                state.layer_confirm_asked = True
                card = build_task_card(state)
                hint = card_to_message(card, guidance.build_confirm_prompt(ctx, state))
                state.pending_presentation = "confirm"  # 代码直接输出确认清单
                return self._replace_guidance_hint(messages, hint, marker=TASK_CARD_MARKER)
            return messages

        # gathering: 确保 ask_queue 非空
        if not ctx.ask_queue:
            ctx.ask_queue = guidance.next_question(ctx, guidance.build_accumulated(state))
        # 每层首次走 gathering → entry=True（呈现建议方案）；已进入过 → entry=False（继续引导）
        entry = not ctx.proposal_shown
        ctx.proposal_shown = True
        card = build_task_card(state, entry=entry)
        hint = card_to_message(card, guidance.build_guidance_prompt(ctx, state, entry=entry))
        if entry:
            state.pending_presentation = "proposal"  # 进入某层 → 代码直接展示建议方案
        elif guidance.missing_required_fields(ctx):
            state.pending_presentation = "ask_missing"  # 只追问缺失必填字段（有建议值的不追问）
        return self._replace_guidance_hint(messages, hint, marker=TASK_CARD_MARKER)

    def _code_present_guidance_round(self, messages: list[dict], verbose: bool = True):
        """代码直接输出本轮内容并收取用户输入（展示/追问/确认收归代码）。

        消费 _run_guidance 设置的 state.pending_presentation：
          - "proposal"    → 代码直接 print 精简建议方案（字段=值 [来源]）；
                            存在缺失必填字段时一并追问（每层只问必填但没建议值的字段）
          - "ask_missing" → 只追问"必填但没建议值"的字段，有建议值的不追问
          - "confirm"     → 代码直接 print 本层确认清单

        返回：
          - None      本轮不由代码展示（交由 LLM 轮处理，如用户追问"为什么"）
          - "handled" 代码已完整处理本轮（调用方跳过 brain.chat 并继续循环）
          - "exit"    用户输入退出指令
        """
        state = self.state
        present = state.pending_presentation
        if present is None:
            return None
        state.pending_presentation = None
        ctx = state.current_layer_ctx()
        if ctx is None:
            # 防御: 标记存在但无当前层（如层状态异常）→ 交回 LLM 轮处理
            return None

        if present == "proposal":
            text = self._format_proposal_display(ctx, state)
            missing = guidance.missing_required_fields(ctx)
            if missing:
                text += "\n" + self._format_missing_required(ctx, missing)
        elif present == "ask_missing":
            missing = guidance.missing_required_fields(ctx)
            text = self._format_missing_required(ctx, missing) if missing else "（缺失必填项已填完）"
        else:  # "confirm"
            text = self._format_confirm_display(ctx, state)

        print(f"\n{text}")
        if self.dry_run:
            user_input = self._guidance_dry_input(state)
            if verbose:
                print(f">>> {user_input} (dry-run)")
        else:
            user_input = input(">>> ").strip()
        if user_input.lower() in ("q", "quit", "exit", "退出"):
            return "exit"
        messages.append({"role": "user", "content": user_input})
        state.update_mentioned("_last_input", user_input)
        self._handle_guidance_user_input(user_input, verbose, messages=messages)
        return "handled"

    def _format_proposal_display(self, ctx, state) -> str:
        """代码直接输出的精简建议方案（字段=值 [来源]），不经 LLM 转述。"""
        proposal = guidance.build_layer_proposal(ctx, state)
        if not proposal:
            return f"第 {ctx.index} 层 {ctx.title}（{ctx.key}）：本层暂无建议字段。"
        missing = set(guidance.missing_required_fields(ctx))
        cases = sorted({p["source_case"] for p in proposal if p["source_case"]})
        case_ref = "、".join(cases) if cases else "知识库"
        lines = [f"第 {ctx.index} 层 {ctx.title}（{ctx.key}）：根据知识库（案例 {case_ref}），本层建议方案："]
        for p in proposal:
            if p["key"] in missing:
                # 缺失必填字段无建议值 → 标注待补充，交由下方追问
                lines.append(f"  - {p['label']} = （待补充）")
                continue
            src = p["source_case"] or "知识库"
            req = "（必填）" if p["required"] else ""
            lines.append(f"  - {p['label']} = {p['value']}  [来源: {src}] {req}".rstrip())
        lines.append("回复'确认'采纳全部，或告诉我要调整的项（如'风速改1m/s'）；问我'为什么'会解释依据。")
        return "\n".join(lines)

    def _format_missing_required(self, ctx, missing) -> str:
        """代码直接追问"必填但没建议值"的字段（有建议值的不追问）。"""
        lines = ["以下必填项没有可参考的建议值，请补充："]
        for key in missing:
            f = ctx.field_map.get(key)
            label = f.label if f else key
            lines.append(f"  - {label}（{key}）")
        return "\n".join(lines)

    def _format_scene_understanding(self, state) -> str:
        """代码直接输出的场景理解转述：物理线索 + 该追问的澄清问题。

        入口缝隙（'加了散热器还是烫'）时，LLM 推断的 physical_clues 是
        内部线索（记录进 state），suggested_questions 才转述给用户追问。
        """
        clues = list(state.scene_clues or [])
        lines = []
        if clues:
            lines.append("根据描述，我判断可能的原因：")
            lines += [f"  - {c}" for c in clues]
        q = (state.pending_scene or {}).get("questions") or []
        if q:
            lines.append("我先确认几个方向：")
            lines += [f"  - {s}" for s in q]
        if not lines:
            lines = ["（暂无法判断方向，请描述得更具体些）"]
        return "\n".join(lines)

    def _code_present_scene_round(self, messages: list[dict],
                                  verbose: bool = True):
        """代码直接转述场景理解的澄清问题并收取回答（入口缝隙转向追问）。

        返回：
          - "handled" 本轮已由代码完整处理（回答将进入下一轮 _handle_guidance_user_input）
          - "exit"    用户输入退出指令
        消费后清空 state.pending_scene；转述只展示 suggested_questions，
        physical_clues 已记录进 state（_handle_scene_understanding 写入），不再重复展示。
        """
        state = self.state
        if not state.pending_scene:
            return None
        # 层已推进（confirming / 换层）时放弃转述澄清问题，避免追问错层。
        cur = state.current_layer_ctx()
        if cur is None or cur.status != guidance.LayerStatus.GATHERING:
            state.pending_scene = None
            return None
        text = self._format_scene_understanding(state)
        print(f"\n{text}")
        if self.dry_run:
            user_input = self._guidance_dry_input(state)
            if verbose:
                print(f">>> {user_input} (dry-run)")
        else:
            user_input = input(">>> ").strip()
        if user_input.lower() in ("q", "quit", "exit", "退出"):
            return "exit"
        messages.append({"role": "user", "content": user_input})
        state.update_mentioned("_last_input", user_input)
        state.pending_scene = None
        # 与 _code_present_guidance_round 一致：本轮收集的回答立即解析进引导，
        # 不留在 messages 里等下一轮（否则下一轮会重复展示建议方案）。
        self._handle_guidance_user_input(user_input, verbose, messages=messages)
        return "handled"

    def _format_confirm_display(self, ctx, state) -> str:
        """代码直接输出的本层确认清单（含来源标注）。"""
        lines = [f"第 {ctx.index} 层 {ctx.title}（{ctx.key}）信息已收集完毕，确认值："]
        if not ctx.fields:
            lines.append("  （本层无待确认字段）")
        for f in ctx.fields:
            if f.key in (state.field_values or {}):
                val = state.field_values[f.key]
                src = state.field_source.get(f.key, {}) or {}
                sc = src.get("source_case", f.source_case) or "知识库"
                conf = src.get("confidence", f.confidence)
                lines.append(f"  - {f.label} = {val}  [来源: {sc}, 置信度: {conf}]")
        lines.append("回复'确认'进入下一层，或指出要修改的项。")
        return "\n".join(lines)

    def _handle_guidance_user_input(self, user_input: str, verbose: bool = True,
                                    messages: Optional[list[dict]] = None) -> None:
        """分层引导用户回答处理（eliciting 文字输出后）。

        - 用户追问建议方案（为什么/这是什么/展开）→ 从 proposal_data 调出完整解释
          注入上下文（方案 A），不当作普通回答去填字段
        - confirming → 用户确认则记层完成并推进下一层；补充则回到 gathering 重新解析
        - gathering  → 结构化抽取 → 保底 → 边聊边检索 → 全部确认则进入 confirming
        """
        state = self.state
        ctx = state.current_layer_ctx()
        if ctx is None:
            return

        # 方案 A: 用户追问建议方案依据 → 调出已存储的完整解释注入上下文
        # 以"任务指令卡"形式注入（proposal_followup：当前在哪/你的任务/你不要做），
        # 标记独立于主卡 [TASK-CARD]，避免被下一轮 _run_guidance 的主卡覆盖。
        if self._is_proposal_followup(user_input):
            detail = guidance.get_proposal_detail(state, ctx.key, user_input)
            if messages is not None:
                card = build_followup_card(state)
                hint = card_to_message(card, detail, marker=PROPOSAL_FOLLOWUP_MARKER)
                messages = self._replace_guidance_hint(
                    messages, hint, marker=PROPOSAL_FOLLOWUP_MARKER)
            if ctx.key in (state.proposal_data or {}):
                state.proposal_data[ctx.key]["proposal_asked"] = True
            if verbose:
                print(f"  [引导] 用户追问建议方案 → 调出 {ctx.key} 层完整解释")
            return

        if ctx.status == "confirming":
            if Scaffold._is_confirmation(user_input):
                report = guidance.confirm_layer(ctx, state)
                state.layer_done.append(ctx.key)
                state.add_choice(factor=ctx.key, choice="确认", challenged=False,
                                 confirmed=True, note="；".join(report.warnings))
                if verbose:
                    print(f"  [引导] 第 {ctx.index} 层 {ctx.key} 已确认 "
                          f"(确认 {len(report.confirmed)}, KB建议 {len(report.kb_suggested)})")
                # 每层量级验证结果累积进挑战门控
                state.magnitude_results.extend(guidance.validate_layer_values(state, ctx.key))
                if state.all_layers_done():
                    # 全层完成 → 汇总方案 → 进入 verifying（自动验证 + 挑战门控）
                    state.plan_draft = guidance.assemble_plan(state)
                    state.current_layer = None
                    state.reset_guidance_to_verifying()
                    if verbose:
                        print("  [引导] 全部 6 层完成, 方案已汇总, 进入 VERIFYING")
                    return
                next_key = self._next_layer_key(ctx.key)
                if next_key:
                    new_ctx = guidance.begin_layer(state.manual, next_key)
                    state.layer_contexts[new_ctx.key] = new_ctx
                    state.current_layer = new_ctx.key
                    new_ctx.ask_queue = guidance.next_question(
                        new_ctx, guidance.build_accumulated(state))
                    if verbose:
                        print(f"  [引导] 进入下一层: {new_ctx.key}")
                return
            # 用户补充/修改 → 回到 gathering，把补充值重新解析进本层
            if verbose:
                print("  [引导] 用户补充/修改 → 回到本层继续收集")
            guidance.reopen_layer(ctx)
            state.layer_confirm_asked = False
            fills_n = self._apply_guidance_fills(ctx, user_input, verbose)
            self._post_guidance_fills(verbose)
            self._handle_scene_understanding(
                ctx, getattr(self, "_last_parse_result", None), verbose)
            self._check_gathering_stall(user_input, fills_n, verbose)
            return

        # gathering: 解析用户白话 → 字段值
        fills_n = self._apply_guidance_fills(ctx, user_input, verbose)
        self._post_guidance_fills(verbose)
        self._handle_scene_understanding(
            ctx, getattr(self, "_last_parse_result", None), verbose)
        self._check_gathering_stall(user_input, fills_n, verbose)

    def _apply_guidance_fills(self, ctx, user_input: str, verbose: bool) -> int:
        """结构化抽取用户回答 + 建议方案采纳（阶段 1b）+ 入口场景理解。

        返回本次新增 field_values 数量（供 D4 无进展检测用）。
        1b 交互语义（引导产出 = 建议方案，不是逼用户填字段）：
          - 用户'确认/同意/可以' → 采纳该层全部建议（标注'基于案例 X'）
          - 用户'X改成Y'/'X是Y' → 只改该字段，其余采纳案例建议
          - 用户'你帮我定'/含糊 → 直接采纳案例建议（标注来源）

        入口场景理解（缝隙，如'加了散热器还是烫'）：
          - parse_answer 返回 physical_clues / suggested_questions / case_direction
            → 记录线索进 state、追加该追问的澄清问题、用方向词补充检索。
        """
        state = self.state
        before = len(state.field_values)
        result = guidance.parse_answer(
            ctx, user_input, brain=self.brain,
            layer_fields=ctx.fields,
            case_matches=state.retrieved_cases or [])
        # 入口场景理解的结果（physical_clues / suggested_questions / case_direction）
        # 由调用方在 _post_guidance_fills 之后消费（_handle_scene_understanding），
        # 避免 refresh_with_retrieval 重算 ask_queue 把追加的追问覆盖掉。
        self._last_parse_result = result
        if verbose and (result.intent != "answer" or result.layer_hint):
            hint = f" | 层提示: {result.layer_hint}" if result.layer_hint else ""
            print(f"  [引导] 解析意图: {result.intent}{hint}")
        fills = result.fills
        for f in fills:
            state.field_values[f.key] = f.value
            src_case = ctx.field_map[f.key].source_case if f.key in ctx.field_map else ""
            state.field_source[f.key] = {
                "source_case": src_case,
                "confidence": ctx.field_map[f.key].confidence if f.key in ctx.field_map else "medium",
                "source": f.source,
            }
            guidance.mark_field_confirmed(ctx, f.key)
            if verbose:
                print(f"  [引导] 字段已填: {f.key} = {f.value}")
        # 1b: 确认/微调/委托 → 其余字段采纳案例建议（标注'基于案例 X 的建议'），
        # 避免逐字段追问（用户全程只需'确认'或'微调'）。
        if (Scaffold._is_skip_answer(user_input) or fills
                or Scaffold._is_confirmation(user_input)):
            self._adopt_pending_suggestions(ctx, verbose)
        return len(state.field_values) - before

    def _handle_scene_understanding(self, ctx, result, verbose: bool) -> None:
        """处理入口场景理解结果：记录线索 / 追加该追问的澄清问题 / 方向词补充检索。

        result 来自 parse_answer（FillResult），缝隙且字段抽不上时携带：
          - physical_clues：LLM 推断的物理方向（记录进 state.scene_clues，供后续引导参考）
          - suggested_questions：该追问什么（追加进当前层 ask_queue，引导转向）
          - case_direction：该查什么案例（方向词补充检索，刷新 matched_cases）
        三者全空 = 无场景理解产出（字段抽取已处理），本函数为空操作。
        """
        state = self.state
        clues = list(getattr(result, "physical_clues", None) or [])
        questions = list(getattr(result, "suggested_questions", None) or [])
        directions = list(getattr(result, "case_direction", None) or [])
        if not (clues or questions or directions):
            return

        # 1) physical_clues → state（供后续引导/方案引用，作为物理方向的追踪记录）
        if clues:
            state.scene_clues.extend(clues)
            if verbose:
                for c in clues:
                    print(f"  [场景理解] 物理线索: {c}")

        # 2) suggested_questions → 当前层 ask_queue（引导转向：先问该追问的，
        #    再问原字段问题），不重复追加；同时记 pending_scene 供本轮代码转述追问。
        #    仅在层仍处 gathering 时生效（_post_guidance_fills 可能已把层推进到
        #    confirming，此时字段已收集完，澄清问题不再有意义）。
        if questions and ctx.status == guidance.LayerStatus.GATHERING:
            q = state.current_layer_ctx()
            if q is not None:
                existing = set(q.ask_queue)
                new = [s for s in questions if s not in existing]
                if new:
                    q.ask_queue = new + list(q.ask_queue)
                    if verbose:
                        for s in new:
                            print(f"  [场景理解] 追加追问: {s}")
            state.pending_scene = {"questions": list(questions)}

        # 3) case_direction → 方向词补充检索（刷新 matched_cases / current layer fields）。
        #    检索由代码确定性驱动；scaffold 侧仅在进入代码展示轮（_run_guidance）前刷新，
        #    避免每条补充案例硬插进问询（direction case 仅作字段来源/参考）。
        #    top_k=4 略大于主检索（3），让方向指向的案例（如 thermal_contact_package）
        #    确实进入结果集参与字段来源。
        if directions:
            cases = guidance.retrieve_cases_by_direction(directions, top_k=4)
            if cases:
                state.retrieved_cases = cases
                old_top = (state.manual.matched_cases[0].case_id
                           if state.manual and state.manual.matched_cases else None)
                new_top = cases[0].case_id if cases else None
                # 方向检索有实质命中（top 或数量变化）→ 重建手册（补充字段来源）。
                # 未命中（方向词无效）→ 保留现手册，方向线索仍记录。
                if old_top != new_top or len(cases) > len(state.manual.matched_cases or []):
                    focus = state.focus_profile
                    if isinstance(focus, dict):
                        from .guidance import FocusProfile
                        focus = FocusProfile(
                            study_type=focus.get("study_type", "stationary"),
                            concern=focus.get("concern", ""),
                            driver=focus.get("driver", ""),
                            equation_hints=list(focus.get("equation_hints", [])),
                            solver_hint=focus.get("solver_hint", {}),
                        )
                    accumulated = guidance.build_accumulated(state)
                    state.manual = guidance.build_manual(
                        accumulated, focus, cases, round_=state.guidance_round)
                    guidance.refresh_layer(ctx, state.manual)
                    if verbose:
                        print(f"  [场景理解] 方向词补充检索 → 重建手册, "
                              f"top={cases[0].case_id} ({len(cases)} 案例)")

    def _adopt_pending_suggestions(self, ctx, verbose: bool = False) -> int:
        """1b: 把该层剩余 pending 字段用案例建议值填上（标注'基于案例 X 的建议'）。

        返回本次补填字段数。触发场景：
          - 用户'确认/同意/可以' → 采纳全部建议
          - 用户'X改成Y'/'X是Y' → 只改该字段，其余保留建议
          - 用户'你帮我定'/含糊 → 直接采纳案例建议（来源标注）
        """
        state = self.state
        n = 0
        for key in guidance.pending_fields(ctx):
            f = ctx.field_map.get(key)
            if f is None or f.status != guidance.FieldStatus.PENDING:
                continue
            sug = guidance.fallback_suggestion(f)
            state.field_values[key] = sug["value"]
            state.field_source[key] = {
                "source_case": f.source_case,
                "confidence": sug["confidence"],
                "evidence": sug["evidence"],
                "source": "agent_inferred",
            }
            guidance.mark_field_kb_suggested(ctx, key)
            n += 1
            if verbose:
                print(f"  [引导] 采纳案例建议: {key} = {sug['value']} (基于案例 {f.source_case})")
        return n

    def _post_guidance_fills(self, verbose: bool) -> None:
        """补填已覆盖字段 + 边聊边检索 + 本层全部确认 → 进入 confirming。"""
        state = self.state
        state.guidance_round += 1
        ctx = state.current_layer_ctx()
        if ctx is not None:
            # 回溯用户对话中已提过的值，避免"已覆盖但未填"导致卡死
            n = guidance.resolve_covered_fields(ctx, state)
            if n and verbose:
                print(f"  [引导] 从对话回溯补填 {n} 个字段")
        guidance.refresh_with_retrieval(state, verbose)
        ctx = state.current_layer_ctx()
        if ctx is not None:
            # D4: pending 非空但 ask_queue 为空（已覆盖却回溯不出数值）→ 强制补填推进，
            #     避免多字段层（physics/boundary）卡死在 gathering。
            if ctx.pending and not ctx.ask_queue:
                guidance.force_fill_stalled(ctx, state, verbose)
        if ctx is not None and guidance.layer_pending_empty(ctx):
            ctx.status = guidance.LayerStatus.CONFIRMING
            state.layer_confirm_asked = False
            if verbose:
                print(f"  [引导] 第 {ctx.index} 层 {ctx.key} 字段收集完毕, 进入确认")

    def _check_gathering_stall(self, user_input: str, fills_n: int, verbose: bool) -> None:
        """D4: gathering 无进展检测 — 连续 N 轮未给可解析值且未跳过 → 强制补填推进。

        有推进（新值 / skip 短语）时清零计数；仍停在 gathering 且本轮无产出则累加，
        达到阈值（2 轮）后 force_fill_stalled 清空 pending → 层进入 confirming。
        """
        state = self.state
        ctx = state.current_layer_ctx()
        if ctx is None or ctx.status != guidance.LayerStatus.GATHERING or not ctx.pending:
            state.guidance_no_progress = 0
            return
        if fills_n > 0 or Scaffold._is_skip_answer(user_input):
            state.guidance_no_progress = 0
            return
        state.guidance_no_progress += 1
        if state.guidance_no_progress >= 2:
            if verbose:
                print(f"  [引导] 已 {state.guidance_no_progress} 轮无新值 → 强制补填剩余字段")
            guidance.force_fill_stalled(ctx, state, verbose)
            state.guidance_no_progress = 0
            self._post_guidance_fills(verbose)

    def _guidance_dry_input(self, state) -> str:
        """分层引导 dry-run 回答：gathering 时委托知识库建议值；confirming 时确认。"""
        ctx = state.current_layer_ctx()
        if ctx is None or ctx.status == "confirming":
            return "确认"
        return "都按知识库参考值；其他参数你帮我定吧"

    def _next_layer_key(self, current: str) -> str | None:
        keys = guidance.LAYER_KEYS
        idx = keys.index(current) if current in keys else -1
        for k in keys[idx + 1:]:
            if k not in self.state.layer_done:
                return k
        return None

    def _replace_guidance_hint(self, messages: list[dict], hint: str,
                               marker: str = "[LAYER-") -> list[dict]:
        """替换/追加 [LAYER-*] 引导提示（始终只保留一条，避免 system 膨胀）。"""
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "system" and marker in (messages[i].get("content") or ""):
                messages[i] = {"role": "system", "content": hint}
                return messages
        messages.append({"role": "system", "content": hint})
        return messages

    def _build_final_schema(self, plan_text: str) -> tuple[dict, list[str]]:
        """converging 输出组装：优先以 plan_draft 为 base，LLM JSON 草稿仅作覆盖。

        plan_draft（assemble_plan 产出，到参数级）缺失时回退到旧 build_bc_schema。
        """
        state = self.state
        if state.plan_draft is None:
            return build_bc_schema(plan_text, state)
        warnings: list[str] = []
        base = copy.deepcopy(state.plan_draft)
        draft = extract_llm_draft(plan_text)
        merged = merge_draft(base, draft)
        final = finalize(merged, warnings)
        valid, errors = validate_schema(final)
        if not valid:
            warnings.append("JSON 校验 (补全后仍): " + "; ".join(errors[:10]))
        return final, warnings

    def _inject_missing_list(self, messages: list[dict]) -> list[dict]:
        """注入/更新缺失因子清单提示 (始终只保留一条 [ELICIT-MISSING] 提示)。

        不覆盖其他 [SYSTEM] 提示 (如阶段提示、追问目标提示), 只替换自己。
        """
        hint = self._build_missing_hint()
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "system" and "[ELICIT-MISSING]" in (messages[i].get("content") or ""):
                messages[i] = {"role": "system", "content": hint}
                return messages
        messages.append({"role": "system", "content": hint})
        return messages

    def _set_eliciting_target(self, messages: list[dict], pending: str) -> list[dict]:
        """注入/更新"当前待问因子"提示 (始终只保留一条 [ELICIT-TARGET] 提示)。

        与缺失因子清单独立, 避免清单被追问目标覆盖。
        """
        hint = (
            f"[SYSTEM] [ELICIT-TARGET] 请现在就向用户询问以下因子: '{pending}'。"
            "一次只问一个, 得到回答后再进入下一个。"
        )
        for i in range(len(messages) - 1, -1, -1):
            if messages[i].get("role") == "system" and "[ELICIT-TARGET]" in (messages[i].get("content") or ""):
                messages[i] = {"role": "system", "content": hint}
                return messages
        messages.append({"role": "system", "content": hint})
        return messages

    def _build_missing_hint(self) -> str:
        """构建缺失因子批量清单提示 (单轮列出全部缺失因子, 请用户一次答完)。"""
        listing = "\n".join(f"  - {f}" for f in self.state.missing_factors)
        return (
            "[SYSTEM] [ELICIT-MISSING] 知识库检索完成, 识别出当前场景仍需覆盖以下关键因子:\n"
            + listing
            + "\n请一次性把这份清单完整呈现给用户, 请用户逐项回答。"
            "用户可在一条回复里给出多项, 也可能分批补充。"
            "若用户对某项说'不知道'/'你帮我定', 请从知识库判断的 implication 字段取默认值并标注来源+可信度。"
            "只有所有关键因子都被确认(或用户授权用默认值)后, 才能进入 VERIFYING 阶段。"
        )

    @staticmethod
    def _is_proposal_followup(text: str) -> bool:
        """判断用户是否为追问建议方案依据（方案 A：为什么/这是什么/展开）。

        命中 → scaffold 从 proposal_data 调出完整解释，不当作普通回答填字段。
        """
        t = (text or "").strip().lower()
        markers = (
            "为什么", "为啥", "为何", "什么原理", "原理", "解释", "说明一下",
            "这是什么", "是什么意思", "啥意思", "是什么", "展开", "详细讲",
            "多讲讲", "说下为什么", "说说为什么", "依据", "理由", "怎么理解",
        )
        return any(m in t for m in markers)

    @staticmethod
    def _is_skip_answer(text: str) -> bool:
        """判断用户回答是否为"不知道/跳过/帮我定" (该因子按已处理记录, 不再追问)。"""
        t = (text or "").strip().lower()
        markers = (
            "不知道", "不清楚", "不确定", "不太确定", "不太清楚", "不了解",
            "不记得", "没想好", "说不准", "拿不准", "不好说", "不一定",
            "跳过", "略过", "忽略", "随便", "不清楚了",
            "你定", "你来定", "你帮我定", "帮我定", "替我定", "你决定", "你选",
            "你推荐", "给个默认", "用默认", "默认值",
            "skip", "unknown", "not sure", "don't know", "no idea", "n/a",
        )
        return any(m in t for m in markers)

    @staticmethod
    def _format_warnings_summary(warnings: list[dict]) -> str:
        """将反例预警列表格式化为可读摘要 (供注入 LLM 上下文)。"""
        if not warnings:
            return ""
        lines = []
        for i, w in enumerate(warnings[:5], 1):
            sev = w.get("severity", w.get("criticality", "medium"))
            factor = w.get("factor", "")
            warning = w.get("warning") or w.get("scenario") or w.get("suggestion") or ""
            suggestion = w.get("suggestion", "")
            line = f"  {i}. [{sev}] {factor}: {warning}"
            if suggestion:
                line += f" (建议: {suggestion})"
            lines.append(line)
        return "\n".join(lines)

    def _inject_stage_hint(self, messages: list[dict]) -> None:
        """注入当前阶段的系统提示,如果还没有的话。"""
        if self.state.guidance_mode and self.state.stage == "eliciting":
            # 分层引导: 每轮由 task_card 注入一张精确的任务指令卡
            # （当前在哪 / 你的任务 / 你不要做），不再叠加模糊的 GUIDANCE_STAGE_HINT，
            # 避免 LLM 从多提示里猜该做什么。
            return
        hint = STAGE_HINTS.get(self.state.stage)
        if not hint:
            return
        # 检查最近5条消息中是否已有阶段提示 (content 可能为 None, 如工具调用消息)
        recent = " ".join((m.get("content") or "") for m in messages[-5:])
        stage_tag = f"STAGE: {self.state.stage.upper()}"
        if stage_tag not in recent:
            messages.append({"role": "system", "content": hint})

    def _inject_challenge_gate(self, messages: list[dict], verbose: bool = True) -> list[dict]:
        """
        在 verifying 阶段根据已缓存的反例/量级结果,确定性计算挑战等级,
        并注入对应强度的系统提示。

        - 等级写入 self.state.challenge_level (供审计/日志)
        - accept 等级不注入任何提示
        - 同一等级的提示只注入一次 (避免 system 消息膨胀)
        """
        result = compute_challenge_level(
            self.state.retrieved_warnings,
            self.state.magnitude_results,
        )
        self.state.challenge_level = result["level"]

        hint = CHALLENGE_HINTS.get(result["level"])
        # block 修正后等待重新校验: 覆盖为重新校验提示
        if self.state.revalidation_pending and result["level"] == CHALLENGE_ACCEPT:
            hint = REVALIDATION_HINT
        if not hint:
            if verbose:
                print(f"  [Challenge] 等级=accept,不注入挑战提示")
            return messages

        # 检查最近消息是否已注入相同等级/相同类型的提示 (去重)
        # content 可能为 None (如工具调用消息), 需兜底为空串
        recent = " ".join((m.get("content") or "") for m in messages[-5:])
        marker = "重新调用 validate_magnitude" if hint == REVALIDATION_HINT else f"等级: {result['level']}"
        if marker in recent:
            return messages

        if verbose:
            print(f"  [Challenge] 等级={result['level']} | 依据: {result['reason']}")

        return self._replace_or_append(
            messages,
            {"role": "system", "content": hint},
        )

    def _handle_tool_calls(
        self, response: dict, messages: list[dict], verbose: bool
    ) -> None:
        """执行工具调用并追加结果到消息列表。"""
        # 构造 assistant 消息 (含 tool_calls)
        full_msg: dict = {"role": "assistant", "content": response.get("content")}
        full_msg["tool_calls"] = [
            {
                "id": tc["id"],
                "function": {
                    "name": tc["name"],
                    "arguments": json.dumps(tc["arguments"], ensure_ascii=False),
                },
                "type": "function",
            }
            for tc in response["tool_calls"]
        ]
        messages.append(full_msg)

        if verbose:
            thought = response.get("content", "")
            if thought:
                print(f"\n[Agent] 大脑:\n{thought}\n")

        # 逐一执行工具
        for tc in response["tool_calls"]:
            name = tc["name"]
            args = tc["arguments"]
            if verbose:
                print(f"[Tool] 调用工具: {name}({args})")

            tool = self.tool_map.get(name)
            if not tool:
                error_msg = f"未知工具: {name}"
                if verbose:
                    print(f"  [Error] {error_msg}")
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": f"错误: {error_msg}",
                })
                continue

            try:
                result = tool.run(**args)
                result_str = str(result)[:3000]
                if verbose:
                    print(f"  [OK] 结果 (前200字): {str(result)[:200]}")
            except Exception as e:
                result_str = f"工具执行出错: {e}"
                if verbose:
                    print(f"  [Error] 异常: {e}")

            # 工具结果 = 该工具的知识库检索结果 缓存到 state
            if name == "retrieve_factor_judgments" and isinstance(result, list):
                self.state.retrieved_judgments.extend(result)
            elif name == "retrieve_negation_knowledge" and isinstance(result, list):
                self.state.retrieved_warnings.extend(result)
            elif name == "validate_magnitude" and isinstance(result, dict):
                # 量级验证结果缓存,供挑战分级门控读取
                # 同一参数只保留最新结果 (重新校验覆盖旧结果, 避免陈旧量级影响判定)
                param = result.get("param_name")
                self.state.magnitude_results = [
                    r for r in self.state.magnitude_results
                    if r.get("param_name") != param
                ]
                self.state.magnitude_results.append(result)
                # 收到新的量级验证 → 修正值已重新校验, 解除待校验标记
                self.state.revalidation_pending = False

            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": result_str,
            })

    @staticmethod
    def _replace_or_append(
        messages: list[dict], new_msg: dict
    ) -> list[dict]:
        """
        如果最后一条 system 消息包含 "[SYSTEM]" 标记,则替换之;
        否则追加。避免 system 消息无限膨胀。
        """
        if messages and messages[-1].get("role") == "system":
            # 如果最后一条就是 system hint, 替换它
            # content 可能为 None (如工具调用消息), 需兜底为空串
            if "[SYSTEM]" in (messages[-1].get("content") or ""):
                messages[-1] = new_msg
                return messages
        messages.append(new_msg)
        return messages

    @staticmethod
    def _is_confirmation(text: str) -> bool:
        """判断用户输入是否为确认。识别中文/英文的确认表达。"""
        t = text.strip().lower()
        confirm_markers = ("确认", "可以", "同意", "没问题", "没问题了", "是的", "采纳", "ok", "yes", "y", "好", "可以了", "没问题可以")
        return any(m in t for m in confirm_markers) and not _is_supplement(t)

    @staticmethod
    def _last_substantive(messages: list[dict]) -> str:
        """取最后一条有实质内容的 assistant 消息文本 (用户确认后返回方案)。"""
        for m in reversed(messages):
            if m.get("role") == "assistant":
                content = m.get("content")
                if content and content.strip():
                    return content
        return ""


def _is_supplement(text: str) -> bool:
    """判断用户输入是否包含补充信息 (如给出数值/新因子), 而非纯确认。"""
    t = text.strip().lower()
    # 包含明确数值或"是...的"补充句式 → 视为补充信息
    has_number = any(ch.isdigit() for ch in t)
    supplement_markers = ("补充", "修改", "调整为", "改为", "还有", "加上", "我加")
    is_marker = any(m in t for m in supplement_markers)
    # 如果含数值且不是纯 "确认/可以", 倾向视为补充
    if has_number and not any(m in t for m in ("确认", "可以", "同意", "没问题")):
        return True
    return is_marker
