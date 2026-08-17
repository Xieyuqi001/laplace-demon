"""
验证每层进入时是否注入"建议方案"提示（不消耗 API，mock brain）。
检查 [LAYER-ELICIT] 提示内容是否包含建议方案表格 + 真实字段值。
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.agent.scaffold import Scaffold
from src.agent.state import SessionState
from src.agent.tools.factor_retrieve import retrieve_factor_judgments


class _MockBrain:
    """mock brain：不调真实 LLM，记录收到的提示。"""
    def __init__(self):
        self.received_system_hints = []
    def chat(self, messages, tools=None):
        # 记录最近一条 system 消息（层提示）
        for m in reversed(messages):
            if m.get("role") == "system" and "[LAYER" in (m.get("content") or ""):
                self.received_system_hints.append(m["content"])
                break
        # 返回"确认"意图，让流程推进
        return {"role": "assistant", "content": "可以，你看着办", "tool_calls": None}
    def has_tool_call(self, r): return bool(r.get("tool_calls"))
    def has_text(self, r):
        c = r.get("content"); return bool(c and c.strip())


state = SessionState("芯片过热，加了散热器还是烫，想改进")
brain = _MockBrain()
scaffold = Scaffold(brain, [retrieve_factor_judgments], state=state, max_steps=30)

# 驱动多轮：每轮先 _run_guidance 注入提示，再 mock 用户确认
msgs = [{"role": "system", "content": "SYSTEM_PROMPT"}, {"role": "user", "content": "芯片过热，想改进"}]

for round_i in range(1, 40):
    # 模拟 _run_enhanced 的 eliciting 流程：注入层提示 → 调 brain → 处理用户输入
    msgs = scaffold._run_guidance(msgs, verbose=False)
    # 注入的层提示
    layer_hint = None
    for m in reversed(msgs):
        if m.get("role") == "system" and "[LAYER" in (m.get("content") or ""):
            layer_hint = m["content"]
            break

    ctx = state.current_layer_ctx()
    layer_key = ctx.key if ctx else "None"

    # 检查建议方案是否出现
    has_proposal = "建议方案" in (layer_hint or "")
    has_source = "[来源:" in (layer_hint or "")
    has_confirm_ask = "请确认" in (layer_hint or "")

    print(f"轮{round_i:2d} | 层={layer_key:8s} | 建议方案={has_proposal} | 来源={has_source} | 请确认={has_confirm_ask}")

    if has_proposal:
        # 打印建议方案片段（截取）
        idx = layer_hint.find("建议方案")
        print("      " + layer_hint[idx:idx+120].replace("\n", " ")[:120])

    # 模拟用户回答"可以，你看着办" → 处理用户输入
    if ctx and ctx.status == "confirming":
        scaffold._handle_guidance_user_input("可以，你看着办", verbose=False)
    elif ctx:
        # gathering：喂一句无实质的确认，触发建议采纳
        scaffold._handle_guidance_user_input("可以，你看着办", verbose=False)

    # 全部层完成则停止
    if state.all_layers_done():
        print("\n全部 6 层完成")
        break

print("\n=== 统计 ===")
print(f"收到层提示数: {len(brain.received_system_hints)}")
print(f"含'建议方案'的提示数: {sum(1 for h in brain.received_system_hints if '建议方案' in h)}")
