"""
零依赖演示 — 不需要 API Key，直接展示 Agent 循环
===============================================
这个文件模拟了"大脑+脚手架+工具"的完整循环，
但用模拟的大脑代替真实 LLM API，让你一眼看懂 agent 的运转逻辑。

跑法:
  python src/agent/demo_no_api.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.agent.tool_base import Tool
from src.agent.tools.kb_search import search_kb


# ── 模拟大脑 ────────────────────────────────────────────

class SimulatedBrain:
    """
    模拟的大脑。
    真实环境下这里换成 Brain 类（调 LLM API）。
    模拟版本用 if/else 来展示同样的"思考→决定→调用工具→看结果→再决定"流程。
    """

    def __init__(self):
        self.step = 0

    def chat(self, messages, tools=None):
        self.step += 1
        # 从消息历史提取用户问题和工具结果
        last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        last_tool = next((m["content"] for m in reversed(messages) if m["role"] == "tool"), None)

        print(f"\n  ▶ 大脑收到了 {len(messages)} 条消息历史")

        # 真正执行一次 search_kb 来获取真实结果
        from src.agent.tools.kb_search import search_kb as real_search

        if self.step == 1:
            # 第一轮：大脑决定需要查知识库
            return {
                "content": "【思考】用户问的是皮肤热敷贴仿真。我看看知识库有没有相关案例。",
                "tool_calls": [{
                    "id": "call_1",
                    "name": "search_kb",
                    "arguments": {"query": "皮肤传热边界条件热通量", "top_k": 3}
                }]
            }
        elif self.step == 2:
            # 第二轮：大脑看到了知识库的结果
            # 跑真实搜索，看看大脑会看到什么
            real_results = real_search.run(query="皮肤传热边界条件热通量", top_k=3)
            factors = [r["factor"] + "(" + r["case_id"] + ")" for r in real_results]
            print(f"  ▶ 真实知识库返回了 {len(real_results)} 条结果:")
            for r in real_results:
                print(f"     - [{r['case_id']}] {r['factor']}")

            return {
                "content": (
                    "【思考】好，知识库返回了" + str(len(real_results)) + "条相关判断。\n"
                    f"包括: {', '.join(factors)}\n\n"
                    "从 dielectric_probe 案例找到了皮肤初始温度 34°C 的判断，\n"
                    "以及注意事项：皮肤表面暴露在室温环境下不能用 37°C。\n"
                    "但热敷贴是 45°C 发热源贴在皮肤表面，这个场景知识库里没有直接案例。\n"
                    "综合所有信息后输出结果。\n\n"
                    "【综合结论】\n"
                    "我整合了以下判断：\n"
                    "1. ✅ skin_initial_temperature — 皮肤初始 34°C\n"
                    "2. ✅ tissue_bioheat_model_selection — 活体组织用 Bioheat Transfer\n"
                    "3. ✅ body_temperature_boundary — 皮肤表面不能固定 37°C\n"
                    "4. ⚠️ 热敷贴是边界热通量，非体热源，知识库无直接对应\n\n"
                    "建议的 BC 设置如下..."
                ),
                "tool_calls": None  # 不调工具了，直接输出
            }
        else:
            return {"content": "完成", "tool_calls": None}


# ── 模拟脚手架 ──────────────────────────────────────────

def scaffold_demo():
    print("=" * 65)
    print("Agent 循环演示（模拟版，不需要 API Key）")
    print("核心逻辑：大脑思考 → 决定调工具 → 看结果 → 再思考 → 输出")
    print("=" * 65)

    messages = [
        {"role": "system", "content": "你是一个 COMSOL 仿真专家助手。"},
        {"role": "user", "content": "皮肤表面贴 45°C 发热贴，仿真怎么做？"},
    ]

    brain = SimulatedBrain()
    tools = {"search_kb": search_kb}
    tool_defs = [search_kb.to_openai_tool()]

    print(f"\n📝 用户: 皮肤表面贴 45°C 发热贴，仿真怎么做？\n")

    for step in range(1, 4):
        print(f"\n{'─'*50}")
        print(f"循环 #{step}")
        print(f"{'─'*50}")

        # 1. 大脑思考
        response = brain.chat(messages, tool_defs)
        print(f"\n🧠 大脑说:\n{response['content'][:300]}...")

        # 2. 追加思考到消息历史
        if response.get("content"):
            messages.append({"role": "assistant", "content": response["content"]})

        # 3. 检查是否调工具
        if response.get("tool_calls"):
            tc = response["tool_calls"][0]
            print(f"\n🔧 决定调用工具: {tc['name']}({tc['arguments']})")

            tool = tools.get(tc["name"])
            result = tool.run(**tc["arguments"])
            print(f"✅ 工具返回 {len(result)} 条结果")

            # 关键步骤：工具结果存回消息历史
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "content": f"找到 {len(result)} 条判断",
            })
            # 继续循环 → 大脑会看到工具结果
        else:
            print(f"\n✅ 大脑决定输出最终结果，循环结束")
            break

    print(f"\n{'='*65}")
    print(f"演示结束")
    print(f"{'='*65}")
    print(f"\n完整消息历史共 {len(messages)} 条:")
    for i, m in enumerate(messages):
        role = {"system": "系统", "user": "用户", "assistant": "大脑", "tool": "工具结果"}.get(m["role"], m["role"])
        text = m["content"][:80]
        print(f"  [{i}] {role}: {text}...")


if __name__ == "__main__":
    scaffold_demo()
