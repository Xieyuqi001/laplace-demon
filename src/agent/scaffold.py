"""
脚手架 — Agent 执行循环
========================
这是 agent 最核心的"发动机"。

循环逻辑：
  1. 把所有消息（历史+工具结果）发给大脑
  2. 大脑决定下一步：
     a. 回复文字 → 输出给用户，循环结束
     b. 调用工具 → 脚手架执行工具，结果追加到消息列表，回到步骤 1
  3. 达到最大步数则终止

这就是 ReAct (Reasoning + Acting) 模式的最小实现。
"""

import json
from typing import Callable
from .tool_base import Tool


class Scaffold:
    """
    脚手架的职责只有一个：让"大脑-工具-大脑-工具-..."的循环跑起来。
    """

    def __init__(self, brain, tools: list[Tool], max_steps: int = 10):
        """
        参数:
          brain:     Brain 实例（LLM 调用接口）
          tools:     Tool 列表（大脑可用的所有工具）
          max_steps: 最大循环步数，防止无限循环
        """
        self.brain = brain
        self.tool_map = {t.name: t for t in tools}
        self.tool_defs = [t.to_openai_tool() for t in tools]
        self.max_steps = max_steps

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
        if verbose:
            print(f"\n{'='*60}")
            print(f"Agent 启动 | 可用工具: {list(self.tool_map.keys())}")
            print(f"{'='*60}\n")

        for step in range(1, self.max_steps + 1):
            if verbose:
                print(f"── Step {step}/{self.max_steps} ──")

            # 1. 调用大脑
            response = self.brain.chat(messages, self.tool_defs)

            # 2. 检查大脑是否调用了工具
            if self.brain.has_tool_call(response):
                # 大脑既有思考文字又要调工具 → 拼成完整 assistant 消息（含 tool_calls）
                full_msg = {"role": "assistant", "content": response.get("content")}
                full_msg["tool_calls"] = [
                    {
                        "id": tc["id"],
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["arguments"], ensure_ascii=False)
                        },
                        "type": "function"
                    }
                    for tc in response["tool_calls"]
                ]
                messages.append(full_msg)

                if verbose:
                    thought = response.get("content", "")
                    if thought:
                        print(f"\n🧠 大脑:\n{thought}\n")

                # 3. 执行每个工具调用
                for tc in response["tool_calls"]:
                    name = tc["name"]
                    args = tc["arguments"]
                    if verbose:
                        print(f"🔧 调用工具: {name}({args})")

                    tool = self.tool_map.get(name)
                    if not tool:
                        error_msg = f"未知工具: {name}"
                        if verbose:
                            print(f"  ❌ {error_msg}")
                        messages.append({
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": f"错误: {error_msg}"
                        })
                        continue

                    try:
                        result = tool.run(**args)
                        result_str = str(result)[:2000]
                        if verbose:
                            print(f"  ✅ 结果（前200字）: {str(result)[:200]}")
                    except Exception as e:
                        result_str = f"工具执行出错: {e}"
                        if verbose:
                            print(f"  ❌ 异常: {e}")

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "content": result_str,
                    })

                # 工具调用完后继续循环
                continue

            # 4. 大脑没有调工具 → 纯文字输出
            if self.brain.has_text(response):
                thought = response["content"]
                if verbose:
                    print(f"\n🧠 大脑:\n{thought}\n")
                messages.append({"role": "assistant", "content": thought})

            # 5. 没有工具调用 → 结束
            if verbose:
                print(f"✅ 大脑决定完成")
            return thought if self.brain.has_text(response) else ""
