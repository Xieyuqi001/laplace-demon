"""
工具基类 — 定义"工具"长什么样
==============================
每个工具 = 名字 + 描述 + 参数Schema + run() 函数。
这是 LLM 能理解和使用工具的最小接口定义。
"""

import json
from typing import Any, Callable


class Tool:
    """
    一个可被 LLM 调用的工具。

    属性:
      name:        工具名（LLM 用这个名字来调用）
      description: 描述何时该用这个工具（LLM 靠这个决定是否调用）
      parameters:  JSON Schema 格式的参数定义
      fn:          实际执行的函数
    """

    def __init__(self, name: str, description: str, parameters: dict, fn: Callable):
        self.name = name
        self.description = description
        self.parameters = parameters
        self.fn = fn

    def to_openai_tool(self) -> dict:
        """转换成 OpenAI 格式的工具定义，供 LLM API 使用。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            }
        }

    def run(self, **kwargs) -> Any:
        """执行工具函数并返回结果。"""
        return self.fn(**kwargs)


# ─── 辅助函数：快速创建工具 ──────────────────────────────

def tool(name: str, description: str, parameters: dict):
    """装饰器：把一个普通函数变成 Tool 实例。"""
    def decorator(func):
        return Tool(name=name, description=description, parameters=parameters, fn=func)
    return decorator
