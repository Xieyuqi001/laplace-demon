"""
大脑 — LLM 调用层
==================
负责两件事：
1. 把消息 + 工具定义发给 LLM API
2. 解析返回结果：是文字回复，还是想调用某个工具

完全兼容 DeepSeek / Qwen / OpenAI 的 API。
"""

import json
import urllib.request
import urllib.error
from typing import Optional

from .config import LLM_CONFIG, get_api_key


class Brain:
    """
    LLM 接口的封装。你只需要：
      brain = Brain()
      brain.chat(messages, tools)  →  返回 Response
    """

    MOCK_DRY_RUN_RESPONSE = "Dry-run mode: mock response. 已收到您的描述。让我查询知识库来分析这个场景。"

    def __init__(self, config: Optional[dict] = None, dry_run: bool = False):
        self.dry_run = dry_run
        if dry_run:
            # 演示模式不需要 API Key 或 LLM 配置
            self.model = "mock"
            return
        cfg = config or LLM_CONFIG
        self.model = cfg["model"]
        self.base_url = cfg["base_url"].rstrip("/")
        self.api_key = cfg.get("api_key") or get_api_key()
        self.temperature = cfg.get("temperature", 0.3)
        self.max_tokens = cfg.get("max_tokens", 4096)

    # ── 调 LLM ─────────────────────────────────────────

    def chat(self, messages: list[dict], tools: Optional[list[dict]] = None) -> dict:
        """
        发送消息给 LLM，返回完整响应。

        参数:
          messages: [{"role": "system"|"user"|"assistant", "content": "..."}, ...]
          tools: OpenAI 格式的工具定义列表（只有大脑能理解工具的 LLM 才传）

        返回:
          { "role": "assistant", "content": "..." or None,
            "tool_calls": [{"name": "...", "arguments": {...}}, ...] or None }
        """
        if self.dry_run:
            return {
                "role": "assistant",
                "content": self.MOCK_DRY_RUN_RESPONSE,
                "tool_calls": None,
            }

        body = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if tools:
            body["tools"] = tools

        # 构建 HTTP 请求
        payload = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            url=f"{self.base_url}/chat/completions",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req) as resp:
                response_data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8")
            raise RuntimeError(
                f"LLM API 错误 ({e.code}): {error_body}"
            ) from e

        # 提取 assistant 的消息
        choice = response_data["choices"][0]
        msg = choice["message"]

        result = {
            "role": "assistant",
            "content": msg.get("content"),
            "tool_calls": None,
        }

        # 解析 tool_calls（如果有的话）
        if "tool_calls" in msg and msg["tool_calls"]:
            parsed_calls = []
            for tc in msg["tool_calls"]:
                parsed_calls.append({
                    "id": tc["id"],
                    "name": tc["function"]["name"],
                    "arguments": json.loads(tc["function"]["arguments"]),
                })
            result["tool_calls"] = parsed_calls

        return result

    # ── 快速判断 ────────────────────────────────────────

    def has_tool_call(self, response: dict) -> bool:
        """大脑是否决定调用工具？"""
        return bool(response.get("tool_calls"))

    def has_text(self, response: dict) -> bool:
        """大脑是否有文字输出？"""
        content = response.get("content")
        return bool(content and content.strip())


if __name__ == "__main__":
    # 快速测试大脑是否连通
    brain = Brain()
    resp = brain.chat([
        {"role": "system", "content": "你是一个助手，请简洁回答。"},
        {"role": "user", "content": "你好，用一句话介绍自己。"},
    ])
    print("测试结果:", resp.get("content"))
