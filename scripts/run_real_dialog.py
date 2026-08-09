"""
真实 LLM 端到端对话驱动脚本
============================
用一个预定义的芯片散热场景，模拟用户多轮回答，
跑完整的 Agent A 闭环（eliciting → verifying → converging → output）。

用法: python -X utf8 scripts/run_real_dialog.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from unittest.mock import patch
from src.agent.main import main

# 预定义的用户输入序列
# 第 1 个 = 初始场景描述（对应 "描述你的模型"）
# 后续 = 对 Agent 追问的回答
USER_INPUTS = [
    "我想模拟芯片散热：5瓦的硅芯片贴在铝散热器上，用风扇强制对流冷却，想知道芯片最高温度和散热效果",
    "散热器与芯片之间涂了导热硅脂，接触良好",
    "入口风速大约 0.5 m/s",
    "环境温度 25 度，即 298.15 K",
    "是的，这些设置都合理，请继续",
    "同意，确认无误",
    "q",  # 回答耗尽时退出
]

answer_iter = iter(USER_INPUTS)

def mock_input(prompt="", *args, **kwargs):
    try:
        ans = next(answer_iter)
    except StopIteration:
        ans = "q"  # 回答耗尽，退出
    print(f"  [用户回复] {ans}")
    return ans

with patch("builtins.input", mock_input):
    main()
