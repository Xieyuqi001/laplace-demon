"""
真实 LLM 分层引导对话驱动脚本
============================
模拟用户逐步回答分层引导（整体→几何→物理场→材料→边界→求解）的追问。
每层回答用具体信息，最后确认，走完整闭环。

用法: python -X utf8 scripts/run_layered_dialog.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from unittest.mock import patch
from src.agent.main import main

# 预定义的用户输入序列（覆盖 6 层 + 确认）
USER_INPUTS = [
    # 初始场景
    "我想模拟芯片散热：5瓦的硅芯片贴在铝散热器上，用风扇强制对流冷却，想知道芯片最高温度和散热效果",
    # 整体层确认
    "是，关注芯片最高温度，环境温度25度",
    # 几何层
    "芯片10mm见方，厚度1mm，散热器基座5mm厚，8片直翅片",
    "几何就按我说的，确认",
    # 物理场层
    "用传热和流体耦合，需要加共轭传热",
    "物理场确认没问题",
    # 材料层
    "芯片是硅，散热器是铝，空气冷却，材料参数用默认的",
    "材料确认没问题",
    # 边界层
    "芯片发热5W，散热器外壁对流换热，入口给风速，出口压力出口",
    "边界条件确认没问题",
    # 求解层
    "关心稳态温度，用稳态求解",
    "求解确认，方案没问题",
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
