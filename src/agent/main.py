"""
Agent 启动入口
===============
演示：大脑 + 脚手架 + 工具的完整运转。
跑这个文件就能看到 agent 是怎么一步步思考、调用工具、得出结论的。

用法:
  python -m src.agent.main                    # 交互式提问
  python -m src.agent.main --dry-run          # 演示模式（不需要 API Key）
"""

import sys
import os

# 加入项目根路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.agent.brain import Brain
from src.agent.scaffold import Scaffold
from src.agent.tools.kb_search import search_kb
from src.agent.tools.web_search import search_web
from src.agent.tool_base import Tool


# ── 系统提示：大脑的人格和能力说明 ───────────────────────

SYSTEM_PROMPT = """你是一位 COMSOL 有限元仿真专家，专门帮助研究人员设置边界条件（BC）。

你的工作方式：
1. 当用户描述一个物理模型，你先思考需要哪些信息才能给出 BC 建议
2. 调用 search_kb 检索知识库中的专家判断（每个判断都标注了适用条件和反例）
3. 如果知识库信息不足，调用 search_web 搜索网络
4. 综合所有信息后给出 BC 建议

输出 BC 建议时必须标注：
- ✅ 可靠：来自案例库且有明确适用条件的判断
- ⚠️ 推测：知识库无直接依据，基于物理推理的推测
- ❌ 不确定：需要用户查文献验证的部分

请用中文回复。始终使用 °C 为单位（COMSOL 中生物传热用摄氏度更方便）。"""


# ── 注册工具 ─────────────────────────────────────────────

def get_tools() -> list[Tool]:
    """组装所有可用工具。"""
    return [search_kb, search_web]


# ── 主函数 ───────────────────────────────────────────────

def main():
    # 检测是否演示模式
    dry_run = "--dry-run" in sys.argv

    # 1. 组装大脑
    brain = Brain()

    # 2. 组装脚手架（大脑 + 工具 + 最大循环步数）
    tools = get_tools()
    scaffold = Scaffold(brain, tools, max_steps=6)

    # 3. 接收用户输入
    if len(sys.argv) > 1 and not dry_run and not sys.argv[1].startswith("--"):
        user_input = " ".join([a for a in sys.argv[1:] if not a.startswith("--")])
    elif dry_run:
        user_input = "我要做皮肤热敷贴的仿真，皮肤表面贴了一个 45°C 的发热贴，想知道皮肤内部温度分布"
    else:
        print("=" * 60)
        print("COMSOL BC Agent — 边界条件设置助手")
        print("输入你的物理模型描述，我来帮你生成 BC 建议。")
        print("输入 'q' 退出。")
        print("=" * 60)
        user_input = input("\n描述你的模型: ").strip()
        if not user_input or user_input.lower() == "q":
            return

    # 4. 构建初始消息
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input},
    ]

    # 5. 启动 agent 循环
    print(f"\n用户问题: {user_input}")
    result = scaffold.run(messages, verbose=True)

    # 6. 输出最终结果
    print(f"\n{result}")


if __name__ == "__main__":
    main()
