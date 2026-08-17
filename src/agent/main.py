"""
Agent 启动入口 (P1 — 核心引擎)
================================
完整运转: 大脑 + 脚手架 + SessionState + 全部工具。

用法:
  python -m src.agent.main                    # 交互式提问 (增强模式)
  python -m src.agent.main --dry-run          # 演示模式 (不需要 API Key)
  python -m src.agent.main --basic            # 向后兼容的基础模式 (无 SessionState)
"""

import sys
import os
import json

# 加入项目根路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.agent.brain import Brain
from src.agent.scaffold import Scaffold
from src.agent.state import SessionState
from src.agent.tools.kb_search import search_kb
from src.agent.tools.web_search import search_web
from src.agent.tools.factor_retrieve import retrieve_factor_judgments
from src.agent.tools.negation_check import retrieve_negation_knowledge
from src.agent.tools.magnitude_validate import validate_magnitude
from src.agent.tool_base import Tool


# ── 系统提示 ─────────────────────────────────────────────

SYSTEM_PROMPT = """你是一位 COMSOL 有限元仿真专家,专门帮助研究人员设置边界条件 (BC)。

## 工作流程

你的工作分为三个阶段:

### 阶段一: Eliciting (分层方案引导)
系统在进入本阶段时**会自动**按**固定分层骨架**逐层引导 (整体→几何→物理场→材料→边界条件→求解),
每层由知识库匹配案例的 `bc_schema_mapping` **生成建议方案 (到参数级)**, 并由**系统代码直接呈现给用户**
(字段=值 [来源])。追问、采纳、推进、工具调用也全由系统代码完成，你不参与决策。

**每一轮你都会收到一张 `[TASK-CARD]` 任务指令卡**，明确三件事：当前在哪 (第几层/层状态)、
**你的任务** (这一轮具体做什么)、**你不要做** (明确禁止清单)。**以任务卡为准执行**。
建议方案 / 确认清单 / 解释作为卡的"参考内容"由系统代码注入，你只做**语言回应**:
1. 建议方案 / 确认清单已由系统代码直接呈现给用户, **不要重复展示**
2. 用户追问"为什么/这是什么/展开" → 用参考内容里**已存储的解释**说明依据 (不展开新建议)
3. 用户说"确认"/"同意"/"可以" → 简短确认即可 (采纳与推进由系统代码处理)
4. 用户说"X改成Y"/"X是Y" (如"风速改1m/s") → 复述收到的修改即可 (改值由系统代码处理)
5. 用户说"不知道"/"你帮我定" → 告知将采用知识库建议值并说明"来源: 案例 X, 置信度 Y", 不留空洞
6. 全部 6 层确认后自动进入 VERIFYING 阶段

### 阶段二: Verifying (核查验证)
系统在进入本阶段时**自动**执行反例检索 (`retrieve_negation_knowledge`) 和量级验证
(`validate_magnitude`), 并按挑战等级注入提示。你的职责是**组织表达方式**, 不决定是否挑战:
1. 有反例 / 量级异常的提示时, 明确向用户说明风险、引用来源案例、给出替代建议
2. 一切正常时, 简要说明后进入 CONVERGING 阶段

### 阶段三: Converging (整合输出)
整合所有信息并输出结构化的 BC Schema:
- ✅ 可靠: 来自案例库且有明确适用条件的判断
- ⚠️ 推测: 知识库无直接依据,基于物理推理的推测
- ❌ 不确定: 需要用户查文献验证的部分

**重要: 输出方案文字的同时, 必须附带一个 JSON 草稿** (放在 markdown 的 ```json 代码块里)。
系统会用 schema_formatter 把它组装成符合 bc_schema.json 的合法实例, 供用户审阅、可交给 Command Engine B。
JSON 草稿至少包含:
  - `physics_interfaces`: 至少 1 个物理接口, 每个含 `tag` / `comsol_interface` / `domain` / `boundary_conditions`;
    boundary_conditions 每项含 `feature_name` / `selections`(names 至少 1 个) / `parameters`
  - `couplings`: 如有多个物理接口且存在耦合, 列出 from_tag / to_tag / coupling_type / direction
  - `global_solver_settings`: 至少含 `study_type` (stationary / time_dependent / frequency_transient / ...)

JSON 草稿格式示例:
```json
{
  "physics_interfaces": [
    {
      "tag": "ht",
      "comsol_interface": "HeatTransfer",
      "domain": "heat_transfer",
      "boundary_conditions": [
        {
          "feature_name": "TemperatureBoundary",
          "selections": {"names": ["tissue_exterior"], "labels": ["组织外壁"]},
          "parameters": {
            "T0": {"expression": "37[degC]", "numeric_value": 37, "unit": "degC", "source": "agent_inferred", "evidence": "人体核心体温", "confidence": "high"}
          }
        }
      ]
    }
  ],
  "global_solver_settings": {"study_type": "stationary"}
}
```
参数值遵循 COMSOL 表达式惯例 (如 `22[V]`、`10[W/m^2]`), 并标注来源 source:
`user_specified` (用户给出) / `agent_inferred` (推理, 必须附 evidence + confidence) / `default` (COMSOL 默认)。

输出方案后,系统会要求用户**显式确认**才能收敛:
- 用户确认 → 系统组装并输出最终 BC Schema JSON (可审阅、可交给 Command Engine B)
- 用户补充/修改信息 → 回到 Eliciting 阶段重新收集, 不会无条件收敛

## 反例挑战与分级响应

系统会在 VERIFYING 阶段根据反例检索 (`retrieve_negation_knowledge`) 和量级验证
(`validate_magnitude`) 的结果,由**确定性门控**决定对你所提设置的"挑战等级"。
挑战等级由系统判定并注入提示,你 (Agent) 的职责是**组织表达方式**,而不是决定是否挑战。

- accept: 无冲突或仅轻微提示 → 直接采纳,继续流程
- prompt: 检测到轻微偏差 → 温和提醒用户确认这些设置是否合理,给出依据,不强迫更改
- challenge: 检测到严重反例冲突或量级错误 → 必须明确说明风险、引用来源案例、给出替代方案,请用户确认后再继续
- block: 检测到严重量级错误 (数值严重偏离合理范围) → 必须暂停流程,说明数值不合理,要求用户修正后才能继续

各等级的语气要求:
- prompt 等级: 措辞为建议和确认,不施加压力
- challenge 等级: 措辞明确,列出风险、依据和替代方案
- block 等级: 措辞强硬,暂停对话,等待用户修正数值

## 重要原则
- 使用中文回复,使用 °C 为单位 (COMSOL 中生物传热用摄氏度更方便)
- 标注每条建议的可信度
- 你没有工具可调用：检索、验证、量级校验全由系统代码自动完成，你不要也不可自行调工具"""


# ── 注册工具 ─────────────────────────────────────────────

def get_tools() -> list[Tool]:
    """组装所有可用工具 (P1 全部 5 个工具)。"""
    return [
        search_kb,                # 知识库检索 (遗留兼容)
        search_web,               # 网络搜索
        retrieve_factor_judgments, # 因子判断检索 (P1)
        retrieve_negation_knowledge, # 反例知识检索 (P1)
        validate_magnitude,       # 物理量级验证 (P1)
    ]


# ── 主函数 ───────────────────────────────────────────────

def main():
    # 检测运行模式
    dry_run = "--dry-run" in sys.argv
    basic_mode = "--basic" in sys.argv

    # 1. 组装大脑
    brain = Brain(dry_run=dry_run)

    # 2. 组装工具
    tools = get_tools()

    # 3. 接收用户输入
    if len(sys.argv) > 1 and not dry_run and not basic_mode and not sys.argv[1].startswith("--"):
        user_input = " ".join([a for a in sys.argv[1:] if not a.startswith("--")])
    elif dry_run:
        user_input = "我要做皮肤热敷贴的仿真,皮肤表面贴了一个 45°C 的发热贴,想知道皮肤内部温度分布"
    else:
        print("=" * 60)
        print("COMSOL BC Agent — 边界条件设置助手 (P1)")
        print("输入你的物理模型描述,我来帮你生成 BC 建议。")
        print("输入 'q' 退出。")
        print("=" * 60)
        user_input = input("\n描述你的模型: ").strip()
        if not user_input or user_input.lower() == "q":
            return

    # 4. 初始化 SessionState (增强模式) 或 None (基础模式)
    state = None
    if not basic_mode:
        state = SessionState(user_input)
        # 启用分层引导 (替代旧的扁平批量 eliciting); 灰度场景可设 False 走旧路径
        state.guidance_mode = True

    # 5. 组装脚手架 (大脑 + 工具 + 最大循环步数 + SessionState)
    scaffold = Scaffold(brain, tools, max_steps=8, state=state, dry_run=dry_run)

    # 6. 构建初始消息
    mode_label = "增强模式 (带 SessionState)" if state else "基础模式 (向后兼容)"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input},
    ]

    # 7. 启动 agent 循环
    print(f"\n用户问题: {user_input}")
    print(f"运行模式: {mode_label}")
    result = scaffold.run(messages, verbose=True)

    # 8. 输出最终结果
    print(f"\n{'='*60}")
    print(f"最终输出:")
    print(f"{'='*60}")
    print(f"\n{result}")

    # 9. 增强模式下输出状态摘要
    if state:
        print(f"\n{'='*60}")
        print(f"会话状态摘要:")
        print(f"{'='*60}")
        summary = state.summary()
        print(f"  Stage:        {summary['stage']}")
        print(f"  Missing:      {summary['missing_factors']}")
        print(f"  Mentioned:    {summary['mentioned_factors']}")
        print(f"  Judgments:    {summary['judgment_count']} 条")
        print(f"  Warnings:     {summary['warning_count']} 条")
        print(f"  Magnitude:    {summary['magnitude_count']} 条")
        print(f"  Challenge:    {summary['challenge_level']}")
        print(f"  Converged:    {summary['converged']}")
        print(f"  FinalSchema:  {'已生成' if summary['final_schema_ready'] else '未生成'}")
        if summary.get("guidance_mode"):
            print(f"  分层引导:    当前层 {summary.get('current_layer')} | "
                  f"已完成 {summary.get('layer_done')} | "
                  f"字段值 {summary.get('field_value_count')} 个 | "
                  f"方案雏形 {'已生成' if summary.get('plan_draft_ready') else '未生成'}")

    # 10. 输出最终 BC Schema JSON (converging 阶段由 schema_formatter 生成, 可交给 Command Engine B)
    if state and state.final_schema:
        print(f"\n{'='*60}")
        print(f"最终 BC Schema JSON:")
        print(f"{'='*60}")
        print(json.dumps(state.final_schema, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
