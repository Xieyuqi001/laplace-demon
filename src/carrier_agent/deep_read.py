"""
深度阅读模块 — Deep Reading Augmentation
========================================
Step 2 of carrier pipeline: 对原始 PDF 文本做深度理解，
补全作者隐含的物理假设、失效边界、替代策略，
使后续的结构化提取能产出更精确的 applicability_condition。
"""

import json
import re
from pathlib import Path
from typing import Optional

# ------------------------------------------------
# Prompt 模板
# ------------------------------------------------

DEEP_READ_SYSTEM_PROMPT = """你是一位 COMSOL 有限元仿真专家，正在分析一份案例文档。
你的任务是"深度阅读"——不是提取信息，而是找出作者隐含但未明写的假设。

你需要特别关注：
1. 边界条件和参数选择的隐含前提（为什么选这个而不是另一个？）
2. 每一个"适用条件"的失效边界（什么情况下这条不成立？）
3. 作者的物理推理链中缺失的中间步骤
4. 该设置与其他案例的关联与差异
5. 该案例中方法逻辑 vs 数值参数的可迁移性差异

每一处隐含假设请按以下格式输出：

### 隐含假设 N：标题
【原文说】...
【作者隐含的假设】...
【为什么会失效】...
【替代方案】如果条件不满足，应该怎么做
【跨案例关联】与其他 COMSOL 案例的联系与区别
"""

DEEP_READ_USER_PROMPT_TEMPLATE = """以下是 COMSOL 案例 PDF 中的核心物理/建模段落。
请逐段做深度阅读，输出作者隐含的所有假设。

案例名称：{case_name}
案例来源：{case_source}

原文段落：
{raw_text}
"""

# ------------------------------------------------
# 增强后的结构化提取 prompt（用于 Phase B）
# ------------------------------------------------

ENHANCED_EXTRACT_SYSTEM_PROMPT = """你是一位 COMSOL 仿真知识工程师。
你的任务是从经过深度阅读补充的文本中提取结构化的专家判断。

与标准提取不同，你需要在原始文本+补充文本中提取以下信息：

每条专家判断包含：
- factor: 物理因子名称（英文小写蛇形）
- judgment: 判断内容
- evidence_original: 原文中的证据
- evidence_inferred: 补充文本中推断出的隐含证据（如果有）
- implication: 该判断转化为 COMSOL 设置的具体含义
- applicability_condition: 精确的适用条件
- not_applicable_when: 不适用的反例场景列表（至少2条，尽量具体）
- alternative_suggestions: 不适用时的替代方案列表
- confidence: high/medium/low
- criticality: 如果误用该判断，后果严重性（high/medium/low）
- methodology_tag: 可选分类标签，如 "safety_verification" / "treatment_heating" / "mesh_strategy"
"""

# ------------------------------------------------
# 核心函数
# ------------------------------------------------

def build_deep_read_prompt(case_name: str, case_source: str, raw_text: str) -> list[dict]:
    """构造深度阅读的 LLM prompt（留给具体推理时使用）。"""
    return [
        {"role": "system", "content": DEEP_READ_SYSTEM_PROMPT},
        {"role": "user", "content": DEEP_READ_USER_PROMPT_TEMPLATE.format(
            case_name=case_name,
            case_source=case_source,
            raw_text=raw_text
        )}
    ]


def build_enhanced_extract_prompt(augmented_text: str, existing_judgments: list[dict]) -> list[dict]:
    """构造增强提取的 LLM prompt，包含已有的判断列表供参考。"""
    existing = json.dumps(existing_judgments, ensure_ascii=False, indent=2) if existing_judgments else "无（首次提取）"
    user_prompt = f"""以下是经过深度阅读补充的案例文本。同时附上已有的判断列表，请参考但不限于这些判断，
对每一条补充 not_applicable_when、alternative_suggestions、criticality 等新字段。

深度阅读补充后的文本：
{augmented_text}

已有的判断列表（请更新补充新字段）：
{existing}

输出格式：JSON 数组（每条包含 factor + 完整字段）。
"""
    return [
        {"role": "system", "content": ENHANCED_EXTRACT_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt}
    ]


def select_key_sections(raw_text: str) -> str:
    """
    从完整 PDF 文本中筛选出"核心物理/建模段落"，
    跳过 Modeling Instructions (COMSOL 操作步骤) 部分。
    """
    lines = raw_text.split("\n")
    sections = []
    in_instructions = False

    for line in lines:
        # 检测进入 Modeling Instructions
        if "Modeling Instructions" in line or "N E W" in line:
            in_instructions = True
        # 检测几何建模指令部分也是操作步骤，跳过
        if "Geometry Modeling Instructions" in line:
            in_instructions = True

        if not in_instructions:
            sections.append(line)

    # 还可能有残余的操作步骤类内容，用简单规则过滤
    # 但留一些缓冲，避免跳过太多
    result = "\n".join(sections)

    # 如果过滤后太短，回退到完整文本
    if len(result) < 500:
        return raw_text

    return result


def save_augmentation(case_name: str, augmented_text: str, output_dir: str | Path):
    """保存深度阅读补充结果。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{case_name}_augmented.md"
    output_path.write_text(augmented_text, encoding="utf-8")
    return str(output_path)


# ------------------------------------------------
# 新字段 schema 定义（用于回补验证）
# ------------------------------------------------

REQUIRED_NEW_FIELDS = [
    "not_applicable_when",
    "alternative_suggestions",
    "criticality",
]

def validate_enhanced_judgment(j: dict) -> list[str]:
    """验证一条判断是否包含所有新字段。返回缺失字段列表。"""
    missing = []
    for field in REQUIRED_NEW_FIELDS:
        if field not in j:
            missing.append(field)
    return missing


def update_json_with_enhancements(
    original_path: str | Path,
    enhanced_judgments: list[dict]
) -> dict:
    """用增强后的判断更新原有 JSON 文件。返回更新后的数据。"""
    path = Path(original_path)
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 建立 factor -> enhanced 的索引
    enhanced_map = {j["factor"]: j for j in enhanced_judgments if "factor" in j}

    updated_count = 0
    for i, old_j in enumerate(data["expert_judgments"]):
        factor = old_j["factor"]
        if factor in enhanced_map:
            new_j = enhanced_map[factor]
            # 合并：保留原有字段，补充新字段
            for key, value in new_j.items():
                if key not in old_j or key in REQUIRED_NEW_FIELDS:
                    old_j[key] = value
            updated_count += 1

    # 写入
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return data


if __name__ == "__main__":
    # 简单 CLI 测试
    import sys
    print("deep_read.py — 深度阅读模块")
    print("此模块供 carrier pipeline 调用，非直接运行。")
