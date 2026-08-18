"""MVP Agent CLI 入口（单轮产出 + 轻量修改）。

用法:
  python -m src.agent.mvp_main [--dry-run] [--script <输出目录>]
  python -m src.agent.mvp_main "描述" [--dry-run] [--script <输出目录>]

流程:
  描述 → LLM 理解 → 代码检索 → 代码骨架 → LLM 整合 → 代码校验 → 展示建议 + BC Schema
  修改循环: 确认 / X改成Y / 为什么 / 重新描述
"""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from src.agent.brain import Brain
from src.agent.guidance import load_cases
from src.agent.mvp.pipeline import (MVPResult, apply_modification, parse_modification,
                                    run_pipeline)
from src.agent.mvp.integrate import LayeredSuggestion

OUTPUT_DIR = "mvp_output"


# ── 展示 ───────────────────────────────────────────────────

def _src_label(vobj: dict) -> str:
    """来源标注 → 人类可读。"""
    src = vobj.get("source", "kb")
    sc = vobj.get("source_case")
    conf = vobj.get("confidence", "")
    if src == "user_specified":
        return "用户指定"
    if src == "agent_inferred":
        ev = vobj.get("evidence", "")
        return f"推理: {ev}" + (f" [{conf}]" if conf else "")
    return f"案例 {sc}" + (f" [{conf}]" if conf else "")


def _fmt_value(v: dict, indent: int = 0) -> str:
    """单值对象 → 行文本。"""
    pad = "  " * indent
    label = v.get("label", "")
    val = v.get("value")
    txt = f"{pad}• {label}: {val}" if label else f"{pad}  {val}"
    return f"{txt}  [{_src_label(v)}]"


def _fmt_node(k: str, v, indent: int = 0) -> list[str]:
    """递归格式化：值对象 → 一行；决策要点段落 → 斜体行；嵌套 → 分节递归。"""
    pad = "  " * indent
    if isinstance(v, dict) and v.get("_type") == "decision_notes":
        notes = v.get("notes", [])
        return [f"{pad}▸ {n}" for n in notes] if notes else []
    if isinstance(v, dict) and "value" in v:
        return [_fmt_value(v, indent)]
    if isinstance(v, dict):
        lines = [f"{pad}{k}:"]
        for kk, vv in v.items():
            lines.extend(_fmt_node(kk, vv, indent + 1))
        return lines
    if isinstance(v, list):
        lines = [f"{pad}{k}:"]
        for vv in v:
            lines.extend(_fmt_node("", vv, indent + 1))
        return lines
    return [f"{pad}{k} = {v}"]


def format_suggestion(sug: LayeredSuggestion) -> str:
    """按 6 层打印精简建模建议。"""
    head = [f"## 建模建议\n{sug.summary}\n"]
    if sug.selected_case:
        head.append(f"基准案例: {sug.selected_case}\n")
    lines = head
    layer_titles = {
        "overall": "整体模型理解", "geometry": "几何", "physics": "物理场",
        "material": "材料", "boundary": "边界条件", "solver": "求解",
    }
    for key, title in layer_titles.items():
        layer = (sug.layers or {}).get(key)
        if not layer:
            continue
        lines.append(f"### [{key}] {title}")
        for k, v in layer.items():
            lines.extend(_fmt_node(k, v))
        lines.append("")
    if sug.missing_info:
        lines.append("### 需要确认/补充")
        for m in sug.missing_info:
            lines.append(f"  - {m}")
        lines.append("")
    if sug.warnings:
        lines.append("### 提示")
        for w in sug.warnings:
            lines.append(f"  - {w}")
        lines.append("")
    return "\n".join(lines)


def print_result(result: MVPResult) -> None:
    print(format_suggestion(result.suggestion))
    print(f"匹配案例: {[c.get('case_id', '?') if isinstance(c, dict) else c.case_id for c in result.cases]}")
    if result.errors:
        print(f"\n⚠️  BC Schema 校验 {len(result.errors)} 条错误:")
        for e in result.errors[:5]:
            print(f"  - {e}")
    else:
        print("\nBC Schema 校验通过（可交 Command Engine B）")


# ── 主函数 ─────────────────────────────────────────────────

def main():
    dry_run = "--dry-run" in sys.argv
    script_dir = None
    if "--script" in sys.argv:
        i = sys.argv.index("--script")
        if i + 1 < len(sys.argv):
            script_dir = sys.argv[i + 1]
    args = [a for a in sys.argv[1:] if not a.startswith("--")]

    brain = Brain(dry_run=dry_run)
    cases = load_cases()

    if args:
        user_input = " ".join(args)
    else:
        print("=" * 60)
        print("COMSOL BC Agent — MVP 版（单轮产出）")
        print("输入你的物理模型描述，我来生成建模建议 + BC Schema。")
        print("输入 'q' 退出。")
        print("=" * 60)
        user_input = input("\n描述你的模型: ").strip()
        if not user_input or user_input.lower() == "q":
            return

    print(f"\n用户问题: {user_input}")
    result = run_pipeline(user_input, brain, cases=cases)
    print_result(result)

    # dry-run 模式：自动确认并结束（不进入交互循环）
    if dry_run:
        finalize_output(result, script_dir)
        return

    # ── 修改循环 ──
    while True:
        print("\n>>> 可输入: 确认(完成) | X改成Y(修改) | 为什么(解释依据) | 重新描述 | q(退出)")
        try:
            inp = input(">>> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not inp:
            continue
        low = inp.lower()
        if low in ("q", "quit", "exit", "退出"):
            break
        if low in ("确认", "可以", "同意", "采纳", "ok", "yes", "y", "完成"):
            finalize_output(result, script_dir)
            break
        mod = parse_modification(inp)
        if mod:
            target, value = mod
            apply_modification(result, target, value)
            # 重新构建 BC Schema（确定性覆盖，不调 LLM）
            from src.agent.mvp.pipeline import build_bc_schema
            result.bc_schema = build_bc_schema(result, verbose=True)
            print_result(result)
            continue
        if any(m in inp for m in ("为什么", "依据", "解释", "说明")):
            explain_fields(result)
            continue
        if any(m in inp for m in ("重新", "重来", "换个模型", "重新描述")):
            print("请重新输入完整模型描述（回车后输入）:")
            user_input = input("描述: ").strip()
            if user_input:
                result = run_pipeline(user_input, brain, cases=cases)
                print_result(result)
            continue
        # 未识别 → 尝试按修改解析（可能漏网），否则提示
        print("（未识别的指令。输入'确认'完成，或'X改成Y'修改，或'重新描述'）")


def explain_fields(result: MVPResult) -> None:
    """解释已生成建议中每个字段的依据（为什么）。"""
    print("\n### 依据说明")
    sug = result.suggestion
    if not sug or not sug.layers:
        print("（无建议可解释）")
        return
    for key, layer in sug.layers.items():
        for k, v in layer.items():
            if not isinstance(v, dict) or "value" not in v:
                continue
            label = f"[{key}] {k}"
            print(f"  {label} = {v.get('value')}")
            print(f"      来源: {_src_label(v)}")
            if v.get("evidence"):
                print(f"      依据: {v.get('evidence')}")


def finalize_output(result: MVPResult, script_dir: str | None) -> None:
    """确认 → 输出最终 BC Schema JSON +（可选）B 引擎脚本。"""
    print("\n" + "=" * 60)
    print("最终 BC Schema:")
    print("=" * 60)
    print(json.dumps(result.bc_schema, ensure_ascii=False, indent=2))

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    schema_path = os.path.join(OUTPUT_DIR, "bc_schema.json")
    with open(schema_path, "w", encoding="utf-8") as f:
        json.dump(result.bc_schema, ensure_ascii=False, indent=2, fp=f)
    print(f"\n已保存: {schema_path}")

    if script_dir:
        from src.command_engine_b import generate_script, save_script
        script, errors, warnings = generate_script(result.bc_schema, output_dir=script_dir)
        if errors:
            print(f"B 引擎错误 {len(errors)} 条:")
            for e in errors[:5]:
                print(f"  - {e}")
        else:
            save_script(script, os.path.join(script_dir, "livelink_script.py"))
            print(f"已生成 livelink 脚本: {os.path.join(script_dir, 'livelink_script.py')}")
            if warnings:
                print(f"（警告 {len(warnings)} 条，不阻断）")


if __name__ == "__main__":
    main()
