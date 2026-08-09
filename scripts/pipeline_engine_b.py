# -*- coding: utf-8 -*-
"""
A+B 闭环 pipeline — Agent A 方案文本 → BC Schema → livelink 脚本
================================================================
把 Agent A 收敛阶段的方案文本 + SessionState 走完整链路:
    1. schema_formatter.build_bc_schema (Agent A 输出 BC Schema JSON)
    2. command_engine_b.generate_script (Command Engine B 翻译为 livelink Python)
    3. command_engine_b.save_script      写入 mph/ 目录

校验失败（schema 缺必填参数）时打印 errors —— 这是"退回 Agent A"的信号,
不会生成脚本文件（由调用方决定是否回到 Agent A 重试）。

用法:
    python -X utf8 scripts/pipeline_engine_b.py \
        --text "肝肿瘤射频消融, 探针插入后加热, 想知道组织温度分布" \
        [--out-dir mph] [--save]

可选: 直接喂一个已完成 BC Schema JSON 文件:
    python -X utf8 scripts/pipeline_engine_b.py --schema path/to/final.json
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from src.agent.schema_formatter import build_bc_schema
from src.agent.state import SessionState
from src.command_engine_b import generate_script, save_script

PROJECT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DEFAULT_OUT_DIR = os.path.join(PROJECT_ROOT, "mph")


def _schema_from_text(text: str) -> dict:
    """Agent A: 方案文本 + 空 SessionState → 补全的 BC Schema。"""
    state = SessionState(text)
    schema, warnings = build_bc_schema(text, state)
    for w in warnings:
        print("[A 警告]", w)
    return schema


def _load_schema(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as fp:
        return json.load(fp)


def main() -> int:
    parser = argparse.ArgumentParser(description="A+B 闭环 pipeline")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", help="用户自然语言描述（走 Agent A）")
    group.add_argument("--schema", help="已完成 BC Schema JSON 文件路径")
    parser.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="输出目录")
    parser.add_argument("--save", action="store_true", help="生成后写入 .py 文件")
    args = parser.parse_args()

    # ── A → B ──
    schema = _schema_from_text(args.text) if args.text else _load_schema(args.schema)
    print("\n=== BC Schema (physics_interfaces=%d) ===" % len(schema.get("physics_interfaces", [])))

    script, errors, warnings = generate_script(schema, args.out_dir)

    if errors:
        print("\n=== 校验失败: 需退回 Agent A ===")
        for e in errors:
            print(" -", e)
        return 2

    print("\n=== 生成完成 ===")
    for w in warnings:
        print(" -", w)

    if args.save:
        title = (schema.get("metadata") or {}).get("title") or "model"
        out = os.path.join(args.out_dir, f"model_{_slug(title)}.py")
        save_script(script, out)
        print(f"脚本已写入: {out}")
    else:
        print(f"脚本 {len(script)} 字符 (未保存, 加 --save 写盘)")
    return 0


def _slug(title: str) -> str:
    import re
    slug = re.sub(r"[^0-9a-zA-Z_]+", "_", str(title)).strip("_").lower()
    return slug or "model"


if __name__ == "__main__":
    raise SystemExit(main())
