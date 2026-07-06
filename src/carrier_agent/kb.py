"""
知识库管理工具 — Knowledge Base CLI
==================================
列出、查看、搜索已入库的结构化案例。
"""

import json
import os
import sys
from pathlib import Path


KB_DIR = Path(__file__).resolve().parent.parent.parent / "knowledge_base" / "structured"


def list_cases():
    """列出所有结构化案例。"""
    files = sorted(KB_DIR.glob("*.json"))
    if not files:
        print("知识库为空")
        return []

    print(f"知识库共 {len(files)} 个案例:\n")
    for f in files:
        with open(f, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        tags = data["scene_tags"]
        n_judgments = len(data["expert_judgments"])
        print(f"  [{data['case_id']}]")
        print(f"    来源: {data['source'].get('application_library_path', 'N/A')}")
        print(f"    物理域: {tags['physics_domain']}/{tags['sub_domain']}")
        print(f"    耦合: {tags.get('coupling', 'N/A')}")
        print(f"    几何: {tags['geometry_type']} ({tags['dimension']})")
        print(f"    专家判断数: {n_judgments}")
        print(f"    应用场景: {data['cross_references']['applicable_to_scenarios'][:3]}")
        print()
    return files


def show_case(case_id: str):
    """显示单个案例的完整内容。"""
    for f in KB_DIR.glob("*.json"):
        with open(f, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        if data["case_id"] == case_id:
            print(json.dumps(data, ensure_ascii=False, indent=2))
            return
    print(f"未找到案例: {case_id}")


def search_keyword(keyword: str):
    """按关键词搜索案例内容。"""
    print(f"搜索关键词: '{keyword}'\n")
    for f in sorted(KB_DIR.glob("*.json")):
        with open(f, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        text = json.dumps(data, ensure_ascii=False)
        if keyword.lower() in text.lower():
            print(f"  [{data['case_id']}] 匹配")
            # 高亮匹配的 judgments
            for j in data["expert_judgments"]:
                if keyword.lower() in json.dumps(j, ensure_ascii=False).lower():
                    print(f"    -> {j['factor']}: {j['judgment'][:100]}...")
            print()


def stats():
    """知识库统计。"""
    files = list(KB_DIR.glob("*.json"))
    if not files:
        print("知识库为空")
        return

    total_judgments = 0
    all_tags = {}
    all_domains = set()

    for f in files:
        with open(f, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        total_judgments += len(data["expert_judgments"])
        tags = data["scene_tags"]
        all_domains.add(f"{tags['physics_domain']}/{tags['sub_domain']}")

    print(f"知识库统计:")
    print(f"  案例总数: {len(files)}")
    print(f"  专家判断总数: {total_judgments}")
    print(f"  覆盖物理域: {len(all_domains)}")
    for d in sorted(all_domains):
        print(f"    - {d}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        list_cases()
    elif sys.argv[1] == "list":
        list_cases()
    elif sys.argv[1] == "show" and len(sys.argv) > 2:
        show_case(sys.argv[2])
    elif sys.argv[1] == "search" and len(sys.argv) > 2:
        search_keyword(sys.argv[2])
    elif sys.argv[1] == "stats":
        stats()
    else:
        print("用法: python kb.py [list|show <case_id>|search <keyword>|stats]")
