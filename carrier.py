"""
搬运工 Agent — 知识工程 Pipeline (Carrier Agent)
=============================================
从 COMSOL PDF 到结构化知识库的完整流程。

Pipeline:
  Step 1 — extract    PDF → 纯文本 (raw_text/)
  Step 2 — deep_read  纯文本 → 深度阅读补充 (deep_reading/)
  Step 3 — structure  补充文本 → 结构化 JSON (structured/)
  Step 4 — backfill   存量 JSON → 增量补充新字段

用法:
    python carrier.py extract                            # Step 1
    python carrier.py deep_read <case>                   # Step 2 (单案例)
    python carrier.py backfill <case>                    # Step 4 (回补新字段)
    python carrier.py list                               # 查看已入库案例
    python carrier.py search <keyword>                   # 按关键词搜索
    python carrier.py stats                              # 知识库统计
"""
import sys
from pathlib import Path

# 将项目根加入 path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return

    cmd = sys.argv[1]

    if cmd == "extract":
        from src.carrier_agent.extract_text import batch_extract
        pdf_dir = PROJECT_ROOT / "docs" / "heat_transfer"
        out_dir = PROJECT_ROOT / "knowledge_base" / "raw_text"
        results = batch_extract(pdf_dir, out_dir)
        print(f"\n完成: 共提取 {len(results)} 个案例")

    elif cmd == "deep_read":
        from src.carrier_agent.deep_read import select_key_sections, save_augmentation
        if len(sys.argv) < 3:
            print("用法: python carrier.py deep_read <case_name>")
            return
        case_name = sys.argv[2]
        txt_path = PROJECT_ROOT / "knowledge_base" / "raw_text" / f"{case_name}.txt"
        if not txt_path.exists():
            print(f"未找到原文: {txt_path}")
            return
        raw_text = txt_path.read_text(encoding="utf-8")
        sections = select_key_sections(raw_text)
        print(f"\n=== Step 2: 深度阅读 — {case_name} ===")
        print(f"原文段落后部分 (核心物理部分):")
        print("-" * 60)
        print(sections[:2000])
        print("-" * 60)
        print(f"\n完整原文 {len(raw_text)} chars → 核心段落 {len(sections)} chars")
        print(f"\n请使用 AI 完成深度阅读（运行 backfill 时自动调用）")
        out_dir = PROJECT_ROOT / "knowledge_base" / "deep_reading"
        save_augmentation(case_name, f"# 深度阅读补充：{case_name}\n\n{sections}", out_dir)

    elif cmd == "backfill":
        from src.carrier_agent.deep_read import select_key_sections
        from src.carrier_agent.kb import list_cases
        if len(sys.argv) < 3:
            print("用法: python carrier.py backfill <case_name|all>")
            return
        target = sys.argv[2]
        cases_dir = PROJECT_ROOT / "knowledge_base" / "structured"
        if target == "all":
            json_files = sorted(cases_dir.glob("*.json"))
        else:
            json_files = [cases_dir / f"{target}.json"]
            if not json_files[0].exists():
                json_files = [cases_dir / f"{target.replace('.json', '')}.json"]

        if not json_files:
            print(f"未找到案例: {target}")
            return

        print(f"\n=== Step 4: 回补新字段 ===")
        for jf in json_files:
            if not jf.exists():
                continue
            print(f"\n准备回补: {jf.name}")
            case_name = jf.stem
            txt_path = PROJECT_ROOT / "knowledge_base" / "raw_text" / f"{case_name}.txt"
            if txt_path.exists():
                sections = select_key_sections(txt_path.read_text(encoding="utf-8"))
                print(f"  相关段落: {len(sections)} chars")
            else:
                print(f"  未找到原文，跳过")
                continue
        print(f"\n共 {len(json_files)} 个案例待回补")

    elif cmd == "list":
        from src.carrier_agent.kb import list_cases
        list_cases()

    elif cmd == "search" and len(sys.argv) > 2:
        from src.carrier_agent.kb import search_keyword
        search_keyword(sys.argv[2])

    elif cmd == "stats":
        from src.carrier_agent.kb import stats
        stats()

    else:
        print(f"未知命令: {cmd}")
        print(__doc__)


if __name__ == "__main__":
    main()
