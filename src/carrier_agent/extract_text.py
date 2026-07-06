"""
搬运工 Agent — Step 1: PDF 文本提取
===============================
使用 PyMuPDF 从 COMSOL 案例 PDF 中提取纯文本，
保存到 knowledge_base/raw_text/ 目录。
"""

import fitz  # PyMuPDF
import json
import os
import re
from pathlib import Path


def extract_text_from_pdf(pdf_path: str | Path) -> str:
    """提取 PDF 全部文本内容。"""
    doc = fitz.open(pdf_path)
    text_pages = []
    for page_num, page in enumerate(doc, 1):
        page_text = page.get_text()
        if page_text.strip():
            text_pages.append(f"--- Page {page_num} ---\n{page_text}")
    doc.close()
    return "\n\n".join(text_pages)


def clean_text(text: str) -> str:
    """基础清洗：合并断行、去除多余空白、移除页眉页脚噪声。"""
    # 合并断行（连字符连接的行）
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    # 删除孤立页眉/页脚行（页码、章节标题等）
    lines = text.split("\n")
    cleaned = []
    for line in lines:
        stripped = line.strip()
        # 跳过纯页码行
        if re.match(r"^\d+$", stripped):
            continue
        # 跳过 COMSOL 版权页眉
        if "COMSOL Multiphysics" in stripped and len(stripped) < 60:
            continue
        # 跳过目录行（含点号页码）
        if re.match(r"^[A-Z][a-z].*\.\.+\.*\d+$", stripped):
            continue
        cleaned.append(line)
    text = "\n".join(cleaned)
    # 合并多个空行为一个
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_and_save(pdf_path: str | Path, output_dir: str | Path) -> dict:
    """提取 PDF 文本并保存。返回元信息。"""
    pdf_path = Path(pdf_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    case_name = pdf_path.parent.name
    output_file = output_dir / f"{case_name}.txt"

    # 提取
    raw_text = extract_text_from_pdf(pdf_path)
    cleaned = clean_text(raw_text)

    # 写入
    output_file.write_text(cleaned, encoding="utf-8")

    info = {
        "case": case_name,
        "source_pdf": str(pdf_path),
        "output_txt": str(output_file),
        "total_chars": len(raw_text),
        "clean_chars": len(cleaned),
        "pages_processed": len(raw_text.split("--- Page ")) - 1,
    }
    return info


def batch_extract(pdf_base_dir: str | Path, output_base_dir: str | Path) -> list[dict]:
    """批量提取目录下所有子目录中的 PDF。"""
    pdf_base_dir = Path(pdf_base_dir)
    output_base_dir = Path(output_base_dir)
    results = []

    for case_dir in sorted(pdf_base_dir.iterdir()):
        if not case_dir.is_dir():
            continue
        pdf_files = list(case_dir.glob("*.pdf"))
        if not pdf_files:
            continue
        # 取第一个 PDF
        pdf_path = pdf_files[0]
        info = extract_and_save(pdf_path, output_base_dir)
        results.append(info)
        print(f"  [{info['case']}] {info['clean_chars']} chars from {info['pages_processed']} pages -> {info['output_txt']}")

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="COMSOL PDF 文本提取")
    parser.add_argument("--pdf-dir", default="docs/heat_transfer",
                        help="PDF 文件所在根目录（含子目录）")
    parser.add_argument("--output-dir", default="knowledge_base/raw_text",
                        help="输出目录")
    parser.add_argument("--single", default=None,
                        help="提取单个案例（子目录名）")

    args = parser.parse_args()

    PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
    pdf_dir = PROJECT_ROOT / args.pdf_dir
    out_dir = PROJECT_ROOT / args.output_dir

    print(f"文本提取开始:")
    print(f"  PDF 目录: {pdf_dir}")
    print(f"  输出目录: {out_dir}")
    print()

    if args.single:
        pdf_path = pdf_dir / args.single
        if pdf_path.is_dir():
            pdf_files = list(pdf_path.glob("*.pdf"))
            if pdf_files:
                info = extract_and_save(pdf_files[0], out_dir)
                print(f"  [{info['case']}] {info['clean_chars']} chars from {info['pages_processed']} pages")
            else:
                print(f"  未找到 PDF: {pdf_path}")
        else:
            print(f"  目录不存在: {pdf_path}")
    else:
        results = batch_extract(pdf_dir, out_dir)
        print(f"\n完成: 共提取 {len(results)} 个案例")
