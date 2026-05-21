#!/usr/bin/env python3
"""Classify documents by relevance to 志愿服务 (volunteer service).

Uses a weighted keyword dictionary with jieba segmentation to score
each document, then assigns a 4-tier relevance classification.
Generates a formatted DOCX report.
"""

import argparse
import json
import logging
import math
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

import jieba
from tqdm import tqdm

from utils import load_stop_words

logger = logging.getLogger("classify_relevance")


# ── Weighted keyword dictionary ────────────────────────────────────────
# Weights reflect how strongly a term indicates volunteer-service relevance.
CORE_KEYWORDS: dict[str, float] = {
    "志愿服务": 1.0,
    "志愿者": 1.0,
    "志愿活动": 1.0,
    "志愿精神": 1.0,
    "志愿组织": 1.0,
    "志愿行动": 1.0,
    "志愿行为": 1.0,
    "志愿工作": 1.0,
    "志愿服务组织": 1.0,
    "青年志愿者": 1.0,
    "大学生志愿者": 1.0,
    "社区志愿者": 1.0,
    "党员志愿者": 1.0,
    "志愿者组织": 1.0,
    "志愿团队": 1.0,
    "志愿者服务": 1.0,
    "志愿性": 0.9,
    "志愿部门": 0.9,
}

STRONG_KEYWORDS: dict[str, float] = {
    "义工": 0.8,
    "公益": 0.8,
    "慈善": 0.8,
    "学雷锋": 0.8,
    "奉献精神": 0.8,
    "社会组织": 0.8,
    "非营利": 0.8,
    "非盈利": 0.8,
    "社工": 0.8,
    "社会工作": 0.8,
    "社会服务": 0.8,
    "NGO": 0.7,
    "NPO": 0.7,
    "无偿献血": 0.8,
    "献爱心": 0.7,
}

MODERATE_KEYWORDS: dict[str, float] = {
    "互助": 0.5,
    "助人": 0.5,
    "爱心": 0.5,
    "捐助": 0.5,
    "帮扶": 0.5,
    "公益活动": 0.5,
    "慈善事业": 0.5,
    "人道主义": 0.5,
    "无偿": 0.5,
    "社区服务": 0.5,
    "公共服务": 0.5,
    "民间组织": 0.5,
    "草根组织": 0.5,
    "公益事业": 0.5,
    "社会公益": 0.5,
    "支教": 0.5,
    "募捐": 0.5,
    "公益组织": 0.5,
    "慈善良心": 0.5,
}

WEAK_KEYWORDS: dict[str, float] = {
    "奉献": 0.3,
    "关爱": 0.3,
    "救助": 0.3,
    "善行": 0.3,
    "好人": 0.3,
    "好事": 0.3,
    "精神文明": 0.3,
    "好人好事": 0.3,
    "善举": 0.3,
    "行善": 0.3,
    "助人为乐": 0.3,
    "见义勇为": 0.3,
    "慈善家": 0.3,
    "热心": 0.2,
    "帮忙": 0.2,
    "办实事": 0.2,
    "解难": 0.2,
}


def build_keyword_dict() -> dict[str, float]:
    """Merge all keyword tiers into a single weighted dictionary."""
    merged: dict[str, float] = {}
    for d in [CORE_KEYWORDS, STRONG_KEYWORDS, MODERATE_KEYWORDS, WEAK_KEYWORDS]:
        for k, v in d.items():
            merged[k] = max(merged.get(k, 0), v)
    return merged


def score_document(
    text: str,
    keyword_dict: dict[str, float],
) -> tuple[float, dict[str, int]]:
    """Score a document's relevance to volunteer service.

    Direct string counting for multi-char phrases, with log-density
    normalization per 1000 chars.

    Returns (normalized_score, matched_keyword_counts).
    """
    if not text or len(text) < 10:
        return 0.0, {}

    doc_len = len(text)
    matched: dict[str, int] = {}
    raw_score = 0.0
    for keyword, weight in keyword_dict.items():
        count = text.count(keyword)
        if count > 0:
            matched[keyword] = count
            raw_score += weight * count

    if doc_len > 0 and raw_score > 0:
        density = raw_score * 1000.0 / doc_len
        final_score = min(1.0, math.log(1.0 + density) / math.log(51.0))
    else:
        final_score = 0.0

    return final_score, matched


def classify_documents(
    cleaned_dir: str,
    keyword_dict: dict[str, float],
    year_map: dict,
    category_map: dict,
) -> list[dict]:
    """Score and classify all cleaned TXT documents."""
    txt_paths = sorted(Path(cleaned_dir).glob("*.txt"))
    if not txt_paths:
        logger.warning("No TXT files found in %s", cleaned_dir)
        return []

    results: list[dict] = []
    all_scores: list[float] = []

    logger.info("Scoring %d documents...", len(txt_paths))
    for p in tqdm(txt_paths, desc="Classifying", unit="doc"):
        filename = p.stem
        with open(p, encoding="utf-8") as f:
            text = f.read()

        score, matched = score_document(text, keyword_dict)

        year = year_map.get(filename)
        categories = category_map.get(filename, [])

        results.append({
            "filename": filename,
            "score": round(score, 4),
            "matched_keywords": matched,
            "year": year,
            "source_categories": categories,
        })
        all_scores.append(score)

    # Determine tier thresholds from score distribution
    nonzero_scores = [s for s in all_scores if s > 0]
    if nonzero_scores:
        # Use percentiles of the nonzero score distribution
        sorted_scores = sorted(nonzero_scores)
        n = len(sorted_scores)
        # 高度相关: top 25% of nonzero scores
        high_cutoff = sorted_scores[int(n * 0.75)] if n >= 4 else sorted_scores[-1]
        # 相关: 50-75 percentile
        med_cutoff = sorted_scores[int(n * 0.50)] if n >= 4 else sorted_scores[0]
        # 部分相关: 25-50 percentile
        low_cutoff = sorted_scores[int(n * 0.25)] if n >= 4 else sorted_scores[0]
    else:
        high_cutoff = med_cutoff = low_cutoff = 0.0

    # Assign tiers
    for r in results:
        s = r["score"]
        if s == 0:
            r["tier"] = "不相关"
        elif s >= high_cutoff:
            r["tier"] = "高度相关"
        elif s >= med_cutoff:
            r["tier"] = "相关"
        elif s >= low_cutoff:
            r["tier"] = "部分相关"
        else:
            r["tier"] = "不相关"

    # Log distribution
    tier_counts = Counter(r["tier"] for r in results)
    logger.info(
        "Classification complete: 高度相关=%d, 相关=%d, 部分相关=%d, 不相关=%d",
        tier_counts.get("高度相关", 0),
        tier_counts.get("相关", 0),
        tier_counts.get("部分相关", 0),
        tier_counts.get("不相关", 0),
    )
    logger.info(
        "Score thresholds — 高度相关≥%.4f, 相关≥%.4f, 部分相关≥%.4f",
        high_cutoff, med_cutoff, low_cutoff,
    )

    return results


# ── DOCX Report Generation ─────────────────────────────────────────────

def generate_docx_report(
    results: list[dict],
    output_path: str,
    keyword_dict: dict[str, float],
) -> None:
    """Generate formatted DOCX classification report."""
    from docx import Document
    from docx.shared import Inches, Pt, Cm, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml.ns import qn, nsdecls
    from docx.oxml import parse_xml

    doc = Document()

    # ── Default style setup ──
    style = doc.styles["Normal"]
    font = style.font
    font.name = "Microsoft YaHei"
    font.size = Pt(10)
    style.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")

    # ── Title page ──
    for _ in range(6):
        doc.add_paragraph()
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = title.add_run("文献志愿服务相关性分类报告")
    run.font.size = Pt(26)
    run.font.bold = True
    run.font.name = "Microsoft YaHei"
    run.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run(f"生成日期：{datetime.now().strftime('%Y年%m月%d日')}")
    run.font.size = Pt(12)
    run.font.color.rgb = RGBColor(128, 128, 128)
    run.font.name = "Microsoft YaHei"
    run.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")

    # Summary stats on title page
    tier_counts = Counter(r["tier"] for r in results)
    total = len(results)
    doc.add_paragraph()
    summary_items = [
        f"文献总数：{total} 篇",
        f"高度相关：{tier_counts.get('高度相关', 0)} 篇 ({100*tier_counts.get('高度相关', 0)/total:.1f}%)",
        f"相关：{tier_counts.get('相关', 0)} 篇 ({100*tier_counts.get('相关', 0)/total:.1f}%)",
        f"部分相关：{tier_counts.get('部分相关', 0)} 篇 ({100*tier_counts.get('部分相关', 0)/total:.1f}%)",
        f"不相关：{tier_counts.get('不相关', 0)} 篇 ({100*tier_counts.get('不相关', 0)/total:.1f}%)",
    ]
    for item in summary_items:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(item)
        run.font.size = Pt(11)
        run.font.name = "Microsoft YaHei"
        run.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")

    doc.add_page_break()

    # ── Helper: add section heading ──
    def add_heading_styled(text: str, level: int = 1):
        h = doc.add_heading(text, level=level)
        for run in h.runs:
            run.font.name = "Microsoft YaHei"
            run.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
        return h

    # ── Helper: create styled table ──
    def create_table(headers: list[str], rows: list[list], col_widths: list[float] | None = None):
        """Create a bordered table with styled header."""
        table = doc.add_table(rows=1 + len(rows), cols=len(headers))
        table.style = "Table Grid"
        table.alignment = WD_TABLE_ALIGNMENT.CENTER

        # Header row
        header_fill = parse_xml(f'<w:shd {nsdecls("w")} w:fill="4472C4"/>')
        for i, text in enumerate(headers):
            cell = table.rows[0].cells[i]
            cell.text = ""
            p = cell.paragraphs[0]
            run = p.add_run(text)
            run.font.size = Pt(9)
            run.font.bold = True
            run.font.color.rgb = RGBColor(255, 255, 255)
            run.font.name = "Microsoft YaHei"
            run.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cell._tc.get_or_add_tcPr().append(header_fill)

        # Data rows
        for r, row_data in enumerate(rows):
            for c, value in enumerate(row_data):
                cell = table.rows[r + 1].cells[c]
                cell.text = ""
                p = cell.paragraphs[0]
                run = p.add_run(str(value))
                run.font.size = Pt(8)
                run.font.name = "Microsoft YaHei"
                run.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")
                # Alternate row shading
                if r % 2 == 1:
                    row_fill = parse_xml(f'<w:shd {nsdecls("w")} w:fill="D9E2F3"/>')
                    cell._tc.get_or_add_tcPr().append(row_fill)

        # Column widths
        if col_widths:
            for i, width in enumerate(col_widths):
                for row in table.rows:
                    row.cells[i].width = Cm(width)

        return table

    # ── Section 1: 分类方法说明 ──
    add_heading_styled("一、分类方法说明", level=1)

    methodology_text = (
        '本报告采用关键词加权密度法（Keyword Density Scoring）对文献与"志愿服务"的相关性进行自动分类。'
        "分类方法如下：\n\n"
        "1. 关键词词典构建：基于志愿服务领域专业术语，构建四级加权关键词词典，权重范围为0.2-1.0。\n"
        "   - 核心关键词（权重0.9-1.0）：志愿服务、志愿者、志愿组织等，共17个术语\n"
        "   - 强相关关键词（权重0.7-0.8）：义工、公益、慈善、社会组织等，共14个术语\n"
        "   - 中等相关关键词（权重0.5）：互助、爱心、捐助、公益活动等，共19个术语\n"
        "   - 弱相关关键词（权重0.2-0.3）：奉献、关爱、善行等，共16个术语\n\n"
        "2. 评分计算：对每篇文献进行全文关键词匹配，统计每个关键词的出现次数，"
        "以加权求和作为原始得分，再通过归一化处理得到最终相关性得分（0-1区间）。\n\n"
        "3. 分级标准：根据得分分布，将有非零得分的文献按百分位数划分为四个等级：\n"
        "   - 高度相关：得分位于非零得分的前25%\n"
        "   - 相关：得分位于非零得分的50%-75%区间\n"
        "   - 部分相关：得分位于非零得分的25%-50%区间\n"
        "   - 不相关：得分为0或位于非零得分的后25%"
    )
    p = doc.add_paragraph(methodology_text)
    p.style.font.name = "Microsoft YaHei"
    for run in p.runs:
        run.font.name = "Microsoft YaHei"
        run.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")

    doc.add_page_break()

    # ── Section 2: 分类结果总览 ──
    add_heading_styled("二、分类结果总览", level=1)

    tier_order = ["高度相关", "相关", "部分相关", "不相关"]
    summary_rows = []
    for tier in tier_order:
        count = tier_counts.get(tier, 0)
        pct = 100 * count / total
        summary_rows.append([tier, str(count), f"{pct:.1f}%"])

    create_table(
        ["相关性等级", "文献数量", "占比"],
        summary_rows,
        col_widths=[5, 4, 4],
    )

    doc.add_paragraph()

    # Year distribution by tier
    add_heading_styled("各等级年份分布（Top 10年份）", level=2)
    for tier in tier_order:
        tier_results = [r for r in results if r["tier"] == tier]
        year_counter = Counter(
            str(r["year"]) if r["year"] is not None else "Unknown"
            for r in tier_results
        )
        top_years = year_counter.most_common(10)
        year_str = "、".join(f"{y}({c}篇)" for y, c in top_years)
        p = doc.add_paragraph(f"{tier}：{year_str}")
        for run in p.runs:
            run.font.size = Pt(9)
            run.font.name = "Microsoft YaHei"
            run.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")

    doc.add_page_break()

    # ── Sections 3-6: Detailed listings per tier ──
    tier_titles = {
        "高度相关": "三、高度相关文献清单",
        "相关": "四、相关文献清单",
        "部分相关": "五、部分相关文献清单",
        "不相关": "六、不相关文献清单",
    }

    for tier in tier_order:
        add_heading_styled(tier_titles[tier], level=1)

        tier_results = [r for r in results if r["tier"] == tier]
        tier_results.sort(key=lambda r: r["score"], reverse=True)

        if not tier_results:
            doc.add_paragraph("（无）")
            continue

        # Build table rows (limit to avoid excessive DOCX size; show all if reasonable)
        max_display = 2000
        display_results = tier_results[:max_display]

        table_headers = ["序号", "文件名", "年份", "得分", "匹配关键词（前5）"]
        table_rows = []
        for i, r in enumerate(display_results, 1):
            # Top 5 matched keywords by count
            top_kw = sorted(r["matched_keywords"].items(), key=lambda x: x[1], reverse=True)[:5]
            kw_str = "、".join(f"{k}({v})" for k, v in top_kw) if top_kw else "-"
            year_str = str(r["year"]) if r["year"] is not None else "未知"
            table_rows.append([str(i), r["filename"], year_str, f"{r['score']:.4f}", kw_str])

        create_table(
            table_headers,
            table_rows,
            col_widths=[1.2, 7.5, 1.5, 1.5, 6.0],
        )

        if len(tier_results) > max_display:
            p = doc.add_paragraph(f"（仅显示前 {max_display} 条，共 {len(tier_results)} 条）")
            for run in p.runs:
                run.font.name = "Microsoft YaHei"
                run.element.rPr.rFonts.set(qn("w:eastAsia"), "Microsoft YaHei")

        # Add page break between tiers (except last)
        if tier != tier_order[-1]:
            doc.add_page_break()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc.save(output_path)
    logger.info("DOCX report saved to %s", output_path)


# ── Main ────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Classify documents by relevance to 志愿服务 and generate DOCX report"
    )
    parser.add_argument("--cleaned-dir", default="output/cleaned",
                        help="Directory with cleaned TXT files")
    parser.add_argument("--data-dir", default="data",
                        help="Directory with stop words file")
    parser.add_argument("--year-map", default="output/metadata/year_map.json",
                        help="Path to year_map.json")
    parser.add_argument("--category-map", default="output/metadata/category_map.json",
                        help="Path to category_map.json")
    parser.add_argument("--output-json", default="output/metadata/relevance_classification.json",
                        help="Output JSON path for classification results")
    parser.add_argument("--output-docx", default="output/metadata/志愿服务相关性分类报告.docx",
                        help="Output DOCX report path")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    # Load metadata
    year_map: dict = {}
    if os.path.exists(args.year_map):
        with open(args.year_map, encoding="utf-8") as f:
            year_map = json.load(f)
        logger.info("Loaded %d entries from year_map.json", len(year_map))

    category_map: dict = {}
    if os.path.exists(args.category_map):
        with open(args.category_map, encoding="utf-8") as f:
            category_map = json.load(f)
        logger.info("Loaded %d entries from category_map.json", len(category_map))

    # Build keyword dictionary
    keyword_dict = build_keyword_dict()
    logger.info("Keyword dictionary: %d terms across 4 weight tiers", len(keyword_dict))

    # Classify all documents
    results = classify_documents(
        args.cleaned_dir,
        keyword_dict,
        year_map,
        category_map,
    )

    # Save JSON results
    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logger.info("Classification results saved to %s", args.output_json)

    # Generate DOCX report
    generate_docx_report(results, args.output_docx, keyword_dict)

    # Print summary
    tier_counts = Counter(r["tier"] for r in results)
    print("\n=== 分类完成 ===")
    total = len(results)
    for tier in ["高度相关", "相关", "部分相关", "不相关"]:
        count = tier_counts.get(tier, 0)
        print(f"  {tier}: {count} 篇 ({100*count/total:.1f}%)")

    # Print some examples from each tier
    print("\n=== 各类别示例 ===")
    for tier in ["高度相关", "相关", "部分相关", "不相关"]:
        examples = [r for r in results if r["tier"] == tier][:3]
        print(f"\n{tier}:")
        for ex in examples:
            top_kw = sorted(ex["matched_keywords"].items(), key=lambda x: x[1], reverse=True)[:3]
            kw_str = ", ".join(f"{k}({v})" for k, v in top_kw) if top_kw else "无匹配"
            print(f"  [{ex['score']:.4f}] {ex['filename']}")
            print(f"    关键词: {kw_str}")


if __name__ == "__main__":
    main()
