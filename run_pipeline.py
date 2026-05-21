#!/usr/bin/env python3
"""PDF Processing Pipeline — Master Orchestrator.

Runs all stages end-to-end:
  Stage 0: Collect & deduplicate PDFs
  Stage 1: PDF → TXT extraction
  Stage 2: Year extraction (from raw TXT)
  Stage 3: Text cleaning
  Stage 4: Year-based folder classification
  Stage 5: TF-IDF keyword extraction
  Stage 6: Catalog + statistics generation

Usage:
  python run_pipeline.py --input-dir 原始数据 --output-dir output --data-dir data
  python run_pipeline.py --input-dir 原始数据/志工 --output-dir test_output  # quick test
"""

import argparse
import json
import logging
import os
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

# ── Import project modules ──────────────────────────────────────────────
from pdf2txt import extract_text_from_pdf
from clean_txt import clean_text, _load_journal_names
from build_keywords import extract_keywords, save_results
from utils import collect_pdfs, extract_year

logger = logging.getLogger("pipeline")


# ═══════════════════════════════════════════════════════════════════════════
# Stage helper functions (module-level for picklability on Windows)
# ═══════════════════════════════════════════════════════════════════════════


def _pdf_worker(args: tuple[str, str]) -> tuple[str, str | None]:
    """Extract text from a single PDF, write to output dir."""
    pdf_path, output_dir = args
    try:
        text = extract_text_from_pdf(pdf_path)
        out_name = Path(pdf_path).stem + ".txt"
        out_path = os.path.join(output_dir, out_name)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
        return (pdf_path, None)
    except Exception as exc:
        return (pdf_path, str(exc))


def _clean_worker(args: tuple[str, str, list[str]]) -> tuple[str, str | None, int, int]:
    """Clean a single TXT file, write to output dir."""
    input_path, output_dir, journal_names = args
    try:
        with open(input_path, encoding="utf-8") as f:
            raw = f.read()
        chars_in = len(raw)
        cleaned = clean_text(raw, journal_names)
        chars_out = len(cleaned)
        out_name = Path(input_path).stem + ".txt"
        out_path = os.path.join(output_dir, out_name)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(cleaned)
        return (input_path, None, chars_in, chars_out)
    except Exception as exc:
        return (input_path, str(exc), 0, 0)


# ═══════════════════════════════════════════════════════════════════════════
# Pipeline stages
# ═══════════════════════════════════════════════════════════════════════════


def stage_1_extract_pdfs(pdf_list: list[dict], output_dir: str, workers: int) -> dict:
    """Stage 1: Convert all unique PDFs to TXT files."""
    raw_dir = os.path.join(output_dir, "raw")
    os.makedirs(raw_dir, exist_ok=True)

    tasks = [(pdf["path"], raw_dir) for pdf in pdf_list]
    success = 0
    failed = 0
    failed_files: list[tuple[str, str]] = []

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_pdf_worker, t): t[0] for t in tasks}
        with tqdm(total=len(futures), desc="Stage 1: PDF→TXT", unit="pdf") as pbar:
            for future in as_completed(futures):
                path, error = future.result()
                if error is None:
                    success += 1
                else:
                    failed += 1
                    failed_files.append((path, error))
                pbar.set_postfix(ok=success, fail=failed)
                pbar.update(1)

    if failed_files:
        log_path = os.path.join(raw_dir, "failed.log")
        with open(log_path, "w", encoding="utf-8") as f:
            for path, err in failed_files:
                f.write(f"{path}\t{err}\n")

    print(f"  PDF→TXT: {success} ok, {failed} failed")
    return {"success": success, "failed": failed}


def stage_2_extract_years(output_dir: str) -> dict[str, int | None]:
    """Stage 2: Extract publication year from each raw TXT."""
    raw_dir = os.path.join(output_dir, "raw")
    meta_dir = os.path.join(output_dir, "metadata")
    os.makedirs(meta_dir, exist_ok=True)

    txt_paths = sorted(Path(raw_dir).glob("*.txt"))
    year_map: dict[str, int | None] = {}
    unknown = 0

    for p in tqdm(txt_paths, desc="Stage 2: Year extraction", unit="txt"):
        with open(p, encoding="utf-8") as f:
            text = f.read()
        year = extract_year(text, p.stem)
        year_map[p.stem] = year
        if year is None:
            unknown += 1

    # Save year map
    year_map_path = os.path.join(meta_dir, "year_map.json")
    with open(year_map_path, "w", encoding="utf-8") as f:
        json.dump(year_map, f, ensure_ascii=False, indent=2)

    print(f"  Years extracted: {len(year_map)} docs, {unknown} unknown")
    return year_map


def stage_3_clean_texts(output_dir: str, data_dir: str, workers: int) -> dict:
    """Stage 3: Clean all raw TXT files."""
    raw_dir = os.path.join(output_dir, "raw")
    cleaned_dir = os.path.join(output_dir, "cleaned")
    os.makedirs(cleaned_dir, exist_ok=True)

    journal_names = _load_journal_names(data_dir)
    txt_paths = sorted(Path(raw_dir).glob("*.txt"))

    if not txt_paths:
        logger.warning("No TXT files found for cleaning")
        return {"success": 0, "failed": 0}

    tasks = [(str(p), cleaned_dir, journal_names) for p in txt_paths]

    success = 0
    failed = 0
    total_in = 0
    total_out = 0
    failed_files: list[tuple[str, str]] = []

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_clean_worker, t): t[0] for t in tasks}
        with tqdm(total=len(futures), desc="Stage 3: Cleaning", unit="txt") as pbar:
            for future in as_completed(futures):
                path, error, c_in, c_out = future.result()
                if error is None:
                    success += 1
                    total_in += c_in
                    total_out += c_out
                else:
                    failed += 1
                    failed_files.append((path, error))
                pbar.set_postfix(ok=success, fail=failed)
                pbar.update(1)

    if failed_files:
        log_path = os.path.join(cleaned_dir, "failed.log")
        with open(log_path, "w", encoding="utf-8") as f:
            for path, err in failed_files:
                f.write(f"{path}\t{err}\n")

    reduction = (1 - total_out / total_in) * 100 if total_in > 0 else 0
    print(f"  Cleaning: {success} ok, {failed} failed")
    print(f"  Size: {total_in:,} → {total_out:,} chars ({reduction:.1f}% reduction)")
    return {"success": success, "failed": failed}


def stage_4_classify_by_year(
    output_dir: str, year_map: dict[str, int | None]
) -> dict:
    """Stage 4: Copy cleaned TXT files into year-named subdirectories."""
    cleaned_dir = os.path.join(output_dir, "cleaned")
    by_year_dir = os.path.join(output_dir, "by_year")
    os.makedirs(by_year_dir, exist_ok=True)

    counts: dict[str, int] = {}
    files_copied = 0

    txt_paths = sorted(Path(cleaned_dir).glob("*.txt"))
    for p in tqdm(txt_paths, desc="Stage 4: Classifying", unit="txt"):
        year = year_map.get(p.stem)
        year_str = str(year) if year is not None else "unknown"
        year_folder = os.path.join(by_year_dir, year_str)
        os.makedirs(year_folder, exist_ok=True)

        dest = os.path.join(year_folder, p.name)
        shutil.copy2(str(p), dest)
        counts[year_str] = counts.get(year_str, 0) + 1
        files_copied += 1

    # Print distribution
    print(f"  Classified {files_copied} files into {len(counts)} year folders:")
    for yr in sorted(counts.keys(), key=lambda y: (y == "unknown", y)):
        print(f"    {yr}: {counts[yr]} docs")

    return counts


def stage_5_build_keywords(output_dir: str, data_dir: str) -> None:
    """Stage 5: Extract TF-IDF keywords from cleaned text."""
    cleaned_dir = os.path.join(output_dir, "cleaned")
    meta_dir = os.path.join(output_dir, "metadata")
    os.makedirs(meta_dir, exist_ok=True)

    keyword_pool, per_doc_keywords = extract_keywords(
        input_dir=cleaned_dir,
        data_dir=data_dir,
    )

    save_results(keyword_pool, per_doc_keywords, meta_dir)

    print(f"  Keyword pool: {keyword_pool['pool_size']} terms")
    print("  Top 20 keywords:")
    for item in keyword_pool["pool"][:20]:
        print(f"    {item['term']}: {item['doc_frequency']} docs")


def stage_6_generate_catalog(
    output_dir: str,
    year_map: dict[str, int | None],
    category_map: dict[str, list[str]],
    keywords_data: list[dict],
) -> None:
    """Stage 6: Generate Excel catalog with statistics sheet."""
    import openpyxl
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    raw_dir = os.path.join(output_dir, "raw")
    meta_dir = os.path.join(output_dir, "metadata")
    os.makedirs(meta_dir, exist_ok=True)

    # ── Build keyword lookup ──
    kw_map: dict[str, dict] = {}
    for item in keywords_data:
        kw_map[item["filename"]] = item

    # ── Extract years (re-read raw TXT for generate_catalog compatibility) ──
    raw_paths = sorted(Path(raw_dir).glob("*.txt"))
    rows: list[dict] = []

    print(f"  Building catalog from {len(raw_paths)} documents...")
    for p in tqdm(raw_paths, desc="Stage 6: Catalog", unit="doc"):
        with open(p, encoding="utf-8") as f:
            raw_text = f.read()
        filename = p.stem
        year = year_map.get(filename)
        unknown_count = 0

        kw = kw_map.get(filename, {})
        keywords = kw.get("keywords", [])
        while len(keywords) < 5:
            keywords.append("")

        rows.append(
            {
                "filename": filename + ".txt",
                "title": filename,
                "year": year if year is not None else "Unknown",
                "keyword_1": keywords[0],
                "keyword_2": keywords[1],
                "keyword_3": keywords[2],
                "keyword_4": keywords[3],
                "keyword_5": keywords[4],
            }
        )

    # ── Create workbook ──────────────────────────────────────────────────
    wb = openpyxl.Workbook()

    # ── Sheet 1: 文献目录 ────────────────────────────────────────────────
    ws1 = wb.active
    ws1.title = "文献目录"

    header_font = Font(name="Microsoft YaHei", bold=True, size=11)
    header_fill = PatternFill(start_color="D9E2F3", end_color="D9E2F3", fill_type="solid")
    header_alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    cell_alignment = Alignment(vertical="top", wrap_text=False)
    cell_font = Font(name="Microsoft YaHei", size=10)

    headers = ["文件名", "文献标题", "出版年份", "主题词1", "主题词2", "主题词3", "主题词4", "主题词5"]

    for col_idx, header in enumerate(headers, 1):
        cell = ws1.cell(row=1, column=col_idx, value=header)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_alignment

    header_to_key = {
        "文件名": "filename", "文献标题": "title", "出版年份": "year",
        "主题词1": "keyword_1", "主题词2": "keyword_2", "主题词3": "keyword_3",
        "主题词4": "keyword_4", "主题词5": "keyword_5",
    }

    for row_idx, row_data in enumerate(rows, 2):
        for col_idx, header in enumerate(headers, 1):
            key = header_to_key.get(header, "")
            cell = ws1.cell(row=row_idx, column=col_idx, value=row_data.get(key, ""))
            cell.font = cell_font
            cell.alignment = cell_alignment

    col_widths = {1: 55, 2: 55, 3: 10, 4: 18, 5: 18, 6: 18, 7: 18, 8: 18}
    for col, width in col_widths.items():
        ws1.column_dimensions[get_column_letter(col)].width = width
    ws1.freeze_panes = "A2"
    ws1.auto_filter.ref = f"A1:H{len(rows) + 1}"

    # ── Sheet 2: 统计概览 ────────────────────────────────────────────────
    ws2 = wb.create_sheet("统计概览")

    # Styles
    title_font = Font(name="Microsoft YaHei", bold=True, size=14)
    section_font = Font(name="Microsoft YaHei", bold=True, size=12)
    bold_font = Font(name="Microsoft YaHei", bold=True, size=10)
    normal_font = Font(name="Microsoft YaHei", size=10)
    thin_border = Border(
        left=Side(style="thin"),
        right=Side(style="thin"),
        top=Side(style="thin"),
        bottom=Side(style="thin"),
    )

    # Title
    ws2.merge_cells("A1:D1")
    cell = ws2.cell(row=1, column=1, value="志愿者研究文献 — 处理统计概览")
    cell.font = title_font
    cell.alignment = Alignment(horizontal="center")

    # Summary stats
    total_docs = len(rows)
    years_found = sum(1 for r in rows if str(r["year"]).isdigit())
    years_unknown = total_docs - years_found
    total_categories = len(set(c for cats in category_map.values() for c in cats))

    row = 3
    for label, value in [
        ("文档总数（去重后）", total_docs),
        ("文档总数（含跨类重复）", sum(len(v) for v in category_map.values())),
        ("来源类别数", len(set(d for cats in category_map.values() for d in cats))),
        ("年份已识别", years_found),
        ("年份未识别", years_unknown),
    ]:
        ws2.cell(row=row, column=1, value=label).font = bold_font
        ws2.cell(row=row, column=2, value=value).font = normal_font
        row += 1

    # ── By-year distribution ──
    row += 1
    ws2.cell(row=row, column=1, value="按年份分布").font = section_font
    row += 1
    for col_idx, hdr in enumerate(["年份", "文档数", "占比"], 1):
        cell = ws2.cell(row=row, column=col_idx, value=hdr)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_alignment
        cell.border = thin_border
    row += 1

    year_counts: dict[str, int] = {}
    for r in rows:
        y = str(r["year"])
        year_counts[y] = year_counts.get(y, 0) + 1

    for yr in sorted(year_counts.keys(), key=lambda y: (y == "Unknown", y)):
        cnt = year_counts[yr]
        pct = f"{cnt / total_docs * 100:.1f}%"
        ws2.cell(row=row, column=1, value=yr).font = normal_font
        ws2.cell(row=row, column=2, value=cnt).font = normal_font
        ws2.cell(row=row, column=3, value=pct).font = normal_font
        for c in range(1, 4):
            ws2.cell(row=row, column=c).border = thin_border
        row += 1

    # Total row
    ws2.cell(row=row, column=1, value="合计").font = bold_font
    ws2.cell(row=row, column=2, value=total_docs).font = bold_font
    ws2.cell(row=row, column=3, value="100.0%").font = bold_font
    for c in range(1, 4):
        ws2.cell(row=row, column=c).border = thin_border

    # ── By-category distribution ──
    row += 2
    ws2.cell(row=row, column=1, value="按来源类别分布").font = section_font
    row += 1
    for col_idx, hdr in enumerate(["类别", "文档数（含跨类）", "占比"], 1):
        cell = ws2.cell(row=row, column=col_idx, value=hdr)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_alignment
        cell.border = thin_border
    row += 1

    cat_counts: dict[str, int] = {}
    for cats in category_map.values():
        for c in cats:
            cat_counts[c] = cat_counts.get(c, 0) + 1
    total_appearances = sum(cat_counts.values())

    for cat in sorted(cat_counts.keys()):
        cnt = cat_counts[cat]
        pct = f"{cnt / total_appearances * 100:.1f}%"
        ws2.cell(row=row, column=1, value=cat).font = normal_font
        ws2.cell(row=row, column=2, value=cnt).font = normal_font
        ws2.cell(row=row, column=3, value=pct).font = normal_font
        for c in range(1, 4):
            ws2.cell(row=row, column=c).border = thin_border
        row += 1

    ws2.cell(row=row, column=1, value="合计").font = bold_font
    ws2.cell(row=row, column=2, value=total_appearances).font = bold_font
    ws2.cell(row=row, column=3, value="100.0%").font = bold_font
    for c in range(1, 4):
        ws2.cell(row=row, column=c).border = thin_border

    # ── Year x Category cross-tabulation ──
    row += 2
    ws2.cell(row=row, column=1, value="年份 × 类别交叉分布").font = section_font
    row += 1

    categories_sorted = sorted(cat_counts.keys())
    # Header row
    ws2.cell(row=row, column=1, value="年份").font = header_font
    ws2.cell(row=row, column=1).fill = header_fill
    ws2.cell(row=row, column=1).border = thin_border
    for j, cat in enumerate(categories_sorted, 2):
        cell = ws2.cell(row=row, column=j, value=cat)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_alignment
        cell.border = thin_border
    ws2.cell(row=row, column=len(categories_sorted) + 2, value="合计").font = header_font
    ws2.cell(row=row, column=len(categories_sorted) + 2).fill = header_fill
    ws2.cell(row=row, column=len(categories_sorted) + 2).border = thin_border
    row += 1

    # Build filename → year lookup for rows
    fn_year: dict[str, str] = {}
    for r in rows:
        fn_year[r["filename"]] = str(r["year"])

    # Count year x category
    from collections import defaultdict
    year_cat: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for stem, cats in category_map.items():
        y = fn_year.get(stem + ".txt", "Unknown")
        for cat in cats:
            year_cat[y][cat] += 1

    for yr in sorted(year_cat.keys(), key=lambda y: (y == "Unknown", y)):
        ws2.cell(row=row, column=1, value=yr).font = normal_font
        ws2.cell(row=row, column=1).border = thin_border
        row_total = 0
        for j, cat in enumerate(categories_sorted, 2):
            val = year_cat[yr].get(cat, 0)
            ws2.cell(row=row, column=j, value=val if val else "").font = normal_font
            ws2.cell(row=row, column=j).border = thin_border
            row_total += val
        ws2.cell(row=row, column=len(categories_sorted) + 2, value=row_total).font = bold_font
        ws2.cell(row=row, column=len(categories_sorted) + 2).border = thin_border
        row += 1

    # Column widths for sheet 2
    ws2.column_dimensions["A"].width = 22
    for j in range(2, len(categories_sorted) + 3):
        ws2.column_dimensions[get_column_letter(j)].width = 14

    # ── Save ──
    catalog_path = os.path.join(meta_dir, "catalog.xlsx")
    wb.save(catalog_path)
    print(f"  Catalog + statistics saved to {catalog_path} ({len(rows)} rows)")


# ═══════════════════════════════════════════════════════════════════════════
# Main entry point
# ═══════════════════════════════════════════════════════════════════════════


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-end PDF processing pipeline for Chinese academic literature",
    )
    parser.add_argument(
        "--input-dir", default="原始数据",
        help="Directory containing PDF source subdirectories (default: 原始数据)",
    )
    parser.add_argument(
        "--output-dir", default="output",
        help="Output root directory (default: output)",
    )
    parser.add_argument(
        "--data-dir", default="data",
        help="Directory with support files like 停用词表.txt (default: data)",
    )
    parser.add_argument(
        "-w", "--workers", type=int, default=os.cpu_count() or 4,
        help="Number of parallel workers (default: CPU count)",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true",
        help="Verbose logging",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    print("=" * 70)
    print("PDF Processing Pipeline")
    print(f"  Input:  {args.input_dir}")
    print(f"  Output: {args.output_dir}")
    print(f"  Data:   {args.data_dir}")
    print(f"  Workers: {args.workers}")
    print("=" * 70)

    pipeline_start = time.time()

    # ── Stage 0: Collect & deduplicate PDFs ──
    print("\n── Stage 0: Collecting PDFs ──")
    pdf_list, category_map = collect_pdfs(args.input_dir)
    if not pdf_list:
        print("No PDF files found. Exiting.")
        sys.exit(1)
    print(f"  {len(pdf_list)} unique PDFs across {len(set(d for cats in category_map.values() for d in cats))} categories")

    # Save category map
    meta_dir = os.path.join(args.output_dir, "metadata")
    os.makedirs(meta_dir, exist_ok=True)
    with open(os.path.join(meta_dir, "category_map.json"), "w", encoding="utf-8") as f:
        json.dump(category_map, f, ensure_ascii=False, indent=2)

    # ── Stage 1: PDF → TXT ──
    print("\n── Stage 1: PDF → TXT extraction ──")
    s1_start = time.time()
    stage_1_extract_pdfs(pdf_list, args.output_dir, args.workers)
    print(f"  Elapsed: {time.time() - s1_start:.1f}s")

    # ── Stage 2: Extract years ──
    print("\n── Stage 2: Year extraction ──")
    s2_start = time.time()
    year_map = stage_2_extract_years(args.output_dir)
    print(f"  Elapsed: {time.time() - s2_start:.1f}s")

    # ── Stage 3: Clean ──
    print("\n── Stage 3: Text cleaning ──")
    s3_start = time.time()
    stage_3_clean_texts(args.output_dir, args.data_dir, args.workers)
    print(f"  Elapsed: {time.time() - s3_start:.1f}s")

    # ── Stage 4: Classify by year ──
    print("\n── Stage 4: Year classification ──")
    s4_start = time.time()
    stage_4_classify_by_year(args.output_dir, year_map)
    print(f"  Elapsed: {time.time() - s4_start:.1f}s")

    # ── Stage 5: TF-IDF keywords ──
    print("\n── Stage 5: Keyword extraction ──")
    s5_start = time.time()
    stage_5_build_keywords(args.output_dir, args.data_dir)
    print(f"  Elapsed: {time.time() - s5_start:.1f}s")

    # ── Stage 6: Catalog + statistics ──
    print("\n── Stage 6: Catalog + statistics ──")
    s6_start = time.time()

    # Load keywords for catalog
    kw_path = os.path.join(meta_dir, "keywords_per_doc.json")
    with open(kw_path, encoding="utf-8") as f:
        keywords_data = json.load(f)

    stage_6_generate_catalog(args.output_dir, year_map, category_map, keywords_data)
    print(f"  Elapsed: {time.time() - s6_start:.1f}s")

    # ── Done ──
    total_elapsed = time.time() - pipeline_start
    print("\n" + "=" * 70)
    print(f"Pipeline complete in {total_elapsed:.1f}s ({total_elapsed / 60:.1f}m)")
    print(f"Output: {os.path.abspath(args.output_dir)}/")
    print("=" * 70)


if __name__ == "__main__":
    main()
