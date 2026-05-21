#!/usr/bin/env python3
"""TXT cleaning pipeline for Chinese academic literature.

7-stage pipeline to remove PDF extraction artifacts and produce clean,
flowing paragraphs ready for tokenization and vectorization.
"""

import argparse
import logging
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

logger = logging.getLogger("clean_txt")

# ── Precompiled patterns ──────────────────────────────────────────────
RE_DOI = re.compile(r"^\s*DOI\s*:\s*10\.", re.IGNORECASE)
RE_YEAR_ISSUE = re.compile(r"^\s*\d{4}\.\d{1,2}\s*$")
RE_TOTAL_ISSUE = re.compile(r"^\s*总第\d+期\s*$")
RE_VOL = re.compile(r"^\s*vol\.\d+\s*$", re.IGNORECASE)
RE_CLASSIFICATION = re.compile(r"^\s*(中图分类号|文献标志码|文章编号|收稿日期|基金项目|作者简介)")
RE_PAGE_MARKER = re.compile(r"^\s*(page|POPULATION|JOURNAL)\s*$")
RE_PAGE_NUMBER_LINE = re.compile(r"^\s*[\··]?\d+[\··]?\s*$")
RE_ISOLATED_DIGITS = re.compile(r"^\s*\d{1,4}\s*$")
RE_SENTENCE_END = re.compile(r"[。！？）】]$")
RE_SECTION_HEADER = re.compile(r"^\s*[一二三四五六七八九十]+\s*[、．.]")
RE_NUMBERED_SECTION = re.compile(r"^\s*\d+\.\d+\s")
RE_BRACKET_SECTION = re.compile(r"^\s*[（(][一二三四五六七八九十]+[）)]")
RE_HYPHEN_BREAK = re.compile(r"-\s*$")
RE_STAT_LINE = re.compile(r"^\s*[\d\s\.\*\+\-<>=pP]+$")
RE_REF_START = re.compile(r"^(【?参考文献】?|参\s*考\s*文\s*献)\s*$")
RE_AUTHOR_LINE = re.compile(r"^\s*(作者简介|通信作者|责任编辑|收稿日期|基金项目|作者单位|作者信息)")
RE_DATE_RECEIVED = re.compile(r"收稿日期\s*[：:]\s*\d{4}[-/]\d{2}[-/]\d{2}")
RE_FUNDING = re.compile(r"^\s*(基金项目|基金|资助项目)\s*[：:]")


def _cjk_ratio(line: str) -> float:
    """Ratio of CJK characters to total meaningful characters in a line."""
    cleaned = line.strip()
    if not cleaned:
        return 0.0
    cjk = sum(1 for c in cleaned if "一" <= c <= "鿿")
    return cjk / len(cleaned) if len(cleaned) > 0 else 0.0


def _load_journal_names(data_dir: str) -> list[str]:
    path = os.path.join(data_dir, "journal_names.txt")
    if not os.path.exists(path):
        return []
    names = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            name = line.strip()
            if name:
                names.append(name)
    return sorted(names, key=len, reverse=True)  # longest first for matching


def clean_text(raw_text: str, journal_names: list[str]) -> str:
    """Run all 7 cleaning stages on raw text. Returns cleaned text."""
    lines = raw_text.split("\n")
    total_lines = len(lines)
    total_bytes = len(raw_text.encode("utf-8"))
    is_short = total_lines < 100 or total_bytes < 10000

    # ── Stage 1: Structural header stripping ──
    if not is_short:
        lines = _strip_headers(lines, journal_names)

    # ── Stage 2: Reference boundary ──
    ref_idx = _find_reference_boundary(lines)

    # ── Stage 3: English suffix removal ──
    if not is_short:
        body_end = _find_english_suffix_boundary(lines, ref_idx)
    else:
        body_end = len(lines)

    body_lines = lines[:body_end]

    # ── Stage 4: Page marker removal (within body) ──
    body_lines = _remove_page_markers(body_lines, journal_names, is_short)

    # ── Stage 5: Line merging ──
    body_lines = _merge_broken_lines(body_lines)

    # ── Stage 6: Whitespace normalization ──
    body_lines = _normalize_whitespace(body_lines)

    # ── Stage 7: Table artifact removal ──
    body_lines = _remove_table_artifacts(body_lines)

    return "\n".join(body_lines)


def _strip_headers(lines: list[str], journal_names: list[str]) -> list[str]:
    """Remove CNKI structural header lines from the top of the document."""
    keep: list[str] = []
    in_header = True
    header_patterns_seen = 0
    max_header_lines = min(30, len(lines))

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            if in_header and header_patterns_seen == 0:
                continue  # skip leading empty lines
            keep.append(line)
            continue

        if i < max_header_lines and in_header:
            if (
                RE_DOI.match(stripped)
                or RE_YEAR_ISSUE.match(stripped)
                or RE_TOTAL_ISSUE.match(stripped)
                or RE_VOL.match(stripped)
                or RE_CLASSIFICATION.match(stripped)
                or RE_DATE_RECEIVED.match(stripped)
                or RE_FUNDING.match(stripped)
                or RE_AUTHOR_LINE.match(stripped)
            ):
                header_patterns_seen += 1
                continue
            # Line containing a known journal name
            if any(jn in stripped for jn in journal_names):
                header_patterns_seen += 1
                continue
            # S-A-03 type session markers
            if re.match(r"^\s*[A-Z]-\d+", stripped):
                header_patterns_seen += 1
                continue
            # If we've seen patterns but this doesn't match, header is done
            if header_patterns_seen > 0:
                in_header = False

        keep.append(line)

    return keep


def _find_reference_boundary(lines: list[str]) -> int:
    """Find the line index where references start. Returns len(lines) if not found."""
    for i, line in enumerate(lines):
        stripped = line.strip()
        if RE_REF_START.match(stripped):
            return i
    return len(lines)


def _find_english_suffix_boundary(lines: list[str], ref_idx: int) -> int:
    """Find where the English suffix starts (after Chinese body, before refs)."""
    search_end = ref_idx if ref_idx < len(lines) else len(lines)
    # Scan from 60% position backwards to find English section start
    consecutive_english = 0
    for i in range(search_end - 1, int(search_end * 0.5), -1):
        stripped = lines[i].strip()
        if not stripped:
            continue
        if _cjk_ratio(stripped) < 0.15 and len(stripped) > 10:
            consecutive_english += 1
        else:
            if consecutive_english >= 3:
                return i + consecutive_english + 1
            consecutive_english = 0
    return search_end


def _remove_page_markers(
    lines: list[str], journal_names: list[str], is_short: bool
) -> list[str]:
    """Remove page number markers and repeated journal headers from body."""
    keep: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            keep.append(line)
            continue
        if RE_PAGE_MARKER.match(stripped):
            continue
        if RE_ISOLATED_DIGITS.match(stripped):
            continue
        if RE_PAGE_NUMBER_LINE.match(stripped):
            continue
        # Repeated journal header with page: "·954· 中国输血杂志..."
        if any(
            jn in stripped
            and (stripped.startswith("·") or stripped.startswith("·"))
            for jn in journal_names
        ):
            continue
        keep.append(line)
    return keep


def _merge_broken_lines(lines: list[str]) -> list[str]:
    """Merge lines that were broken mid-sentence by PDF layout."""
    if not lines:
        return lines

    merged: list[str] = []
    buffer = ""

    for line in lines:
        stripped = line.strip()
        if not stripped:
            if buffer:
                merged.append(buffer)
                buffer = ""
            merged.append("")
            continue

        # Skip section headers — don't merge into previous line
        if (
            RE_SECTION_HEADER.match(stripped)
            or RE_NUMBERED_SECTION.match(stripped)
            or RE_BRACKET_SECTION.match(stripped)
        ):
            if buffer:
                merged.append(buffer)
                buffer = ""
            buffer = stripped
            merged.append(buffer)
            buffer = ""
            continue

        if buffer:
            # Check if previous line ended mid-sentence
            prev = buffer
            if RE_HYPHEN_BREAK.search(prev):
                # Hyphenation break — remove hyphen and join
                buffer = re.sub(r"-\s*$", "", prev) + stripped
            elif RE_SENTENCE_END.search(prev):
                # Proper sentence end — start new line
                merged.append(buffer)
                buffer = stripped
            else:
                # Mid-sentence break — merge
                buffer = prev + stripped
        else:
            buffer = stripped

    if buffer:
        merged.append(buffer)

    return merged


def _normalize_whitespace(lines: list[str]) -> list[str]:
    """Normalize whitespace: collapse spaces, strip, remove empty lines."""
    result: list[str] = []
    for line in lines:
        cleaned = line.strip()
        if not cleaned:
            continue
        cleaned = cleaned.replace("　", " ")  # full-width space
        cleaned = re.sub(r"\s{2,}", " ", cleaned)
        result.append(cleaned)
    return result


def _remove_table_artifacts(lines: list[str]) -> list[str]:
    """Remove lines that are clearly table data fragments (no CJK content)."""
    keep: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        # Lines with no CJK characters, short, mostly digits/symbols
        if _cjk_ratio(stripped) == 0 and len(stripped) < 30:
            # Check if it looks like a table fragment
            if RE_STAT_LINE.match(stripped):
                continue
        keep.append(line)
    return keep


# ── Batch processing ──────────────────────────────────────────────────


def _worker(args: tuple[str, str, list[str]]) -> tuple[str, str | None, int, int]:
    """Worker for parallel cleaning. Returns (path, error, chars_in, chars_out)."""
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


def process_directory(input_dir: str, output_dir: str, data_dir: str, workers: int) -> dict:
    """Clean all TXT files in input_dir, write to output_dir."""
    os.makedirs(output_dir, exist_ok=True)

    journal_names = _load_journal_names(data_dir)
    txt_paths = sorted(Path(input_dir).glob("*.txt"))
    if not txt_paths:
        logger.warning("No TXT files found in %s", input_dir)
        return {"success": 0, "failed": 0}

    tasks = [(str(p), output_dir, journal_names) for p in txt_paths]

    success = 0
    failed = 0
    total_in = 0
    total_out = 0
    failed_files: list[tuple[str, str]] = []

    start = time.time()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_worker, t): t[0] for t in tasks}
        with tqdm(total=len(futures), desc="Cleaning", unit="txt") as pbar:
            for future in as_completed(futures):
                path, error, c_in, c_out = future.result()
                if error is None:
                    success += 1
                    total_in += c_in
                    total_out += c_out
                else:
                    failed += 1
                    failed_files.append((path, error))
                pbar.set_postfix(success=success, fail=failed)
                pbar.update(1)

    elapsed = time.time() - start

    if failed_files:
        log_path = os.path.join(output_dir, "failed.log")
        with open(log_path, "w", encoding="utf-8") as f:
            for path, err in failed_files:
                f.write(f"{path}\t{err}\n")

    reduction = (1 - total_out / total_in) * 100 if total_in > 0 else 0
    print(f"\nDone. {success} succeeded, {failed} failed in {elapsed:.1f}s")
    print(f"Size reduction: {total_in:,} → {total_out:,} chars ({reduction:.1f}%)")
    if failed_files:
        print(f"Failure details: {output_dir}/failed.log")

    return {"success": success, "failed": failed}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean raw PDF-extracted TXT files for Chinese academic literature"
    )
    parser.add_argument("--input-dir", default="output", help="Directory with raw TXT files")
    parser.add_argument("--output-dir", default="output_clean", help="Directory for cleaned TXT")
    parser.add_argument("--data-dir", default="data", help="Directory with support files")
    parser.add_argument("-w", "--workers", type=int, default=os.cpu_count() or 4)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    process_directory(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        data_dir=args.data_dir,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
