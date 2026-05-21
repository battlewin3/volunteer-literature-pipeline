#!/usr/bin/env python3
"""Detect and fix two-column PDF layout interleaving in extracted text.

Phase 1: Scan raw TXT files for two-column interleaving patterns.
Phase 2: Re-extract affected PDFs using column-aware extraction.
Phase 3: Re-clean the fixed raw texts.

Usage:
  python fix_columns.py --detect-only          # Just detect, don't fix
  python fix_columns.py --fix                  # Detect + re-extract + re-clean
  python fix_columns.py --fix --limit 10       # Fix only first 10 detected files
  python fix_columns.py --workers 8            # Use 8 parallel workers
"""

import argparse
import json
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

from pdf2txt import extract_text_from_pdf, _page_has_columns
from clean_txt import clean_text, _load_journal_names

logger = logging.getLogger("fix_columns")

# ── Detection patterns ──────────────────────────────────────────────────


def detect_from_raw_txt(raw_dir: str) -> tuple[list[str], dict[str, dict]]:
    """Scan raw TXT files for two-column interleaving signals.

    Returns (two_col_filenames, signal_details).
    """
    txt_paths = sorted(Path(raw_dir).glob("*.txt"))
    if not txt_paths:
        logger.warning("No TXT files found in %s", raw_dir)
        return [], {}

    two_col: list[str] = []
    details: dict[str, dict] = {}

    for p in tqdm(txt_paths, desc="Detecting from raw TXT", unit="file"):
        with open(p, encoding="utf-8", errors="replace") as f:
            text = f.read()

        lines = text.split("\n")
        non_empty = [l for l in lines if l.strip()]
        if not non_empty:
            continue

        # Signal 1: U+0082 separator character (pdfplumber column artifact)
        x82_count = text.count("\x82")
        has_x82 = x82_count > 0

        # Signal 2: Short-line ratio (lines < 40 chars without sentence end)
        # Two-column raw TXT has many short fragments
        short_lines = 0
        for l in non_empty:
            stripped = l.strip()
            if len(stripped) < 40 and not stripped.endswith(
                ("。", "！", "？", "）", "】")
            ):
                short_lines += 1
        short_ratio = short_lines / len(non_empty) if non_empty else 0

        details[p.stem] = {
            "has_x82": has_x82,
            "x82_count": int(x82_count),
            "short_ratio": round(short_ratio, 3),
        }

        # Classify as two-column candidate if:
        # - has_x82 (strongest signal — pdfplumber column separator), OR
        # - very high short_ratio (>0.58) even without x82
        if has_x82 or short_ratio > 0.58:
            two_col.append(p.stem)

    logger.info(
        "Raw TXT detection: %d / %d files flagged as two-column candidates",
        len(two_col), len(txt_paths),
    )
    return two_col, details


def build_pdf_lookup(input_dir: str) -> dict[str, str]:
    """Build mapping from filename stem to PDF path.

    Scans subdirectories of input_dir for PDF files.
    """
    lookup: dict[str, str] = {}
    input_path = Path(input_dir)
    if not input_path.is_dir():
        return lookup

    for pdf_path in input_path.rglob("*.pdf"):
        lookup[pdf_path.stem] = str(pdf_path)
    return lookup


def _re_extract_worker(args: tuple[str, str, str]) -> tuple[str, str | None]:
    """Re-extract a single PDF. Returns (stem, error_or_None)."""
    stem, pdf_path, raw_dir = args
    try:
        text = extract_text_from_pdf(pdf_path)
        out_path = os.path.join(raw_dir, stem + ".txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(text)
        return (stem, None)
    except Exception as exc:
        return (stem, str(exc))


def _re_clean_worker(args: tuple[str, str, str, list[str]]) -> tuple[str, str | None]:
    """Re-clean a single raw TXT. Returns (stem, error_or_None)."""
    stem, raw_dir, cleaned_dir, journal_names = args
    try:
        raw_path = os.path.join(raw_dir, stem + ".txt")
        with open(raw_path, encoding="utf-8") as f:
            raw_text = f.read()
        cleaned = clean_text(raw_text, journal_names)
        out_path = os.path.join(cleaned_dir, stem + ".txt")
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(cleaned)
        return (stem, None)
    except Exception as exc:
        return (stem, str(exc))


def phase1_detect(
    raw_dir: str, input_dir: str, pdf_lookup: dict[str, str]
) -> list[str]:
    """Detect two-column files from raw TXT, optionally verify with PDF.

    Returns list of filename stems to fix.
    """
    print("\n" + "=" * 60)
    print("Phase 1: Detecting two-column files")
    print("=" * 60)

    # Step 1a: Quick raw TXT detection
    candidates, details = detect_from_raw_txt(raw_dir)
    print(f"  Raw TXT candidates: {len(candidates)} files")

    if not candidates:
        return []

    # Step 1b: PDF-level verification (filters false positives)
    print("  Verifying with PDF analysis...")
    verified: list[str] = []
    for stem in tqdm(candidates, desc="  PDF verify", unit="pdf"):
        pdf_path = pdf_lookup.get(stem)
        if not pdf_path:
            continue
        try:
            has_cols = _page_has_columns(pdf_path)
        except Exception:
            has_cols = False
        if has_cols:
            verified.append(stem)

    print(f"  PDF-verified two-column: {len(verified)} files")

    # Save detection details
    os.makedirs("output/metadata", exist_ok=True)
    detection_path = "output/metadata/two_column_detection.json"
    with open(detection_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "candidates": len(candidates),
                "pdf_verified": len(verified),
                "verified_files": verified,
                "details": {k: v for k, v in details.items() if k in candidates},
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"  Detection details saved to {detection_path}")

    return verified


def phase2_re_extract(
    stems: list[str], pdf_lookup: dict[str, str], raw_dir: str, workers: int
) -> int:
    """Re-extract PDFs using column-aware extraction. Returns success count."""
    print("\n" + "=" * 60)
    print("Phase 2: Re-extracting PDFs with column-aware method")
    print("=" * 60)

    tasks = []
    for stem in stems:
        pdf_path = pdf_lookup.get(stem)
        if pdf_path:
            tasks.append((stem, pdf_path, raw_dir))
        else:
            logger.warning("PDF not found for: %s", stem)

    if not tasks:
        print("  No PDFs to process.")
        return 0

    success = 0
    failed = 0

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_re_extract_worker, t): t[0] for t in tasks}
        with tqdm(total=len(futures), desc="  Re-extracting", unit="pdf") as pbar:
            for future in as_completed(futures):
                stem, error = future.result()
                if error is None:
                    success += 1
                else:
                    failed += 1
                    logger.error("Re-extract failed for %s: %s", stem, error)
                pbar.set_postfix(ok=success, fail=failed)
                pbar.update(1)

    print(f"  Re-extracted: {success} ok, {failed} failed")
    return success


def phase3_re_clean(
    stems: list[str], raw_dir: str, cleaned_dir: str, data_dir: str, workers: int
) -> int:
    """Re-clean the re-extracted raw TXT files. Returns success count."""
    print("\n" + "=" * 60)
    print("Phase 3: Re-cleaning fixed raw texts")
    print("=" * 60)

    journal_names = _load_journal_names(data_dir)
    tasks = [(s, raw_dir, cleaned_dir, journal_names) for s in stems]

    success = 0
    failed = 0

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_re_clean_worker, t): t[0] for t in tasks}
        with tqdm(total=len(futures), desc="  Re-cleaning", unit="txt") as pbar:
            for future in as_completed(futures):
                stem, error = future.result()
                if error is None:
                    success += 1
                else:
                    failed += 1
                    logger.error("Re-clean failed for %s: %s", stem, error)
                pbar.set_postfix(ok=success, fail=failed)
                pbar.update(1)

    print(f"  Re-cleaned: {success} ok, {failed} failed")
    return success


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Detect and fix two-column PDF layout artifacts"
    )
    parser.add_argument(
        "--input-dir", default="原始数据",
        help="Directory containing source PDFs (default: 原始数据)",
    )
    parser.add_argument(
        "--raw-dir", default="output/raw",
        help="Directory with raw TXT files (default: output/raw)",
    )
    parser.add_argument(
        "--cleaned-dir", default="output/cleaned",
        help="Directory with cleaned TXT files (default: output/cleaned)",
    )
    parser.add_argument(
        "--data-dir", default="data",
        help="Directory with support files (default: data)",
    )
    parser.add_argument(
        "--detect-only", action="store_true",
        help="Only detect two-column files, don't fix",
    )
    parser.add_argument(
        "--fix", action="store_true",
        help="Detect, re-extract, and re-clean (default if no other action)",
    )
    parser.add_argument(
        "--limit", type=int, default=0,
        help="Limit to first N detected files (for testing)",
    )
    parser.add_argument(
        "-w", "--workers", type=int, default=os.cpu_count() or 4,
        help="Number of parallel workers",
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

    if not args.detect_only and not args.fix:
        args.fix = True  # default action

    # Build PDF lookup
    print("Building PDF lookup...")
    pdf_lookup = build_pdf_lookup(args.input_dir)
    print(f"  Found {len(pdf_lookup)} PDFs in {args.input_dir}")

    # Phase 1: Detect
    stems = phase1_detect(args.raw_dir, args.input_dir, pdf_lookup)

    if args.limit and args.limit < len(stems):
        print(f"  Limiting to first {args.limit} files")
        stems = stems[:args.limit]

    if args.detect_only:
        print(f"\nDetected {len(stems)} two-column files.")
        if stems:
            print("Sample:", ", ".join(stems[:10]))
        return

    if not stems:
        print("\nNo two-column files detected. Nothing to fix.")
        return

    # Phase 2: Re-extract
    start = time.time()
    ok = phase2_re_extract(stems, pdf_lookup, args.raw_dir, args.workers)

    # Phase 3: Re-clean
    ok = phase3_re_clean(
        stems, args.raw_dir, args.cleaned_dir, args.data_dir, args.workers
    )

    elapsed = time.time() - start
    print(f"\nDone in {elapsed:.1f}s. Fixed {ok} of {len(stems)} files.")
    print(f"Raw texts updated in: {os.path.abspath(args.raw_dir)}/")
    print(f"Cleaned texts updated in: {os.path.abspath(args.cleaned_dir)}/")


if __name__ == "__main__":
    main()
