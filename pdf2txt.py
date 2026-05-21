#!/usr/bin/env python3
"""PDF → TXT batch converter for Chinese academic literature.

Uses pdfplumber for accurate text extraction with proper CJK support.
Detects and properly handles two-column academic journal layouts.
"""

import argparse
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pdfplumber
from tqdm import tqdm

logger = logging.getLogger("pdf2txt")

# ── Column detection thresholds ─────────────────────────────────────────
MIN_CHARS_FOR_DETECTION = 80    # Need enough CJK chars on page to analyze
HISTOGRAM_BINS = 40             # Number of bins for x0 histogram
MIN_VALLEY_DEPTH_RATIO = 0.22   # Valley must be < 22% of taller peak
COLUMN_SEARCH_START = 0.15      # Search for valley starting at 15% of width
COLUMN_SEARCH_END = 0.85        # Search for valley ending at 85% of width
MIN_PEAK_CHARS = 0.08           # Each peak must have >= 8% of total CJK chars


def _is_cjk_char(ch: str) -> bool:
    """Check if a character is in the CJK unified ideograph range."""
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FFF or   # CJK Unified
            0x3400 <= cp <= 0x4DBF or   # CJK Unified Ext-A
            0x20000 <= cp <= 0x2A6DF)   # CJK Unified Ext-B


def _detect_page_columns(page, min_chars: int = MIN_CHARS_FOR_DETECTION
                         ) -> float | None:
    """Detect two-column layout via histogram analysis of CJK char x0 positions.

    Filters to CJK characters only (excluding Latin, digits, punctuation
    that often fill the column gap). Builds a histogram across the page
    width, then looks for a valley between two peaks in the middle region.
    Returns the x-coordinate of the valley, or None if single-column.
    """
    if not page.chars:
        return None

    # Collect x0 of CJK characters only
    x0s = [c["x0"] for c in page.chars
           if (c["text"] or "").strip() and _is_cjk_char(c["text"])]
    if len(x0s) < min_chars:
        return None

    page_width = page.width or (page.bbox[2] - page.bbox[0])
    bin_width = page_width / HISTOGRAM_BINS

    # Build histogram of CJK char x0 positions
    bins = [0] * HISTOGRAM_BINS
    for x in x0s:
        idx = min(HISTOGRAM_BINS - 1, int(x / bin_width))
        bins[idx] += 1

    # Search for a two-peak pattern in the middle region
    start_bin = int(HISTOGRAM_BINS * COLUMN_SEARCH_START)
    end_bin = int(HISTOGRAM_BINS * COLUMN_SEARCH_END)

    # Find the bin with the minimum count in the search region
    # (this is the valley between columns)
    min_bin = start_bin
    min_val = bins[start_bin]
    for i in range(start_bin, end_bin):
        if bins[i] < min_val:
            min_val = bins[i]
            min_bin = i

    # Find max bins to the left and right of the valley
    left_max = max(bins[:min_bin + 1]) if min_bin > 0 else 0
    right_max = max(bins[min_bin:]) if min_bin < HISTOGRAM_BINS - 1 else 0

    if left_max == 0 or right_max == 0:
        return None

    # Check that the valley is deep enough relative to both peaks
    valley_ratio = min_val / max(left_max, right_max)
    if valley_ratio > MIN_VALLEY_DEPTH_RATIO:
        return None

    # Check that both sides have substantial CJK char counts
    # (sum across bins, not just single-bin peak)
    left_total = sum(bins[:min_bin])
    right_total = sum(bins[min_bin + 1:])
    total_cjk = len(x0s)
    if (left_total < total_cjk * MIN_PEAK_CHARS or
            right_total < total_cjk * MIN_PEAK_CHARS):
        return None

    return (min_bin + 0.5) * bin_width


def _page_has_columns(pdf_path: str, sample_pages: int = 4) -> bool:
    """Quick check if a PDF has two-column layout by sampling a few pages."""
    try:
        with pdfplumber.open(pdf_path) as pdf:
            column_pages = 0
            total_checked = 0
            for page in pdf.pages[:sample_pages]:
                total_checked += 1
                # Apply header/footer crop for accurate detection
                pb = page.bbox
                page_height = pb[3] - pb[1]
                top_margin = pb[1] + page_height * 0.08
                bottom_margin = pb[3] - page_height * 0.08
                if bottom_margin - top_margin > page_height * 0.1:
                    cropped = page.within_bbox(
                        (pb[0], max(pb[1], top_margin),
                         pb[2], min(pb[3], bottom_margin))
                    )
                else:
                    cropped = page
                if _detect_page_columns(cropped):
                    column_pages += 1
            return column_pages >= 2 or (
                total_checked > 0 and column_pages / total_checked >= 0.5
            )
    except Exception:
        return False


def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from a single PDF file, preserving reading order.

    Detects two-column layouts via character-position analysis and
    splits each page at the column boundary so left-column text
    and right-column text are extracted independently, then
    concatenated in correct reading order.

    Filters out headers/footers by ignoring text near page edges.
    """
    paragraphs: list[str] = []
    last_split_x: float | None = None  # carry forward across pages
    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                pb = page.bbox  # (x0, top, x1, bottom)
                page_height = pb[3] - pb[1]
                top_margin = pb[1] + page_height * 0.08
                bottom_margin = pb[3] - page_height * 0.08

                crop_x0 = pb[0]
                crop_top = max(pb[1], top_margin)
                crop_x1 = pb[2]
                crop_bottom = min(pb[3], bottom_margin)

                if crop_bottom - crop_top <= page_height * 0.1:
                    page_text = page.extract_text(
                        x_tolerance=3, y_tolerance=3, keep_blank_chars=False,
                    )
                    if page_text:
                        paragraphs.append(page_text)
                    continue

                # Detect column split from the header/footer-cropped region
                cropped = page.within_bbox(
                    (crop_x0, crop_top, crop_x1, crop_bottom)
                )
                split_x = _detect_page_columns(cropped)

                # Fall back to previous page's split if detection fails
                # (handles last-page L-shaped layouts)
                if split_x is None and last_split_x is not None:
                    split_x = last_split_x
                elif split_x is not None:
                    last_split_x = split_x

                if split_x is None:
                    page_text = cropped.extract_text(
                        x_tolerance=3, y_tolerance=3, keep_blank_chars=False,
                    )
                    if page_text:
                        paragraphs.append(page_text)
                else:
                    combined = _extract_two_columns(
                        page, crop_x0, crop_top, crop_x1,
                        crop_bottom, split_x,
                    )
                    if combined:
                        paragraphs.append(combined)

    except Exception as exc:
        raise RuntimeError(f"Failed to extract text from {pdf_path}: {exc}") from exc

    return "\n\n".join(paragraphs)


def _extract_two_columns(page, x0: float, top: float, x1: float,
                         bottom: float, split_x: float) -> str:
    """Extract left and right column text from a page, concatenated."""
    margin = 3  # small margin around split to avoid edge artifacts
    parts: list[str] = []

    # Left column
    try:
        left = page.within_bbox(
            (x0, top, split_x - margin, bottom)
        )
        left_text = left.extract_text(
            x_tolerance=3, y_tolerance=3, keep_blank_chars=False,
        )
        if left_text:
            parts.append(left_text.strip())
    except Exception:
        pass

    # Right column
    try:
        right = page.within_bbox(
            (split_x + margin, top, x1, bottom)
        )
        right_text = right.extract_text(
            x_tolerance=3, y_tolerance=3, keep_blank_chars=False,
        )
        if right_text:
            parts.append(right_text.strip())
    except Exception:
        pass

    return "\n".join(parts) if parts else ""


def _worker(args: tuple[str, str]) -> tuple[str, str | None]:
    """Worker function for parallel processing. Returns (pdf_path, error_msg_or_None)."""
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


def process_directory(
    input_dir: str,
    output_dir: str,
    workers: int,
    recursive: bool = False,
) -> dict:
    """Batch-convert all PDFs in input_dir to text files in output_dir.

    Returns a dict with counts: success, failed, skipped.
    """
    os.makedirs(output_dir, exist_ok=True)

    # Collect PDF paths
    pattern = "**/*.pdf" if recursive else "*.pdf"
    pdf_paths = sorted(Path(input_dir).glob(pattern))
    if not pdf_paths:
        logger.warning("No PDF files found in %s", input_dir)
        return {"success": 0, "failed": 0, "skipped": 0}

    tasks = [(str(p), output_dir) for p in pdf_paths]

    success = 0
    failed = 0
    failed_files: list[tuple[str, str]] = []

    start = time.time()
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_worker, t): t[0] for t in tasks}
        with tqdm(total=len(futures), desc="Converting", unit="pdf") as pbar:
            for future in as_completed(futures):
                pdf_path, error = future.result()
                if error is None:
                    success += 1
                else:
                    failed += 1
                    failed_files.append((pdf_path, error))
                pbar.set_postfix(success=success, fail=failed)
                pbar.update(1)

    elapsed = time.time() - start

    # Write failure log
    if failed_files:
        log_path = os.path.join(output_dir, "failed.log")
        with open(log_path, "w", encoding="utf-8") as f:
            for path, err in failed_files:
                f.write(f"{path}\t{err}\n")

    print(f"\nDone. {success} succeeded, {failed} failed in {elapsed:.1f}s")
    if failed_files:
        print(f"Failure details written to {output_dir}/failed.log")

    return {"success": success, "failed": failed, "skipped": 0}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch convert PDFs to TXT (optimized for Chinese academic literature)",
    )
    parser.add_argument("input_dir", help="Directory containing PDF files")
    parser.add_argument(
        "-o", "--output-dir",
        default=None,
        help="Output directory (default: <input_dir>/output)",
    )
    parser.add_argument(
        "-w", "--workers",
        type=int,
        default=os.cpu_count() or 4,
        help="Number of parallel workers (default: CPU count)",
    )
    parser.add_argument(
        "-r", "--recursive",
        action="store_true",
        help="Search subdirectories recursively",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Verbose logging",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    output_dir = args.output_dir or os.path.join(args.input_dir, "output")
    process_directory(
        input_dir=args.input_dir,
        output_dir=output_dir,
        workers=args.workers,
        recursive=args.recursive,
    )


if __name__ == "__main__":
    main()
