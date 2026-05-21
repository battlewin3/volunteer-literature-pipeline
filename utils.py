#!/usr/bin/env python3
"""Shared utilities for the PDF processing pipeline."""

import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger("utils")

# ── Year extraction patterns (priority order) ─────────────────────────
RE_DOI_YEAR = re.compile(r"DOI\s*:\s*10\.\d+/[^.]*\.(\d{4})", re.IGNORECASE)
RE_YEAR_ISSUE = re.compile(r"^\s*(\d{4})\.\d{1,2}\s*$")
RE_RECEIVED_DATE = re.compile(r"收稿日期\s*[：:]\s*(\d{4})")
RE_FILENAME_YEAR = re.compile(r"[（(](\d{4})[）)]")
RE_COPYRIGHT = re.compile(r"\(c\)\s*(\d{4})", re.IGNORECASE)
RE_ANY_YEAR = re.compile(r"(\d{4})")

CURRENT_YEAR = datetime.now().year


def extract_year(raw_text: str, filename: str) -> Optional[int]:
    """Extract publication year from raw text. Returns None if not found.

    Priority order:
    1. DOI year       (DOI: 10.xxxx/yyyy.nnnn)
    2. Year.issue     (2024.03 as header line)
    3. Received date  (收稿日期: 2024-03-15)
    4. Filename year  (filename(2024).pdf)
    5. Copyright      ((c) 2024)
    6. Fallback       First valid 1950-CURRENT+2 year in first 50 lines
    """
    lines = raw_text.split("\n")
    first_50 = "\n".join(lines[:50])

    # 1. DOI year
    m = RE_DOI_YEAR.search(raw_text)
    if m:
        year = int(m.group(1))
        if 1950 <= year <= CURRENT_YEAR + 2:
            return year

    # 2. Year.issue pattern in first 5 lines
    for line in lines[:5]:
        m = RE_YEAR_ISSUE.match(line.strip())
        if m:
            year = int(m.group(1))
            if 1950 <= year <= CURRENT_YEAR + 2:
                return year

    # 3. Received date
    m = RE_RECEIVED_DATE.search(first_50)
    if m:
        year = int(m.group(1))
        if 1950 <= year <= CURRENT_YEAR + 2:
            return year

    # 4. Filename year in parentheses
    m = RE_FILENAME_YEAR.search(filename)
    if m:
        year = int(m.group(1))
        if 1950 <= year <= CURRENT_YEAR + 2:
            return year

    # 5. Copyright year
    m = RE_COPYRIGHT.search(raw_text)
    if m:
        year = int(m.group(1))
        if 1950 <= year <= CURRENT_YEAR + 2:
            return year

    # 6. Fallback: first valid 4-digit year in first 50 lines
    for m in RE_ANY_YEAR.finditer(first_50):
        year = int(m.group(1))
        if 1950 <= year <= CURRENT_YEAR + 2:
            return year

    return None


def load_stop_words(data_dir: str) -> set[str]:
    """Load Chinese stop words from 停用词表.txt."""
    path = os.path.join(data_dir, "停用词表.txt")
    stops: set[str] = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                word = line.strip()
                if word:
                    stops.add(word)
    logger.info("Loaded %d stop words", len(stops))
    return stops


def collect_pdfs(input_dir: str) -> tuple[list[dict], dict[str, list[str]]]:
    """Scan subdirectories, collect PDFs, and deduplicate by filename.

    When the same filename appears in multiple source directories,
    the first occurrence is treated as primary and subsequent ones
    are recorded in the category map.

    Returns:
        pdfs: List of dicts with keys: path, filename, categories
        category_map: Dict mapping filename -> list of category names
    """
    input_path = Path(input_dir)
    subdirs = sorted(
        [d for d in input_path.iterdir() if d.is_dir()],
        key=lambda d: d.name,
    )

    if not subdirs:
        # input_dir has no subdirs; treat input_dir itself as a flat PDF dir
        pdf_paths = sorted(input_path.glob("*.pdf"))
        pdfs = [
            {
                "path": str(p),
                "filename": p.name,
                "categories": ["root"],
            }
            for p in pdf_paths
        ]
        category_map = {p.stem: ["root"] for p in pdf_paths}
        return pdfs, category_map

    # Scan each subdirectory
    seen_filenames: set[str] = set()
    pdfs: list[dict] = []
    category_map: dict[str, list[str]] = {}
    duplicates = 0

    for subdir in subdirs:
        category = subdir.name
        for pdf_path in sorted(subdir.glob("*.pdf")):
            stem = pdf_path.stem
            if stem in seen_filenames:
                category_map[stem].append(category)
                duplicates += 1
            else:
                seen_filenames.add(stem)
                pdfs.append(
                    {
                        "path": str(pdf_path),
                        "filename": pdf_path.name,
                        "categories": [category],
                    }
                )
                category_map[stem] = [category]

    logger.info(
        "Found %d unique PDFs across %d subdirectories (%d duplicate appearances)",
        len(pdfs),
        len(subdirs),
        duplicates,
    )
    return pdfs, category_map
