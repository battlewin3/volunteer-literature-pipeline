#!/usr/bin/env python3
"""Correct publication years using GB/T 7714 citations from timeinformation.txt.

Parses citation blocks → fuzzy-matches titles to filenames → updates
year_map.json → re-organizes output/by_year/ directories.
"""

import json
import logging
import os
import re
import shutil
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

from tqdm import tqdm

logger = logging.getLogger("correct_years")

CURRENT_YEAR = 2026
YEAR_MIN = 1900
YEAR_MAX = CURRENT_YEAR

TITLE_PAT = re.compile(r"\.\.\s+(.+?)\[(?:J|D|M|C|R)\]")
YEAR_PAT = re.compile(r"(\d{4})")
CIT_SPLIT = re.compile(r"(?=\[\d+\])")


def parse_citations(filepath: str) -> dict[str, int]:
    """Parse all GB citations, returning {title: year} dict."""
    with open(filepath, encoding="utf-8") as f:
        content = f.read()

    # Split into blocks by blank lines
    lines = content.split("\n")
    blocks = []
    current = []
    for line in lines:
        if line.strip():
            current.append(line.strip())
        else:
            if current:
                blocks.append("".join(current))
                current = []
    if current:
        blocks.append("".join(current))

    logger.info("Found %d citation blocks", len(blocks))

    title_year: dict[str, int] = {}
    duplicates = 0

    for block in blocks:
        parts = [c.strip() for c in CIT_SPLIT.split(block) if c.strip()]
        for cit in parts:
            m = TITLE_PAT.search(cit)
            if not m:
                continue
            title = m.group(1).strip()
            if not title:
                continue

            after = cit[m.end():]
            years = [int(y) for y in YEAR_PAT.findall(after)
                     if YEAR_MIN <= int(y) <= YEAR_MAX]
            if not years:
                continue
            year = years[0]

            if title in title_year and title_year[title] != year:
                duplicates += 1
            title_year[title] = year

    logger.info("Parsed %d unique citation titles (%d duplicates across blocks)",
                len(title_year), duplicates)
    return title_year


def normalize_for_match(s: str) -> str:
    """Normalize a string for fuzzy comparison."""
    # Replace common filename substitutions
    s = s.replace("_", " ")
    # Remove common punctuation differences
    for ch in "：:（）()《》〈〉\"\"''？?！!，,。．.；;":
        s = s.replace(ch, "")
    # Collapse whitespace
    s = re.sub(r"\s+", "", s)
    return s.lower()


def match_citations_to_files(
    title_year: dict[str, int],
    filenames: list[str],
    threshold: float = 0.85,
) -> dict[str, tuple[int, str, float]]:
    """Fuzzy-match citation titles to filenames.

    Returns: {filename: (year, matched_title, confidence)}
    """
    # Pre-normalize citation titles
    norm_titles = [(t, y, normalize_for_match(t)) for t, y in title_year.items()]

    result: dict[str, tuple[int, str, float]] = {}

    for fname in tqdm(filenames, desc="Matching", unit="file"):
        norm_fname = normalize_for_match(fname)
        best_score = 0.0
        best_title = ""
        best_year = None

        for orig_title, year, norm_title in norm_titles:
            # Quick containment check first
            if norm_title in norm_fname or norm_fname in norm_title:
                score = 1.0
            else:
                score = SequenceMatcher(None, norm_fname, norm_title).ratio()

            if score > best_score:
                best_score = score
                best_title = orig_title
                best_year = year
                if score == 1.0:
                    break  # perfect match, stop searching

        if best_score >= threshold and best_year is not None:
            result[fname] = (best_year, best_title, best_score)

    return result


def update_year_map(
    year_map_path: str,
    matches: dict[str, tuple[int, str, float]],
) -> dict:
    """Update year_map.json with corrected years. Returns stats."""
    with open(year_map_path, encoding="utf-8") as f:
        year_map = json.load(f)

    stats = {
        "total_in_map": len(year_map),
        "matched": 0,
        "added": 0,       # was null, now has year
        "changed": 0,     # had different year
        "unchanged": 0,   # same year confirmed
        "unmatched": 0,
    }

    for fname, (new_year, _, _) in matches.items():
        if fname not in year_map:
            continue
        stats["matched"] += 1
        old = year_map[fname]
        if old is None:
            year_map[fname] = new_year
            stats["added"] += 1
        elif old != new_year:
            year_map[fname] = new_year
            stats["changed"] += 1
        else:
            stats["unchanged"] += 1

    stats["unmatched"] = stats["total_in_map"] - stats["matched"]

    # Write updated map
    with open(year_map_path, "w", encoding="utf-8") as f:
        json.dump(year_map, f, ensure_ascii=False, indent=2)

    # Also save low-confidence matches for review
    low_conf_path = year_map_path.replace("year_map.json", "year_map_low_confidence.json")
    low_conf = {
        fname: {"year": y, "matched_title": t, "confidence": round(c, 3)}
        for fname, (y, t, c) in matches.items()
        if c < 0.95
    }
    if low_conf:
        with open(low_conf_path, "w", encoding="utf-8") as f:
            json.dump(low_conf, f, ensure_ascii=False, indent=2)
        logger.info("Saved %d low-confidence matches to %s", len(low_conf), low_conf_path)

    return stats, year_map


def reorganize_by_year(
    cleaned_dir: str,
    by_year_dir: str,
    year_map: dict,
) -> dict:
    """Re-organize cleaned TXT files into year-named subdirectories."""
    # Remove existing year folders
    if os.path.exists(by_year_dir):
        for entry in os.listdir(by_year_dir):
            entry_path = os.path.join(by_year_dir, entry)
            if os.path.isdir(entry_path):
                shutil.rmtree(entry_path)

    # Count per year
    year_counts: dict[str, int] = defaultdict(int)
    copied = 0
    missing_source = 0

    for fname, year in tqdm(year_map.items(), desc="Re-organizing", unit="file"):
        year_str = str(year) if year is not None else "Unknown"
        year_dir = os.path.join(by_year_dir, year_str)
        os.makedirs(year_dir, exist_ok=True)

        src = os.path.join(cleaned_dir, fname + ".txt")
        dst = os.path.join(year_dir, fname + ".txt")
        if os.path.exists(src):
            shutil.copy2(src, dst)
            copied += 1
            year_counts[year_str] += 1
        else:
            missing_source += 1

    logger.info("Copied %d files to %d year directories (%d missing sources)",
                copied, len(year_counts), missing_source)

    # Print year distribution summary
    print("\nYear distribution (top 20):")
    for year_str in sorted(year_counts.keys(), key=lambda y: year_counts[y], reverse=True)[:20]:
        print(f"  {year_str}: {year_counts[year_str]} files")

    return {"copied": copied, "missing_source": missing_source,
            "year_dirs": len(year_counts), "year_counts": dict(year_counts)}


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    base = Path(__file__).parent
    time_info = base / "timeinformation.txt"
    year_map_path = base / "output" / "metadata" / "year_map.json"
    cleaned_dir = base / "output" / "cleaned"
    by_year_dir = base / "output" / "by_year"

    # Step 1: Parse citations
    logger.info("=== Step 1: Parsing GB citations ===")
    title_year = parse_citations(str(time_info))

    # Step 2: Load filenames and match
    logger.info("=== Step 2: Matching citations to files ===")
    with open(year_map_path, encoding="utf-8") as f:
        year_map_old = json.load(f)
    filenames = list(year_map_old.keys())
    logger.info("Loaded %d filenames from year_map.json", len(filenames))

    matches = match_citations_to_files(title_year, filenames)

    logger.info("Matched %d / %d files (%.1f%%)",
                len(matches), len(filenames),
                100 * len(matches) / len(filenames))

    # Step 3: Update year_map.json
    logger.info("=== Step 3: Updating year_map.json ===")
    stats, year_map_new = update_year_map(str(year_map_path), matches)

    print("\nYear correction statistics:")
    print(f"  Total in year_map:   {stats['total_in_map']}")
    print(f"  Matched to citation: {stats['matched']}")
    print(f"    Added (was null):  {stats['added']}")
    print(f"    Changed (diff):    {stats['changed']}")
    print(f"    Unchanged (same):  {stats['unchanged']}")
    print(f"  Unmatched:           {stats['unmatched']}")

    # Step 4: Re-organize by_year
    logger.info("=== Step 4: Re-organizing output/by_year/ ===")
    reorg_stats = reorganize_by_year(
        str(cleaned_dir), str(by_year_dir), year_map_new)

    print(f"\nReorganization: {reorg_stats['copied']} files → "
          f"{reorg_stats['year_dirs']} year folders "
          f"(+ {reorg_stats['missing_source']} missing sources)")

    logger.info("Done. Next: regenerate catalog with 'python generate_catalog.py'")


if __name__ == "__main__":
    main()
