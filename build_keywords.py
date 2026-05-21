#!/usr/bin/env python3
"""TF-IDF keyword extraction for Chinese academic texts.

Uses jieba segmentation + sklearn TfidfVectorizer to assign
5 topic keywords per document and build a global keyword pool.
"""

import argparse
import json
import logging
import os
import re
import time
from pathlib import Path

import jieba
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from tqdm import tqdm

from utils import load_stop_words

logger = logging.getLogger("build_keywords")

RE_WHITESPACE = re.compile(r"\s+")


def preprocess_text(text: str) -> str:
    """Minimal preprocessing: remove excessive whitespace, keep CJK + meaningful chars."""
    text = RE_WHITESPACE.sub(" ", text)
    return text.strip()


def jieba_tokenizer(text: str, stop_words: set[str]) -> list[str]:
    """Tokenize Chinese text with jieba, filtering stop words and short tokens."""
    tokens = jieba.cut(text)
    result: list[str] = []
    for token in tokens:
        token = token.strip()
        if len(token) < 2:
            continue
        if token in stop_words:
            continue
        # Filter pure numbers and pure punctuation
        if token.isdigit():
            continue
        if re.match(r"^[\d\.\-\+\*/,;:!?()（）\[\]{}<>%=]+$", token):
            continue
        result.append(token)
    return result


def build_jieba_tokenizer_fn(stop_words: set[str]):
    """Return a callable tokenizer for TfidfVectorizer."""
    return lambda text: jieba_tokenizer(text, stop_words)


def extract_keywords(
    input_dir: str,
    data_dir: str,
    max_features: int = 50000,
    max_df: float = 0.7,
    min_df: int = 3,
) -> tuple[dict, list[dict]]:
    """Extract top-5 keywords per document using TF-IDF.

    Returns (keyword_pool, per_doc_keywords).
    """
    stop_words = load_stop_words(data_dir)

    # Load all documents
    txt_paths = sorted(Path(input_dir).glob("*.txt"))
    if not txt_paths:
        logger.warning("No TXT files found in %s", input_dir)
        return {}, []

    corpus: list[str] = []
    file_names: list[str] = []
    doc_lengths: list[int] = []

    logger.info("Loading %d documents...", len(txt_paths))
    for p in tqdm(txt_paths, desc="Loading", unit="doc"):
        with open(p, encoding="utf-8") as f:
            text = f.read()
        text = preprocess_text(text)
        corpus.append(text)
        file_names.append(p.stem)
        doc_lengths.append(len(text))

    # Adjust min_df for small corpora
    effective_min_df = min(2, len(corpus) - 1) if min_df > len(corpus) else min_df

    logger.info("Running TF-IDF on %d documents...", len(corpus))
    start = time.time()

    tokenizer_fn = build_jieba_tokenizer_fn(stop_words)
    vectorizer = TfidfVectorizer(
        tokenizer=tokenizer_fn,
        max_features=max_features,
        max_df=max_df,
        min_df=effective_min_df,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )

    try:
        tfidf_matrix = vectorizer.fit_transform(corpus)
    except ValueError as e:
        logger.error("TF-IDF failed: %s. Trying with lower min_df...", e)
        vectorizer = TfidfVectorizer(
            tokenizer=tokenizer_fn,
            max_features=max_features,
            max_df=max_df,
            min_df=1,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )
        tfidf_matrix = vectorizer.fit_transform(corpus)

    elapsed = time.time() - start
    logger.info("TF-IDF complete in %.1fs. Matrix shape: %s", elapsed, tfidf_matrix.shape)

    feature_names = vectorizer.get_feature_names_out()

    # Extract top 5 keywords per document
    per_doc_keywords: list[dict] = []
    keyword_doc_freq: dict[str, int] = {}

    for i in tqdm(range(tfidf_matrix.shape[0]), desc="Extracting keywords", unit="doc"):
        row = tfidf_matrix[i]
        if row.nnz == 0:
            per_doc_keywords.append(
                {"filename": file_names[i], "keywords": [], "scores": []}
            )
            continue

        # Get top 5 indices sorted by TF-IDF score
        row_coo = row.tocoo()
        top_indices = np.argsort(row_coo.data)[-5:][::-1]
        top_feature_indices = row_coo.col[top_indices]
        top_scores = row_coo.data[top_indices]

        keywords = []
        scores = []
        for idx, score in zip(top_feature_indices, top_scores):
            term = feature_names[idx]
            keywords.append(term)
            scores.append(float(score))
            keyword_doc_freq[term] = keyword_doc_freq.get(term, 0) + 1

        per_doc_keywords.append(
            {
                "filename": file_names[i],
                "keywords": keywords,
                "scores": scores,
            }
        )

    # Build global keyword pool sorted by document frequency
    pool = sorted(
        [{"term": k, "doc_frequency": v} for k, v in keyword_doc_freq.items()],
        key=lambda x: x["doc_frequency"],
        reverse=True,
    )

    keyword_pool = {
        "total_docs": len(corpus),
        "pool_size": len(pool),
        "pool": pool,
    }

    return keyword_pool, per_doc_keywords


def save_results(
    keyword_pool: dict,
    per_doc_keywords: list[dict],
    output_dir: str,
) -> None:
    """Save keyword pool and per-document keywords to JSON files."""
    os.makedirs(output_dir, exist_ok=True)

    pool_path = os.path.join(output_dir, "keyword_pool.json")
    with open(pool_path, "w", encoding="utf-8") as f:
        json.dump(keyword_pool, f, ensure_ascii=False, indent=2)
    logger.info("Keyword pool saved to %s", pool_path)

    docs_path = os.path.join(output_dir, "keywords_per_doc.json")
    with open(docs_path, "w", encoding="utf-8") as f:
        json.dump(per_doc_keywords, f, ensure_ascii=False, indent=2)
    logger.info("Per-document keywords saved to %s", docs_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="TF-IDF keyword extraction for Chinese academic texts"
    )
    parser.add_argument("--input-dir", default="output_clean", help="Directory with cleaned TXT files")
    parser.add_argument("--output-dir", default="output_metadata", help="Directory for keyword output")
    parser.add_argument("--data-dir", default="data", help="Directory with stop_words.txt")
    parser.add_argument("--max-features", type=int, default=50000)
    parser.add_argument("--max-df", type=float, default=0.7)
    parser.add_argument("--min-df", type=int, default=3)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    keyword_pool, per_doc_keywords = extract_keywords(
        input_dir=args.input_dir,
        data_dir=args.data_dir,
        max_features=args.max_features,
        max_df=args.max_df,
        min_df=args.min_df,
    )

    save_results(keyword_pool, per_doc_keywords, args.output_dir)

    # Print top 20 keywords
    print("\nTop 20 topic keywords by document frequency:")
    for item in keyword_pool["pool"][:20]:
        print(f"  {item['term']}: {item['doc_frequency']} docs")


if __name__ == "__main__":
    main()
