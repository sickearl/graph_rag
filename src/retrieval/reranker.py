"""BM25 reranker for retrieved chunks."""

from __future__ import annotations

from typing import Any

from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> list[str]:
    """Simple tokenizer for BM25 (lowercase, split on non-word chars)."""
    import re
    return re.findall(r"\w+", text.lower())


def rerank(
    query: str,
    candidates: list[dict[str, Any]],
    final_k: int = 5,
) -> list[dict[str, Any]]:
    """Rerank candidates using BM25 over chunk content.

    Combines the original vector similarity score with a normalized
    BM25 score to produce a final ranking.

    Args:
        query: The user's query text.
        candidates: List of chunk dicts (must have 'content' and 'score').
        final_k: Number of results to return.

    Returns:
        Top-k candidates, sorted by combined score.
    """
    if not candidates:
        return []

    if len(candidates) == 1:
        return candidates[:final_k]

    tokenized_corpus = [_tokenize(c["content"]) for c in candidates]
    tokenized_query = _tokenize(query)

    if not tokenized_query or all(len(doc) == 0 for doc in tokenized_corpus):
        return sorted(candidates, key=lambda c: c.get("score", 0.0), reverse=True)[:final_k]

    bm25 = BM25Okapi(tokenized_corpus)
    bm25_scores = bm25.get_scores(tokenized_query)

    max_bm25 = max(bm25_scores) if bm25_scores.any() else 1.0
    if max_bm25 == 0:
        max_bm25 = 1.0

    for i, candidate in enumerate(candidates):
        normalized_bm25 = bm25_scores[i] / max_bm25
        vector_score = candidate.get("score", 0.0)
        candidate["combined_score"] = 0.5 * vector_score + 0.5 * normalized_bm25

    candidates.sort(key=lambda c: c.get("combined_score", 0.0), reverse=True)
    return candidates[:final_k]
