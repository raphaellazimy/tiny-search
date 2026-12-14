"""Hybrid search: combine a keyword ranking and a semantic ranking.

BM25 scores and cosine similarities are on unrelated scales, so adding them
makes no sense. Reciprocal Rank Fusion (Cormack et al., 2009) ignores the
scores and only looks at positions.
"""

from collections.abc import Sequence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], top_k: int = 10, k: int = 60
) -> list[tuple[str, float]]:
    """Merge several rankings (lists of doc ids, best first) into one.

    score(doc) = sum over the rankings containing doc of 1 / (k + position)

    A document placed well by both rankers beats one placed well by only one.
    `k` flattens the curve: with k=60, being 1st instead of 2nd matters little.
    60 is the value used in the original paper.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    scores: dict[str, float] = {}
    for ranking in rankings:
        for position, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1 / (k + position)
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ranked[:top_k]
