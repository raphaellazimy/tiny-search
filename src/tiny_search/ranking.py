"""Rank the documents of an inverted index against a query.

A search returns a list of (doc_id, score) pairs, best first. Only documents
containing at least one query term are scored: we walk the postings of each
query term and add up the contributions per document.
"""

import math

from .index import InvertedIndex
from .tokenizer import tokenize


def search_tfidf(index: InvertedIndex, query: str, top_k: int = 10) -> list[tuple[str, float]]:
    """Rank documents with TF-IDF.

    score(doc) = sum over query terms of (1 + ln tf) * ln(N / df)

    - tf: occurrences of the term in the document. The log dampens it: ten
      occurrences are better than one, but not ten times better.
    - N / df: total documents over documents containing the term, so rare
      terms weigh more. A term present everywhere has a weight of 0.
    """
    scores: dict[str, float] = {}
    for term in tokenize(query):
        postings = index.get_postings(term)
        if not postings:
            continue
        idf = math.log(index.num_documents / len(postings))
        for doc_id, tf in postings.items():
            scores[doc_id] = scores.get(doc_id, 0.0) + (1 + math.log(tf)) * idf
    return _best(scores, top_k)


def search_bm25(
    index: InvertedIndex,
    query: str,
    top_k: int = 10,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[str, float]]:
    """Rank documents with Okapi BM25.

    score(doc) = sum over query terms of
        idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / average_length))

    Two improvements over TF-IDF:
    - saturation: the tf part grows with tf but never exceeds k1 + 1;
      a larger k1 makes it saturate more slowly.
    - length normalization: a match in a long document counts less than in a
      short one. b=0 turns this off, b=1 applies it fully.

    idf = ln(1 + (N - df + 0.5) / (df + 0.5)), the variant used by Lucene,
    which stays positive even for a term present in most documents.
    """
    scores: dict[str, float] = {}
    average_length = index.average_document_length
    for term in tokenize(query):
        postings = index.get_postings(term)
        if not postings:
            continue
        df = len(postings)
        idf = math.log(1 + (index.num_documents - df + 0.5) / (df + 0.5))
        for doc_id, tf in postings.items():
            length_norm = 1 - b + b * index.doc_lengths[doc_id] / average_length
            term_score = idf * tf * (k1 + 1) / (tf + k1 * length_norm)
            scores[doc_id] = scores.get(doc_id, 0.0) + term_score
    return _best(scores, top_k)


def _best(scores: dict[str, float], top_k: int) -> list[tuple[str, float]]:
    """Return the `top_k` highest scores; ties are broken by doc_id."""
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    return ranked[:top_k]
