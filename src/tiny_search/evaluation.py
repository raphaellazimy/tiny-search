"""Measure ranking quality on a test collection.

A test collection has three parts: documents, queries, and relevance
judgments ("qrels") saying which documents answer each query. A ranker is
scored by comparing what it returns with those judgments.

Files are expected in the BEIR layout (https://github.com/beir-cellar/beir):

    corpus.jsonl    {"_id": ..., "title": ..., "text": ...}
    queries.jsonl   {"_id": ..., "text": ...}
    qrels/test.tsv  query-id <tab> corpus-id <tab> score, with a header line
"""

import csv
import json
from collections.abc import Callable, Sequence
from pathlib import Path

from .index import InvertedIndex


def precision_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Share of the top `k` results that are relevant.

    Always divided by `k`: returning fewer than `k` results is not rewarded.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    return sum(doc_id in relevant for doc_id in ranked[:k]) / k


def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Share of the relevant documents found in the top `k` results."""
    if k < 1:
        raise ValueError("k must be at least 1")
    if not relevant:
        raise ValueError("recall is undefined without relevant documents")
    return sum(doc_id in relevant for doc_id in ranked[:k]) / len(relevant)


def reciprocal_rank(ranked: Sequence[str], relevant: set[str]) -> float:
    """1 / position of the first relevant result, or 0 if there is none."""
    for position, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            return 1 / position
    return 0.0


def evaluate(
    search: Callable[[str], Sequence[str]],
    queries: dict[str, str],
    qrels: dict[str, set[str]],
    k: int = 10,
) -> dict[str, float]:
    """Average the metrics over every query that has a relevance judgment.

    `search` takes a query text and returns document ids, best first. Only the
    top `k` are looked at, so the last metric is MRR@k. A query with no result
    counts as 0 instead of being skipped.
    """
    if not qrels:
        raise ValueError("no relevance judgment to evaluate against")

    precision = recall = mrr = 0.0
    for query_id, relevant in qrels.items():
        ranked = list(search(queries[query_id]))[:k]
        precision += precision_at_k(ranked, relevant, k)
        recall += recall_at_k(ranked, relevant, k)
        mrr += reciprocal_rank(ranked, relevant)

    count = len(qrels)
    return {
        f"P@{k}": precision / count,
        f"Recall@{k}": recall / count,
        f"MRR@{k}": mrr / count,
    }


def load_corpus(path: str | Path) -> dict[str, str]:
    """Return {doc_id: title and text} from a `corpus.jsonl` file."""
    return {
        record["_id"]: f"{record.get('title', '')} {record['text']}"
        for record in _read_jsonl(path)
    }


def index_corpus(path: str | Path) -> InvertedIndex:
    """Build an index from a `corpus.jsonl` file."""
    index = InvertedIndex()
    for doc_id, text in load_corpus(path).items():
        index.add_document(doc_id, text)
    return index


def load_queries(path: str | Path) -> dict[str, str]:
    """Return {query_id: text} from a `queries.jsonl` file."""
    return {record["_id"]: record["text"] for record in _read_jsonl(path)}


def load_qrels(path: str | Path) -> dict[str, set[str]]:
    """Return {query_id: relevant doc ids}; a score of 0 means not relevant."""
    qrels: dict[str, set[str]] = {}
    with open(path, encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            if int(row["score"]) > 0:
                qrels.setdefault(row["query-id"], set()).add(row["corpus-id"])
    return qrels


def _read_jsonl(path: str | Path):
    """Yield one object per non-empty line, without loading the whole file."""
    with open(path, encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)
