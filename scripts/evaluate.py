"""Compare the rankers on SciFact. Run scripts/download_scifact.py first."""

import sys
from pathlib import Path

from tiny_search import search_bm25, search_tfidf
from tiny_search.evaluation import evaluate, index_corpus, load_qrels, load_queries

DATA = Path(__file__).resolve().parent.parent / "data" / "scifact"
K = 10


def main() -> int:
    if not (DATA / "corpus.jsonl").is_file():
        print("Dataset missing, run scripts/download_scifact.py first", file=sys.stderr)
        return 1

    index = index_corpus(DATA / "corpus.jsonl")
    queries = load_queries(DATA / "queries.jsonl")
    qrels = load_qrels(DATA / "qrels" / "test.tsv")
    print(f"{index.num_documents} documents, {len(qrels)} test queries\n")

    header = None
    for name, ranker in [("TF-IDF", search_tfidf), ("BM25", search_bm25)]:

        def search(query, ranker=ranker):
            return [doc_id for doc_id, _ in ranker(index, query, top_k=K)]

        metrics = evaluate(search, queries, qrels, k=K)
        if header is None:
            header = list(metrics)
            print(f"{'ranker':<8}" + "".join(f"{metric:>12}" for metric in header))
        print(f"{name:<8}" + "".join(f"{metrics[metric]:>12.3f}" for metric in header))
    return 0


if __name__ == "__main__":
    sys.exit(main())
