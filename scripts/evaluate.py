"""Compare the rankers on SciFact. Run scripts/download_scifact.py first.

The semantic and hybrid rows need `pip install -e ".[semantic]"`. Embedding the
whole corpus takes a few minutes on a laptop CPU.
"""

import sys
from pathlib import Path

from tiny_search import search_bm25, search_tfidf
from tiny_search.evaluation import evaluate, index_corpus, load_corpus, load_qrels, load_queries
from tiny_search.hybrid import reciprocal_rank_fusion

DATA = Path(__file__).resolve().parent.parent / "data" / "scifact"
K = 10
# How many results of each ranker the hybrid search merges.
CANDIDATES = 100


def main() -> int:
    if not (DATA / "corpus.jsonl").is_file():
        print("Dataset missing, run scripts/download_scifact.py first", file=sys.stderr)
        return 1

    index = index_corpus(DATA / "corpus.jsonl")
    queries = load_queries(DATA / "queries.jsonl")
    qrels = load_qrels(DATA / "qrels" / "test.tsv")
    print(f"{index.num_documents} documents, {len(qrels)} test queries\n")

    def ids(results):
        return [doc_id for doc_id, _ in results]

    rankers = {
        "TF-IDF": lambda query: ids(search_tfidf(index, query, top_k=K)),
        "BM25": lambda query: ids(search_bm25(index, query, top_k=K)),
    }

    try:
        from tiny_search.semantic import VectorIndex, load_embedder

        embed = load_embedder()
        print("Embedding the corpus...\n", flush=True)
        vectors = VectorIndex.build(load_corpus(DATA / "corpus.jsonl"), embed)
    except ImportError:
        print('Semantic rankers skipped: pip install -e ".[semantic]"\n')
    else:
        rankers["Semantic"] = lambda query: ids(vectors.search(query, embed, top_k=K))
        rankers["Hybrid"] = lambda query: ids(
            reciprocal_rank_fusion(
                [
                    ids(search_bm25(index, query, top_k=CANDIDATES)),
                    ids(vectors.search(query, embed, top_k=CANDIDATES)),
                ],
                top_k=K,
            )
        )

    header = None
    for name, search in rankers.items():
        metrics = evaluate(search, queries, qrels, k=K)
        if header is None:
            header = list(metrics)
            print(f"{'ranker':<10}" + "".join(f"{metric:>12}" for metric in header))
        print(f"{name:<10}" + "".join(f"{metrics[metric]:>12.3f}" for metric in header))
    return 0


if __name__ == "__main__":
    sys.exit(main())
