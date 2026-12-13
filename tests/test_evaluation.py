import json

import pytest

from tiny_search.evaluation import (
    evaluate,
    index_corpus,
    load_qrels,
    load_queries,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


def test_precision_counts_relevant_results_in_the_top_k():
    assert precision_at_k(["a", "b", "c", "d"], {"a", "c", "d"}, k=2) == 0.5


def test_precision_divides_by_k_even_with_fewer_results():
    assert precision_at_k(["a"], {"a"}, k=10) == 0.1


def test_recall_is_the_share_of_relevant_documents_found():
    assert recall_at_k(["a", "b", "c"], {"a", "c", "z", "y"}, k=3) == 0.5


@pytest.mark.parametrize("metric", [precision_at_k, recall_at_k])
def test_k_must_be_positive(metric):
    with pytest.raises(ValueError):
        metric(["a"], {"a"}, k=0)


def test_recall_needs_a_relevant_document():
    with pytest.raises(ValueError):
        recall_at_k(["a"], set(), k=1)


def test_reciprocal_rank_uses_the_first_relevant_result():
    assert reciprocal_rank(["x", "y", "a", "b"], {"a", "b"}) == pytest.approx(1 / 3)


def test_reciprocal_rank_is_zero_without_a_hit():
    assert reciprocal_rank(["x", "y"], {"a"}) == 0.0


def test_evaluate_averages_over_judged_queries():
    queries = {"q1": "first", "q2": "second", "unjudged": "ignored"}
    qrels = {"q1": {"a"}, "q2": {"b"}}
    results = {"first": ["a", "x"], "second": []}

    metrics = evaluate(results.__getitem__, queries, qrels, k=2)

    # q1: P=0.5, recall=1, RR=1. q2 has no result and counts as 0.
    assert metrics == {"P@2": 0.25, "Recall@2": 0.5, "MRR@2": 0.5}


def test_evaluate_ignores_results_after_k():
    metrics = evaluate(lambda _: ["x", "a"], {"q": "query"}, {"q": {"a"}}, k=1)
    assert metrics["MRR@1"] == 0.0


def test_evaluate_rejects_empty_qrels():
    with pytest.raises(ValueError):
        evaluate(lambda _: [], {}, {})


def test_index_corpus_includes_titles(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    records = [{"_id": "1", "title": "Penguins", "text": "They swim."}]
    corpus.write_text("\n".join(map(json.dumps, records)) + "\n", encoding="utf-8")

    index = index_corpus(corpus)

    assert index.num_documents == 1
    assert index.get_postings("penguins") == {"1": 1}


def test_load_queries(tmp_path):
    path = tmp_path / "queries.jsonl"
    path.write_text('{"_id": "7", "text": "cold birds"}\n\n', encoding="utf-8")
    assert load_queries(path) == {"7": "cold birds"}


def test_load_qrels_keeps_only_positive_judgments(tmp_path):
    path = tmp_path / "test.tsv"
    path.write_text(
        "query-id\tcorpus-id\tscore\n1\ta\t1\n1\tb\t0\n1\tc\t2\n2\td\t0\n",
        encoding="utf-8",
    )
    assert load_qrels(path) == {"1": {"a", "c"}}
