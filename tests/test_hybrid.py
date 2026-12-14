import pytest

from tiny_search.hybrid import reciprocal_rank_fusion


def test_score_is_the_sum_of_reciprocal_positions():
    result = dict(reciprocal_rank_fusion([["a", "b"], ["b"]], k=60))

    assert result["a"] == pytest.approx(1 / 61)
    assert result["b"] == pytest.approx(1 / 62 + 1 / 61)


def test_document_found_by_both_rankings_comes_first():
    keyword = ["only_keyword", "both", "x"]
    semantic = ["only_semantic", "both", "y"]

    assert reciprocal_rank_fusion([keyword, semantic])[0][0] == "both"


def test_one_empty_ranking_keeps_the_order_of_the_other():
    result = reciprocal_rank_fusion([[], ["b", "a", "c"]])

    assert [doc_id for doc_id, _ in result] == ["b", "a", "c"]


def test_ties_are_broken_by_doc_id_and_top_k_applies():
    result = reciprocal_rank_fusion([["b"], ["a"]], top_k=1)

    assert [doc_id for doc_id, _ in result] == ["a"]


def test_top_k_must_be_positive():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([["a"]], top_k=0)
