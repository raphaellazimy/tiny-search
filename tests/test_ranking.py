import math

import pytest

from tiny_search.index import InvertedIndex
from tiny_search.ranking import search_tfidf


def build_index(docs: dict[str, str]) -> InvertedIndex:
    index = InvertedIndex()
    for doc_id, text in docs.items():
        index.add_document(doc_id, text)
    return index


@pytest.fixture
def index() -> InvertedIndex:
    return build_index(
        {
            "cats": "cat cat cat sleeps",
            "pets": "cat dog",
            "dogs": "dog barks loudly",
        }
    )


def test_tfidf_score_matches_formula(index):
    # "cat" appears in 2 of the 3 documents, 3 times in "cats".
    results = dict(search_tfidf(index, "cat"))

    assert results["cats"] == pytest.approx((1 + math.log(3)) * math.log(3 / 2))
    assert results["pets"] == pytest.approx(math.log(3 / 2))


def test_tfidf_only_returns_matching_documents(index):
    assert [doc_id for doc_id, _ in search_tfidf(index, "cat")] == ["cats", "pets"]


def test_tfidf_rare_term_weighs_more(index):
    # "barks" is in 1 document, "cat" in 2: "dogs" beats "pets".
    ranking = [doc_id for doc_id, _ in search_tfidf(index, "cat barks")]

    assert ranking.index("dogs") < ranking.index("pets")


def test_query_is_tokenized_like_documents(index):
    assert search_tfidf(index, "The CAT!") == search_tfidf(index, "cat")


@pytest.mark.parametrize("query", ["", "the", "giraffe"])
def test_query_without_known_terms_returns_nothing(index, query):
    assert search_tfidf(index, query) == []


def test_empty_index_returns_nothing():
    assert search_tfidf(InvertedIndex(), "cat") == []


def test_ties_are_broken_by_doc_id():
    index = build_index({"b": "cat", "a": "cat", "c": "dog"})

    assert [doc_id for doc_id, _ in search_tfidf(index, "cat")] == ["a", "b"]


def test_top_k_limits_results(index):
    assert len(search_tfidf(index, "cat dog", top_k=2)) == 2


def test_top_k_must_be_positive(index):
    with pytest.raises(ValueError):
        search_tfidf(index, "cat", top_k=0)
