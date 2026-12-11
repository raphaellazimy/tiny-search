import math

import pytest

from tiny_search.index import InvertedIndex
from tiny_search.ranking import search_bm25, search_tfidf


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


def test_bm25_score_matches_formula(index):
    # lengths: cats=4, pets=2, dogs=3, so the average is 3. "cat": df=2, N=3.
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    length_norm = 1 - 0.75 + 0.75 * 4 / 3

    results = dict(search_bm25(index, "cat"))

    assert results["cats"] == pytest.approx(idf * 3 * 2.5 / (3 + 1.5 * length_norm))


def test_bm25_prefers_shorter_document():
    index = build_index({"long": "cat dog bird fish horse", "short": "cat dog"})

    assert [doc_id for doc_id, _ in search_bm25(index, "cat")] == ["short", "long"]


def test_bm25_without_length_normalization_ignores_length():
    index = build_index({"long": "cat dog bird fish horse", "short": "cat dog"})

    results = dict(search_bm25(index, "cat", b=0))

    assert results["long"] == pytest.approx(results["short"])


def test_bm25_term_frequency_saturates():
    index = build_index({"once": "cat", "many": "cat " * 100})
    scores = dict(search_bm25(index, "cat", b=0, k1=1.5))

    # 100 occurrences are worth less than (k1 + 1) times a single one.
    assert scores["once"] < scores["many"] < 2.5 * scores["once"]


def test_bm25_common_term_keeps_a_positive_score():
    index = build_index({"a": "cat", "b": "cat"})

    assert all(score > 0 for _, score in search_bm25(index, "cat"))


@pytest.mark.parametrize("query", ["", "the", "giraffe"])
def test_bm25_query_without_known_terms_returns_nothing(index, query):
    assert search_bm25(index, query) == []
