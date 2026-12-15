import numpy as np
import pytest

from tiny_search import InvertedIndex
from tiny_search.searcher import Searcher
from tiny_search.semantic import VectorIndex


@pytest.fixture
def index():
    index = InvertedIndex()
    index.add_document("cat", "the cat sleeps on the sofa")
    index.add_document("dog", "a dog barks at the cat")
    return index


def fake_embed(texts):
    # Hand-made 2D vectors: "pet" texts point one way, anything else the other.
    return np.array([[1.0, 0.0] if "cat" in t or "dog" in t else [0.0, 1.0] for t in texts])


def test_keyword_rankers_work_without_vectors(index):
    searcher = Searcher(index)

    assert not searcher.has_vectors
    assert [d for d, _ in searcher.search("sleeps", "bm25")] == ["cat"]
    assert [d for d, _ in searcher.search("sleeps", "tfidf")] == ["cat"]


def test_unknown_ranker_is_rejected(index):
    with pytest.raises(ValueError, match="unknown ranker"):
        Searcher(index).search("cat", "magic")


def test_semantic_needs_vectors(index):
    with pytest.raises(ValueError, match="no vectors"):
        Searcher(index).search("cat", "semantic")


def test_semantic_and_hybrid_use_the_vectors(index):
    vectors = VectorIndex.build({"cat": "cat", "dog": "dog", "bird": "bird"}, fake_embed, "fake")
    searcher = Searcher(index, vectors, fake_embed)

    semantic = searcher.search("cat", "semantic", top_k=3)
    hybrid = searcher.search("cat", "hybrid", top_k=3)

    assert {d for d, _ in semantic[:2]} == {"cat", "dog"}
    assert hybrid[0][0] == "cat"  # first for BM25 and tied-first for the vectors


def test_load_reads_index_and_vectors(index, tmp_path):
    path = tmp_path / "t.idx"
    index.save(path)
    assert not Searcher.load(path).has_vectors

    VectorIndex.build({"cat": "cat", "dog": "dog"}, fake_embed, "fake").save(f"{path}.vectors.npz")
    assert Searcher.load(path).has_vectors
