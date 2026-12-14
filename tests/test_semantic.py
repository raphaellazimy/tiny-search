import pytest

np = pytest.importorskip("numpy")

from tiny_search.semantic import VectorIndex  # noqa: E402

# A fake model with hand-picked 2D vectors: no download, predictable results.
VECTORS = {
    "cat": [1.0, 0.0],
    "kitten": [2.0, 0.6],
    "car": [0.0, 3.0],
    "feline": [1.0, 0.05],
}


def fake_embed(texts):
    return np.array([VECTORS[text] for text in texts])


@pytest.fixture
def index():
    return VectorIndex.build({"d1": "car", "d2": "cat", "d3": "kitten"}, fake_embed, "fake")


def test_search_ranks_by_direction_not_by_length(index):
    results = index.search("feline", fake_embed)

    assert [doc_id for doc_id, _ in results] == ["d2", "d3", "d1"]


def test_identical_direction_has_similarity_one(index):
    [(doc_id, score)] = index.search("cat", fake_embed, top_k=1)

    assert doc_id == "d2"
    assert score == pytest.approx(1.0)


def test_save_and_load_give_the_same_results(index, tmp_path):
    path = tmp_path / "vectors.npz"
    index.save(path)
    loaded = VectorIndex.load(path)

    assert loaded.model_name == "fake"
    # Scores are compared approximately: normalizing again on load may change
    # the last digit of a float.
    expected = index.search("feline", fake_embed)
    results = loaded.search("feline", fake_embed)
    assert [doc_id for doc_id, _ in results] == [doc_id for doc_id, _ in expected]
    assert [score for _, score in results] == pytest.approx([score for _, score in expected])


def test_build_needs_at_least_one_document():
    with pytest.raises(ValueError):
        VectorIndex.build({}, fake_embed)


def test_one_vector_per_document_is_required():
    with pytest.raises(ValueError):
        VectorIndex(["a", "b"], np.array([[1.0, 0.0]]), "fake")
