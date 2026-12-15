import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
np = pytest.importorskip("numpy")

from fastapi.testclient import TestClient  # noqa: E402

from tiny_search import InvertedIndex  # noqa: E402
from tiny_search.api import create_app  # noqa: E402
from tiny_search.semantic import VectorIndex  # noqa: E402


@pytest.fixture
def index_path(tmp_path):
    index = InvertedIndex()
    index.add_document("cat", "the cat sleeps on the sofa")
    index.add_document("dog", "a dog barks at the cat")
    path = tmp_path / "t.idx"
    index.save(path)
    return path


@pytest.fixture
def client(index_path):
    return TestClient(create_app(str(index_path)))


def test_health_reports_documents_and_available_rankers(client):
    body = client.get("/health").json()

    assert body == {"status": "ok", "documents": 2, "rankers": ["bm25", "tfidf"]}


def test_search_returns_ranked_hits(client):
    response = client.get("/search", params={"q": "sleeps"})

    assert response.status_code == 200
    body = response.json()
    assert body["query"] == "sleeps"
    assert body["ranker"] == "bm25"
    assert [(h["rank"], h["doc_id"]) for h in body["results"]] == [(1, "cat")]
    assert body["results"][0]["score"] > 0


def test_search_respects_top_k_and_ranker(client):
    body = client.get("/search", params={"q": "cat", "top_k": 1, "ranker": "tfidf"}).json()

    assert body["ranker"] == "tfidf"
    assert len(body["results"]) == 1


def test_no_match_gives_an_empty_list(client):
    response = client.get("/search", params={"q": "zebra"})

    assert response.status_code == 200
    assert response.json()["results"] == []


@pytest.mark.parametrize(
    "params",
    [{}, {"q": ""}, {"q": "cat", "top_k": 0}, {"q": "cat", "top_k": 101}, {"q": "cat", "ranker": "magic"}],
)
def test_bad_parameters_are_rejected(client, params):
    assert client.get("/search", params=params).status_code == 422


def test_semantic_without_vectors_is_a_conflict(client):
    response = client.get("/search", params={"q": "cat", "ranker": "semantic"})

    assert response.status_code == 409


def test_semantic_with_vectors(index_path, monkeypatch):
    def embed(texts):
        return np.array([[1.0, 0.0] if "cat" in t else [0.0, 1.0] for t in texts])

    VectorIndex.build({"cat": "cat", "dog": "dog"}, embed, "fake").save(f"{index_path}.vectors.npz")
    from tiny_search import semantic

    monkeypatch.setattr(semantic, "load_embedder", lambda *args: embed)
    client = TestClient(create_app(str(index_path)))

    assert "hybrid" in client.get("/health").json()["rankers"]
    body = client.get("/search", params={"q": "cat", "ranker": "semantic"}).json()
    assert body["results"][0]["doc_id"] == "cat"


def test_missing_index_fails_at_startup(tmp_path):
    with pytest.raises(FileNotFoundError):
        create_app(str(tmp_path / "nope.idx"))
