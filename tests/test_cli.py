import pytest

from tiny_search.cli import build_index, main


@pytest.fixture
def corpus(tmp_path):
    folder = tmp_path / "docs"
    (folder / "pets").mkdir(parents=True)
    (folder / "cat.txt").write_text("The cat sleeps on the sofa", encoding="utf-8")
    (folder / "pets" / "dog.md").write_text("A dog barks at the cat", encoding="utf-8")
    (folder / "bird.txt").write_text("A bird sings", encoding="utf-8")
    (folder / "image.png").write_bytes(b"\x89PNG")
    (folder / ".hidden.txt").write_text("secret cat", encoding="utf-8")
    return folder


@pytest.fixture
def index_file(corpus, tmp_path, capsys):
    path = tmp_path / "test.idx"
    assert main(["index", str(corpus), "--index", str(path)]) == 0
    capsys.readouterr()  # discard the output of the indexing step
    return path


def test_build_index_keeps_only_visible_text_files(corpus):
    index = build_index(corpus)

    assert set(index.doc_lengths) == {"bird.txt", "cat.txt", "pets/dog.md"}


def test_build_index_ignores_byte_order_mark(tmp_path):
    (tmp_path / "bom.txt").write_text("cat", encoding="utf-8-sig")

    assert build_index(tmp_path).get_postings("cat") == {"bom.txt": 1}


def test_index_command_reports_what_it_did(corpus, tmp_path, capsys):
    path = tmp_path / "test.idx"

    assert main(["index", str(corpus), "--index", str(path)]) == 0
    assert "Indexed 3 documents" in capsys.readouterr().out
    assert path.exists()


@pytest.mark.parametrize("ranker", ["bm25", "tfidf"])
def test_query_command_lists_matching_documents(index_file, capsys, ranker):
    code = main(["query", "cat", "sofa", "--index", str(index_file), "--ranker", ranker])

    lines = capsys.readouterr().out.splitlines()
    assert code == 0
    assert len(lines) == 2
    assert lines[0].endswith("cat.txt")  # matches both words
    assert lines[1].endswith("pets/dog.md")


def test_query_command_limits_results(index_file, capsys):
    main(["query", "cat", "--index", str(index_file), "--top-k", "1"])

    assert len(capsys.readouterr().out.splitlines()) == 1


def test_query_without_match(index_file, capsys):
    assert main(["query", "giraffe", "--index", str(index_file)]) == 0
    assert "No matching document" in capsys.readouterr().out


def test_query_rejects_top_k_below_one(index_file):
    with pytest.raises(SystemExit):
        main(["query", "cat", "--index", str(index_file), "--top-k", "0"])


def test_query_without_index(tmp_path, capsys):
    assert main(["query", "cat", "--index", str(tmp_path / "missing.idx")]) == 1
    assert "no index at" in capsys.readouterr().err


def test_query_with_corrupt_index(tmp_path, capsys):
    path = tmp_path / "broken.idx"
    path.write_text("not json", encoding="utf-8")

    assert main(["query", "cat", "--index", str(path)]) == 1
    assert "cannot read" in capsys.readouterr().err


def test_index_missing_folder(tmp_path, capsys):
    assert main(["index", str(tmp_path / "nowhere")]) == 1
    assert "is not a folder" in capsys.readouterr().err


def test_index_folder_without_documents(tmp_path, capsys):
    path = tmp_path / "test.idx"

    assert main(["index", str(tmp_path), "--index", str(path)]) == 1
    assert "no .txt or .md file" in capsys.readouterr().err
    assert not path.exists()


@pytest.fixture
def fake_model(monkeypatch):
    """Replace the real model: a text becomes (is about a cat, is about a bird)."""
    np = pytest.importorskip("numpy")
    from tiny_search import semantic

    def embed(texts):
        return np.array(
            [["cat" in t.lower() or "feline" in t, "bird" in t.lower()] for t in texts],
            dtype=float,
        )

    monkeypatch.setattr(semantic, "load_embedder", lambda *args: embed)


def test_semantic_query_matches_without_a_shared_word(corpus, tmp_path, capsys, fake_model):
    path = str(tmp_path / "test.idx")
    main(["index", str(corpus), "--index", path, "--embeddings"])
    capsys.readouterr()

    assert main(["query", "feline", "--index", path, "--ranker", "semantic"]) == 0
    assert capsys.readouterr().out.splitlines()[0].endswith("cat.txt")


def test_hybrid_query_puts_the_double_match_first(corpus, tmp_path, capsys, fake_model):
    path = str(tmp_path / "test.idx")
    main(["index", str(corpus), "--index", path, "--embeddings"])
    capsys.readouterr()

    assert main(["query", "cat", "sofa", "--index", path, "--ranker", "hybrid"]) == 0
    assert capsys.readouterr().out.splitlines()[0].endswith("cat.txt")


def test_hybrid_query_needs_vectors(index_file, capsys):
    assert main(["query", "cat", "--index", str(index_file), "--ranker", "hybrid"]) == 1
    assert "--embeddings" in capsys.readouterr().err


def test_indexing_without_embeddings_removes_stale_vectors(corpus, tmp_path, fake_model):
    path = tmp_path / "test.idx"
    main(["index", str(corpus), "--index", str(path), "--embeddings"])
    main(["index", str(corpus), "--index", str(path)])

    assert not (tmp_path / "test.idx.vectors.npz").exists()
