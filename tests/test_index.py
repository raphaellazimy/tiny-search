import pytest

from tiny_search.index import InvertedIndex


@pytest.fixture
def index():
    idx = InvertedIndex()
    idx.add_document("d1", "The cat sat on the mat")
    idx.add_document("d2", "The dog chased the cat, the cat ran")
    return idx


def test_postings_store_term_frequencies(index):
    assert index.get_postings("cat") == {"d1": 1, "d2": 2}
    assert index.get_postings("dog") == {"d2": 1}


def test_unknown_term_has_no_postings(index):
    assert index.get_postings("zebra") == {}
    assert index.document_frequency("zebra") == 0


def test_lookup_does_not_add_unknown_terms(index):
    index.get_postings("zebra")
    assert "zebra" not in index.postings


def test_stopwords_are_not_indexed(index):
    assert index.get_postings("the") == {}


def test_document_statistics(index):
    # d1 -> cat sat mat (3 terms), d2 -> dog chased cat cat ran (5 terms)
    assert index.num_documents == 2
    assert index.document_frequency("cat") == 2
    assert index.doc_lengths == {"d1": 3, "d2": 5}
    assert index.average_document_length == 4.0


def test_empty_index():
    index = InvertedIndex()
    assert index.num_documents == 0
    assert index.average_document_length == 0.0


def test_empty_document_is_counted():
    index = InvertedIndex()
    index.add_document("empty", "")
    assert index.num_documents == 1
    assert index.doc_lengths["empty"] == 0


def test_duplicate_id_is_rejected(index):
    with pytest.raises(ValueError):
        index.add_document("d1", "another text")
    # the rejected document must not have changed the index
    assert index.get_postings("another") == {}


def test_save_and_load_round_trip(index, tmp_path):
    path = tmp_path / "index.json"
    index.save(path)
    loaded = InvertedIndex.load(path)
    assert loaded.postings == index.postings
    assert loaded.doc_lengths == index.doc_lengths


def test_loaded_index_can_still_grow(index, tmp_path):
    path = tmp_path / "index.json"
    index.save(path)
    loaded = InvertedIndex.load(path)
    loaded.add_document("d3", "a new cat")
    assert loaded.document_frequency("cat") == 3


def test_load_rejects_unknown_format(tmp_path):
    path = tmp_path / "index.json"
    path.write_text('{"version": 999}', encoding="utf-8")
    with pytest.raises(ValueError):
        InvertedIndex.load(path)
