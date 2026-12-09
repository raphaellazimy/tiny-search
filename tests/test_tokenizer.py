from tiny_search.tokenizer import STOPWORDS, strip_accents, tokenize


def test_lowercases_and_splits_on_punctuation():
    assert tokenize("Hello, World!") == ["hello", "world"]


def test_removes_stopwords():
    assert tokenize("The cat is on the mat") == ["cat", "mat"]


def test_can_keep_stopwords():
    assert tokenize("the cat", remove_stopwords=False) == ["the", "cat"]


def test_strips_accents():
    assert strip_accents("café Zoë") == "cafe Zoe"
    assert tokenize("Café") == ["cafe"]


def test_keeps_duplicates_for_term_frequency():
    assert tokenize("data data science") == ["data", "data", "science"]


def test_numbers_are_tokens():
    assert tokenize("Python 3.12") == ["python", "3", "12"]


def test_underscore_and_hyphen_split_words():
    assert tokenize("foo_bar well-known") == ["foo", "bar", "well", "known"]


def test_empty_and_only_punctuation():
    assert tokenize("") == []
    assert tokenize("!!! ... ???") == []


def test_stopwords_are_lowercase_ascii():
    assert all(w == w.lower() and w.isascii() for w in STOPWORDS)
