"""Inverted index: for each term, which documents contain it and how many times.

Instead of scanning every document at query time, we look up each query term
and only touch the documents listed for it (its "postings").
"""

import json
from collections import Counter
from pathlib import Path

from .tokenizer import tokenize

# Bump this if the layout of the saved file changes.
FORMAT_VERSION = 1


class InvertedIndex:
    """In-memory inverted index over documents identified by a string id."""

    def __init__(self) -> None:
        # term -> {doc_id: number of occurrences of the term in that document}
        self.postings: dict[str, dict[str, int]] = {}
        # doc_id -> number of terms in the document (needed later by BM25)
        self.doc_lengths: dict[str, int] = {}

    def add_document(self, doc_id: str, text: str) -> None:
        """Tokenize `text` and register its terms under `doc_id`."""
        if doc_id in self.doc_lengths:
            raise ValueError(f"document {doc_id!r} is already indexed")

        terms = tokenize(text)
        self.doc_lengths[doc_id] = len(terms)
        for term, count in Counter(terms).items():
            self.postings.setdefault(term, {})[doc_id] = count

    def get_postings(self, term: str) -> dict[str, int]:
        """Return {doc_id: term frequency} for `term` (empty if unknown).

        `term` must already be normalized, i.e. produced by `tokenize`.
        """
        return self.postings.get(term, {})

    def document_frequency(self, term: str) -> int:
        """Number of documents containing `term`."""
        return len(self.get_postings(term))

    def save(self, path: str | Path) -> None:
        """Write the index to `path` as JSON.

        JSON rather than pickle: it is readable, and loading an untrusted
        file cannot execute code.
        """
        data = {
            "version": FORMAT_VERSION,
            "doc_lengths": self.doc_lengths,
            "postings": self.postings,
        }
        Path(path).write_text(json.dumps(data), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "InvertedIndex":
        """Read back an index written by `save`."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("version") != FORMAT_VERSION:
            raise ValueError(f"unsupported index format: {data.get('version')!r}")

        index = cls()
        index.doc_lengths = data["doc_lengths"]
        index.postings = data["postings"]
        return index

    @property
    def num_documents(self) -> int:
        return len(self.doc_lengths)

    @property
    def average_document_length(self) -> float:
        if not self.doc_lengths:
            return 0.0
        return sum(self.doc_lengths.values()) / len(self.doc_lengths)
