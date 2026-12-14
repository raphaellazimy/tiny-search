"""Semantic search: compare the meaning of texts instead of their words.

A neural network (an "embedding model") turns each text into a vector, so that
texts about the same thing end up close to each other. A document can then
match a query without sharing a single word with it.

The model is used as is (it is not written here) and comes with the optional
dependencies: pip install -e ".[semantic]"
"""

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np

# Small English model (384 dimensions) that runs on a laptop CPU.
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

# Turns a list of texts into a matrix with one row per text.
Embedder = Callable[[Sequence[str]], np.ndarray]


def load_embedder(model_name: str = DEFAULT_MODEL) -> Embedder:
    """Load an embedding model; it is downloaded on first use.

    The import is here so that the rest of the package works without the
    optional dependency. Raises ImportError if it is missing.
    """
    from fastembed import TextEmbedding

    model = TextEmbedding(model_name)

    def embed(texts: Sequence[str]) -> np.ndarray:
        return np.array(list(model.embed(list(texts))))

    return embed


class VectorIndex:
    """The vector of every document, searched by cosine similarity.

    Every query is compared with every document. That is exact and fast enough
    for thousands of documents; millions would call for an approximate nearest
    neighbor index.
    """

    def __init__(self, doc_ids: Sequence[str], vectors: np.ndarray, model_name: str) -> None:
        if len(doc_ids) != len(vectors):
            raise ValueError("there must be exactly one vector per document")
        self.doc_ids = list(doc_ids)
        self.vectors = _normalize(vectors)
        # Vectors from different models cannot be compared, so remember it.
        self.model_name = model_name

    @classmethod
    def build(
        cls, documents: dict[str, str], embed: Embedder, model_name: str = DEFAULT_MODEL
    ) -> "VectorIndex":
        """Embed `documents`, given as {doc_id: text}."""
        if not documents:
            raise ValueError("no document to embed")
        return cls(list(documents), embed(list(documents.values())), model_name)

    def search(self, query: str, embed: Embedder, top_k: int = 10) -> list[tuple[str, float]]:
        """Return the `top_k` (doc_id, cosine similarity) pairs, best first.

        Unlike BM25, every document gets a score, so results are returned even
        when nothing is really related to the query.
        """
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        query_vector = _normalize(embed([query]))[0]
        # For vectors of length 1, the dot product is the cosine similarity.
        similarities = self.vectors @ query_vector
        ranked = sorted(zip(self.doc_ids, similarities.tolist()), key=lambda p: (-p[1], p[0]))
        return ranked[:top_k]

    def save(self, path: str | Path) -> None:
        """Write the vectors to `path` in NumPy's .npz format."""
        # A file object stops NumPy from appending ".npz" to the name.
        with open(path, "wb") as file:
            np.savez(
                file,
                doc_ids=np.array(self.doc_ids),
                vectors=self.vectors,
                model_name=np.array(self.model_name),
            )

    @classmethod
    def load(cls, path: str | Path) -> "VectorIndex":
        """Read back a file written by `save`."""
        # allow_pickle=False: loading an untrusted file cannot execute code.
        with np.load(path, allow_pickle=False) as data:
            return cls(data["doc_ids"].tolist(), data["vectors"], str(data["model_name"]))


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """Scale each row to length 1 (a row of zeros is left unchanged)."""
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.where(lengths == 0, 1, lengths)
