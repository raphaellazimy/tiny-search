"""One place that runs any ranker, shared by the command line and the API.

Keeping this out of both front ends means "hybrid" means the same thing
everywhere.
"""

from collections.abc import Callable
from pathlib import Path

from .hybrid import reciprocal_rank_fusion
from .index import InvertedIndex
from .ranking import search_bm25, search_tfidf

KEYWORD_RANKERS = {"bm25": search_bm25, "tfidf": search_tfidf}
VECTOR_RANKERS = ["hybrid", "semantic"]  # need the vectors file
RANKERS = sorted([*KEYWORD_RANKERS, *VECTOR_RANKERS])
# How many results of each ranker the hybrid search merges.
CANDIDATES = 100


def vectors_path(index_path: str | Path) -> Path:
    """The file holding the document vectors, next to the index."""
    return Path(f"{index_path}.vectors.npz")


class Searcher:
    """An index, plus the document vectors when they exist.

    The embedding model is slow to load, so it is loaded on the first
    semantic or hybrid query only, then kept.
    """

    def __init__(self, index: InvertedIndex, vectors=None, embed: Callable | None = None):
        self.index = index
        self.vectors = vectors
        self._embed = embed

    @classmethod
    def load(cls, index_path: str | Path) -> "Searcher":
        """Read an index and, if present, its vectors file.

        Raises FileNotFoundError or ValueError like `InvertedIndex.load`.
        """
        index = InvertedIndex.load(index_path)
        vectors = None
        if vectors_path(index_path).is_file():
            from .semantic import VectorIndex  # needs NumPy, which is optional

            vectors = VectorIndex.load(vectors_path(index_path))
        return cls(index, vectors)

    @property
    def has_vectors(self) -> bool:
        return self.vectors is not None

    def search(self, query: str, ranker: str = "bm25", top_k: int = 10) -> list[tuple[str, float]]:
        """Return (doc_id, score) pairs, best first.

        Raises ValueError for an unknown ranker or a missing vectors file,
        and ImportError if the embedding packages are not installed.
        """
        if ranker in KEYWORD_RANKERS:
            return KEYWORD_RANKERS[ranker](self.index, query, top_k=top_k)
        if ranker not in VECTOR_RANKERS:
            raise ValueError(f"unknown ranker {ranker!r}, choose from {', '.join(RANKERS)}")
        if self.vectors is None:
            raise ValueError("this index has no vectors, rebuild it with --embeddings")

        if self._embed is None:
            from .semantic import load_embedder

            self._embed = load_embedder(self.vectors.model_name)
        if ranker == "semantic":
            return self.vectors.search(query, self._embed, top_k=top_k)

        depth = max(CANDIDATES, top_k)
        rankings = [
            [doc_id for doc_id, _ in search_bm25(self.index, query, top_k=depth)],
            [doc_id for doc_id, _ in self.vectors.search(query, self._embed, top_k=depth)],
        ]
        return reciprocal_rank_fusion(rankings, top_k=top_k)
