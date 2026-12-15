"""HTTP API: the same search as the command line, over the network.

    pip install -e ".[api]"
    tiny-search index examples/docs
    TINY_SEARCH_INDEX=tiny-search.idx uvicorn tiny_search.api:app

Then open http://127.0.0.1:8000/docs for the interactive documentation that
FastAPI generates from the code below.
"""

import os
from typing import Annotated

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel

from .searcher import RANKERS, Searcher

DEFAULT_INDEX = "tiny-search.idx"


class Hit(BaseModel):
    rank: int
    doc_id: str
    score: float


class SearchResponse(BaseModel):
    query: str
    ranker: str
    results: list[Hit]


def create_app(index_path: str | None = None) -> FastAPI:
    """Build the application around the index at `index_path`.

    A function (not a global) so that tests can build an app on a small index.
    The index is read once at startup, then kept in memory.
    """
    path = index_path or os.environ.get("TINY_SEARCH_INDEX", DEFAULT_INDEX)
    searcher = Searcher.load(path)  # fails at startup if the index is missing
    app = FastAPI(title="tiny-search", description="A small search engine written from scratch.")

    @app.get("/health")
    def health() -> dict:
        """Tell whether the service is up and what it can do."""
        return {
            "status": "ok",
            "documents": searcher.index.num_documents,
            "rankers": RANKERS if searcher.has_vectors else ["bm25", "tfidf"],
        }

    @app.get("/search", response_model=SearchResponse)
    def search(
        q: Annotated[str, Query(min_length=1, description="words to search for")],
        ranker: Annotated[str, Query(description=f"one of {', '.join(RANKERS)}")] = "bm25",
        top_k: Annotated[int, Query(ge=1, le=100)] = 10,
    ) -> SearchResponse:
        if ranker not in RANKERS:
            raise HTTPException(422, f"unknown ranker {ranker!r}, choose from {', '.join(RANKERS)}")
        if ranker in ("hybrid", "semantic") and not searcher.has_vectors:
            raise HTTPException(409, "this index has no vectors, rebuild it with --embeddings")
        try:
            results = searcher.search(q, ranker, top_k=top_k)
        except ImportError:
            raise HTTPException(501, 'embeddings need: pip install -e ".[semantic]"') from None
        hits = [Hit(rank=r, doc_id=d, score=s) for r, (d, s) in enumerate(results, start=1)]
        return SearchResponse(query=q, ranker=ranker, results=hits)

    return app


def __getattr__(name: str):
    # `uvicorn tiny_search.api:app` looks up `app`. Building it here, on first
    # access, means that importing this module does not need an index.
    if name == "app":
        global app
        app = create_app()
        return app
    raise AttributeError(name)
