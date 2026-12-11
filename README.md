# tiny-search

A small search engine written from scratch in Python, with no search library.

Planned pipeline:

1. **Tokenizer** – turns raw text into normalized terms (done)
2. **Inverted index** – maps each term to the documents containing it, saved to disk as JSON (done)
3. **Ranking** – TF-IDF and BM25 (done)
4. **CLI** – `tiny-search index` and `tiny-search query`
5. **Evaluation** – precision@k and MRR on a public dataset
6. **Hybrid search** – BM25 + embeddings
7. **API** – FastAPI service

## Usage

```python
from tiny_search import InvertedIndex, search_bm25

index = InvertedIndex()
index.add_document("a", "The cat sleeps on the sofa")
index.add_document("b", "A dog barks at the cat next door")

for doc_id, score in search_bm25(index, "sleeping cat", top_k=5):
    print(doc_id, round(score, 3))
```

There is no stemming yet, so "sleeping" does not match "sleeps": both documents
are found through "cat", and the shorter one ranks first.

## Development

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/python -m pytest
```

## License

MIT
