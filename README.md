# tiny-search

A small search engine written from scratch in Python, with no search library.

Planned pipeline:

1. **Tokenizer** – turns raw text into normalized terms (done)
2. **Inverted index** – maps each term to the documents containing it, saved to disk as JSON (done)
3. **Ranking** – TF-IDF, then BM25
4. **CLI** – `tiny-search index` and `tiny-search query`
5. **Evaluation** – precision@k and MRR on a public dataset
6. **Hybrid search** – BM25 + embeddings
7. **API** – FastAPI service

## Development

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[dev]"
.venv/Scripts/python -m pytest
```

## License

MIT
