# tiny-search

A small search engine written from scratch in Python, with no search library.

Planned pipeline:

1. **Tokenizer** – turns raw text into normalized terms (done)
2. **Inverted index** – maps each term to the documents containing it, saved to disk as JSON (done)
3. **Ranking** – TF-IDF and BM25 (done)
4. **CLI** – `tiny-search index` and `tiny-search query` (done)
5. **Evaluation** – precision@k and MRR on a public dataset (done)
6. **Hybrid search** – BM25 + embeddings
7. **API** – FastAPI service

## Command line

Install the package (see [Development](#development)), activate the virtual
environment, then index a folder of `.txt` and `.md` files and search it:

```console
$ tiny-search index examples/docs
Indexed 3 documents (23 distinct terms) into tiny-search.idx

$ tiny-search query warm cat
 1.   1.374  cats.txt
 2.   0.422  dogs.txt
```

Options of `query`: `--ranker bm25|tfidf`, `--top-k N`. Both commands accept
`--index FILE` to choose where the index is stored.

## Evaluation

The rankers are compared on [SciFact](https://github.com/allenai/scifact), in
the [BEIR](https://github.com/beir-cellar/beir) packaging: 5,183 scientific
abstracts and 300 test claims, each with the abstracts that are evidence for it.

```bash
.venv/Scripts/python scripts/download_scifact.py   # saves into data/, not committed
.venv/Scripts/python scripts/evaluate.py
```

| Ranker | P@10  | Recall@10 | MRR@10 |
|--------|-------|-----------|--------|
| TF-IDF | 0.084 | 0.768     | 0.610  |
| BM25   | 0.087 | 0.784     | 0.639  |

- **P@10 looks low by construction**: a claim has 1.13 relevant abstracts on
  average, so even a perfect ranker would reach only about 0.113. Recall@10 and
  MRR@10 are more telling here.
- **BM25 beats TF-IDF** on all three: the first relevant abstract tends to
  appear higher.
- `k1` and `b` keep their default values; they were not tuned on the test
  queries, which would make the numbers optimistic.

## Library usage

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
