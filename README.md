# tiny-search

[![CI](https://github.com/raphaellazimy/tiny-search/actions/workflows/ci.yml/badge.svg)](https://github.com/raphaellazimy/tiny-search/actions/workflows/ci.yml)

A small search engine written from scratch in Python, with no search library.
The only borrowed part is the optional embedding model used for semantic search.

Pipeline:

1. **Tokenizer** – turns raw text into normalized terms (done)
2. **Inverted index** – maps each term to the documents containing it, saved to disk as JSON (done)
3. **Ranking** – TF-IDF and BM25 (done)
4. **CLI** – `tiny-search index` and `tiny-search query` (done)
5. **Evaluation** – precision@k and MRR on a public dataset (done)
6. **Hybrid search** – BM25 + embeddings (done)
7. **API** – FastAPI service, tested in CI (done)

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

## Semantic and hybrid search

BM25 only finds documents that contain the words of the query. An embedding
model ([bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5), run
locally with [FastEmbed](https://github.com/qdrant/fastembed)) turns texts into
vectors, so that related texts are close even without a shared word:

```console
$ pip install -e ".[semantic]"
$ tiny-search index examples/docs --embeddings
$ tiny-search query puppy --ranker semantic
 1.   0.624  dogs.txt
 2.   0.508  cats.txt
 3.   0.484  python.txt
```

`--ranker hybrid` merges the BM25 and semantic rankings with
[Reciprocal Rank Fusion](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf):
each ranking gives a document `1 / (60 + position)`, and the two are added.
Positions are used because BM25 scores and cosine similarities are not on the
same scale.

The model is downloaded on first use. It reads English only and truncates long
documents, so only the beginning of a long file counts in semantic search.

## HTTP API

The same search is available over HTTP with [FastAPI](https://fastapi.tiangolo.com/):

```console
$ pip install -e ".[api]"
$ tiny-search index examples/docs
$ TINY_SEARCH_INDEX=tiny-search.idx uvicorn tiny_search.api:app   # PowerShell: $env:TINY_SEARCH_INDEX="tiny-search.idx"

$ curl "http://127.0.0.1:8000/search?q=warm+cat&top_k=2"
{"query":"warm cat","ranker":"bm25","results":[{"rank":1,"doc_id":"cats.txt","score":1.3735695926697864},{"rank":2,"doc_id":"dogs.txt","score":0.4224751723557174}]}

$ curl http://127.0.0.1:8000/health
{"status":"ok","documents":3,"rankers":["bm25","tfidf"]}
```

`/search` takes `q`, `ranker` (`bm25`, `tfidf`, and `semantic` or `hybrid` when
the index was built with `--embeddings`) and `top_k` (1 to 100). Wrong
parameters give a 422, a semantic query on an index without vectors a 409.
Interactive documentation is generated at `/docs`. The index is loaded once,
at startup.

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
| Semantic (embeddings) | 0.095 | 0.845 | 0.685 |
| Hybrid (BM25 + semantic) | 0.094 | 0.835 | 0.682 |

- **P@10 looks low by construction**: a claim has 1.13 relevant abstracts on
  average, so even a perfect ranker would reach only about 0.113. Recall@10 and
  MRR@10 are more telling here.
- **BM25 beats TF-IDF** on all three: the first relevant abstract tends to
  appear higher.
- **Embeddings beat BM25**: claims are often worded differently from the
  abstracts that support them.
- **Hybrid does not beat semantic alone here**, it is marginally lower. Fusion
  gives both rankings the same weight, even when one is clearly weaker. It
  still improves a lot on BM25.
- Embedding the 5,183 abstracts took about 10 minutes on a laptop CPU, the
  price of the better ranking.
- `k1`, `b` and the fusion constant keep their usual values; they were not tuned on the test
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

GitHub Actions runs the tests on Python 3.10 and 3.12 for every push. The
embedding model is replaced by hand-made vectors in the tests, so CI downloads
nothing and finishes in seconds.

## License

MIT
