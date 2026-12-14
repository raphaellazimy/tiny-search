"""Command line interface.

    tiny-search index FOLDER   # build an index from the text files in FOLDER
    tiny-search query WORDS    # search the saved index

With `index --embeddings`, a vector is also saved for each document, which
enables `query --ranker semantic` and `query --ranker hybrid`.

The two steps are separate so that documents are read and tokenized once,
then searched as many times as needed.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .hybrid import reciprocal_rank_fusion
from .index import InvertedIndex
from .ranking import search_bm25, search_tfidf

DEFAULT_INDEX = "tiny-search.idx"
TEXT_SUFFIXES = {".txt", ".md"}
KEYWORD_RANKERS = {"bm25": search_bm25, "tfidf": search_tfidf}
VECTOR_RANKERS = ["hybrid", "semantic"]  # need the vectors file
# How many results of each ranker the hybrid search merges.
CANDIDATES = 100
MISSING_DEPENDENCY = 'embeddings need extra packages: pip install -e ".[semantic]"'


def vectors_path(index_path: str) -> Path:
    """The file holding the document vectors, next to the index."""
    return Path(f"{index_path}.vectors.npz")


def read_documents(folder: Path) -> dict[str, str]:
    """Return {doc_id: text} for every text file under `folder`.

    The document id is the path relative to `folder`, with forward slashes so
    that it is the same on every operating system. Hidden files and folders
    (names starting with a dot) are skipped.
    """
    documents = {}
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        hidden = any(part.startswith(".") for part in relative.parts)
        if hidden or not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        # utf-8-sig drops the byte order mark some Windows editors add;
        # "replace" keeps one badly encoded file from stopping the whole run.
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        documents[relative.as_posix()] = text
    return documents


def build_index(folder: Path) -> InvertedIndex:
    """Index every text file under `folder`, subfolders included."""
    return _index_documents(read_documents(folder))


def _index_documents(documents: dict[str, str]) -> InvertedIndex:
    index = InvertedIndex()
    for doc_id, text in documents.items():
        index.add_document(doc_id, text)
    return index


def run_index(args: argparse.Namespace) -> int:
    folder = Path(args.folder)
    if not folder.is_dir():
        return _error(f"{folder} is not a folder")

    documents = read_documents(folder)
    if not documents:
        return _error(f"no .txt or .md file found in {folder}")

    vectors = None
    if args.embeddings:
        # Imported here: NumPy and the model are optional and slow to load.
        try:
            from .semantic import VectorIndex, load_embedder

            vectors = VectorIndex.build(documents, load_embedder())
        except ImportError:
            return _error(MISSING_DEPENDENCY)

    index = _index_documents(documents)
    index.save(args.index)
    # Vectors left by an earlier run would not match the new index.
    vectors_path(args.index).unlink(missing_ok=True)
    if vectors is not None:
        vectors.save(vectors_path(args.index))
    print(
        f"Indexed {index.num_documents} documents "
        f"({len(index.postings)} distinct terms) into {args.index}"
    )
    return 0


def run_query(args: argparse.Namespace) -> int:
    try:
        index = InvertedIndex.load(args.index)
    except FileNotFoundError:
        return _error(f"no index at {args.index}, run `tiny-search index FOLDER` first")
    except ValueError as exc:  # not JSON, or written by another format version
        return _error(f"cannot read {args.index}: {exc}")

    # nargs="+" gives a list of words, so quotes around the query are optional.
    query = " ".join(args.words)
    if args.ranker in KEYWORD_RANKERS:
        results = KEYWORD_RANKERS[args.ranker](index, query, top_k=args.top_k)
    else:
        if not vectors_path(args.index).is_file():
            return _error(
                f"no vectors for {args.index}, run `tiny-search index FOLDER --embeddings` first"
            )
        try:
            results = _search_with_vectors(index, query, args)
        except ImportError:
            return _error(MISSING_DEPENDENCY)
    if not results:
        print("No matching document.")
        return 0

    # Fusion scores are small (about 2/60 at most), so they need more decimals.
    decimals = 4 if args.ranker == "hybrid" else 3
    for rank, (doc_id, score) in enumerate(results, start=1):
        print(f"{rank:>2}. {score:7.{decimals}f}  {doc_id}")
    return 0


def _search_with_vectors(
    index: InvertedIndex, query: str, args: argparse.Namespace
) -> list[tuple[str, float]]:
    """Run the semantic or hybrid ranker."""
    from .semantic import VectorIndex, load_embedder

    vectors = VectorIndex.load(vectors_path(args.index))
    embed = load_embedder(vectors.model_name)
    if args.ranker == "semantic":
        return vectors.search(query, embed, top_k=args.top_k)

    depth = max(CANDIDATES, args.top_k)
    rankings = [
        [doc_id for doc_id, _ in search_bm25(index, query, top_k=depth)],
        [doc_id for doc_id, _ in vectors.search(query, embed, top_k=depth)],
    ]
    return reciprocal_rank_fusion(rankings, top_k=args.top_k)


def _error(message: str) -> int:
    """Print `message` on stderr and return the exit code for a failure."""
    print(f"tiny-search: error: {message}", file=sys.stderr)
    return 1


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tiny-search",
        description="A small search engine written from scratch.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    index_cmd = commands.add_parser("index", help="index the .txt and .md files of a folder")
    index_cmd.add_argument("folder", help="folder to index")
    index_cmd.add_argument(
        "--index", default=DEFAULT_INDEX, help="index file to write (default: %(default)s)"
    )
    index_cmd.add_argument(
        "--embeddings", action="store_true", help="also embed documents, for semantic search"
    )
    index_cmd.set_defaults(run=run_index)

    query_cmd = commands.add_parser("query", help="search an index")
    query_cmd.add_argument("words", nargs="+", help="words to search for")
    query_cmd.add_argument(
        "--index", default=DEFAULT_INDEX, help="index file to read (default: %(default)s)"
    )
    query_cmd.add_argument(
        "--ranker",
        choices=sorted([*KEYWORD_RANKERS, *VECTOR_RANKERS]),
        default="bm25",
        help="default: %(default)s",
    )
    query_cmd.add_argument(
        "--top-k", type=_positive_int, default=10, help="number of results (default: %(default)s)"
    )
    query_cmd.set_defaults(run=run_query)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of the `tiny-search` command. Returns the exit code."""
    args = build_parser().parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
