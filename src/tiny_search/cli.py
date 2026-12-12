"""Command line interface.

    tiny-search index FOLDER   # build an index from the text files in FOLDER
    tiny-search query WORDS    # search the saved index

The two steps are separate so that documents are read and tokenized once,
then searched as many times as needed.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from .index import InvertedIndex
from .ranking import search_bm25, search_tfidf

DEFAULT_INDEX = "tiny-search.idx"
TEXT_SUFFIXES = {".txt", ".md"}
RANKERS = {"bm25": search_bm25, "tfidf": search_tfidf}


def build_index(folder: Path) -> InvertedIndex:
    """Index every text file under `folder`, subfolders included.

    The document id is the path relative to `folder`, with forward slashes so
    that it is the same on every operating system. Hidden files and folders
    (names starting with a dot) are skipped.
    """
    index = InvertedIndex()
    for path in sorted(folder.rglob("*")):
        relative = path.relative_to(folder)
        hidden = any(part.startswith(".") for part in relative.parts)
        if hidden or not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        # utf-8-sig drops the byte order mark some Windows editors add;
        # "replace" keeps one badly encoded file from stopping the whole run.
        text = path.read_text(encoding="utf-8-sig", errors="replace")
        index.add_document(relative.as_posix(), text)
    return index


def run_index(args: argparse.Namespace) -> int:
    folder = Path(args.folder)
    if not folder.is_dir():
        return _error(f"{folder} is not a folder")

    index = build_index(folder)
    if index.num_documents == 0:
        return _error(f"no .txt or .md file found in {folder}")

    index.save(args.index)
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
    results = RANKERS[args.ranker](index, query, top_k=args.top_k)
    if not results:
        print("No matching document.")
        return 0

    for rank, (doc_id, score) in enumerate(results, start=1):
        print(f"{rank:>2}. {score:7.3f}  {doc_id}")
    return 0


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
    index_cmd.set_defaults(run=run_index)

    query_cmd = commands.add_parser("query", help="search an index")
    query_cmd.add_argument("words", nargs="+", help="words to search for")
    query_cmd.add_argument(
        "--index", default=DEFAULT_INDEX, help="index file to read (default: %(default)s)"
    )
    query_cmd.add_argument(
        "--ranker", choices=sorted(RANKERS), default="bm25", help="default: %(default)s"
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
