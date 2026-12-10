"""tiny-search: a small search engine written from scratch."""

from .index import InvertedIndex
from .tokenizer import tokenize

__all__ = ["InvertedIndex", "tokenize"]
