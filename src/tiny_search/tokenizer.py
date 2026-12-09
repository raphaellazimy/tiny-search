"""Turn raw text into a list of normalized terms.

Steps: lowercase -> strip accents -> split on non-alphanumeric characters
-> drop stopwords. The same function must be used for documents AND queries,
otherwise terms would not match in the index.
"""

import re
import unicodedata

# Small English stopword list: very frequent words that carry little meaning.
STOPWORDS = frozenset(
    "a an and are as at be by for from has he in is it its of on that the to was were will with".split()
)

# A token is a run of letters/digits (underscore excluded).
_TOKEN_RE = re.compile(r"[^\W_]+")


def strip_accents(text: str) -> str:
    """Remove accents: 'café' -> 'cafe' (NFD splits letter and accent mark)."""
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(c for c in decomposed if not unicodedata.combining(c))


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    """Return the list of terms of `text`, in order, duplicates kept.

    Duplicates are kept on purpose: term frequency is needed for TF-IDF/BM25.
    """
    text = strip_accents(text.lower())
    tokens = _TOKEN_RE.findall(text)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens
