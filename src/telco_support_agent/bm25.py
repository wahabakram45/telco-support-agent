"""BM25 keyword search, from scratch. See learn/07-hybrid-search.md.

Sparse retrieval: a chunk scores high when it contains the query's words, especially rare ones
("eSIM", "*123#", "Max Elite"), and especially in a short chunk. No embeddings, no API calls.
"""

import math
import re
from collections import Counter
from typing import Any

from telco_support_agent.chunking import Chunk
from telco_support_agent.vector_index import SearchResult, _matches

# Words so common they carry no signal. Kept short on purpose: BM25's idf already pushes
# frequent words toward zero; this just skips the worst offenders.
STOPWORDS = frozenset(
    "a an and are as at be but by can do does for from how i if in is it its me my of on or "
    "so that the their there this to was what when where which who will with you your".split()
)

# Words, numbers with decimals (75.00), and USSD codes (*123#) as single tokens.
TOKEN_RE = re.compile(r"\*\d+#|\d+(?:\.\d+)?|[^\W\d_]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lowercase, split into words / numbers / USSD codes, drop stopwords.

    "How much is the GCC Day Pass? Dial *123#" → ["much", "gcc", "day", "pass", "dial", "*123#"]
    Unicode-aware, so Arabic words survive as tokens (they just won't match English chunks).
    """
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def idf(n_docs: int, doc_freq: int) -> float:
    """Inverse document frequency: how rare, and so how informative, a term is.

    The BM25 (Lucene) form: ln(1 + (N - df + 0.5) / (df + 0.5)). Always > 0, highest for terms
    in very few documents.
    """
    return math.log(1 + (n_docs - doc_freq + 0.5) / (doc_freq + 0.5))


def term_score(
    tf: int, doc_len: int, avg_doc_len: float, idf_value: float, k1: float, b: float
) -> float:
    """One query term's contribution to one document's BM25 score.

    idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avg_doc_len))

    - tf saturates: the 1st occurrence counts most, the 10th barely adds (k1 controls how fast).
    - Length normalization: the same tf in a short document counts more (b controls how much;
      b=0 ignores length, b=1 fully normalizes).
    - tf = 0 → 0.
    """
    nume = tf * (k1 + 1)
    denom = tf + k1 * (1 - b + (b * (doc_len / avg_doc_len)))
    return idf_value * (nume / denom)


class BM25Index:
    """An inverted index over chunks: term → {chunk row: term frequency}."""

    model = "bm25"  # so it can stand in wherever an index reports its model

    def __init__(self, chunks: list[Chunk], k1: float = 1.2, b: float = 0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        # Index the same text we embed: context header ("Flex Smart (KSA) > Price") + content.
        docs = [tokenize(c.embed_text) for c in chunks]
        self.doc_lens = [len(d) for d in docs]
        self.avg_doc_len = sum(self.doc_lens) / max(len(docs), 1)
        self.postings: dict[str, dict[int, int]] = {}
        for row, doc in enumerate(docs):
            for term, tf in Counter(doc).items():
                self.postings.setdefault(term, {})[row] = tf
        self.idf = {t: idf(len(docs), len(rows)) for t, rows in self.postings.items()}

    def __len__(self) -> int:
        return len(self.chunks)

    def scores(self, query: str) -> dict[int, float]:
        """BM25 score of every chunk that shares at least one term with the query."""
        totals: dict[int, float] = {}
        for term in set(tokenize(query)):
            for row, tf in self.postings.get(term, {}).items():
                totals[row] = totals.get(row, 0.0) + term_score(
                    tf, self.doc_lens[row], self.avg_doc_len, self.idf[term], self.k1, self.b
                )
        return totals

    def search(
        self, query: str, k: int = 5, where: dict[str, Any] | None = None
    ) -> list[SearchResult]:
        """Top-k chunks by BM25 score. Chunks with no query term in common are never returned."""
        scored = [
            (row, s)
            for row, s in self.scores(query).items()
            if not where or _matches(self.chunks[row], where)
        ]
        scored.sort(key=lambda x: (-x[1], x[0]))
        return [
            SearchResult(rank=r, score=round(s, 4), chunk=self.chunks[row])
            for r, (row, s) in enumerate(scored[:k], start=1)
        ]
