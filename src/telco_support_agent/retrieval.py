"""Question in, top-k chunks out: embed the query, search the index."""

from typing import Any, Literal, Protocol

import numpy as np

from telco_support_agent.bm25 import BM25Index
from telco_support_agent.chunking import Chunk
from telco_support_agent.embeddings import Embedder
from telco_support_agent.vector_index import SearchResult, VectorIndex


class Index(Protocol):
    """Anything searchable: our numpy VectorIndex, or ChromaIndex."""

    model: str

    def all_chunks(self) -> list[Chunk]: ...

    def search(
        self, query_vector: np.ndarray, k: int = 5, where: dict[str, Any] | None = None
    ) -> list[SearchResult]: ...


def make_retriever(mode: "RetrievalMode | None" = None, reranker: str | None = None) -> Any:
    """The retriever the app uses, from .env: RETRIEVAL_MODE (lesson 07), RERANKER (lesson 08)."""
    from telco_support_agent.config import get_settings

    settings = get_settings()
    mode = mode or settings.retrieval_mode
    base = Retriever() if mode == "dense" else HybridRetriever(mode)
    reranker = reranker or settings.reranker
    if reranker == "none":
        return base
    from telco_support_agent.rerank import (  # avoid importing torch unless needed
        CrossEncoderReranker,
        LLMReranker,
        RerankingRetriever,
    )

    scorer = LLMReranker() if reranker == "llm" else CrossEncoderReranker(settings.reranker_model)
    return RerankingRetriever(base, scorer, candidates=settings.rerank_candidates)


def load_index(store: str) -> Index:
    if store == "chroma":
        from telco_support_agent.chroma_store import ChromaIndex  # heavy import; only if used

        return ChromaIndex()
    return VectorIndex.load()


class Retriever:
    def __init__(self, index: Index | None = None, embedder: Embedder | None = None):
        self.embedder = embedder or Embedder()
        self.index = index or load_index(self.embedder.settings.vector_store)
        # Vectors from different models live in different spaces: comparing them is meaningless.
        if self.index.model != self.embedder.model:
            raise ValueError(
                f"index was built with {self.index.model!r} but queries would use "
                f"{self.embedder.model!r}; rebuild the index"
            )

    def retrieve(
        self, question: str, k: int = 5, where: dict[str, Any] | None = None
    ) -> list[SearchResult]:
        return self.index.search(self.embedder.embed_one(question), k=k, where=where)


# --- lesson 07: hybrid search ---

RetrievalMode = Literal["dense", "sparse", "hybrid"]


def rrf_fuse(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: merge ranked lists of ids into one, using ranks only.

    score(id) = sum over lists containing it of 1 / (k + rank), rank counting from 1.
    An id missing from a list gets nothing from that list. Returns (id, score) pairs, best
    first; ties keep the order in which ids were first seen (list 0 first, then by rank).
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1 / (k + rank)
    # sorted() is stable, so equal scores keep first-seen order (dicts preserve insertion order)
    return sorted(scores.items(), key=lambda pair: -pair[1])


class HybridRetriever:
    """Dense (embeddings), sparse (BM25), or both fused with RRF. Same interface as Retriever.

    Each retriever fetches `candidates` results; RRF merges them; the top k are returned. The
    score on each result is its RRF score (sparse/dense modes keep the native score).
    """

    def __init__(
        self,
        mode: RetrievalMode = "hybrid",
        dense: Retriever | None = None,
        sparse: BM25Index | None = None,
        candidates: int = 20,
        rrf_k: int = 60,
    ):
        self.mode, self.candidates, self.rrf_k = mode, candidates, rrf_k
        self.dense = dense or Retriever()
        # Build BM25 from the dense index's own chunks: one source of truth, so the two indexes
        # can't drift apart, and it works in the Docker image (which ships data/chroma, no docs).
        self.sparse = sparse or BM25Index(self.dense.index.all_chunks())
        # what the eval harness reports in its config
        self.embedder, self.index = self.dense.embedder, self.dense.index

    def retrieve(
        self, question: str, k: int = 5, where: dict[str, Any] | None = None
    ) -> list[SearchResult]:
        if self.mode == "dense":
            return self.dense.retrieve(question, k=k, where=where)
        if self.mode == "sparse":
            return self.sparse.search(question, k=k, where=where)
        depth = max(k, self.candidates)
        dense = self.dense.retrieve(question, k=depth, where=where)
        sparse = self.sparse.search(question, k=depth, where=where)
        chunks = {r.chunk.chunk_id: r.chunk for r in dense + sparse}
        fused = rrf_fuse(
            [[r.chunk.chunk_id for r in dense], [r.chunk.chunk_id for r in sparse]], self.rrf_k
        )
        return [
            SearchResult(rank=rank, score=round(score, 6), chunk=chunks[cid])
            for rank, (cid, score) in enumerate(fused[:k], start=1)
        ]
