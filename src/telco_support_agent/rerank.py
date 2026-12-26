"""Rerankers: re-order a retriever's candidates by reading question and chunk together.
See learn/08-rerankers.md.

Two-stage retrieval: a fast retriever (bi-encoder and/or BM25) fetches ~20 candidates; a slower,
more accurate reranker scores each (question, chunk) pair and keeps the best k.
"""

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

from pydantic import BaseModel, Field

from telco_support_agent.llm import LLMClient
from telco_support_agent.vector_index import SearchResult


class Reranker(Protocol):
    name: str

    def score(self, question: str, texts: list[str]) -> list[float]:
        """One relevance score per text; higher = more relevant. Scale is reranker-specific."""
        ...


class CrossEncoderReranker:
    """A local cross-encoder (sentence-transformers). The model reads "[question] [SEP] [chunk]"
    as ONE input, so every word of the question can attend to every word of the chunk."""

    def __init__(self, model: str = "cross-encoder/ms-marco-MiniLM-L6-v2", max_length: int = 512):
        from sentence_transformers import CrossEncoder  # heavy (torch); only when used

        self.name = model
        self.model = CrossEncoder(model, max_length=max_length)

    def score(self, question: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        return [float(s) for s in self.model.predict([(question, t) for t in texts])]


RERANK_PROMPT = """You rank search results for a telecom support assistant.
For each numbered passage, grade how useful it is for answering the customer's question:
3 = directly answers it, 2 = contains part of the answer, 1 = related topic but doesn't answer,
0 = unrelated. Grade every passage. Judge relevance, not writing quality."""


class PassageGrade(BaseModel):
    passage: int = Field(description="The passage number, as given.")
    grade: int = Field(description="0, 1, 2 or 3.")


class Grades(BaseModel):
    grades: list[PassageGrade]


class LLMReranker:
    """Uses the chat model as a reranker: one call grades all candidates (0-3)."""

    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm or LLMClient()
        self.name = f"llm:{self.llm.settings.llm_model}"
        self.cost_usd = 0.0

    def score(self, question: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        passages = "\n\n".join(f"<passage {i}>\n{t}\n</passage>" for i, t in enumerate(texts))
        user = f"<question>{question}</question>\n\n{passages}"
        grades, record = self.llm.extract(RERANK_PROMPT, user, Grades)
        self.cost_usd += record.cost_usd
        by_index = {g.passage: min(max(g.grade, 0), 3) for g in grades.grades}
        # Missing grades count as 0, and the original rank breaks ties (see rerank()).
        return [float(by_index.get(i, 0)) for i in range(len(texts))]


def rerank(results: list[SearchResult], scores: list[float], k: int) -> list[SearchResult]:
    """Re-order `results` by `scores` (higher first) and keep the top k, with fresh ranks.

    - Ties keep the original retrieval order (the first-stage rank is a good tie-breaker).
    - Each returned SearchResult carries its reranker score and its new rank (1 = best).
    - Raises ValueError if the lengths differ.
    """
    # TODO(you) — lesson 08, Task 1. ~5 lines.
    # Hint: sort the *indices* 0..n-1 by score (sorted() is stable, so ties keep their order),
    # then build new SearchResults with rank and score set.
    raise NotImplementedError


@dataclass
class RerankStats:
    calls: int = 0
    seconds: list[float] = field(default_factory=list)


class RerankingRetriever:
    """First stage: any retriever, `candidates` deep. Second stage: the reranker keeps k."""

    def __init__(self, base: Any, reranker: Reranker, candidates: int = 20):
        self.base, self.reranker, self.candidates = base, reranker, candidates
        self.embedder, self.index = base.embedder, base.index  # for the eval report's config
        self.stats = RerankStats()

    def retrieve(
        self, question: str, k: int = 5, where: dict[str, Any] | None = None
    ) -> list[SearchResult]:
        results = self.base.retrieve(question, k=max(k, self.candidates), where=where)
        start = time.perf_counter()
        scores = self.reranker.score(question, [r.chunk.embed_text for r in results])
        self.stats.calls += 1
        self.stats.seconds.append(time.perf_counter() - start)
        return rerank(results, scores, k)
