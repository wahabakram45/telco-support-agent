from datetime import date

import pytest

from telco_support_agent.chunking import Chunk
from telco_support_agent.llm import CallRecord
from telco_support_agent.rerank import (
    Grades,
    LLMReranker,
    PassageGrade,
    RerankingRetriever,
    rerank,
)
from telco_support_agent.vector_index import SearchResult


def result(cid: str, rank: int, text: str = "") -> SearchResult:
    chunk = Chunk(
        chunk_id=cid,
        doc_id=cid.split("#")[0],
        title=cid,
        text=text or f"text of {cid}",
        doc_type="policy",
        market="KSA",
        effective_from=date(2026, 1, 1),
    )
    return SearchResult(rank=rank, score=0.5, chunk=chunk)


RESULTS = [result(c, i) for i, c in enumerate(["a#0", "b#0", "c#0", "d#0"], start=1)]


def ids(results: list[SearchResult]) -> list[str]:
    return [r.chunk.chunk_id for r in results]


# --- your Task 1: rerank() ---


def test_rerank_orders_by_score_and_keeps_k():
    out = rerank(RESULTS, [0.1, 0.9, 0.5, 0.3], k=2)
    assert ids(out) == ["b#0", "c#0"]


def test_rerank_gives_fresh_ranks_and_reranker_scores():
    out = rerank(RESULTS, [0.1, 0.9, 0.5, 0.3], k=3)
    assert [r.rank for r in out] == [1, 2, 3]
    assert [r.score for r in out] == [0.9, 0.5, 0.3]


def test_rerank_ties_keep_first_stage_order():
    # An LLM grading 0-3 produces lots of ties; the retriever's order should break them.
    out = rerank(RESULTS, [2, 3, 2, 3], k=4)
    assert ids(out) == ["b#0", "d#0", "a#0", "c#0"]


def test_rerank_k_larger_than_candidates_returns_all():
    assert len(rerank(RESULTS, [1, 2, 3, 4], k=10)) == 4


def test_rerank_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        rerank(RESULTS, [1.0, 2.0], k=2)


def test_rerank_does_not_mutate_its_input():
    rerank(RESULTS, [0.1, 0.9, 0.5, 0.3], k=2)
    assert [r.rank for r in RESULTS] == [1, 2, 3, 4] and ids(RESULTS)[0] == "a#0"


# --- two-stage retrieval (given) ---


class FakeBase:
    embedder = index = None

    def __init__(self):
        self.asked_k = None

    def retrieve(self, question, k=5, where=None):
        self.asked_k = k
        return RESULTS[:k]


class FakeScorer:
    name = "fake"

    def score(self, question, texts):
        return [float(len(t)) if "c#0" in t else 0.0 for t in texts]  # loves chunk c


def test_reranking_retriever_fetches_candidates_then_keeps_k():
    base = FakeBase()
    retriever = RerankingRetriever(base, FakeScorer(), candidates=20)
    out = retriever.retrieve("q", k=2)
    assert base.asked_k == 20  # first stage goes deep...
    assert ids(out)[0] == "c#0" and len(out) == 2  # ...second stage keeps the best k
    assert retriever.stats.calls == 1 and len(retriever.stats.seconds) == 1


# --- the LLM reranker (given) ---

RECORD = CallRecord(
    model="fake",
    input_tokens=1,
    cached_input_tokens=0,
    output_tokens=1,
    cost_usd=0.001,
    latency_s=0.1,
)


class FakeLLM:
    class settings:  # noqa: N801  (mimics LLMClient.settings)
        llm_model = "fake-model"

    def __init__(self, grades):
        self.grades, self.user = grades, None

    def extract(self, system, user, schema):
        self.user = user
        return Grades(grades=[PassageGrade(passage=p, grade=g) for p, g in self.grades]), RECORD


def test_llm_reranker_maps_grades_back_to_passages():
    llm = FakeLLM([(0, 1), (1, 3), (2, 0)])
    scores = LLMReranker(llm).score("How much?", ["x", "y", "z"])
    assert scores == [1.0, 3.0, 0.0]
    assert "<passage 1>\ny\n</passage>" in llm.user and "<question>How much?" in llm.user


def test_llm_reranker_defends_against_missing_and_out_of_range_grades():
    reranker = LLMReranker(FakeLLM([(1, 7), (5, 3)]))  # passage 0 missing, 5 doesn't exist
    assert reranker.score("q", ["x", "y"]) == [0.0, 3.0]
    assert reranker.cost_usd == pytest.approx(0.001)
