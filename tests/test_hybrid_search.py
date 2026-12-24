from datetime import date

import pytest

from telco_support_agent.bm25 import BM25Index, idf, term_score, tokenize
from telco_support_agent.chunking import Chunk
from telco_support_agent.retrieval import HybridRetriever, rrf_fuse
from telco_support_agent.vector_index import SearchResult


def chunk(cid: str, text: str, market: str = "KSA") -> Chunk:
    return Chunk(
        chunk_id=cid,
        doc_id=cid.split("#")[0],
        title=cid,
        text=text,
        doc_type="policy",
        market=market,
        effective_from=date(2026, 1, 1),
    )


CHUNKS = [
    chunk("gcc#0", "The GCC Day Pass costs 25 SAR for 1 GB in Bahrain, Kuwait and Oman."),
    chunk("esim#0", "eSIM activation takes up to 15 minutes. Dial *123# to check your balance."),
    chunk("roam#0", "Roaming data outside the GCC is charged per 100 MB.", market="UAE"),
    chunk(
        "long#0",
        "Roaming roaming roaming. " + "Filler words about many unrelated plan details. " * 20,
    ),
]


# --- tokenizer (given) ---


def test_tokenize_keeps_codes_numbers_and_drops_stopwords():
    assert tokenize("How much is the GCC Day Pass? Dial *123# for 75.00 SAR") == [
        "much", "gcc", "day", "pass", "dial", "*123#", "75.00", "sar",
    ]  # fmt: skip


def test_tokenize_keeps_arabic_words():
    assert tokenize("كم سعر باقة الخليج") == ["كم", "سعر", "باقة", "الخليج"]


def test_idf_is_higher_for_rarer_terms_and_always_positive():
    assert idf(100, 1) > idf(100, 10) > idf(100, 100) > 0


# --- your Task 1: the BM25 term score ---


def test_term_score_is_zero_when_the_term_is_absent():
    assert term_score(0, 10, 10.0, 2.0, k1=1.2, b=0.75) == 0.0


def test_term_score_worked_example():
    # tf=2, doc as long as average: norm = 1.2 * (1 - 0.75 + 0.75 * 1) = 1.2
    # score = 2.0 * 2 * 2.2 / (2 + 1.2) = 2.75
    assert term_score(2, 10, 10.0, 2.0, k1=1.2, b=0.75) == pytest.approx(2.75)


def test_term_frequency_saturates():
    one, two, ten = (term_score(tf, 10, 10.0, 1.0, k1=1.2, b=0.75) for tf in (1, 2, 10))
    assert one < two < ten
    assert two - one > (ten - two) / 8  # each extra occurrence adds less than the one before...
    assert ten < 1.0 * (1.2 + 1)  # ...and the score never passes idf * (k1 + 1)


def test_shorter_documents_score_higher_for_the_same_tf():
    short = term_score(1, 5, 10.0, 1.0, k1=1.2, b=0.75)
    long = term_score(1, 40, 10.0, 1.0, k1=1.2, b=0.75)
    assert short > long


def test_b_zero_ignores_document_length():
    assert term_score(1, 5, 10.0, 1.0, k1=1.2, b=0) == pytest.approx(
        term_score(1, 40, 10.0, 1.0, k1=1.2, b=0)
    )


# --- the BM25 index (given, but needs your term_score) ---


def test_bm25_finds_exact_rare_terms():
    index = BM25Index(CHUNKS)
    assert index.search("*123#")[0].chunk.chunk_id == "esim#0"
    assert index.search("Bahrain")[0].chunk.chunk_id == "gcc#0"


def test_bm25_prefers_a_short_focused_chunk_over_keyword_stuffing():
    results = BM25Index(CHUNKS).search("roaming data", k=4)
    assert results[0].chunk.chunk_id == "roam#0"  # not long#0, despite "roaming" x3


def test_bm25_never_returns_chunks_with_no_shared_term():
    assert BM25Index(CHUNKS).search("كم سعر") == []


def test_bm25_respects_metadata_filters():
    results = BM25Index(CHUNKS).search("roaming data", k=4, where={"market": ["KSA"]})
    assert "roam#0" not in [r.chunk.chunk_id for r in results]


# --- your Task 2: Reciprocal Rank Fusion ---


def test_rrf_worked_example():
    fused = dict(rrf_fuse([["a", "b"], ["b", "c"]], k=60))
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)  # rank 2 in list 1, rank 1 in list 2
    assert fused["a"] == pytest.approx(1 / 61)
    assert fused["c"] == pytest.approx(1 / 62)


def test_rrf_rewards_agreement_between_lists():
    # b is only 2nd in each list, but it's in BOTH: it beats x and y, which are 1st in one.
    assert rrf_fuse([["x", "b"], ["y", "b"]])[0][0] == "b"


def test_rrf_is_best_first_and_includes_every_id_once():
    fused = rrf_fuse([["a", "b", "c"], ["d", "a"]])
    ids = [i for i, _ in fused]
    assert sorted(ids) == ["a", "b", "c", "d"] and ids[0] == "a"
    scores = [s for _, s in fused]
    assert scores == sorted(scores, reverse=True)


def test_rrf_small_k_makes_top_ranks_dominate():
    # With k=1, rank 1 is worth 1/2 and rank 2 only 1/3; with k=60, 1/61 vs 1/62: nearly equal.
    top, second = (dict(rrf_fuse([["a", "b"]], k=1))[i] for i in "ab")
    assert top / second == pytest.approx(1.5)
    top, second = (dict(rrf_fuse([["a", "b"]], k=60))[i] for i in "ab")
    assert top / second < 1.02


def test_rrf_empty_input():
    assert rrf_fuse([]) == [] and rrf_fuse([[], []]) == []


# --- the hybrid retriever (given) ---


class FakeDense:
    """Stands in for Retriever: returns a fixed ranking, no embeddings or API calls."""

    def __init__(self, ranking: list[str]):
        self.by_id = {c.chunk_id: c for c in CHUNKS}
        self.ranking, self.embedder, self.index = ranking, None, None

    def retrieve(self, question, k=5, where=None):
        return [
            SearchResult(rank=r, score=0.5, chunk=self.by_id[cid])
            for r, cid in enumerate(self.ranking[:k], start=1)
        ]


def test_hybrid_rescues_what_dense_ranks_low():
    # Dense puts the GCC chunk last; BM25 puts it first (it says "Bahrain"). RRF lifts it.
    dense = FakeDense(["long#0", "roam#0", "esim#0", "gcc#0"])
    hybrid = HybridRetriever("hybrid", dense=dense, sparse=BM25Index(CHUNKS))
    assert hybrid.retrieve("Bahrain", k=2)[0].chunk.chunk_id == "gcc#0"


def test_modes_delegate():
    dense = FakeDense(["long#0", "roam#0"])
    sparse = BM25Index(CHUNKS)
    assert (
        HybridRetriever("dense", dense=dense, sparse=sparse).retrieve("x", k=1)[0].chunk.chunk_id
        == "long#0"
    )
    assert (
        HybridRetriever("sparse", dense=dense, sparse=sparse)
        .retrieve("*123#", k=1)[0]
        .chunk.chunk_id
        == "esim#0"
    )
