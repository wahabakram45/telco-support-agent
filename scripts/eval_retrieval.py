"""Score retrieval on the golden set. Lesson 05.

Run: uv run python scripts/eval_retrieval.py                     # print the report
     uv run python scripts/eval_retrieval.py --misses            # what was retrieved for each miss
     uv run python scripts/eval_retrieval.py --save baseline     # save to data/eval/results/
     uv run python scripts/eval_retrieval.py --compare baseline  # deltas against a saved run
     uv run python scripts/eval_retrieval.py --mode hybrid --compare baseline --diff   # lesson 07
     uv run python scripts/eval_retrieval.py --rerank cross-encoder --compare baseline --diff  # 08
"""

import argparse
import json

from telco_support_agent.config import get_settings
from telco_support_agent.golden import load_corpus_chunks, load_golden
from telco_support_agent.retrieval import HybridRetriever
from telco_support_agent.retrieval_eval import METRICS, RESULTS_DIR, RetrievalReport, evaluate


def show(report: RetrievalReport, baseline: RetrievalReport | None) -> None:
    k = report.k
    print(
        f"Golden set: {report.n_items} questions, {report.n_scored} scored "
        f"({len(report.skipped)} unanswerable skipped)   config: {report.config}\n"
    )
    print(f"{'metric':<14}{'value':>7}   95% CI          " + ("Δ vs baseline" if baseline else ""))
    for m in METRICS:
        lo, hi = report.ci95[m]
        line = f"{f'{m}@{k}':<14}{report.overall[m]:>7.3f}   [{lo:.3f}, {hi:.3f}]"
        if baseline:
            line += f"   {report.overall[m] - baseline.overall[m]:+.3f}"
        print(line)
    curve = "  ".join(f"@{n}: {v:.2f}" for n, v in report.hit_curve.items())
    print(f"\nhit curve      {curve}\n")

    cols = ["hit", "recall", "mrr", "ndcg", "distractor"]
    print(f"{'category':<22}{'n':>3}" + "".join(f"{c:>11}" for c in cols))
    for cat, row in report.by_category.items():
        print(f"{cat:<22}{row['n']:>3.0f}" + "".join(f"{row[c]:>11.2f}" for c in cols))


def show_misses(report: RetrievalReport) -> None:
    misses = [r for r in report.items if r.hit == 0]
    print(f"\n{len(misses)} misses (nothing relevant in the top {report.k}):")
    for r in misses:
        print(f"\n  [{r.id}] ({r.category}, {r.market}) {r.question}")
        print(f"      relevant chunks in corpus: {r.n_relevant}")
        for i, x in enumerate(r.retrieved, start=1):
            mark = "✓" if x.grade else ("⚠ distractor" if x.distractor else "")
            print(f"      {i:>2}. {x.score:.3f}  {x.chunk_id:<40} {mark}")


def show_diff(report: RetrievalReport, baseline: RetrievalReport) -> None:
    """Per-question changes vs the baseline: an average hides wins and losses that cancel."""
    before = {r.id: r for r in baseline.items}
    changed = [
        (r, before[r.id])
        for r in report.items
        if r.id in before and (r.mrr, r.recall) != (before[r.id].mrr, before[r.id].recall)
    ]
    print(f"\n{len(changed)} questions changed (mrr / recall, baseline → now):")
    for r, b in sorted(changed, key=lambda x: x[0].mrr - x[1].mrr):
        up, down = r.mrr > b.mrr or r.recall > b.recall, r.mrr < b.mrr or r.recall < b.recall
        sign = "~" if up and down else "+" if up else "-"  # ~ = mixed
        print(
            f"  {sign} [{r.id}] mrr {b.mrr:.2f} → {r.mrr:.2f}   recall {b.recall:.2f} → "
            f"{r.recall:.2f}   {r.question[:60]}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--save", metavar="LABEL", help="save the run under this label")
    parser.add_argument("--compare", metavar="LABEL", help="show deltas against a saved run")
    parser.add_argument("--misses", action="store_true", help="print every miss in detail")
    parser.add_argument("--diff", action="store_true", help="per-question changes (with --compare)")
    parser.add_argument(
        "--mode", choices=["dense", "sparse", "hybrid"], help="default: RETRIEVAL_MODE"
    )
    parser.add_argument("--rrf-k", type=int, default=60, help="RRF constant (hybrid only)")
    parser.add_argument("--candidates", type=int, default=20, help="per-retriever depth (hybrid)")
    parser.add_argument(
        "--rerank", choices=["none", "cross-encoder", "llm"], help="default: RERANKER (lesson 08)"
    )
    parser.add_argument("--rerank-model", help="cross-encoder model; default: RERANKER_MODEL")
    parser.add_argument("--rerank-candidates", type=int, help="default: RERANK_CANDIDATES")
    args = parser.parse_args()

    settings = get_settings()
    chunks = load_corpus_chunks()
    mode = args.mode or settings.retrieval_mode
    retriever = HybridRetriever(mode, candidates=args.candidates, rrf_k=args.rrf_k)
    reranker_kind = args.rerank or settings.reranker
    if reranker_kind != "none":
        from telco_support_agent.rerank import (
            CrossEncoderReranker,
            LLMReranker,
            RerankingRetriever,
        )

        scorer = (
            LLMReranker()
            if reranker_kind == "llm"
            else CrossEncoderReranker(args.rerank_model or settings.reranker_model)
        )
        depth = args.rerank_candidates or settings.rerank_candidates
        retriever = RerankingRetriever(retriever, scorer, candidates=depth)
    report = evaluate(load_golden(), retriever, chunks, k=args.k, label=args.save or "dev")
    report.config["retrieval_mode"] = mode
    if reranker_kind != "none":
        report.config["reranker"] = retriever.reranker.name
        report.config["rerank_candidates"] = retriever.candidates
        secs = sorted(retriever.stats.seconds)
        cost = getattr(retriever.reranker, "cost_usd", 0.0)
        print(
            f"reranker {retriever.reranker.name}: p50 {secs[len(secs) // 2] * 1000:.0f} ms, "
            f"p95 {secs[int(0.95 * len(secs))] * 1000:.0f} ms per query, "
            f"${cost / len(secs) * 1000:.2f} per 1k queries\n"
        )
    baseline = None
    if args.compare:
        path = RESULTS_DIR / f"retrieval_{args.compare}.json"
        baseline = RetrievalReport(**json.loads(path.read_text()))
    show(report, baseline)
    if args.diff and baseline:
        show_diff(report, baseline)
    if args.misses:
        show_misses(report)
    if args.save:
        print(f"\nsaved → {report.save()}")


if __name__ == "__main__":
    main()
