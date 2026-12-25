# Lesson 07 — BM25 & hybrid search: when keywords beat embeddings

> **Goal:** add keyword search (BM25) next to the embeddings, fuse the two with Reciprocal Rank
> Fusion, and decide **with the evals** whether it ships. Write BM25's scoring formula and RRF
> yourself; everything else is built.
> **Time:** ~2.5 hours (1 h reading, 30 min code, 45 min experiments and the decision, quiz).

Lessons 05 and 06 gave us a baseline and a way to tell whether a change helps. This is the first
change we measure. One question to keep in mind: our 4 retrieval misses are "Dubai tourist SIM",
"cheapest prepaid plan", "can I use my data in Bahrain?" and an Arabic question. Which of them can
*keyword* search possibly fix?

---

## Part A — Concepts

### 0. Vocabulary: "chunk" = the thing we search

Throughout this lesson, **chunk** means the same thing it has since lesson 02: **one piece of one
document**, the unit that gets indexed, retrieved and shown to the LLM.

How we get them (`chunk_by_headings`, lesson 02):
- **Corpus:** our markdown documents in `data/docs/` (`plans/`, `policy/`, `faq/`).
- **Split:** each document is cut at its headings, and any section over 300 tokens is cut again.
- **Name:** each piece is `<doc_id>#<n>`. `faq-roaming` becomes `faq-roaming#0` … `faq-roaming#6`.
- **Total:** 201 chunks for the whole corpus.
- **Metadata:** every chunk keeps its document's metadata (market, doc type, dates, whether it's
  superseded). That's what the `where={"market": ...}` filters use.
- **Context header:** every chunk gets a header prepended (`context`, e.g. "Travel GCC (UAE)"). The
  header + text is `embed_text`, which is what we embed **and** what BM25 indexes.

A real one, `plan-travel-gcc-uae#0` (its `embed_text`):

```
Travel GCC (UAE)

Roaming add-on from TelcoX UAE.
**Price:** 45.00 AED every 7 days
**Available now** (since 2026-01-01).
| Roaming data | 3 GB in Saudi Arabia, Bahrain, Kuwait, Oman, Qatar |   (plus a few more rows)
```

**Why search chunks and not whole documents?**
- **Precision:** a match points at the section that answers, not a 3-page policy.
- **Fit:** only a few chunks fit in the LLM's prompt.
- **Sharper scores:** each chunk's embedding is about one topic.

**Chunk = "document" in the textbooks.** Search literature (and BM25's formula) says "document"
for whatever unit you index. Here that unit is a chunk. So in §3:
- **N** = 201, the number of chunks;
- **df** = how many *chunks* contain the word;
- **len** = the chunk's length in tokens;
- **avg_len** = the average over all chunks (~32 tokens after dropping stopwords).

When this lesson says "a short chunk scores higher", it means a short *section*, not a short file.

**Chunking choices change keyword search too:**
- Big chunks would dilute BM25's length normalization.
- Tiny chunks would split "Bahrain" from the price it belongs to.

Our heading-based chunks keep one plan's facts together, which is why the Bahrain question works.

### 1. Dense vs sparse retrieval

| | **Dense** (embeddings, lesson 03) | **Sparse** (keywords: BM25) |
|---|---|---|
| Represents text as | ~1,500 numbers, all non-zero | A vocabulary-sized vector, almost all zeros (one slot per word) |
| Matches | **Meaning**: "share my internet" ≈ "tethering" | **Exact words**: "*123#", "Max Elite", "Bahrain" |
| Strong at | Paraphrase, synonyms, other languages, vague questions | Rare terms, codes, product names, numbers, typos-free jargon |
| Weak at | Exact identifiers, rare names it never saw, "which one says *X*?" | Synonyms, paraphrase, anything not literally in the text |
| Cost | An embedding API call per query, a vector index | Microseconds, no model, no API |
| Explainable? | No: "the vectors were close" | Yes: "these words matched, this one is rare" |

They fail on **different** questions. That's the whole case for combining them: two retrievers
with uncorrelated errors make a better pair than either alone, the same reason ensembles work in
ML.

Why dense misses exact terms: an embedding squeezes a chunk into one point. "Bahrain" is one word
in a chunk about the GCC Day Pass's price and validity; it barely moves the vector. The query "can
I use my data in Bahrain?" lands near *generic* data and roaming chunks instead.

### 2. The inverted index

Search engines don't scan every document. They store, for each word, the documents containing it:

```
"bahrain"   → {plan-max-elite-ksa#0: 1, plan-max-elite-uae#0: 1,
               plan-travel-gcc-ksa#0: 1, plan-travel-gcc-uae#0: 1}
"tethering" → {fair-usage-policy#3: 3, faq-network-devices#3: 2, faq-network-devices#4: 2}
```

A query only touches the lists for its own words, so cost depends on how rare the words are, not on
the corpus size. That's how Elasticsearch searches billions of documents. Ours: 201 chunks, 936
distinct terms, 4,917 postings, built in 7 ms, searched in ~0.04 ms.

### 3. From TF-IDF to BM25

Score a chunk for a query by adding up a score per query word. What should a word's score depend on?

1. **How rare the word is (IDF).** "data" is in 86 of our 201 chunks and tells you little. "Bahrain" is
   in 4 and tells you a lot.
   `idf = ln(1 + (N − df + 0.5) / (df + 0.5))`, where N = number of chunks and df = chunks
   containing the word.
2. **How often it appears in the chunk (TF), with diminishing returns.** The 1st "roaming" is strong
   evidence; the 5th adds little. Raw TF (as in plain TF-IDF) lets keyword stuffing win.
3. **The chunk's length.** One mention in a 30-word chunk means more than one in a 3,000-word page.

BM25 ("Best Match 25", from 1994, still the default in Lucene, Elasticsearch and OpenSearch) puts
these together. For one query term in one chunk:

```
                       tf · (k1 + 1)
score = idf · ─────────────────────────────────────
               tf + k1 · (1 − b + b · len / avg_len)
```

- **k1** (usually 1.2–2.0) controls saturation. As tf grows, the fraction tends to (k1 + 1), so no
  word can contribute more than `idf · (k1 + 1)`, however often it repeats.
- **b** (usually 0.75) controls length normalization. b = 0 ignores length; b = 1 fully divides by
  relative length.

**Worked example** (tf = 2, chunk of average length, idf = 2.0, k1 = 1.2, b = 0.75): the
length factor is `1 − 0.75 + 0.75 · 1 = 1`, so the denominator is `2 + 1.2 = 3.2`, and the score is
`2.0 · 2 · 2.2 / 3.2 = 2.75`. With tf = 10 it would be `2.0 · 22 / 11.2 = 3.93`: five times the
occurrences, 1.4 times the score.

### 4. Tokenization decides what can match

BM25 matches tokens, so the tokenizer is half the algorithm. Ours (`bm25.py: tokenize`):
- lowercases, so "GCC" matches "gcc";
- keeps USSD codes (`*123#`) and decimals (`75.00`) as single tokens, which a naive split breaks;
- drops a short stopword list ("the", "is", "how"). IDF would push them near zero anyway.

What we deliberately **don't** do, and what it costs:

| Technique | What it does | Why we skip it (for now) |
|---|---|---|
| **Stemming** (Porter) / lemmatization | "roaming", "roams" → "roam" | Adds a dependency; our corpus is small and consistent |
| **Synonyms** | "internet sharing" → also "tethering" | Hand-maintained lists rot; this is what dense is for |
| **Arabic analysis** | Normalizing alef forms, stripping "ال" | Our chunks are English, so an Arabic query shares no tokens with them whatever we do |
| **N-grams / phrases** | "day pass" as one unit | Small gain, more index; BM25 already rewards both words |

The Arabic row matters: BM25 scores **0** on our Arabic questions. Only the multilingual
embeddings can serve them. That's one reason hybrid beats replacing dense with sparse.

### 5. Fusing two rankings: the score problem

Dense gives cosine similarities around 0.2–0.6. BM25 gives unbounded scores around 0–20, which
depend on the query's length and words. You can't add them. Options:

| Method | How | Trade-off |
|---|---|---|
| **Convex combination** | Normalize each (min-max or z-score per query), then `α · dense + (1 − α) · sparse` | Uses score *magnitudes*, which carry information, but normalization is fragile (one outlier squashes the rest) and α needs tuning per corpus |
| **Reciprocal Rank Fusion (RRF)** | Ignore scores, use ranks: `Σ 1 / (k + rank)` | No tuning, no normalization, robust. Throws away "how much better" #1 was than #2 |
| **Learned fusion / reranker** | A model scores the merged candidates | Best quality, costs latency and a model: lesson 08 |

### 6. Reciprocal Rank Fusion

For each chunk, add `1 / (k + rank)` from every list it appears in (rank from 1). Missing from a
list? It gets nothing from that list.

Example, k = 60:

| Chunk | Dense rank | BM25 rank | RRF score |
|---|---|---|---|
| A | 1 | — | 1/61 = 0.0164 |
| B | 2 | 1 | 1/62 + 1/61 = **0.0325** |
| C | — | 2 | 1/62 = 0.0161 |

B wins: it's only 2nd in dense, but **both** retrievers like it. RRF rewards agreement.

**What k does.** With k = 1, rank 1 is worth 1/2 and rank 2 only 1/3: the top of each list
dominates. With k = 60, 1/61 vs 1/62: nearly flat, so appearing in both lists matters more than
exact position. k = 60 comes from the original paper (Cormack et al., 2009) and is the default in
Elasticsearch, OpenSearch, Weaviate and Qdrant. We measured k ∈ {10, 30, 60} and candidate depth
∈ {10, 20, 40} on our golden set: hit@5 and MRR didn't move at all, recall by under 0.01. That
robustness is RRF's selling point.

**Candidate depth.** Each retriever returns its top `candidates` (we use 20), RRF merges, and we
keep the top k. Too shallow and a chunk BM25 ranks 25th can never be rescued; too deep costs time
(negligible for us).

### 7. Where hybrid lives in production

You rarely write BM25 yourself at work. You choose where it runs:

| Option | Notes |
|---|---|
| **Elasticsearch / OpenSearch** | Mature BM25 with analyzers for every language, plus kNN vectors and built-in RRF. The usual choice if search already exists |
| **Vector DBs with hybrid**: Weaviate, Qdrant, Milvus, Pinecone | Sparse vectors next to dense, fusion built in |
| **Postgres**: `tsvector` full-text + `pgvector` | One database for everything; fuse in SQL. Good up to millions of rows |
| **Learned sparse**: SPLADE, BGE-M3 sparse | A model predicts which words (including ones *not* in the text) matter. Sparse and explainable, with some synonym power. Needs a model at index and query time |
| **In-process** (`rank_bm25`, `bm25s`, ours) | Fine for thousands of chunks; rebuild on every start |

Why we wrote our own: 60 lines, no dependency, and you can now explain every number it produces. We
build it from the chunks stored in the vector index (`all_chunks()`), so the two indexes can't
drift apart. It also works in the Docker image, which ships `data/chroma` but no source documents.

### 8. Our results

Same 73 answerable questions, k = 5. Run it yourself in Task 3.

| Mode | hit@5 | recall@5 | MRR | nDCG@5 | hit@1 |
|---|---|---|---|---|---|
| dense (baseline) | 0.945 | 0.871 | 0.902 | 0.850 | 0.86 |
| sparse (BM25 only) | 0.945 | 0.790 | 0.868 | 0.784 | 0.82 |
| **hybrid (RRF)** | **0.959** | 0.868 | **0.916** | 0.847 | **0.88** |

What to read from this:
- **BM25 alone is surprisingly strong.** It ties dense on hit@5 with no model at all. That's common
  on product catalogues full of names and numbers. Its recall is lower because it misses the second
  relevant chunk when that one uses different words.
- **Hybrid wins a little, and the averages hide what happened.** 9 questions changed. 3 got better,
  including seed-001 ("can I use my data in Bahrain?"), from **missed entirely to rank 1** with full
  recall, because BM25 matched "Bahrain" literally. That's one of lesson 06's over-refusals. 5 got
  worse, mostly losing a *second* relevant chunk from the top 5 (e.g. "share my phone's internet":
  BM25 doesn't know it means tethering, and its noise pushes the second chunk out).
- **It's inside the noise.** The 95% confidence intervals overlap heavily: +0.014 hit is one
  question out of 73. The honest summary is: hybrid fixes a real failure class (exact names that
  dense blurs) and costs a little recall elsewhere.
- **It can't fix the other misses,** as the opening question suggested. "Tourist" isn't in the
  visitor-line policy; "cheapest" needs comparing prices, not matching words; the Arabic question
  shares no tokens with English chunks. Those need query understanding (lesson 09) or a reranker
  (lesson 08).

### 9. Our decisions

| Decision | Chosen | Alternatives | Why |
|---|---|---|---|
| Sparse method | BM25, written by hand | TF-IDF; `rank_bm25`; SPLADE; Elasticsearch | Industry default, no dependency, fully explainable; Elasticsearch is the production answer at scale |
| k1, b | 1.2, 0.75 | Tuning them | The standard defaults; with 73 questions, tuning would overfit the golden set |
| What gets indexed | `embed_text` (context header + text) | Text only | The header carries the plan name and market, the exact terms BM25 is good at |
| Fusion | RRF, k = 60, 20 candidates each | Convex combination; a reranker | No tuning, robust (our sweep proved it); the reranker is next lesson |
| Default mode | **Your call, Task 4** | — | The evals decide, not the hype |

---

## Part B — Build

What's already built:
- `bm25.py`: `tokenize`, `idf`, `BM25Index` (inverted index, search, metadata filters).
- `retrieval.py`: `HybridRetriever` (modes `dense` / `sparse` / `hybrid`) and `make_retriever()`,
  which reads `RETRIEVAL_MODE` from `.env`. The pipeline, the eval script and the CI gate all use
  it.
- `eval_retrieval.py`: `--mode`, `--rrf-k`, `--candidates`, and `--diff` (per-question changes vs
  `--compare`).
- `tests/test_hybrid_search.py`: 19 tests; 15 wait for your two functions.

### Task 1 — BM25's term score (~10 min)
Implement `term_score` in `src/telco_support_agent/bm25.py`. The formula is in the docstring and
§3. Tests: worked example (2.75), tf = 0, saturation, length normalization, b = 0.
```bash
uv run pytest tests/test_hybrid_search.py -k "term or bm25"
```

### Task 2 — Reciprocal Rank Fusion (~10 min)
Implement `rrf_fuse` in `src/telco_support_agent/retrieval.py` (§6). Then everything passes:
```bash
uv run pytest
```

### Task 3 — Measure (~20 min, free: embeddings are cached)
```bash
uv run python scripts/eval_retrieval.py --mode sparse --compare baseline --diff
uv run python scripts/eval_retrieval.py --mode hybrid --compare baseline --diff
```
Pick **one question hybrid made worse** and explain why from `--misses`-style evidence. Try
`uv run python scripts/search.py "<question>" --mode sparse` (or `dense`) too, to see each
retriever's list on its own. Is the loss a problem a customer would notice?

### Task 4 — Decide whether hybrid ships (~20 min, ~$0.06)
Retrieval metrics are a proxy. What matters is the answers:
```bash
RETRIEVAL_MODE=hybrid uv run python scripts/eval_generation.py --save hybrid --compare baseline
```
Look at over-refusal (did seed-001 get answered?), correctness and faithfulness. Then decide:
- **Ship it:** set `RETRIEVAL_MODE=hybrid` in `.env` and `.env.example`, re-save the retrieval
  baseline (`eval_retrieval.py --save baseline`) and the generation baseline in the same change
  (lesson 06: baselines move with the code), and fill the ROADMAP's v1 row.
- **Don't:** keep `dense`, and write one line in the ROADMAP saying why. A measured "no" is a
  perfectly good result, and an interview story too.

Tell me your decision and reasoning; I'll do the re-saving with you.

---

## Part C — Interview drill

1. Dense retrieval misses "*123#" and "Max Elite". Why, and what fixes it?
2. Write BM25 for one term. What do k1 and b do?
3. Why does BM25 saturate term frequency? What attack does that stop?
4. Why can't you just add a cosine score to a BM25 score?
5. Explain RRF. What does k = 60 do compared with k = 1?
6. Hybrid improved hit@5 by 0.014 on 73 questions. Ship it?
7. When would BM25 alone beat embeddings? When is it useless?
8. Where would you run hybrid search for 50 million documents?

Answers: `interview-bank.md` §07.
