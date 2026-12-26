# Lesson 08 — Rerankers: read the question and the chunk together

> **Goal:** add a second retrieval stage that re-orders the top 20 candidates with a model that
> reads each (question, chunk) pair *together*. Compare a small cross-encoder, a bigger one, and
> an LLM, on quality, latency, cost and hardware, then decide what ships.
> **Time:** ~2.5 hours (1 h reading, 15 min code, 45 min experiments, 30 min decision, quiz).

Lesson 07 ended with a diagnosis: every loss from hybrid search was a good chunk pushed down by
keyword noise ("phone" matching a 5G page, "20 GB" matching DataGo 20). Neither retriever *reads*:
dense compares two pre-computed vectors, and BM25 counts words. A reranker reads.

Setup: rerankers need PyTorch, kept out of the default install so the Docker image stays small:
```bash
uv sync --group rerank       # ~1 GB: torch, transformers, sentence-transformers
```

---

## Part A — Concepts

### 1. Bi-encoder vs cross-encoder

Our embedding search is a **bi-encoder**: question and chunk are encoded **separately**, each into
one vector, and compared with a dot product.

```
bi-encoder (lesson 03)                 cross-encoder (this lesson)
question ─► encoder ─► vector ─┐       [question] [SEP] [chunk] ─► encoder ─► one score
chunk    ─► encoder ─► vector ─┴► cos
```

| | **Bi-encoder** | **Cross-encoder** |
|---|---|---|
| Input | Question alone; chunk alone | Question and chunk as **one** sequence |
| What attention sees | Words of one text | Every question word next to every chunk word |
| Pre-compute chunks? | **Yes**: embed once at index time | **No**: the score depends on the question |
| Cost per query | 1 embedding + a vector search over millions | 1 model run **per candidate** |
| Accuracy | Good: meaning squeezed into one vector | Better: can check "does *this* chunk answer *this* question?" |

That's why a cross-encoder can tell that "share my phone's internet" matches a chunk about
*tethering*, and that a 5G-coverage chunk mentioning "phone" doesn't answer it. It sees the
words interacting, not two summaries.

And it's why a cross-encoder **can't be the first stage**. Scoring all 201 chunks per question is
already wasteful; for 10 million chunks it's impossible. So:

### 2. Retrieve, then rerank

```
all chunks ──(bi-encoder / BM25: fast, recall-oriented)──► top 20 ──(reranker: slow, precise)──► top 5 ──► LLM
```

- **Stage 1 casts a wide net.** Its job is recall: the right chunk must be *somewhere* in the
  20. Its hit@10 is 0.97 for us.
- **Stage 2 orders the net.** Its job is precision at the top: the right chunks in the 5 the LLM
  sees.
- **A reranker can't rescue what stage 1 missed.** It only re-orders. If a chunk is 25th and you
  fetch 20, it's gone. That's why depth (`RERANK_CANDIDATES`) is a recall vs latency knob: more
  candidates means more chances, and more model runs.

### 3. The kinds of reranker

| Kind | Examples | Quality | Latency (20 candidates) | Cost | Runs where |
|---|---|---|---|---|---|
| **Small cross-encoder** | `ms-marco-MiniLM-L6-v2` (22M params) | Good | ~40 ms on a laptop CPU | Free | Your process |
| **Bigger cross-encoder** | `bge-reranker-base` (278M), `bge-reranker-v2-m3` (568M, multilingual) | Better | 250 ms+ on CPU; fast on GPU | Free, needs hardware | Your process or an inference server |
| **Hosted rerank API** | Cohere Rerank, Voyage, Jina | Strong, multilingual | ~100–300 ms + network | ~$1–2 per 1k searches | Their servers (your data leaves) |
| **LLM as reranker** | Our `gpt-5.4-nano` grading 0–3 | Best here | Seconds | Tokens: ~20 chunks per call | API |
| **Late interaction** | ColBERT | Between bi- and cross-encoder | Fast | Big index (a vector per token) | Specialized index |

**LLM reranking styles:**
- **Pointwise** (ours): grade each passage independently, here all in one call. It's simple and
  parallel, but produces lots of ties.
- **Listwise:** the LLM returns the ids in order. It sees all the candidates at once, but long
  lists suffer position bias and lost-in-the-middle.
- **Pairwise:** "is A or B more relevant?" It's the most accurate, but costs O(n²) calls.

### 4. Reranker scores are for ordering, not for meaning

A cross-encoder outputs a raw logit (MiniLM gave −11.5 to +8.6 across 30 of our questions). It's comparable
*within* one question's candidates, but not across questions or models: 3.2 isn't "80% relevant".
Two consequences:
- `rerank()` just sorts. Don't mix reranker scores with retriever scores.
- If you want a "nothing relevant, refuse" threshold, calibrate it on labelled data first. That's
  the same lesson as lesson 06's judge.

The LLM's 0–3 grades are coarser, so **ties are common**. Ours break ties by the first-stage
rank: if the reranker can't tell two chunks apart, trust the retriever's order.

### 5. Choosing a model: language, domain, size, hardware

- **Language.** MiniLM was trained on MS MARCO, English web search. It can't read our Arabic
  questions. `bge-reranker-v2-m3` can.
- **Domain.** Web search isn't telecom support. A general reranker can still mis-rank telecom
  jargon. Fine-tuning a reranker on your own (question, chunk) pairs is possible, and it's the
  reranker version of lesson 18.
- **Size vs hardware, learned the hard way.** I tried `bge-reranker-v2-m3` (568M params, 2.3 GB)
  on this M2 with 8 GB RAM. The model plus 8 eval threads didn't fit in memory; macOS swapped about
  20 GB to disk and filled it, so the run had to be killed. On a GPU server it's routine. On a
  laptop CPU it's the wrong choice. Check memory **before** you pick a model: weights alone are
  ~4 bytes per parameter in float32 (568M → 2.3 GB), plus activations per batch.
- **Max length.** Cross-encoders read up to ~512 tokens, question and chunk together. Longer
  chunks get truncated silently. Our ~300-token chunks fit; whole documents wouldn't.

### 6. Latency: the budget is end to end

Our answer latency is p50 2.4 s and p95 6.6 s, almost all of it the LLM. Adding a reranker
means:
- **MiniLM, about 40 ms:** invisible to users.
- **bge-reranker-base, about 260 ms on CPU:** noticeable on every request. On a GPU, ~10–20 ms.
- **LLM reranking, about 2.7 s:** doubles time-to-first-token. Unacceptable for chat.

**Parallel load changes this.** Measured alone, bge-reranker-base takes ~260 ms. With 8 threads
sharing the CPU (as in the generation eval) each call took ~2.6 s, because they queue for the same
cores. A CPU reranker serving real traffic hits the same queue. That's why production rerankers run
on GPUs or behind an inference server with batching (Hugging Face TEI, Triton). Run the generation
eval with `--workers 1` for honest per-request latency.

### 7. Our results

First stage, then rerank the top 20 to keep 5. Same 73 answerable questions.

| Configuration | hit@5 | recall@5 | MRR | nDCG@5 | hit@1 | Rerank p50 / p95 | Cost per 1k |
|---|---|---|---|---|---|---|---|
| dense (baseline) | 0.945 | 0.871 | 0.902 | 0.850 | 0.86 | — | — |
| hybrid (lesson 07) | 0.959 | 0.868 | 0.916 | 0.847 | 0.88 | — | — |
| dense + MiniLM | 0.973 | 0.894 | 0.897 | 0.845 | 0.85 | 42 / 100 ms | $0 |
| hybrid + MiniLM | 0.959 | 0.875 | 0.892 | 0.837 | 0.85 | 42 / 80 ms | $0 |
| dense + bge-base | 0.973 | 0.880 | 0.901 | 0.854 | 0.84 | 261 / 446 ms | $0 |
| hybrid + bge-base | **0.986** | 0.884 | 0.901 | 0.852 | 0.84 | 266 / 474 ms | $0 |
| dense + LLM | 0.973 | **0.935** | **0.953** | **0.924** | **0.95** | 2.7 / 3.8 s | $0.61 |
| hybrid + LLM | **0.986** | 0.919 | 0.952 | 0.912 | 0.92 | 2.7 / 3.0 s | $0.61 |
| dense + bge-v2-m3 | — | — | — | — | — | Didn't fit in 8 GB RAM | — |

What to read from it:
- **Cross-encoders improve "is it in the top 5" but not "is it first".** hit@5 rises to
  0.97–0.99; MRR and hit@1 stay flat or drop slightly. They pull missed chunks *into* the top 5
  but don't reliably put the best one first.
- **The LLM reranker is in another league on ordering.** MRR 0.95 and hit@1 0.95: the best chunk
  is first for 95% of questions. It's also 60× slower than MiniLM and doubles the cost per query
  (generation is $0.29 per 1k).
- **Hybrid + a reranker fixes lesson 07's problem.** Hybrid alone lost chunks to BM25 noise; with
  bge-base or the LLM on top, hybrid gets the best hit@5 (0.986, one miss out of 73). Hybrid finds
  more candidates; the reranker throws out the noise. That's why "hybrid + rerank" is the standard
  production stack.
- **The leftover misses are telling.**
  - "Dubai tourist SIM" (h-011) is missed by every *dense*-first configuration, whatever the
    reranker. Dense never fetches the visitor-line chunk into its top 20, and a reranker can't
    promote what isn't there. With a *hybrid* first stage, BM25 brings it into the candidates and
    bge-base or the LLM ranks it in. That's stage 1's recall setting the ceiling, in one question.
  - "Cheapest prepaid plan" (h-071) comes and goes between configurations. It needs *comparing
    prices* across plans, which no relevance model does. That's lesson 09 (query understanding)
    and lesson 10 (tools).

### 8. Running it in production

- **In-process CPU** (what we built): simplest, but adds ~1 GB of torch to the image and competes
  with request handling for CPU.
- **Inference server:** Hugging Face Text Embeddings Inference (TEI) serves rerankers on GPU with
  batching. The app calls it over HTTP.
- **Hosted API:** Cohere or Voyage. No infrastructure, but data leaves your network: a
  data-protection question for a telco.
- **Shrink the model:** ONNX export plus int8 quantization makes cross-encoders 2–4× faster on CPU
  with small accuracy loss.
- **Cache:** the same (question, chunk) pair always gets the same score, so popular questions can be
  cached.

### 9. Our decisions

| Decision | Chosen | Alternatives | Why |
|---|---|---|---|
| Architecture | Two-stage: retrieve 20, rerank to 5 | Rerank everything; no reranker | A cross-encoder can't scan the corpus; 20 is enough given hit@10 = 0.97 |
| Rerankers compared | MiniLM, bge-base, LLM | Cohere API; ColBERT | Spans small/large/LLM on one axis; no new vendor or key |
| LLM style | Pointwise grades 0–3, one call | Listwise; pairwise | One call, robust parsing, ties broken by first-stage rank |
| Ties | First-stage order | Random; reranker-only | The retriever's opinion is the best tie-breaker we have |
| Torch | Optional `rerank` group | Always installed | Keeps the Docker image and CI fast until we decide to ship it |
| Default | **Your call, Task 3** | — | Quality vs latency vs cost vs image size: the evals decide |

---

## Part B — Build

What's already built:
- `rerank.py`: `CrossEncoderReranker`, `LLMReranker` (prompt, structured grades, defenses against
  missing or out-of-range grades), `RerankingRetriever` (two stages, with timing).
- `.env` settings `RERANKER` (none / cross-encoder / llm), `RERANKER_MODEL` and
  `RERANK_CANDIDATES`, used by `make_retriever()`, so the pipeline, the API, the eval and the CI
  gate all follow them.
- `eval_retrieval.py`: `--rerank`, `--rerank-model`, `--rerank-candidates`; it prints the
  reranker's p50/p95 and cost per 1k queries.
- `tests/test_rerank.py`: 9 tests; 7 wait for you.

### Task 1 — `rerank()` (~10 min)
In `src/telco_support_agent/rerank.py`: re-order the results by the reranker's scores, keep the top
k, and give each result its new rank and score. Ties keep the first-stage order. The docstring has
the full contract.
```bash
uv run pytest tests/test_rerank.py
```

### Task 2 — Measure (~30 min; cross-encoders are free, the LLM is ~$0.05 per run)
```bash
uv run python scripts/eval_retrieval.py --rerank cross-encoder --rerank-model cross-encoder/ms-marco-MiniLM-L6-v2 --compare baseline --diff
uv run python scripts/eval_retrieval.py --mode hybrid --rerank cross-encoder --compare baseline --diff
uv run python scripts/eval_retrieval.py --rerank llm --compare baseline --diff
```
The first run downloads the model (90 MB for MiniLM, 1.1 GB for bge-base). Don't try
`bge-reranker-v2-m3` on this laptop (§5).

Look at the `--diff` for hybrid + bge-base. Did it win back the lesson 07 losses (h-014
tethering, h-012 parental controls)?

### Task 3 — Decide what ships (~30 min, ~$0.06)
Pick your best candidate, then check the answers:
```bash
RETRIEVAL_MODE=hybrid RERANKER=cross-encoder uv run python scripts/eval_generation.py --save hybrid-rerank --compare baseline --workers 1
```
(`--workers 1` keeps the latency honest; it takes ~4 minutes.) Weigh:
- correctness, over-refusal and faithfulness, with `--diff`-style per-question reading as in lesson
  07;
- latency added to every request;
- what shipping it means for the Docker image: torch is ~1 GB, so the image grows by roughly 1 GB or more
  (from 879 MB), or you'd need a separate inference server.

Tell me your decision; I'll do the re-saving with you.

---

## Part C — Interview drill

1. Why can't a cross-encoder be your first-stage retriever?
2. Bi-encoder vs cross-encoder: what does the cross-encoder see that the bi-encoder can't?
3. Your reranker improved hit@5 but not MRR. What does that tell you?
4. How do you choose how many candidates to rerank?
5. Cross-encoder, hosted rerank API or LLM reranker: how do you choose?
6. Can you threshold a cross-encoder score to decide "no relevant document"?
7. The reranker is fast in your benchmark but slow in production. Why?
8. Hybrid alone didn't help; hybrid + reranker did. Explain.

Answers: `interview-bank.md` §08.
