# ADR 0005: Local cross-encoder reranking

- Status: Accepted, then superseded as the default by evaluation (see Update below). The
  reranker stays available as the `hybrid_rerank` mode, an optional extra.
- Date: 2026-12-17

## Context

Fused retrieval ([ADR 0004](0004-rrf-fusion.md)) gives a good candidate set but a rough order.
Both of its inputs score the query and the chunk separately: an embedding per text, or term
statistics. Neither reads the question and the passage together. The model sees only the top 8
chunks, so the order of the top 50 decides what evidence it gets. The verified-citation design
depends on the right passage being in those 8.

## Decision

Rerank the fused top-50 with a **cross-encoder** and keep the top 8.

- Model: **`BAAI/bge-reranker-base`** (`RERANKER_MODEL`), run with `sentence-transformers`'
  `CrossEncoder`, **locally on CPU** (`RERANKER_DEVICE=cpu`). It scores each
  (question, chunk text) pair jointly. Higher means more relevant.
- Behind the `Reranker` port: `adapters/cross_encoder_reranker.py`. The model is loaded on the
  first rerank, not when the container is built. Commands that never rerank (ingestion,
  dense-only evaluation) do not import torch or download the model.
- Pairs are truncated to 512 tokens (`RERANKER_MAX_LENGTH`), the model's limit.
- Ties are broken by `chunk_id`. Model and inference errors are wrapped in `RetrievalError`.
- Agents run several sub-queries per analysis, so they rerank 30 candidates per sub-query
  instead of 50. A question still reranks 50.
- Tests use the adapter with an injected deterministic scorer (pairs in, scores out) and
  `IdentityReranker` for pipeline tests, so no test loads the model.

## Alternatives considered

- **No reranker.** Kept as the `hybrid` ablation arm. Phase 4 measures what reranking adds to
  Recall@8, MRR and nDCG@8, and what it costs in latency.
- **Hosted rerank APIs** (Cohere Rerank, Voyage, Jina). Often stronger and fast, but they add an
  account, a per-query fee, a network dependency and another vendor receiving filing text. The
  port keeps this open: it would be one more adapter.
- **LLM-as-reranker** (ask the model to rank the 50). Uses the configured LLM, but costs tokens
  for 50 chunks of about 800 tokens on every question. That is the long-context cost the
  retrieval path exists to avoid.
- **Larger cross-encoders** (`bge-reranker-large`, `bge-reranker-v2-m3`). Likely more accurate,
  with a longer context for v2-m3, but slower on CPU. The model is a config value, so the
  ablation can try them.
- **GPU or Apple MPS.** Faster, but the stack (Docker, CI) targets CPU-only machines, and the
  device is one config value if a GPU is available.

## Consequences

- Rerank latency now dominates retrieval. On the development machine (Apple silicon, CPU), 50
  pairs took about 4.5 s with the model warm and about 8 s on a process's first rerank. Model
  load is about 1 s once cached. The 8-chunk context and the LLM call follow. Phase 4 records
  p50/p95 latency per mode.
- First use downloads the model (about 1.1 GB) into the Hugging Face cache. The Docker image
  should bake it in (Phase 5).
- `sentence-transformers` pulls in `torch`. On macOS the PyPI wheel is already CPU/MPS-only.
  On Linux (Docker, CI) install torch from the CPU wheel index
  (`--extra-index-url https://download.pytorch.org/whl/cpu`). The default Linux wheel bundles
  CUDA libraries of several GB.
- Chunks are about 800 tokens (ADR 0002) and the reranker reads at most 512 tokens per pair,
  question included. So the end of a long chunk does not affect its score. If evaluation
  shows misses caused by this, options are smaller chunks, scoring overlapping windows and
  taking the max, or a longer-context reranker.
- Reranker scores (sigmoid outputs, 0 to 1) replace RRF scores on the final chunks.
  `RetrievalResult.fused` keeps the pre-rerank order for the debug view.

## Update (2026-12-17): windowed scoring tested; default mode set by Recall@8

### Context

The first ablation showed reranking lowering Recall@8 (hybrid 0.758, hybrid + rerank 0.635).
316 of the 399 chunks are longer than the ~490 tokens left for the passage in a 512-token
(question, chunk) pair (median 741 tokens in the reranker's tokenizer). So the cross-encoder
never read about a third of a typical chunk. This update tests the fix this ADR named:
score overlapping windows and take the max.

### Decision

- Added `hybrid_rerank_windowed` (since removed, see below). Each candidate is cut (with the reranker's own tokenizer, at
  token boundaries) into evenly spaced windows that fit in 512 tokens with the question, each
  sharing at least 64 tokens with the next. The chunk gets its best window's score. A chunk
  that fits is one window, so it scores as before. The `Reranker` port gained a keyword-only
  `windowed` flag, so both modes share one loaded model.
- Compared all four modes on retrieval only (31 answerable questions, top 8, no LLM calls). In
  the same change, questions about several companies became one search per company (see
  `core/retrieval.py`), so all four modes below include it:

| Mode | Recall@8 | MRR@8 | nDCG@8 | No relevant chunk in top 8 | p50 latency |
|---|---|---|---|---|---|
| dense | **0.736** | 0.554 | 0.545 | 4/31 | 236 ms |
| hybrid | 0.734 | 0.515 | 0.518 | 3/31 | 229 ms |
| hybrid_rerank | 0.648 | 0.411 | 0.415 | 5/31 | 3,815 ms |
| hybrid_rerank_windowed | 0.603 | 0.400 | 0.396 | 7/31 | 7,439 ms |

- **The default mode (`RETRIEVAL_MODE`) is now `dense`**, the highest Recall@8, as the rule set
  for this decision required. Its lead over `hybrid` is 0.002, much less than one question
  (about 0.03), so the two are tied on this set. `hybrid` misses one fewer question entirely
  (3/31 vs 4/31), and `dense` has slightly better MRR and nDCG. A larger golden set should
  settle it.

### Consequences

- Windowed scoring does not rescue the reranker. It lowers Recall@8 further (0.648 to 0.603),
  loses more factual questions (0.500 to 0.333) and risk questions (0.762 to 0.619), and doubles
  latency (about 2.1 windows per chunk). It gains only on numeric questions (0.705 to 0.769).
  Truncation was not the main problem: on these filings `bge-reranker-base` ranks other chunks
  above the labelled evidence even when it reads the whole chunk.
- With `dense` as the default, a question no longer runs BM25 or the cross-encoder. It
  retrieves in about 0.24 s instead of about 3.8 s, and the reranker model is not loaded unless
  a rerank mode is chosen. The agents follow the same default.
- BM25, RRF and `hybrid_rerank` stay in the code, selectable by `RETRIEVAL_MODE` and compared
  on every ablation run. [ADR 0004](0004-rrf-fusion.md) still describes how fusion works when
  `hybrid` is chosen.
- Options not yet tried: a stronger or longer-context reranker (`bge-reranker-v2-m3`), smaller
  chunks, or fine-tuning on filing text. Each is a config change or a new adapter behind the
  same port, measured by the same ablation.

### Follow-up (2026-12-17): windowed scoring removed; reranker made optional

- **Windowed scoring is removed** from the `Reranker` port, the cross-encoder adapter and the
  retrieval modes. The reason is YAGNI: it lost on every measure that matters here (Recall@8,
  MRR, nDCG, latency), so no caller needs it, and keeping it would mean a port flag, a tokenizer
  splitter and tests to maintain for an option nobody should pick. The result above stays as the
  record. The full report and per-question records of that run are in
  `evals/history/retrieval_windowed_rerank.md` and
  `evals/history/ablation_details_v2_labels_per_company.jsonl`. If a longer-context or stronger
  reranker is tried later, it is a new adapter or model name, measured by the same ablation.
- **`sentence-transformers` and `torch` are now an optional extra**: `pip install -e ".[rerank]"`.
  The default install (dense or hybrid) does not need them, which saves several GB on Linux.
  Asking for `hybrid_rerank` without the extra fails with a clear `ConfigurationError` from the
  container (and `RetrievalError` from the adapter if a rerank is requested per call), naming
  the install command.

