# ADR 0005: Local cross-encoder reranking

- Status: Accepted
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
