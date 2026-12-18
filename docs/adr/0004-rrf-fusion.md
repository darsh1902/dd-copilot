# ADR 0004: Reciprocal Rank Fusion for hybrid retrieval

- Status: Accepted
- Date: 2026-12-17

## Context

Retrieval runs two searches over the same chunks (same `chunk_id`s):

- **Dense** (Qdrant, `text-embedding-3-small`, cosine similarity) finds passages that mean
  the same thing in different words: a question about "overseas production partners" can
  find a passage that only says "contract manufacturers".
- **BM25** (`rank_bm25`) finds exact terms that embeddings blur: defined names, product names,
  numbers, legal phrases ("Digital Markets Act", "Item 1C", "goodwill impairment").

10-K questions need both. The two lists have to be merged into one ranking. Their scores are on
unrelated scales. Cosine similarities bunch together (the dense top 8 for one test question
on this corpus all scored between 0.40 and 0.49). BM25 scores are unbounded and depend on query
length and corpus statistics. So the scores cannot be added or compared directly.

## Decision

Fuse with **Reciprocal Rank Fusion** (Cormack, Clarke and Büttcher, SIGIR 2009):

    score(chunk) = sum over lists of 1 / (k + rank in that list),   k = 60, rank 1-based

- Inputs: dense top-50 and BM25 top-50 (`DENSE_K`, `BM25_K`), with the same metadata filters.
- Output: the fused ranking. In `hybrid` mode its top-8 (`TOP_N`) go to the model. In
  `hybrid_rerank` mode its top-50 (`RERANK_CANDIDATES`) go to the cross-encoder
  ([ADR 0005](0005-cross-encoder-reranking.md)).
- `k = 60` (`RRF_K`) is the value from the original paper and the common default. It flattens
  the gap between rank 1 and rank 10, so a chunk that ranks well in both lists beats one that
  tops a single list.
- Ties are broken by `chunk_id`, and a chunk repeated within one list counts once, so fusion is
  deterministic.
- `core/retrieval.py` implements it as a pure function, `reciprocal_rank_fusion`, unit-tested
  on hand-computed scores.

## Alternatives considered

- **Weighted sum of normalised scores** (min-max or z-score per list, then `a*dense +
  (1-a)*bm25`). It uses more information than ranks, but needs a weight and a normalisation
  that must be tuned on labelled data. Min-max is also unstable when one list has a single
  strong hit. RRF needs neither, and Phase 4 will show whether a tuned blend beats it.
- **Qdrant's built-in hybrid query** (sparse vectors plus server-side RRF or DBSF fusion). It
  would move BM25 into Qdrant, which means sparse-vector ingestion and the `VectorStore` port
  growing a hybrid method, and fusion would leave our code. That makes the ablation harder to
  control and test with fakes. Worth revisiting if the corpus outgrows an in-memory BM25.
- **Dense only.** Kept as an ablation arm (`RETRIEVAL_MODE=dense`), not as the default.
- **Learned fusion.** Too little labelled data (a 30–50 question golden set) to train one.

## Consequences

- Fusion is about 10 lines of pure code with no parameters to tune beyond `k`.
- RRF scores (at most 2/61, about 0.033) mean nothing on their own and only order chunks. The
  CLI labels them as RRF scores. The reranker's scores replace them in `hybrid_rerank` mode.
- Each retrieval runs both searches. BM25 over a few thousand chunks in memory takes
  milliseconds, so the cost is the query embedding, which dense search needs anyway.
- `RetrievalResult` keeps the dense, BM25 and fused lists, so the ablation and the UI's debug
  view can show where each chunk came from.
- The Phase 4 ablation (`dense` vs `hybrid` vs `hybrid_rerank`) is what validates this choice.
  Until then, fusion is the default because it is cheap and well established, not because it
  was measured on this corpus.
