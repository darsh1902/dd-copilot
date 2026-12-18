## Windowed reranking tested, then removed (run on 2026-12-17)

`hybrid_rerank_windowed` scored each chunk by its best overlapping window that fits in the cross-encoder's 512 tokens with the question (about 2.1 windows per chunk), instead of the chunk's first 512 tokens. It did worse than plain reranking and took twice as long, so it was removed (YAGNI; see docs/adr/0005-cross-encoder-reranking.md). This run already used per-company search for cross-company questions. Per-question records: `evals/history/ablation_details_v2_labels_per_company.jsonl`.

| Mode | Recall@8 | MRR@8 | nDCG@8 | No relevant chunk in top 8 | p50 latency | p95 latency | Cost/query |
|---|---|---|---|---|---|---|---|
| dense | 0.736 | 0.554 | 0.545 | 4/31 | 243 ms | 516 ms | $0.000000 |
| hybrid | 0.734 | 0.515 | 0.518 | 3/31 | 236 ms | 305 ms | $0.000000 |
| hybrid_rerank | 0.648 | 0.411 | 0.415 | 5/31 | 3,793 ms | 3,966 ms | $0.000000 |
| hybrid_rerank_windowed | 0.603 | 0.400 | 0.396 | 7/31 | 7,297 ms | 7,656 ms | $0.000000 |

| Category (n) | dense | hybrid | hybrid_rerank | hybrid_rerank_windowed |
|---|---|---|---|---|
| cross_company (5) | 0.564 | 0.386 | 0.519 | 0.469 |
| factual (6) | 0.833 | 1.000 | 0.500 | 0.333 |
| numeric (13) | 0.744 | 0.731 | 0.705 | 0.769 |
| risk (7) | 0.762 | 0.762 | 0.762 | 0.619 |
