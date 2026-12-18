## Before per-company retrieval and windowed reranking (v2 labels, run on 2026-12-17)

Superseded. In this run every question was one global search, so a cross-company question could get chunks from only one company (X-01 and X-04 got none from Apple under `hybrid_rerank`). The reranker scored only the first 512 tokens of each chunk, and the long-context baseline got no prompt-cache hits between questions within a run. Answers were generated with `hybrid_rerank`. Retrieval was read from the v1 run. Per-question records: `evals/history/ablation_details_v2_labels.jsonl`.

| Mode | Recall@8 | MRR@8 | nDCG@8 | No relevant chunk in top 8 | p50 latency | p95 latency | Cost/query |
|---|---|---|---|---|---|---|---|
| dense | 0.715 | 0.556 | 0.530 | 4/31 | 234 ms | 293 ms | $0.000000 |
| hybrid | 0.758 | 0.498 | 0.523 | 3/31 | 238 ms | 329 ms | $0.000000 |
| hybrid_rerank | 0.635 | 0.409 | 0.408 | 5/31 | 3,832 ms | 3,991 ms | $0.000000 |

| Category (n) | dense | hybrid | hybrid_rerank |
|---|---|---|---|
| cross_company (5) | 0.431 | 0.531 | 0.436 |
| factual (6) | 0.833 | 1.000 | 0.500 |
| numeric (13) | 0.744 | 0.731 | 0.705 |
| risk (7) | 0.762 | 0.762 | 0.762 |

| System | n | Accuracy | Answerable correct | Mean fact recall | Traps rejected | False "not found" | Citations verified | Fully verified answers | Cost/query | p50 latency | p95 latency |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hybrid_rerank (all questions) | 39 | 30/39 (77%) | 22/31 (71%) | 0.75 | 8/8 (100%) | 4/31 (13%) | 49/49 (100%) | 27/27 (100%) | $0.000825 | 5,503 ms | 7,490 ms |
| hybrid_rerank (long-context subset) | 10 | 7/10 (70%) | 5/8 (62%) | 0.69 | 2/2 (100%) | 1/8 (12%) | 12/12 (100%) | 7/7 (100%) | $0.000831 | 5,856 ms | 10,247 ms |
| long-context baseline (subset) | 10 | 8/10 (80%) | 6/8 (75%) | 0.89 | 2/2 (100%) | 0/8 (0%) | 16/20 (80%) | 6/8 (75%) | $0.008408 | 1,426 ms | 2,983 ms |

The baseline's 831,550 cached input tokens in that run were left over from the v1 run, which had sent the same prompts. Within the v1 run itself, none of the 7 questions asked about a filing already sent read it from the cache.
