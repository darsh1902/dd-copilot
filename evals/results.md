# Ablation results

Run on 2026-12-17 by `evals/run_ablation.py`. Generated file: re-run the script rather than editing it.

## Setup

- Corpus: FY2026 10-Ks for AAPL, MSFT, NKE. Golden sets: 31 answerable questions, 8 "not found" traps (`evals/answer_golden.jsonl`).
- LLM `gpt-6-luna` (reasoning effort `low`), embeddings `text-embedding-3-small`, reranker `BAAI/bge-reranker-base` on cpu. Prompt `answer_v1`.
- Retrieval: top 8 chunks; dense top-50 + BM25 top-50, RRF k=60; 50 fused candidates reranked.
- Filters: ticker and year inferred from each question by the app's rules, as in production.
- One run per system. With 31 questions, a difference of one question is about 3 points of recall or accuracy, so small gaps are noise.

## Retrieval (no LLM calls)

Relevant chunks are those containing the label's verbatim evidence quote. Latency is the whole retrieval call (query embedding, searches, fusion, CPU reranking) after a warm-up. Cost is query embeddings only.

Not re-run: these retrieval results are read from `evals/history/ablation_details_v1_labels.jsonl`. Retrieval does not depend on the expected facts, and the relevant chunks are unchanged.

| Mode | Recall@8 | MRR@8 | nDCG@8 | No relevant chunk in top 8 | p50 latency | p95 latency | Cost/query |
|---|---|---|---|---|---|---|---|
| dense | 0.715 | 0.556 | 0.530 | 4/31 | 234 ms | 293 ms | $0.000000 |
| hybrid | 0.758 | 0.498 | 0.523 | 3/31 | 238 ms | 329 ms | $0.000000 |
| hybrid_rerank | 0.635 | 0.409 | 0.408 | 5/31 | 3,832 ms | 3,991 ms | $0.000000 |

Recall@8 by question category:

| Category (n) | dense | hybrid | hybrid_rerank |
|---|---|---|---|
| cross_company (5) | 0.431 | 0.531 | 0.436 |
| factual (6) | 0.833 | 1.000 | 0.500 |
| numeric (13) | 0.744 | 0.731 | 0.705 |
| risk (7) | 0.762 | 0.762 | 0.762 |

## Answers (v2 labels)

Scored with rules against each label's expected facts (`core.evaluation`), not an LLM judge. An answerable question is **correct** only if the answer says it was found and states every expected fact (all its numbers, or most of its words for a fact without numbers). A trap is correct if the answer is "not found". The rules can miss correct paraphrases, so read accuracy as a lower bound. **Citations verified** counts every citation that `core.verify` matched to its source (chunk for RAG, page for long-context); **fully verified** is the share of found answers whose citations all verified.

| System | n | Accuracy | Answerable correct | Mean fact recall | Traps rejected | False "not found" | Citations verified | Fully verified answers | Cost/query | p50 latency | p95 latency |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hybrid_rerank (all questions) | 39 | 30/39 (77%) | 22/31 (71%) | 0.75 | 8/8 (100%) | 4/31 (13%) | 49/49 (100%) | 27/27 (100%) | $0.000825 | 5,503 ms | 7,490 ms |
| hybrid_rerank (long-context subset) | 10 | 7/10 (70%) | 5/8 (62%) | 0.69 | 2/2 (100%) | 1/8 (12%) | 12/12 (100%) | 7/7 (100%) | $0.000831 | 5,856 ms | 10,247 ms |
| long-context baseline (subset) | 10 | 8/10 (80%) | 6/8 (75%) | 0.89 | 2/2 (100%) | 0/8 (0%) | 16/20 (80%) | 6/8 (75%) | $0.008408 | 1,426 ms | 2,983 ms |

Long-context subset: AAPL-01, AAPL-07, AAPL-08, MSFT-02, MSFT-06, MSFT-07, NKE-02, NKE-07, TRAP-01, TRAP-07. Each call sends one whole filing (60,299 to 99,989 tokens of context); 831,550 input tokens were served from the prompt cache across the subset.

Incorrect answers:

- `hybrid_rerank_answer` **AAPL-05** (said not found): Not found in the filings.
- `hybrid_rerank_answer` **AAPL-07** (fact recall 0.50): Apple says a significant majority of its manufacturing is performed in whole or in part by outsourcing partners located primarily in China mainland, India, Japan, South Korea, Taiwan and Vietnam. It warns that global supply chains can be highly concentrated, and disruption or instability in regions where it relies on single or limited sources for critical components could cause significant disruptions.
- `hybrid_rerank_answer` **MSFT-06** (said not found): Not found in the filings.
- `hybrid_rerank_answer` **MSFT-07** (fact recall 0.00): Microsoft says AI infrastructure investments will increase operating costs and may decrease operating margins. It also discloses risks that limited availability of land, energy, networking supplies, servers, and other components could constrain datacenter expansion and its ability to meet customer demand; infrastructure capacity constraints and rising costs could adversely affect its business and results.
- `hybrid_rerank_answer` **NKE-04** (said not found): Not found in the filings.
- `hybrid_rerank_answer` **NKE-05** (fact recall 0.50): The filing does not quantify concentration among wholesale customers overall. It reports that NIKE’s three largest U.S. customers accounted for approximately 29% of U.S. sales in fiscal 2026; the excerpts do not state what share of sales those customers represented through wholesale specifically.
- `hybrid_rerank_answer` **X-01** (said not found): Not found in the filings.
- `hybrid_rerank_answer` **X-04** (fact recall 0.00): The excerpts provide Nike’s Greater China performance but no Apple filing, so a company-to-company comparison is not available. Nike’s Greater China revenues decreased 13% on a currency-neutral basis in fiscal 2026; wholesale revenues decreased 14% and NIKE Direct revenues decreased 12%.
- `hybrid_rerank_answer` **X-05** (fact recall 0.33): For Microsoft, AI-related spending is hitting cost of revenue and gross margin: cost of revenue rose $18.5 billion, driven by Microsoft Cloud growth, and Microsoft Cloud gross margin percentage fell to 66% amid AI-infrastructure investments and growing AI product usage. It is also increasing operating expenses, including R&D spending on compute capacity, AI talent, and data; R&D expense was $35,562 million in fiscal 2026, up 9%. The Apple excerpts do not identify where AI spending affected its fiscal 2026 P&L.
- `long_context` **AAPL-08** (fact recall 0.33): The European Commission opened a formal investigation into how Apple lets developers communicate and promote offers and conclude contracts with users, and a second investigation into whether Apple’s contractual requirements for developers and app marketplaces violate the DMA. In April 2025, it fined Apple €500 million in the first investigation and ordered it to remove technical and commercial restrictions on steering users to alternative distribution channels; it also issued preliminary findings in the second investigation, which could lead to a cease-and-desist order and fines if a violation is ultimately found.
- `long_context` **MSFT-07** (fact recall 0.75): Microsoft says its cloud and AI infrastructure investments require substantial and increasing capital expenditures and are made ahead of fully developed revenue streams, so expected revenue or returns may not materialize on the anticipated timeline or at expected levels. Demand is difficult to forecast: overestimating it or misaligning capacity could leave infrastructure underutilized and lead to asset impairments, while demand exceeding capacity could prevent Microsoft from meeting customer needs promptly. The filing also flags uncertainty in AI costs—including training and inference, components, and energy—and risks from competition, slower AI adoption, customers shifting workloads elsewhere, and constraints on land, power, networking supplies, servers, or other components.

## Rerank scores: answerable vs traps

Top-1 cross-encoder score per question (hybrid_rerank). A not-found threshold would skip the LLM call when the best chunk scores below it.

| Group | n | min | p25 | median | p75 | max |
|---|---|---|---|---|---|---|
| Answerable | 31 | 0.035 | 0.385 | 0.903 | 0.973 | 1.000 |
| Traps | 8 | 0.204 | 0.743 | 0.923 | 0.965 | 0.981 |

**No cutoff helps on this set.** Traps score as high as answerable questions, so the best rule is to apply no threshold (answer all 31 answerable questions, reject 0/8 traps: 79%). Any cutoff that rejects a trap rejects more answerable questions with it; not-found has to stay the model's decision.

| Cutoff | Answerable kept | Traps rejected | Accuracy |
|---|---|---|---|
| 0.10 | 29/31 | 0/8 | 74% |
| 0.25 | 26/31 | 1/8 | 69% |
| 0.50 | 22/31 | 2/8 | 62% |
| 0.75 | 17/31 | 2/8 | 49% |
| 0.90 | 16/31 | 3/8 | 49% |

Per-trap top scores: TRAP-01 0.901, TRAP-02 0.970, TRAP-03 0.963, TRAP-04 0.875, TRAP-05 0.349, TRAP-06 0.204, TRAP-07 0.981, TRAP-08 0.944.

Lowest-scoring answerable questions: MSFT-03 0.035, X-02 0.091, MSFT-06 0.126, MSFT-01 0.196, MSFT-04 0.232.

## Filter inference

Inferred ticker matched the label's ticker on 29/31 answerable questions (cross-company questions should have none).

## Cost

Estimated from the prices configured in `.env`, using the token counts the API reports. Calls made by this run only; reused retrieval results are not counted.

```
49 LLM call(s): 1,121,288 input tokens (1,121,141 cached), 8,223 output tokens (0 reasoning); 557 embedding tokens
estimated cost $0.116251
```

## Answers with v1 labels (run on 2026-12-17)

Superseded. These answers were scored against the v1 labels, whose expected facts included some things the questions did not ask for (for example a driver or a prior-year figure). Those extra facts made correct answers count as wrong. The v2 labels keep only the facts each question asks for; see "Answers" above. Retrieval was not affected: the relevant chunks are the same in v1 and v2.

Cost of that full run (retrieval for all modes, answers, long-context subset):

```
49 LLM call(s): 1,121,288 input tokens (0 cached), 8,238 output tokens (0 reasoning); 2,228 embedding tokens
estimated cost $0.116292
```


Scored with rules against each label's expected facts (`core.evaluation`), not an LLM judge. An answerable question is **correct** only if the answer says it was found and states every expected fact (all its numbers, or most of its words for a fact without numbers). A trap is correct if the answer is "not found". The rules can miss correct paraphrases, so read accuracy as a lower bound. **Citations verified** counts every citation that `core.verify` matched to its source (chunk for RAG, page for long-context); **fully verified** is the share of found answers whose citations all verified.

| System | n | Accuracy | Answerable correct | Mean fact recall | Traps rejected | False "not found" | Citations verified | Fully verified answers | Cost/query | p50 latency | p95 latency |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hybrid_rerank (all questions) | 39 | 21/39 (54%) | 13/31 (42%) | 0.62 | 8/8 (100%) | 3/31 (10%) | 48/49 (98%) | 27/28 (96%) | $0.000825 | 5,354 ms | 6,366 ms |
| hybrid_rerank (long-context subset) | 10 | 3/10 (30%) | 1/8 (12%) | 0.42 | 2/2 (100%) | 1/8 (12%) | 14/14 (100%) | 7/7 (100%) | $0.000842 | 5,538 ms | 6,586 ms |
| long-context baseline (subset) | 10 | 5/10 (50%) | 3/8 (38%) | 0.69 | 2/2 (100%) | 0/8 (0%) | 19/20 (95%) | 7/8 (88%) | $0.008409 | 1,703 ms | 3,129 ms |

Long-context subset: AAPL-01, AAPL-07, AAPL-08, MSFT-02, MSFT-06, MSFT-07, NKE-02, NKE-07, TRAP-01, TRAP-07. Each call sends one whole filing (60,299 to 99,989 tokens of context); 0 input tokens were served from the prompt cache across the subset.

Incorrect answers:

- `hybrid_rerank_answer` **AAPL-01** (fact recall 0.67): Apple’s fiscal 2026 top line (net sales) was $478,834 million, up $62,673 million year over year from $416,161 million in 2025. The filing does not state the year-over-year increase as a percentage.
- `hybrid_rerank_answer` **AAPL-05** (said not found): Not found in the filings.
- `hybrid_rerank_answer` **AAPL-07** (fact recall 0.33): Apple says a significant majority of its manufacturing is performed in whole or in part by outsourcing partners located primarily in China mainland, India, Japan, South Korea, Taiwan and Vietnam. It warns that global supply chains can be highly concentrated and that disruption or instability in regions where it relies on single or limited sources for critical components could cause significant disruptions.
- `hybrid_rerank_answer` **AAPL-08** (fact recall 0.50): On April 23, 2025, the European Commission fined Apple €500 million in the Article 5(4) investigation and ordered it to remove technical and commercial restrictions that prevent developers from steering users to alternative distribution channels outside the App Store. It also issued preliminary findings in a separate Article 6(4) investigation; the filing says a final violation finding could lead to a cease-and-desist order and fines, but does not say that the Commission had issued a final determination in that investigation.
- `hybrid_rerank_answer` **MSFT-01** (fact recall 0.67): Microsoft’s top line (revenue) was $331,839 million in fiscal 2026, up 18% from fiscal 2025.
- `hybrid_rerank_answer` **MSFT-02** (fact recall 0.50): Microsoft Cloud revenue was $214.4 billion in fiscal year 2026.
- `hybrid_rerank_answer` **MSFT-05** (fact recall 0.67): OpenAI investment gains increased Microsoft’s fiscal 2026 net income by $5.0 billion and diluted EPS by $0.67.
- `hybrid_rerank_answer` **MSFT-06** (said not found): Not found in the filings.
- `hybrid_rerank_answer` **MSFT-07** (fact recall 0.00): Microsoft says its AI infrastructure investments may increase operating costs and decrease operating margins. It also discloses risks from limited availability of permitted land, predictable and affordable energy, networking supplies, servers, GPUs, and other components; power constraints or delays could restrict datacenter expansion and impair its ability to meet customer demand and execute its growth strategy. The filing also notes that supply-chain and energy issues, regulation, geopolitical disruptions, and third-party infrastructure disruptions could affect infrastructure availability, reliability, or cost.
- `hybrid_rerank_answer` **NKE-01** (fact recall 0.33): NIKE, Inc. revenues were $46,398 million in fiscal 2026.
- `hybrid_rerank_answer` **NKE-02** (fact recall 0.33): NIKE Direct revenues were $17.7 billion in fiscal 2026, compared with $18.8 billion in fiscal 2025, primarily driven by a decrease in traffic.
- `hybrid_rerank_answer` **NKE-04** (said not found): Not found in the filings.
- `hybrid_rerank_answer` **NKE-05** (fact recall 0.50): In fiscal 2026, NIKE’s three largest U.S. customers accounted for approximately 29% of sales in the United States. The excerpts do not state how concentrated wholesale customers are globally or what share of sales those customers represented specifically through wholesale.
- `hybrid_rerank_answer` **NKE-08** (fact recall 0.67): As of June 30, 2026, Swoosh, LLC beneficially owned approximately 79% of NIKE’s Class A Common Stock; if converted, its corresponding ownership of Class B Common Stock would be approximately 16%. Because those shares are available for resale, a sale or the prospect of a substantial sale could adversely affect NIKE’s common-stock market price. The excerpt describes a potential share-overhang risk, but does not identify a separate governance risk from this ownership.
- `hybrid_rerank_answer` **X-01** (fact recall 0.50): The filings provided cover only NIKE, Inc.; they report fiscal 2026 revenue of $46,398 million. Apple and Microsoft are not covered, so I can’t rank the three companies by fiscal 2026 revenue.
- `hybrid_rerank_answer` **X-02** (fact recall 0.33): Microsoft has approximately 223,000 full-time employees as of June 30, 2026. The excerpts do not provide employee counts for Apple or a third company, so they do not establish which of all three has the most employees.
- `hybrid_rerank_answer` **X-04** (fact recall 0.00): The excerpts provide Nike’s Greater China results, but no Apple filing or Apple performance information. Nike’s Greater China revenues decreased 13% on a currency-neutral basis in fiscal 2026, and reported EBIT decreased 20%.
- `hybrid_rerank_answer` **X-05** (fact recall 0.33): For Microsoft, fiscal 2026 AI-related spending is reflected in cost of revenue, which increased $18.5 billion (21%) driven by Microsoft Cloud growth and continued AI-infrastructure investments; it also appears in research and development, where expenses rose $3.1 billion (9%) due to compute capacity, AI talent, and data investments. The provided Apple excerpts do not identify where AI spending affected its fiscal 2026 P&L.
- `long_context` **AAPL-07** (fact recall 0.67): Apple says substantially all of its hardware products are manufactured by outsourcing partners located primarily in China mainland, India, Japan, South Korea, Taiwan and Vietnam. It also relies on partners in Asia for final assembly of substantially all hardware products, and says reliance on single-source partners and concentrated supply chains can expose it to disruptions and limit its control over production and distribution.
- `long_context` **AAPL-08** (fact recall 0.25): The European Commission opened a formal noncompliance investigation into Apple’s App Store rules for developer communications and offers, and a separate investigation into whether Apple’s contractual requirements for developers and app marketplaces violate the DMA. In April 2025, it fined Apple €500 million in the first investigation and ordered Apple to remove restrictions on steering users to alternative distribution channels; it also issued preliminary findings in the second investigation.
- `long_context` **MSFT-02** (fact recall 0.50): Microsoft Cloud generated $214.4 billion in revenue in fiscal year 2026.
- `long_context` **MSFT-06** (fact recall 0.33): Microsoft’s capital expenditures—additions to property and equipment—were $115.948 billion for fiscal year 2026.
- `long_context` **MSFT-07** (fact recall 0.75): Microsoft says its cloud and AI infrastructure investments require substantial and increasing capital expenditures, are made ahead of fully developed revenue streams, and may not generate expected returns if customer demand, Azure AI workload use, or adoption develops more slowly than expected. Demand is difficult to forecast: overinvestment or capacity misalignment could leave infrastructure underused and lead to asset impairments, while demand exceeding available capacity could prevent Microsoft from meeting customer needs on time. The company also cites uncertainty around AI costs—including training and inference, components, and energy—and risks from power, land, permitting, staffing, and component supply constraints that could delay or raise the cost of infrastructure expansion.
