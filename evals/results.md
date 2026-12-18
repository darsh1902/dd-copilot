# Ablation results

Run on 2026-12-17 by `evals/run_ablation.py`. Generated file: re-run the script rather than editing it.

## Setup

- Corpus: FY2026 10-Ks for AAPL, MSFT, NKE. Golden sets: 31 answerable questions, 8 "not found" traps (`evals/answer_golden.jsonl`).
- LLM `gpt-6-luna` (reasoning effort `low`), embeddings `text-embedding-3-small`, reranker `BAAI/bge-reranker-base` on cpu. Prompt `answer_v1`.
- Retrieval: top 8 chunks; dense top-50 + BM25 top-50, RRF k=60; 50 fused candidates reranked. `hybrid_rerank` scores the first 512 tokens of each (question, chunk) pair; `hybrid_rerank_windowed` scores each chunk by its best overlapping window that fits in 512 tokens with the question.
- Filters: ticker and year inferred from each question by the app's rules, as in production. A question about several companies (two or more named, or "compare", "the three companies", ...) is searched once per company and the results merged by rank: ceil(8 / companies) chunks and ceil(50 / companies) rerank candidates per company.
- One run per system. With 31 questions, a difference of one question is about 3 points of recall or accuracy, so small gaps are noise.

## Retrieval (no LLM calls)

Relevant chunks are those containing the label's verbatim evidence quote. Latency is the whole retrieval call (query embedding, searches, fusion, CPU reranking) after a warm-up. Cost is query embeddings only.

| Mode | Recall@8 | MRR@8 | nDCG@8 | No relevant chunk in top 8 | p50 latency | p95 latency | Cost/query |
|---|---|---|---|---|---|---|---|
| dense | 0.736 | 0.554 | 0.545 | 4/31 | 243 ms | 516 ms | $0.000000 |
| hybrid | 0.734 | 0.515 | 0.518 | 3/31 | 236 ms | 305 ms | $0.000000 |
| hybrid_rerank | 0.648 | 0.411 | 0.415 | 5/31 | 3,793 ms | 3,966 ms | $0.000000 |
| hybrid_rerank_windowed | 0.603 | 0.400 | 0.396 | 7/31 | 7,297 ms | 7,656 ms | $0.000000 |

Highest Recall@8: `dense` (0.736). The app's default mode (`RETRIEVAL_MODE`) for this run: `dense`.

After this run, `hybrid_rerank_windowed` was removed (it lost; YAGNI). Its rows are kept here as the record of this run and in `evals/history/retrieval_windowed_rerank.md`; the next run reports three modes.

Recall@8 by question category:

| Category (n) | dense | hybrid | hybrid_rerank | hybrid_rerank_windowed |
|---|---|---|---|---|
| cross_company (5) | 0.564 | 0.386 | 0.519 | 0.469 |
| factual (6) | 0.833 | 1.000 | 0.500 | 0.333 |
| numeric (13) | 0.744 | 0.731 | 0.705 | 0.769 |
| risk (7) | 0.762 | 0.762 | 0.762 | 0.619 |

Cross-company questions, one global search vs one search per company. **Companies covered** counts, over these questions, the companies the label needs that have at least one relevant chunk in the top 8: the answer needs every one. Recall@8 alone undercounts the split, because one company can have several relevant chunks (the same passage in overlapping chunks) and the split caps each company's share.

| Mode | Global: Recall@8 | Global: companies covered | Per company: Recall@8 | Per company: companies covered |
|---|---|---|---|---|
| dense | 0.431 | 7/12 | 0.564 | 9/12 |
| hybrid | 0.531 | 8/12 | 0.386 | 7/12 |
| hybrid_rerank | 0.436 | 6/12 | 0.519 | 9/12 |
| hybrid_rerank_windowed | 0.507 | 7/12 | 0.469 | 8/12 |

## Answers (v2 labels)

Generated in the default retrieval mode, `dense`. Scored with rules against each label's expected facts (`core.evaluation`). An answerable question is **correct** only if the answer says it was found and states every expected fact (all its numbers, or most of its words for a fact without numbers). A trap is correct if the answer is "not found". The rules can miss correct paraphrases, so read accuracy as a lower bound (the LLM judge below re-grades risk and cross-company answers). **Citations verified** counts every citation that `core.verify` matched to its source (chunk for RAG, page for long-context); **fully verified** is the share of found answers whose citations all verified.

**Cost/query is an upper bound:** cached input tokens are priced at the full input price (`CACHED_INPUT_COST_PER_MTOK` is not set), which overstates the long-context baseline most.

| System | n | Accuracy | Answerable correct | Mean fact recall | Traps rejected | False "not found" | Citations verified | Fully verified answers | Cost/query | p50 latency | p95 latency |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dense (all questions) | 39 | 31/39 (79%) | 23/31 (74%) | 0.81 | 8/8 (100%) | 2/31 (6%) | 57/61 (93%) | 26/29 (90%) | $0.000829 | 2,057 ms | 3,426 ms |
| dense (long-context subset) | 10 | 6/10 (60%) | 4/8 (50%) | 0.64 | 2/2 (100%) | 1/8 (12%) | 17/18 (94%) | 6/7 (86%) | $0.000843 | 2,282 ms | 3,573 ms |
| long-context baseline (subset) | 10 | 8/10 (80%) | 6/8 (75%) | 0.89 | 2/2 (100%) | 0/8 (0%) | 16/20 (80%) | 6/8 (75%) | $0.008408 | 1,426 ms | 2,983 ms |

Long-context subset: AAPL-01, AAPL-07, AAPL-08, MSFT-02, MSFT-06, MSFT-07, NKE-02, NKE-07, TRAP-01, TRAP-07. Each call sends one whole filing (60,299 to 99,989 tokens of context).
Not re-run: the baseline's answers are read from `evals/history/ablation_details_v2_labels.jsonl`, with that run's latency and cost; they are scored and judged again here.

Incorrect answers (by the rules):

- `dense_answer` **AAPL-05** (said not found): Not found in the filings.
- `dense_answer` **AAPL-08** (fact recall 0.33; judge: correct): The European Commission opened a formal investigation into Apple’s developer communication and steering practices, and a second investigation into whether its contractual requirements for third-party developers and marketplaces violated the DMA. In the first investigation, it fined Apple €500 million and ordered it to remove restrictions preventing developers from steering users to alternative distribution channels outside the App Store; Apple appealed that decision. The Commission also issued preliminary findings in the second investigation.
- `dense_answer` **MSFT-06** (said not found): Not found in the filings.
- `dense_answer` **MSFT-07** (fact recall 0.75; judge: partial): Microsoft says its cloud and AI infrastructure investments require substantial and increasing capital expenditures, continued access to capital, and are being made ahead of fully developed revenue streams; the revenue may not arrive when or at the levels expected. Returns also depend on uncertain customer demand and continued Azure use for AI workloads, and slower adoption or customers shifting workloads could prevent expected returns. Demand is difficult to forecast: overestimation or misaligned capacity may leave infrastructure underused and lead to asset impairments, while demand exceeding capacity may limit timely service to customers; elevated model, component, or energy costs and falling prices could also hurt margins and results.
- `dense_answer` **MSFT-08** (fact recall 0.50; judge: correct): Electricity availability, reliability, and cost are critical to operating and expanding Microsoft’s datacenters. Power constraints, connection delays, outages, shortages, rising energy costs, or requirements imposed by utilities or regulators could limit datacenter development and expansion; if Microsoft cannot secure adequate power on commercially reasonable terms, its ability to support customer demand and execute its growth strategy could be adversely affected.
- `dense_answer` **NKE-05** (fact recall 0.50): The filing does not quantify concentration among wholesale customers overall. It reports that in fiscal 2026 Nike’s three largest U.S. customers accounted for approximately 29% of U.S. sales, while no customer accounted for 10% or more of consolidated revenues.
- `dense_answer` **NKE-07** (fact recall 0.00; judge: incorrect): The excerpts describe Greater China’s fiscal 2026 headwinds as lower revenues, including weaker footwear and apparel sales and a decline in NIKE Direct, as well as gross-margin pressure from unfavorable foreign-currency exchange-rate changes. They do not state what headwinds Nike expects in Greater China going forward.
- `dense_answer` **X-05** (fact recall 0.00; judge: partial): For Microsoft, AI spending is hitting operating expenses—especially R&D, which includes AI training and infrastructure costs and increased 9% to $35.562 billion in fiscal 2026—and gross margin, where continued AI-infrastructure investment and growing AI product usage contributed to a slight decrease in gross margin percentage. The excerpts do not specify where Apple’s fiscal 2026 AI spending appears in its P&L.
- `long_context` **AAPL-08** (fact recall 0.33; judge: partial): The European Commission opened a formal investigation into how Apple lets developers communicate and promote offers and conclude contracts with users, and a second investigation into whether Apple’s contractual requirements for developers and app marketplaces violate the DMA. In April 2025, it fined Apple €500 million in the first investigation and ordered it to remove technical and commercial restrictions on steering users to alternative distribution channels; it also issued preliminary findings in the second investigation, which could lead to a cease-and-desist order and fines if a violation is ultimately found.
- `long_context` **MSFT-07** (fact recall 0.75; judge: partial): Microsoft says its cloud and AI infrastructure investments require substantial and increasing capital expenditures and are made ahead of fully developed revenue streams, so expected revenue or returns may not materialize on the anticipated timeline or at expected levels. Demand is difficult to forecast: overestimating it or misaligning capacity could leave infrastructure underutilized and lead to asset impairments, while demand exceeding capacity could prevent Microsoft from meeting customer needs promptly. The filing also flags uncertainty in AI costs—including training and inference, components, and energy—and risks from competition, slower AI adoption, customers shifting workloads elsewhere, and constraints on land, power, networking supplies, servers, or other components.

## LLM judge: risk and cross-company questions

The rules above check numbers well but miss paraphrases, which matter most for risk answers (facts without numbers) and cross-company answers (several facts across companies). For those questions, `gpt-6-luna` (reasoning effort `medium`) also grades each answer against the label's reference answer and expected facts, with a short rubric (`prompts/judge_v1.md`): **correct** states every fact and contradicts nothing in the reference, **partial** states some, **incorrect** states none (an answer of "not found" is graded incorrect without a call). **Agree** counts questions where the rules and the judge give the same correct/not-correct call. The judge is the same model that wrote the answers and may be lenient; neither score is ground truth, so read the answers where they disagree.

| System | n | Rules: correct | Judge: correct | Judge: partial | Judge: incorrect | Rules: fact recall | Judge: fact recall | Agree |
|---|---|---|---|---|---|---|---|---|
| dense | 12 | 7/12 | 7/12 | 4/12 | 1/12 | 0.72 | 0.80 | 8/12 |
| long-context baseline | 4 | 2/4 | 2/4 | 2/4 | 0/4 | 0.77 | 0.77 | 4/4 |

| Question | Category | System | Rules: fact recall | Rules | Judge | Judge: facts | Judge's reason |
|---|---|---|---|---|---|---|---|
| X-01 | cross_company | dense | 1.00 | correct | correct | 4/4 | All facts stated. |
| X-02 | cross_company | dense | 1.00 | correct | partial | 1/1 | It states Microsoft’s approximate employee count, but incorrectly says a comparison with Apple cannot be confirmed; the reference ranks Apple second. |
| X-03 | cross_company | dense | 1.00 | correct | partial | 1/2 | The answer states Nike’s $986 million benefit but omits Apple’s reduction of products cost of sales and says Apple did not describe its accounting. |
| X-04 | cross_company | dense | 1.00 | correct | correct | 2/2 | All facts stated. |
| X-05 | cross_company | dense | 0.00 | wrong | partial | 1/3 | It states Microsoft R&D rose 9%, but omits Apple’s 32% R&D increase and Microsoft Cloud’s 66% gross margin; it also incorrectly says Apple’s AI spending location is unspecified. |
| AAPL-07 | risk | dense | 1.00 | correct | correct | 2/2 | All facts stated. |
| AAPL-08 | risk | dense | 0.33 | wrong | correct | 3/3 | All facts stated. |
| MSFT-07 | risk | dense | 0.75 | wrong | partial | 3/4 | The answer covers the revenue and underutilization/impairment risks, but does not state that the investments are on an accelerated timeline. |
| MSFT-08 | risk | dense | 0.50 | wrong | correct | 2/2 | All facts stated. |
| NKE-06 | risk | dense | 1.00 | correct | correct | 4/4 | All facts stated. |
| NKE-07 | risk | dense | 0.00 | wrong | incorrect | 0/4 | The answer omits all four stated headwinds and says future expectations are not stated, contrary to the reference. |
| NKE-08 | risk | dense | 1.00 | correct | correct | 2/2 | All facts stated. |
| AAPL-07 | risk | long-context baseline | 1.00 | correct | correct | 2/2 | All facts stated. |
| AAPL-08 | risk | long-context baseline | 0.33 | wrong | partial | 1/3 | The answer states the €500 million fine but does not identify either investigation as Article 5(4) or Article 6(4). |
| MSFT-07 | risk | long-context baseline | 0.75 | wrong | partial | 3/4 | The answer covers the revenue and underutilization/impairment risks but does not state that the investments are on an accelerated timeline. |
| NKE-07 | risk | long-context baseline | 1.00 | correct | correct | 4/4 | All facts stated. |

## Rerank scores: answerable vs traps

Top-1 cross-encoder score per question (`hybrid_rerank`). A not-found threshold would skip the LLM call when the best chunk scores below it.

| Group | n | min | p25 | median | p75 | max |
|---|---|---|---|---|---|---|
| Answerable | 31 | 0.035 | 0.385 | 0.903 | 0.973 | 1.000 |
| Traps | 8 | 0.204 | 0.743 | 0.923 | 0.965 | 0.981 |

**No cutoff helps on this set.** Traps score as high as answerable questions, so the best rule is to apply no threshold (answer all 31 answerable questions, reject 0/8 traps: 79%). Any cutoff that rejects a trap rejects more answerable questions with it; not-found has to stay the model's decision.

| Cutoff | Answerable kept | Traps rejected | Accuracy |
|---|---|---|---|
| 0.10 | 30/31 | 0/8 | 77% |
| 0.25 | 26/31 | 1/8 | 69% |
| 0.50 | 22/31 | 2/8 | 62% |
| 0.75 | 17/31 | 2/8 | 49% |
| 0.90 | 16/31 | 3/8 | 49% |

Per-trap top scores: TRAP-01 0.901, TRAP-02 0.970, TRAP-03 0.963, TRAP-04 0.875, TRAP-05 0.349, TRAP-06 0.204, TRAP-07 0.981, TRAP-08 0.944.

Lowest-scoring answerable questions: MSFT-03 0.035, MSFT-06 0.126, X-02 0.138, MSFT-01 0.196, MSFT-04 0.232.

## Filter inference

Inferred ticker matched the label's ticker on 29/31 answerable questions (cross-company questions should have none). Cross-company questions searched once per company: 5/5 searched exactly the companies the label names; other questions searched per company: none.

## Cost

Estimated from the prices configured in `.env`, using the token counts the API reports. `CACHED_INPUT_COST_PER_MTOK` is not set, so cached input tokens are priced at the full input price: every cost figure in this report is an upper bound, most of all for the long-context baseline, whose filing is mostly read from the cache. Calls made by this run only (answers, judge, query embeddings); reused results are not counted.

```
55 LLM call(s): 295,166 input tokens (0 cached), 9,679 output tokens (1,652 reasoning); 3,105 embedding tokens
estimated cost $0.034418
```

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
