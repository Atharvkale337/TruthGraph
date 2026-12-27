# TRUTHGRAPH Historical Replay Benchmark Scorecard

- **Generated:** `2026-12-27T14:06:27.854581+00:00`
- **Mode:** `smoke` (`mock=False`, `split=all`)
- **Dataset:** 20 / 95 replay cases (30 dev, 65 test, 20 smoke) + 100 t0 claims
- **Class Balance (evaluated):** `{"historically_valid": 4, "stale": 11, "unchanged": 5}`
- **Repos:** Amazon (company), Apple Inc., Meta Platforms, Microsoft, Nvidia, fastapi/fastapi, pydantic/pydantic
- **Models:** LLM `gemini-2.5-flash`, NLI `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`, Embeddings `BAAI/bge-small-en-v1.5`
- **Pricing Table:** `gemini-2.5-flash` (input `$0.30/1M`, output `$2.50/1M`, source: `provider_usage_metadata`)
- **Bootstrap:** 1000 resamples, 95% CI, seed `42`

## 1. t0 Hallucination Detection (Claim Corruption Suite)

| Metric | Value | 95% CI |
|---|---:|---:|
| Precision | 1.0000 | [1.0000, 1.0000] |
| Recall | 1.0000 | [1.0000, 1.0000] |
| F1 | 1.0000 | [1.0000, 1.0000] |

- **Verdict counts:** `{"contradicted": 5, "supported": 50, "unsupported": 45}`
- **False-premise probes caught:** 4 / 4
- **Local NLI latency:** p50 `161.821 ms`, p95 `216.416 ms` (61 calls)

| Subtype | Correct | Total | Accuracy |
|---|---:|---:|---:|
| `hard_negative_flag_swap` | 10 | 10 | 100.00% |
| `hard_negative_numeric_swap` | 10 | 10 | 100.00% |
| `hard_negative_partial_truth` | 10 | 10 | 100.00% |
| `hard_negative_wrong_version` | 10 | 10 | 100.00% |
| `invented_symbol` | 10 | 10 | 100.00% |
| `supported_code_claim` | 25 | 25 | 100.00% |
| `true_paraphrase` | 25 | 25 | 100.00% |

## 2. t1 Drift Detection & Cost Comparison (4 Baselines)

| Baseline | Precision | Recall | F1 (95% CI) | Noise FPR | Repair Acc | Abstain P | t1 LLM Calls | t1 Tokens (in/out) | t1 Cost (USD) | NLI p50/p95 ms | Peak RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Plain RAG** | 0.000 | 0.000 | 0.000 [0.000, 0.000] | 0.0% | 45.0% | 0.00 | 0 | 0/0 | $0.000000 | 0.000/0.000 | 4.38 MB |
| **Brute-Force LLM** | 1.000 | 0.818 | 0.900 [0.714, 1.000] | 0.0% | 80.0% | 0.00 | 29 | 12559/2504 | $0.010028 | 239.896/543.940 | 5.71 MB |
| **Citation-Lineage Only** | 0.444 | 0.364 | 0.400 [0.111, 0.640] | 100.0% | 76.5% | 0.00 | 9 | 6439/1195 | $0.004919 | 224.541/332.183 | 5.72 MB |
| **TRUTHGRAPH Full** | 1.000 | 0.636 | 0.778 [0.500, 0.947] | 0.0% | 78.6% | 0.17 | 11 | 6808/1301 | $0.005295 | 206.707/251.175 | 7.50 MB |

## 3. Per-Category Detection Accuracy

| Category | Plain RAG | Brute-Force LLM | Citation-Lineage Only | TRUTHGRAPH Full |
|---|---:|---:|---:|---:|
| `breaking_api` | 0.00% (TP=0, FP=0) | 100.00% (TP=2, FP=0) | 50.00% (TP=1, FP=0) | 50.00% (TP=1, FP=0) |
| `deprecation_rename` | 0.00% (TP=0, FP=0) | 100.00% (TP=2, FP=0) | 50.00% (TP=1, FP=0) | 0.00% (TP=0, FP=0) |
| `new_addition` | 0.00% (TP=0, FP=0) | 100.00% (TP=3, FP=0) | 0.00% (TP=0, FP=0) | 66.67% (TP=2, FP=0) |
| `heading_move_split` | 100.00% (TP=0, FP=0) | 100.00% (TP=0, FP=0) | 0.00% (TP=0, FP=2) | 100.00% (TP=0, FP=0) |
| `typo_noise` | 100.00% (TP=0, FP=0) | 100.00% (TP=0, FP=0) | 0.00% (TP=0, FP=3) | 100.00% (TP=0, FP=0) |
| `historical` | 100.00% (TP=0, FP=0) | 100.00% (TP=0, FP=0) | 100.00% (TP=0, FP=0) | 100.00% (TP=0, FP=0) |
| `leadership_evolution` | 0.00% (TP=0, FP=0) | 100.00% (TP=1, FP=0) | 100.00% (TP=1, FP=0) | 100.00% (TP=1, FP=0) |
| `metric_update` | 0.00% (TP=0, FP=0) | 100.00% (TP=1, FP=0) | 100.00% (TP=1, FP=0) | 100.00% (TP=1, FP=0) |
| `retroactive_correction` | 0.00% (TP=0, FP=0) | 0.00% (TP=0, FP=0) | 0.00% (TP=0, FP=0) | 100.00% (TP=2, FP=0) |

## 4. Per-Dataset Breakdown

| Dataset | Baseline | Cases | Precision | Recall | F1 | Noise FPR | Repair Acc |
|---|---|---:|---:|---:|---:|---:|---:|
| `github` | **Plain RAG** | 12 | 0.000 | 0.000 | 0.000 | 0.0% | 50.0% |
| `github` | **Brute-Force LLM** | 12 | 1.000 | 1.000 | 1.000 | 0.0% | 100.0% |
| `github` | **Citation-Lineage Only** | 12 | 0.333 | 0.333 | 0.333 | 100.0% | 88.9% |
| `github` | **TRUTHGRAPH Full** | 12 | 1.000 | 0.333 | 0.500 | 0.0% | 62.5% |
| `wikipedia` | **Plain RAG** | 8 | 0.000 | 0.000 | 0.000 | 0.0% | 37.5% |
| `wikipedia` | **Brute-Force LLM** | 8 | 1.000 | 0.600 | 0.750 | 0.0% | 62.5% |
| `wikipedia` | **Citation-Lineage Only** | 8 | 0.667 | 0.400 | 0.500 | 100.0% | 62.5% |
| `wikipedia` | **TRUTHGRAPH Full** | 8 | 1.000 | 1.000 | 1.000 | 0.0% | 100.0% |

## 5. Change Classifier Evaluation (`evolution` vs `correction`)

| Metric | Value |
|---|---:|
| Historical cases evaluated | 4 |
| Accuracy | 1.0000 |
| Precision (`correction`) | 1.0000 |
| Recall (`correction`) | 1.0000 |
| F1 (`correction`) | 1.0000 |
| Confusion (TP/FP/TN/FN) | 2/0/2/0 |
| Historical classifier LLM calls | 4 |
| `current_state` classifier LLM calls | 0 |

## Knowledge-Cutoff Note

GitHub: Prioritizes post-2024 release transitions where applicable (v2.9.0->v2.10.6, v2.10.0->v2.11.0, 0.115.0->0.115.12) alongside classic breaking migrations (v1.10.18->v2.10.0, 0.100.0->0.115.0). Offline --mock mode replays curated self-contained fixture excerpts; live mode fetches tagged docs via GitHubDocsConnector. Wikipedia: Contains paraphrased CC BY-SA 4.0-structured revision pairs spanning 2017-2025 corporate transitions, financial updates, retroactive corrections/errata, Path-2 additions, typo noise, and historical queries. Offline --mock mode replays curated self-contained fixtures deterministically; live mode targets WikipediaConnector.
