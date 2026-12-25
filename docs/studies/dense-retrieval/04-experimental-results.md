# 04 — Study 1 Experimental Results: Dense Embeddings & Full `Item 1A + 1C` Passage Retrieval

**Status:** Phases 0–4 executed end-to-end on real SEC Form 10-K filings (MAG7 `train >= 2019` + 9-company multi-sector S&P 500 expansion) and Google Colab GPUs via reproducible notebooks. **Phase 5 (`D5` blind Definition v1 `validation` & `D6` unseen-company/held-out-sector `test`) remains strictly gated and untouched (`DR-04`, `DR-07`).**  
**Frozen extraction contract:** `extraction_version = b80af62d6785` preserved untouched (`DR-03`); `src/features/information_loss_schema.py` remains pure Python stdlib (`DR-17`).  
**Total Colab GPU spend:** **`12.39` CCUs** across all 3 executed GPU notebooks (`3,272.72 → 3,260.33` CCUs; **`3.1%`** of the `400`-CCU ceiling; `0` active VMs remaining).

---

## 1. Executive Summary & Recommended Architecture

Study 1 tested whether neural dense, learned-sparse, multi-vector, and cross-encoder retrieval over the **full eligible year-`t` `Item 1A + 1C`** corpus outperforms both the frozen `1:1` lexical incumbent (`A0`) and a strongly engineered pure-CPU lexical stack (`B5`), and whether retrieval-guided evidence packets beat passing the entire `Item 1A + 1C` filing directly to a frozen LLM verifier (`A4`).

### Five Core Empirical Conclusions

1. **Scope, non-exclusivity, and granularity dominate raw encoder choice (`H1`, `H2`, `DR-12`):**
   - Fixing greedy `1:1` matching, `HEADING_WEIGHT=0.50`, and `len>2` token stripping **with zero neural models** (`A0 → B1`) lifts real `D0 dev-v0` `EC@2,048` by **`+17.9 pp`** (`0.750 → 0.929`, paired bootstrap 95% CI `[+3.6, +32.1]`), recovering all `5/5` surviving incumbent `prior_only` failures.
   - Moving from whole-factor to sentence granularity on the identical `BGE-M3` checkpoint lifts `D0 EC@512` by **`+35.7 pp`** (`0.536 → 0.893`) and `D4` multi-disclosure containment at `B=2,048` from `0.825 → 1.000` (`sentence_context`).
   - Coverage-aware packing (`DR-12`) beats `top_k` and `round_robin` by **`+17.9 pp`** on real `D0` at tight `B=512` (`0.929` vs `0.750`) and doubles `1:N` split recovery (`0.60` vs `0.30`).

2. **Dense & learned-sparse retrieval decisively beat tuned lexical on real cross-section `Item 1C` restructurings and paraphrases (`H3`, `H4`, `H6`):**
   - On verbatim/lightly edited `D0 dev-v0`, pure-CPU `B5` (`EC@2,048 = 0.893`, `LOCO 0.864–0.909`) is competitive with neural models (`C2 Qwen3-0.6B = 0.964`, `C1 BGE-M3 = 0.964`).
   - On **real multi-sector S&P 500 `Item 1A → 1C` cybersecurity transitions (`D3_sp500_1c`, `n=28` across 9 non-MAG7 firms)**, lexical `B5` collapses to **`0.321`**, whereas **`B6 SPLADE` reaches `0.857` (`+53.6 pp`)** and **`C2 Qwen3-Embedding-0.6B` reaches `0.750` (`+42.9 pp`)**. On `D4` full paraphrases (`p09`), `B5` scores `0.20` while `Qwen3-0.6B` and `BGE-M3` score **`1.00`**.
   - **Matched-budget `H6` refuted:** At identical reranker candidate depth (`k=40`), lexical shortlist → reranker (`G2`) caps at `D0 = 0.857`, `D3 MAG7 1C = 0.000–0.083`, `D4 paraphrase = 0.20`, whereas dense shortlist → reranker (`G3`) reaches **`D0 = 0.964`, `D1 = 0.905`, `D3 MAG7 1C = 0.500`, `D4 paraphrase = 1.00`** across all three cross-encoders.

3. **Late-interaction MaxSim (`E2`) leads partial-loss sentence localization; `0.6B` dense + MRL `512`-d sits at the Pareto frontier (`H8`, `H12`):**
   - Isolating all three heads of `BAAI/bge-m3` on the identical backbone, **`E2` ColBERT MaxSim** achieves **`0.4592` sentence-level Unmatched-Unit AUPRC** (`2.65×` `B5` `0.1729` and `+21.1 pp` above `BGE-M3` dense `0.2478`) and `#1` MAG7 `Item 1C` (`0.417` vs `0.167`).
   - Scaling `Qwen3-Embedding` `0.6B → 4B → 8B` yields zero `D0` (`0.964 / 0.929 / 0.964`) or `D1` (`0.905` all three) lift at `6.4×–11.7×` higher encoding cost (`0.055 → 0.639` CCU/1k factors). Matryoshka truncation to `512`-d preserves `0.964` `D0 EC@2,048` on `Qwen3-0.6B`.
   - Domain-branded **`FinBERT` (`D3`) is the worst model in the entire study** (`D0 = 0.679`, `MRR = 0.072`), and causal open-weight finance fine-tuning (`FinLang/finance-embeddings-investopedia` vs `BAAI/bge-base-en-v1.5`, substituted after verifying `FinanceMTEB/FinE5` is a weightless commercial stub) underperforms generalist `Qwen3-0.6B`.

4. **Exhaustive local cross-encoding (`F2`) is fast enough on `BGE-Reranker-v2-m3` (`91.9 > 87 pairs/s` even on T4), yet *underperforms* shortlisted retrieval on accuracy (`H9` refuted):**
   - Scoring all `27,849` factor→sentence pairs without a Stage-1 retriever drops `D0 EC@2,048` from `0.964` (`G3`) to `0.893` (`F2 BGE-v2-m3`) and `0.929` (`F2 Qwen3-0.6B`), and drops `D3 MAG7 1C` to `0.000–0.167` due to unshortlisted topical distractors.
   - Conservative scope-verified exact bypass (`DR-11`) skips **`56.93%` (`5,917/10,393`)** of all `train` sentences (`39.67%` of `F3` cross-encoder pairs), blocks `714` scope hazards, and achieves **`0/20 (0.0%)` false bypasses** on the changed-bullet-stem trap (`D4 p12`) vs **`20/20 (100%)`** for naive string matching.

5. **Packetized retrieval beats BOTH `A0` incumbent AND `A4` full `Item 1A + 1C` context end-to-end across two independent frozen verifiers while cutting input tokens by `71%` (`H10`, `H11`, `DR-02`):**
   - **`deepseek-chat` (frontier API verifier):** Packetized retrieval lifts `D0 Macro-F1` from **`0.651` (`A0`)** and **`0.762` (`A4` full 15.3k-token filing)** to **`0.873` (`B5`, `+11.1 pp` vs `A4`)** and **`0.850` (`G2`/`G4`/`G5`, `+8.8 pp` vs `A4`)**, reaching `94%–97%` of the `0.900` gold oracle, cutting input tokens by **`71.1%–71.7%`**, eliminating `prior_only` false-`total` errors (**`100% → 0.0%`**), and hitting **`0.0%` (`0/20`) Move FPR** on `D4` relocations/splits/merges/`1C` moves.
   - **`Qwen/Qwen2.5-7B-Instruct` (open-weight Colab T4 verifier):** Exact same ordering — packetized retrieval lifts `D0 Macro-F1` from **`0.250` (`A4` 15.0k-token filing)** and **`0.409` (`A0`)** to **`0.558` (`B5`, `+30.8 pp` vs `A4`)** and **`0.486` (`G2`/`G4`/`G5`, `+23.6 pp` vs `A4`)** at **`70.8%–71.4%` token reduction**, while revealing that a 7B model still suffers `95%–100%` Move FPR on complex reorganizations (quantifying why Study 2's verifier selection remains essential).

### Recommended Candidate Pipeline for Blind `D5`/`D6` Validation

> **Primary candidate (`G5-Qwen3-0.6B` / `BGE-M3` + `DR-02` Fallback):**
> 1. Offset-preserving clean retrieval view (`src/features/retrieval_units.py` + `src/features/item_1c_scope.py`, `report_date >= 2023-12-15` pre-gated).
> 2. Conservative scope-verified exact sentence bypass (`DR-11`, removes `56.9%` unchanged sentences safely).
> 3. Dual Stage-1 recall over full `Item 1A + 1C` sentences: **`Qwen/Qwen3-Embedding-0.6B`** (`512`-d MRL or `1024`-d, `0.055 CCU/1k factors`) or **`B6 SPLADE` + `Qwen3-0.6B`** fused with **`B5` tuned lexical** (`k=40` deduplicated pool).
> 4. Optional Stage-2 reranker **`Qwen/Qwen3-Reranker-0.6B`** (`0/10` polarity inversion) or **`BAAI/bge-reranker-v2-m3`** (`4×` faster, `0.02` CCU/1k shortlisted) + **coverage-aware packet assembly (`B = 2,048` tokens)** + **`E2` BGE-M3 ColBERT** (if unmatched-sentence scoring is surfaced).
> 5. **`DR-02` Two-Stage Absence Gate:** Route predicted `total` losses (`~6.7%` of factors) to full-context `A4` verification on a frontier-capable verifier (`63.3%` net token savings with zero false-absence risk).

---

## 2. Pre-Registered Hypothesis Verdict Matrix (`H1`–`H12`)

| ID | Pre-Registered Hypothesis | Decisive Measured Comparison (Exploratory `train` + S&P 500 Expansion) | Verdict |
|---|---|---|---|
| **H1** | Non-exclusive full-scope lexical (`B1`) recovers incumbent `prior_only`/split failures without neural models | `A0` (`0.750`) → `B1` (`0.929` `EC@2,048`, `MRR = 0.964`, **`+17.9 pp`**, paired bootstrap 95% CI `[+3.6, +32.1]`; `5/5` surviving `prior_only` recovered) | **CONFIRMED** |
| **H2** | Changing granularity (factor → sentence) lifts partial-loss containment more than upgrading a whole-factor dense encoder | `BGE-M3` at `B=512`: factor `0.536` → paragraph `0.714` → sentence **`0.893`** (`+35.7 pp`); `D4` at `B=2,048`: `0.825` → `0.983` → `1.000` (`sentence_context`). Same gain on `Qwen3-0.6B` (`0.536 → 0.821` at `B=512`; `0.825 → 0.992` on `D4`) | **CONFIRMED** |
| **H3** | Tuned lexical + exact diff (`B5`) competes with dense (`C`) on verbatim/lightly edited 10-Ks | `D0`: `B5` (`0.893`, `LOCO 0.864–0.909`) vs `C1 BGE-M3` (`0.964`), `C2 Qwen3-0.6B` (`0.964`), `C5 Arctic-v2` (`0.929`); `D1`: `B5` (`0.810`) vs `C2` (`0.905`). Competitive on `D0` verbatim/light edits, trails by `7–10 pp` overall | **CONFIRMED (Verbatim) / TRAILS ON REWRITES** |
| **H4** | Dense/learned-sparse adds unique recall on heavy paraphrases & `Item 1C` restructurings | `D3 S&P 500 1C` (`n=28` real): `B5 = 0.321` vs `C2 Qwen3-0.6B = 0.750` (**`+42.9 pp`**), `B6 SPLADE = 0.857` (**`+53.6 pp`**); `D3 MAG7 1C` (`n=12` real): `B5 = 0.083` vs `G1 (B5∪Qwen3-0.6B) = 0.500` (**`+41.7 pp`**); `D4 p09` paraphrase: `0.20 → 1.00` (**`+80.0 pp`**) | **CONFIRMED** |
| **H5** | Stage-2 cross-encoder reranking improves `EC@2,048` beyond Stage-1 RRF (`G1` vs `G4`) | `G1 (B5 ∪ Qwen3-0.6B)`: `D0 = 0.929`, `D3 MAG7 1C = 0.500`, `D3 SP500 1C = 0.536` vs `G4_hybrid_rerank_k40`: `D0 = 0.929`, `D3 MAG7 1C = 0.417`, `D3 SP500 1C = 0.607` (`+7.1 pp` on S&P 500 1C; `R@10` lifts `0.643 → 0.768` on `Qwen3-Reranker-0.6B`; `G3 dense→rerank` hits `0.964` `D0` & `0.500` MAG7 1C) | **PARTIALLY CONFIRMED** *(lifts `R@10`, `S&P 500 1C`, and `FS` on `Qwen3-4B`; flat on `D0 EC@2,048`)* |
| **H6** | Tuned lexical + reranker (`G2`) matches hybrid/dense + reranker (`G4`/`G3`) at equal `k=40` | Across all 3 rerankers at `k=40`: `G2` (`D0 = 0.857`, `D3 MAG7 1C = 0.000–0.083`, `D3 SP500 = 0.357`, `D4 p09 = 0.20`) is crushed by `G3` (`D0 = 0.964`, `D3 MAG7 1C = 0.333–0.500`, `D3 SP500 = 0.607–0.643`, `D4 p09 = 1.00`) and `G4` (`D0 = 0.929`, `D3 MAG7 1C = 0.417`, `D4 p09 = 1.00`) | **REFUTED** *(dense Stage-1 earns its complexity)* |
| **H7** | Conservative exact-match bypass cuts neural compute substantially with `<1%` error | Removes **`56.93%` (`5,917/10,393`)** of `train` sentences (`39.67%` of `F3` pairs), blocks `714` scope hazards, **`0/20 (0.0%)`** false bypasses on `D4 p12` vs `20/20 (100%)` naive; zero `D0`/`D4` EC regression (`G4` vs `G5` identical). Deployment gate (`~300+` blind human-audited bypasses) remains open for Phase 5 | **CONFIRMED MECHANICALLY / GATED FOR DEPLOYMENT** |
| **H8** | Late-interaction MaxSim (`E2`) improves specificity-preserving recovery over dense (`C1`) on identical `BGE-M3` backbone | `E2` MaxSim hits **`0.4592` sentence Unmatched-Unit AUPRC** (`+21.1 pp` over `C1` dense `0.2478`, `+9.9 pp` over `B7` sparse `0.3598`) and `0.417` `D3 MAG7 1C` (vs `0.167` dense), though standalone `E2` trails on coarse `D0 EC@2,048` (`0.786` vs `0.964`); 3-head `G6` recovers `0.929` `D0` + `0.4001` AUPRC + `0.0` False Support | **CONFIRMED (Specificity/AUPRC) / MIXED (Standalone EC)** |
| **H9** | Exhaustive local cross-encoding (`F2`/`F3`) outperforms shortlisted cascades at filing-local scale | `BGE-v2-m3` passes the `87 p/s` speed gate on T4 (`91.9 p/s`, `23.7` CCU/40-co), **yet `F2` loses on quality** (`D0 = 0.893`, `D1 = 0.809`, `D3 MAG7 1C = 0.000`) vs shortlisted `G3` (`0.964` / `0.905` / `0.333`). `Qwen3-0.6B` (`23.1 p/s`, `94.4` CCU) & `4B` (`3.1 p/s`, `711` CCU) fail speed gate. `F3` residual hits top `MRR = 0.419` (`R@10 = 0.946`) but `EC = 0.893` | **REFUTED** |
| **H10** | Higher Stage-1 `EC@2,048` translates into higher downstream verifier Macro-F1 and lower Move FPR | `deepseek-chat`: `incomplete` (`0.042`) < `A0` (`0.651`, `90%` Move FPR) < `G5` (`0.850`, `0%` Move FPR) & `B5` (`0.873`, `0%` Move FPR) < `gold_oracle` (`0.900`). `Qwen2.5-7B`: `incomplete` (`0.205`) < `A0` (`0.409`) < `G5` (`0.486`) < `B5` (`0.558`) < `gold_oracle` (`0.594`). All packetized arms cut `PO-Surv FalseTotal` `100% → 0%` | **CONFIRMED (Exploratory `train`; `test` gated)** |
| **H11** | Packetized retrieval cuts verifier tokens `≥50%` vs `A4` full context at non-inferior Macro-F1 | Cuts actual input tokens by **`70.8%–71.7%`** (`63.3%–67.3%` with `DR-02` fallback) AND **strictly beats `A4`** on Macro-F1 across BOTH verifiers: **`+8.8 to +11.1 pp`** on `deepseek-chat` (`0.850–0.873` vs `0.762`) and **`+23.6 to +30.8 pp`** on `Qwen2.5-7B` (`0.486–0.558` vs `0.250`) | **CONFIRMED (Exploratory `train`; `test` gated)** |
| **H12** | Scaling dense encoders `0.6B → 4B → 8B` yields diminishing returns vs CCU cost | `Qwen3-Embedding` `0.6B / 4B / 8B`: `D0 = 0.964 / 0.929 / 0.964`, `D1 = 0.905 / 0.905 / 0.905`, `D3 SP500 1C = 0.750 / 0.679 / 0.750` while cost jumps **`11.7×`** (`0.055 → 0.348 → 0.639` CCU/1k factors); `8B` adds modest `D3 MAG7 1C` (`0.333 → 0.500`) & AUPRC (`0.183 → 0.300`) | **CONFIRMED** |

---

## 3. Phase 0 — Corpus Assembly, Multi-Sector S&P 500 Expansion & Integrity Audits

### 3.1 Corpus Scale Across 13 Companies & 7 GICS Sectors (`DR-03`, `DR-05`, `DR-16`)

Using dynamic CIK resolution via `SecCompanyClient.company_reference()` in sibling module [corpus_expansion.py](../../../src/features/corpus_expansion.py) (avoiding the hardcoded MAG7 `COMPANY_CIKS` dict and keeping `extraction_version = b80af62d6785` untouched), we assembled **85 consecutive-year 10-K filing pairs** (`2019–2026`) totaling **`2,315` extracted current-year risk factors** (`30,638` clean sentences) with strict quarantine of `AMZN`, `META`, and `TSLA`:

| Split / Issuer | GICS Sector | CIK | Loaded Filings | Current Factors | `>384w` (`~512` tok) | `>1,000w` Tail | Median / Max Words | Eligible `Item 1C` Extracted (Word Range) |
|---|---|---|---:|---:|---:|---:|---:|---|
| **MAG7 `train` (`4` firms, `27` pairs)** | | | **31** | **713** | **285 (40.0%)** | **32** | **318 / 4,054** | **12/12 (370–1,256w, med 513w)** |
| `AAPL` | Information Tech | `0000320193` | 8 | 195 | 66 (33.8%) | 3 | 293 / 1,106 | 3/3 |
| `GOOGL` | Communication Svcs | `0001652044` | 7 | 177 | 75 (42.4%) | 4 | 338 / 1,166 | 3/3 |
| `MSFT` | Information Tech | `0000789019` | 8 | 185 | 52 (28.1%) | 8 | 291 / 2,255 | 3/3 |
| `NVDA` | Information Tech | `0001045810` | 8 | 156 | 92 (59.0%) | 17 | 432 / 4,054 | 3/3 |
| **S&P 500 Expansion (`9` firms, `58` pairs)** | | | **67** | **1,602** | **513 (32.0%)** | **40** | **278 / 2,122** | **27/27 (24–1,466w, med 882w)** |
| `JNJ` | Health Care | `0000200406` | 7 | 127 | 20 (15.7%) | 0 | 237 / 721 | 3/3 (543–548w) |
| `UNH` | Health Care | `0000731766` | 7 | 122 | 68 (55.7%) | 12 | 438 / 1,239 | 3/3 (785–799w) |
| `JPM` | Financials | `0000019617` | 7 | 269 | 114 (42.4%) | 5 | 331 / 1,258 | 3/3 (24–24w)* |
| `V` | Financials | `0001403161` | 8 | 146 | 78 (53.4%) | 17 | 401 / 2,122 | 3/3 (1,329–1,466w) |
| `CAT` | Industrials | `0000018230` | 7 | 162 | 25 (15.4%) | 0 | 264 / 751 | 3/3 (1,070–1,074w) |
| `PG` | Consumer Staples | `0000080424` | 8 | 126 | 28 (22.2%) | 0 | 199 / 983 | 3/3 (872–919w) |
| `HD` | Consumer Discret. | `0000354950` | 8 | 175 | 68 (38.9%) | 4 | 326 / 2,004 | 3/3 (1,177–1,182w) |
| `DIS` | Communication Svcs | `0001744489` | 8 | 163 | 74 (45.4%) | 2 | 355 / 1,646 | 3/3 (851–870w) |
| `NEE` | Utilities | `0000753308` | 7 | 312 | 38 (12.2%) | 0 | 182 / 799 | 3/3 (915–977w) |

**Three Real-World Cross-Sector Findings (`DR-05`, `DR-16`):**
1. **`XOM` Ticker Resolution Hazard (`DR-16`):** SEC's live `company_tickers.json` now maps `XOM` to a newly formed holding-company CIK `0002115436` (`ExxonMobil Holdings Corp`, 0 historical 10-Ks) rather than legacy CIK `0000034088`. Any S&P 500 expansion pipeline must track predecessor CIKs across corporate reorganizations.
2. **`JPM` 24-Word `Item 1C` Cross-Reference (`DR-05`):** JPMorgan Chase's `Item 1C` is a 24-word pointer incorporating cybersecurity disclosures by reference from MD&A (`Item 7`), proving that `Item 1C` word count varies by **`61×`** (`24w` `JPM` to `1,466w` `V`) across sectors and short `Item 1C` sections are genuine filings rather than extraction failures.
3. **Zero Pre-2023 `Item 1C` Crashes (`DR-05`):** Strict `report_date >= 2023-12-15` pre-gating in [item_1c_scope.py](../../../src/features/item_1c_scope.py) classified all `46` pre-cutoff filings (`15` MAG7 + `31` S&P 500) as `ineligible` without touching `edgar_crawler_adapter` and extracted **`39/39` (`100%`)** post-cutoff `Item 1C` sections cleanly.

### 3.2 Preprocessing Audit (`DR-08`, `DR-09`) & Exact Tokenizer Truncation Audit (`DR-10`)

- **Bullet-list repair (`DR-08`):** [retrieval_units.py](../../../src/features/retrieval_units.py) split **`881`** MAG7 and **`3,047`** S&P 500 semicolon-newline bullets while attaching their introductory `context_stem` and keeping immutable character offsets, reducing merged `>150`-word "sentences" by **`78.8%`** (`52 → 11` MAG7) and **`77.7%`** (`139 → 31` S&P 500).
- **Running-footer masking (`DR-09`):** Masked **`86`** MAG7 and **`11`** S&P 500 non-bold running footers strictly in `indexed_text` while leaving `raw_text` untouched for verbatim citations.
- **`pilot-24` PR `#28` reconciliation (`DR-03`):** Reconciled legacy transition `#13` (`art-31a98fb5480b18d05dc4`, MSFT 2026 factor `#12` split under `b80af62d6785`) back to MSFT 2025 prior factor `#11`, yielding `21` valid prior-factor queries (`D1`, excluding `2` `current_only` additions `#5` and `#6` plus `#24` duplicate/non-prior check).

| Tokenizer / Checkpoint | Native Max Context | `p50` Tokens | `p95` Tokens | Max Tokens | `>512` tok (MAG7) | `>512` tok (S&P 500) | Silent Truncation at Native Context |
|---|---:|---:|---:|---:|---:|---:|---:|
| `intfloat/multilingual-e5-large-instruct` | `512` | 411 | 1,178 | 5,579 | 40.95% | 35.33% | **37.06%** (`858 / 2,315`) |
| `ProsusAI/finbert` / `SPLADE` / `ColBERTv2` | `512` | 364 | 1,033 | 4,981 | 35.20% | 27.53% | **29.89%** (`692 / 2,315`) |
| `nlpaueb/sec-bert-base` | `512` | 345 | 983 | 4,790 | 32.54% | 23.78% | **26.48%** (`613 / 2,315`) |
| `intfloat/e5-mistral-7b-instruct` | `4,096` | 387 | 1,096 | 5,377 | 38.71% | 32.52% | **0.09%** (`2 / 2,315`) |
| `BAAI/bge-m3` / `snowflake-arctic-embed-l-v2.0` | `8,192` | 411 | 1,178 | 5,579 | 40.95% | 35.33% | **0.00%** |
| `lightonai/modernbert-embed-large` | `8,192` | 361 | 1,020 | 4,938 | 34.92% | 26.90% | **0.00%** |
| `Qwen/Qwen3-Embedding-0.6B` (`4B`/`8B`) | `32,768` | 351 | 998 | 4,913 | 33.10% | 25.47% | **0.00%** |

![DR-10 Exact Tokenizer Truncation Audit across 2,315 Real 10-K Factors](figures/fig2_tokenizer_truncation_audit.png)

---

## 4. Phase 1 — Classical Baseline Decomposition (Pure CPU, `0` Colab CCUs)

All Phase 1 benchmarks ran deterministically on CPU via the classical retrieval modules in `src/retrieval/` and `src/evals/retrieval_eval.py` with train-only IDF (`DR-04`) and strict separation between real benchmarks (`D0`, `D1`, `D3 MAG7 1C`, `D3 S&P 500 1C`) and synthetic counterfactuals (`D4`, `12` probes × `10` source factors = `120` queries).

### 4.1 Step-by-Step Classical Ablation Ladder (`EC@2,048`)

| Arm | `D0` Real (`n=28` surv) | `D0` `Δ` vs `A0` (95% CI) | `D0` `MRR` | `D1` Real (`n=21`) | `D3` MAG7 `1C` (`n=12`) | `D3` S&P 500 `1C` (`n=28`) | `p95` CPU (ms) | `D4` Syn (`n=120`)* | `D4` Split `p02`* | `D4` Para `p09`* |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A0` Frozen incumbent** | `0.750` | baseline | `0.786` | `0.714` | `0.000` | `0.000` | `0.7` | `0.467` | `0.00` | `0.00` |
| **`A1` Naive TF-IDF (full 1A+1C)** | `0.929` | `+17.9 pp [+3.6, +32.1]` | `0.964` | `0.810` | `0.000` | `0.000` | `18.1` | `0.850` | `0.70` | `0.30` |
| **`A2` Vanilla BM25 (sent)** | `0.929` | `+17.9 pp [+3.6, +32.1]` | `0.294` | `0.857` | `0.417` | `0.607` | `14.2` | `0.867` | `1.00` | `0.20` |
| **`A5` Exact-only alignment** | `0.143` | `-60.7 pp [-82.1, -39.3]` | `0.107` | `0.429` | `0.000` | `0.000` | `7.0` | `0.300` | `0.40` | `0.00` |
| **`B1` Repaired incumbent (`hw=0.10`)** | **`0.929`** | **`+17.9 pp [+3.6, +32.1]`** | **`0.964`** | `0.810` | `0.000` | `0.000` | `23.9` | `0.817` | `0.50` | `0.30` |
| **`B2` Tuned `BM25+`** (`k1=1.2, b=0.4, δ=1`) | `0.893` | `+14.3 pp [+0.0, +32.1]` | `0.248` | `0.810` | `0.167` | `0.429` | `101.9` | `0.858` | `1.00` | `0.30` |
| **`B3` Word 1–2g + Char 3–5g TF-IDF** | `0.929` | `+17.9 pp [+3.6, +32.1]` | `0.286` | `0.857` | `0.250` | `0.429` | `365.3` | `0.883` | `1.00` | `0.40` |
| **`B4` Entity & Figure exact index** | `0.536` | `-21.4 pp [-46.4, +3.6]` | `0.169` | `0.191` | `0.000` | `0.000` | `102.0` | `0.650` | `1.00` | `0.00` |
| **`B5` Tuned Lexical + Exact + Coverage** | **`0.893`** | `+14.3 pp [+0.0, +32.1]` | `0.244` | `0.810` | `0.083` | `0.321` | `114.4` | `0.867` | `1.00` | `0.20` |

*\*Synthetic `D4` metrics are reported in separate columns and never pooled into real-corpus averages (`DR-04`).*

![Phase 1 Classical Baseline Decomposition Ladder](figures/fig1_phase1_classical_ladder.png)

### 4.2 Key Phase 1 Mechanistic Ablations

- **Preprocessing cleanup lift (`DR-08` + `DR-09`):** Turning on bullet-splitting + footer masking (`clean=True`) lifts `B5` `D0 EC@2,048` by **`+3.6 pp`** (`0.857 → 0.893`) and improves `A2` `D1 MRR` (`0.365 → 0.392`).
- **`Item 1C` scope ablation (`DR-05`):** With `include_1c=False`, `B5` scores `0.000` on `D3 MAG7 1C`, `0.000` on `D3 S&P 500 1C`, and `0.000` on `D4 p04`. Enabling `include_1c=True` immediately recovers `0.083` MAG7, `0.321` S&P 500, and `1.000` `D4 p04` — and neural encoders (`C2`, `B6`) then push S&P 500 `Item 1C` to **`0.750–0.857`**.
- **Heading-weight sweep (`B1`):** Reducing `HEADING_WEIGHT` from `0.50` (`MRR = 0.946`) to `0.10` (`MRR = 0.964`) improves top-rank precision while preserving `0.929` `EC@2,048`.
- **Corpus-wide `D2` (`705` MAG7 `train` factors / `10,393` sentences) `DR-11` Exact Bypass Audit:**
  - Conservative scope-verified exact bypass removes **`56.93%` (`5,917 / 10,393`)** of prior sentences vs `63.80%` (`6,631`) for naive string matching — actively **blocking `714` contextual hazards** (`282` short boilerplate, `138` missing bullet stem, `135` adjacent polarity/tense shift, `86` heading+neighbor scope change, `73` changed bullet stem).
  - On **`D4 p12` (changed bullet-stem trap, `20` trapped bullets):** naive exact bypass triggers **`20/20 (100%)` unsafe false bypasses**, whereas conservative scope-verified bypass triggers **`0/20 (0.0%)`**.
- **Corpus-wide `DR-13` Length-Bias Proof (`215` intact `unchanged`/`editorial` MAG7 factors):**
  - Raw factor-level worst-match score correlates strongly with factor length (**`r = +0.4806`** for `raw_max`, `r = +0.4371` for `worst_decile`).
  - False-positive partial-loss flag rate (`raw_max >= 0.45`) inflates **`10.8×`** from **`5.71%`** on short intact factors (`≤10` sentences) to **`61.90%`** on long intact factors (`≥25` sentences), confirming that raw `min_i max_j` must be length-calibrated before thresholding.

---

## 5. Phase 2 — Neural Retrieval Screening (Colab GPU Notebook 1, `19` Arms, `3.92` CCUs)

Executed cleanly on Colab `Tesla T4` (`14.6 GB`, `1.32 CCU/hr`) in [study1_01_dense_sparse_multivector_colab_output.ipynb](../../../notebooks/study1_01_dense_sparse_multivector_colab_output.ipynb) using global unique-text deduplication (`45,275 → 8,973` unique sentences = **`5.05×`** compute reduction) and native FP16 Tensor Cores (`4`-bit NF4 for `4B`/`7B`/`8B` models).

> **Factual Model Universe Update (`DR-14`):** Live Hugging Face Hub inspection confirmed `FinanceMTEB/FinE5` is a weightless README stub (`cc-by-nc-nd-4.0`) pointing to a commercial API. To preserve an exact open-weight causal finance fine-tuning control, we paired **`BAAI/bge-base-en-v1.5` (`C9`)** against its direct financial fine-tune **`FinLang/finance-embeddings-investopedia` (`D1`)**.

### 5.1 Full 19-Arm Neural Comparison vs. `B5` Tuned Lexical (`EC@2,048`)

| Arm | Family | `D0` Real (`LOCO`) | `D0` `MRR` | `D0` `R@10` | `D0` Sent AUPRC | `D0` False Supp | `D1` Real | `D3` MAG7 `1C` | `D3` S&P 500 `1C` | `D4` Para `p09`* | Warmed `tok/s` | Peak VRAM | `CCU / 1k` Factors |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `B5` Tuned Lexical *(CPU)* | Classical | `0.893` `(0.86–0.91)` | `0.244` | `0.679` | `0.1729` | `1.0` | `0.810` | `0.083` | `0.321` | `0.20` | CPU | — | `0.000` |
| **`C2_qwen3_0.6b`** | General Dense | **`0.964`** `(0.95–1.00)` | **`0.386`** | `0.643` | `0.1831` | **`0.0`** | **`0.905`** | `0.333` | **`0.750`** | **`1.00`** | `8,500` | `1.22 GB` | `0.055` |
| **`C4_qwen3_8b`** *(4-bit)* | General Dense | **`0.964`** `(0.95–1.00)` | `0.323` | **`0.750`** | `0.3004` | **`0.0`** | **`0.905`** | **`0.500`** | **`0.750`** | **`1.00`** | `726` | `4.71 GB` | `0.639` |
| **`C1_bge_m3_dense`** | General Dense | **`0.964`** `(0.95–1.00)` | `0.279` | `0.536` | `0.2478` | `1.0` | `0.857` | `0.167` | `0.714` | **`1.00`** | `22,869` | `1.16 GB` | **`0.020`** |
| **`B6_splade`** | Learned Sparse | `0.929` `(0.90–0.95)` | `0.336` | `0.679` | `0.2075` | **`0.0`** | **`0.905`** | `0.333` | **`0.857`** | `0.90` | `24,551` | `1.61 GB` | `0.019` |
| **`G6_bge_m3_3head`** | 3-Head Hybrid | `0.929` `(0.90–0.95)` | `0.298` | `0.536` | **`0.4001`** | **`0.0`** | `0.857` | `0.333` | `0.607` | **`1.00`** | `22,869` | `1.16 GB` | `0.020` |
| **`E2_bge_m3_colbert`** | Late-Int MaxSim | `0.786` `(0.73–0.82)` | `0.245` | `0.321` | **`0.4592`** | `0.5` | `0.762` | **`0.417`** | `0.607` | **`1.00`** | `22,869` | `1.16 GB` | `0.020` |
| `B7_bge_m3_sparse` | Learned Sparse | `0.893` | `0.332` | `0.536` | `0.3598` | — | `0.857` | `0.333` | `0.643` | `0.20` | `22,869` | `1.16 GB` | `0.020` |
| `C3_qwen3_4b` *(4-bit)* | General Dense | `0.929` | `0.296` | `0.679` | `0.2845` | — | `0.905` | `0.333` | `0.679` | `1.00` | `1,333` | `2.79 GB` | `0.348` |
| `C5_arctic_embed_l_v2` | General Dense | `0.929` | `0.247` | `0.571` | `0.1872` | — | `0.905` | `0.333` | `0.714` | `1.00` | `22,095` | `1.15 GB` | `0.021` |
| `C6_modernbert_embed_large` | General Dense | `0.929` | `0.291` | `0.536` | `0.1985` | — | `0.905` | `0.167` | `0.571` | `1.00` | `3,498` | `1.61 GB` | `0.133` |
| `E1_colbertv2` | Late-Int MaxSim | `0.929` | `0.286` | `0.446` | `0.2522` | — | `0.857` | `0.167` | `0.607` | `1.00` | `36,408` | `0.35 GB` | `0.013` |
| `C7_multilingual_e5_large` | 512-tok Control | `0.893` | `0.272` | `0.464` | `0.2696` | — | `0.857` | `0.250` | `0.571` | `1.00` | `21,740` | `1.14 GB` | `0.021` |
| `C8_e5_mistral_7b` *(4-bit)* | General Dense | `0.786` | `0.241` | `0.321` | `0.2063` | — | `0.810` | `0.083` | `0.571` | `1.00` | `845` | `3.84 GB` | `0.549` |
| `C9_bge_base_en_v15` | Causal Base | `0.929` | `0.265` | `0.607` | `0.2556` | — | `0.857` | `0.083` | `0.643` | `1.00` | `38,344` | `0.49 GB` | `0.012` |
| `D1_finlang_investopedia` | Causal Finance | `0.964` | `0.264` | `0.500` | `0.1709` | — | `0.810` | `0.167` | `0.607` | `1.00` | `38,251` | `0.49 GB` | `0.012` |
| `D2_sec_bert_sentence` | Domain MLM | `0.893` | `0.112` | `0.179` | `0.2051` | — | `0.810` | `0.167` | `0.464` | `1.00` | `37,101` | `0.47 GB` | `0.013` |
| `D2_sec_bert_naive_fac_512` | Naive 512-tok | `0.929` | `0.964` | `0.964` | — | — | `0.810` | `0.000` | `0.143` | `0.70` | `37,101` | `0.47 GB` | `0.013` |
| `D3_finbert_sentence` | Neg. Control | **`0.679`** | **`0.072`** | `0.214` | `0.1901` | — | `0.714` | `0.083` | `0.393` | `1.00` | `36,055` | `0.49 GB` | `0.013` |
| `D3_finbert_naive_fac_512` | Neg. Control | `0.929` | `0.946` | `0.964` | — | — | `0.905` | `0.000` | `0.107` | `0.20` | `36,055` | `0.49 GB` | `0.013` |

![Phase 2 Neural Screening vs. B5 Tuned Lexical Baseline](figures/fig3_neural_vs_lexical_screening.png)

**Exact filing-local `numpy` matmul verification:** Across all dense encoders, exact filing-local cosine matrix multiplication took **`2.6–13.9 ms` per filing** (`3.3 ms` for `1024`-d models, `9.5 ms` for `Qwen3-0.6B`, `13.9 ms` for `4096`-d `8B`), confirming zero need for FAISS or approximate vector indices.

### 5.2 Granularity Ablation (`H2`) & Qwen3 Scale / Matryoshka MRL Curve (`H12`)

| Model / Granularity | `D0 EC@512` | `D0 EC@1,024` | `D0 EC@2,048` | `D0 EC@4,096` | `D4 EC@512`* | `D4 EC@2,048`* |
|---|---:|---:|---:|---:|---:|---:|
| `BGE-M3` **factor** | `0.536` | `0.607` | `0.893` | `0.929` | `0.550` | `0.825` |
| `BGE-M3` **paragraph** | `0.714` | `0.857` | `0.929` | `0.964` | `0.842` | `0.975` |
| `BGE-M3` **sentence** | **`0.893`** | **`0.929`** | **`0.964`** | **`0.964`** | **`0.875`** | `0.983` |
| `BGE-M3` **sentence+context** | `0.893` | `0.929` | `0.929` | `0.929` | `0.825` | **`1.000`** |
| `Qwen3-0.6B` **factor** | `0.536` | `0.714` | `0.929` | `0.929` | `0.575` | `0.825` |
| `Qwen3-0.6B` **paragraph** | `0.714` | `0.857` | `0.929` | `0.964` | `0.850` | `0.992` |
| `Qwen3-0.6B` **sentence** | **`0.821`** | **`0.929`** | **`0.964`** | **`0.964`** | **`0.900`** | **`0.992`** |

**Matryoshka (MRL) Dimension Compression (`Qwen3-Embedding-0.6B`):** `256`-d (`D0 = 0.929`, `MRR = 0.287`) → **`512`-d (`D0 = 0.964`, `MRR = 0.337`)** → `1024`-d (`D0 = 0.964`, `MRR = 0.386`), cutting vector footprint by `50%` at zero `EC@2,048` loss.

![H2 Granularity Ablation and H12 Qwen3 Scale & MRL Curve](figures/fig4_granularity_and_qwen3_scale_mrl.png)

---

## 6. Phase 3 — Cross-Encoder Rerankers, Matched-Budget Hybrids (`G1`–`G6`), Exhaustive `F2`/`F3` & Packing (Colab GPU Notebook 2, `4.29` CCUs)

Executed cleanly on Colab `Tesla T4` in [study1_02_rerankers_hybrids_exhaustive_colab_output.ipynb](../../../notebooks/study1_02_rerankers_hybrids_exhaustive_colab_output.ipynb). Note: `jinaai/jina-reranker-v2-base-multilingual` (CC-BY-NC-4.0 comparator) failed to load under Colab's `transformers 5.27.1` due to an upstream `trust_remote_code` `TypeError: attribute name must be string, not 'torch.dtype'`; all three Apache-2.0 open-weight rerankers (`BGE-Reranker-v2-m3`, `Qwen3-Reranker-0.6B`, `Qwen3-Reranker-4B`) completed 100% of queries.

### 6.1 Matched-Budget Fusion & Reranker Comparison (`DR-12` Equal Deduplicated Pool `k=40`)

| Pipeline / Reranker | `D0` `EC@2,048` | `D0` `MRR` | `D0` `R@10` | `D0` False Supp | `D1` `EC@2,048` | `D3` MAG7 `1C` | `D3` S&P 500 `1C` | `D4` All* | `D4` Para `p09`* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`G1` RRF (`B5 ∪ Qwen3-0.6B`, no rerank)** | `0.929` | `0.319` | `0.643` | — | `0.857` | **`0.500`** | `0.536` | `0.983` | `1.00` |
| `G1` RRF (`B5 ∪ BGE-M3`, no rerank) | `0.929` | `0.287` | `0.607` | — | `0.857` | `0.167` | `0.571` | `1.000` | `1.00` |
| `BGE-Reranker-v2-m3` — `G2` Lex→Rerank (`k=40`) | `0.857` | `0.280` | `0.607` | `1.0` | `0.810` | `0.000` | `0.357` | `0.858` | `0.20` |
| **`BGE-Reranker-v2-m3` — `G3` Dense→Rerank (`k=40`)** | **`0.964`** | `0.298` | `0.696` | `1.0` | **`0.905`** | `0.333` | **`0.643`** | **`1.000`** | **`1.00`** |
| `BGE-Reranker-v2-m3` — `G4`/`G5` Hybrid→Rerank (`k=40`) | `0.929` | `0.296` | `0.661` | `1.0` | `0.857` | `0.417` | `0.607` | `0.992` | `1.00` |
| `Qwen3-Reranker-0.6B` — `G2` Lex→Rerank (`k=40`) | `0.857` | `0.232` | `0.679` | `0.5` | `0.810` | `0.083` | `0.357` | `0.858` | `0.20` |
| **`Qwen3-Reranker-0.6B` — `G3` Dense→Rerank (`k=40`)** | **`0.964`** | `0.258` | `0.732` | `0.5` | **`0.905`** | **`0.500`** | `0.607` | `0.992` | **`1.00`** |
| `Qwen3-Reranker-0.6B` — `G4`/`G5` Hybrid→Rerank (`k=40`) | `0.929` | `0.263` | **`0.768`** | `0.5` | `0.857` | `0.417` | `0.607` | `0.983` | `1.00` |
| `Qwen3-Reranker-4B` *(4-bit)* — `G3` Dense→Rerank (`k=40`) | **`0.964`** | `0.236` | `0.732` | **`0.0`** | **`0.905`** | **`0.500`** | `0.607` | **`1.000`** | **`1.00`** |
| `Qwen3-Reranker-4B` *(4-bit)* — `G4`/`G5` Hybrid (`k=40`) | `0.929` | `0.234` | `0.732` | **`0.0`** | `0.857` | `0.417` | `0.607` | `0.992` | `1.00` |
| **Exhaustive `F2` (`BGE-v2-m3`, zero Stage-1)** | `0.893` | `0.285` | `0.661` | — | `0.810` | `0.000` | — | — | `1.00` |
| **Exhaustive `F2` (`Qwen3-0.6B`, zero Stage-1)** | `0.929` | `0.259` | `0.750` | — | `0.905` | `0.167` | — | — | `1.00` |
| **Exhaustive Residual `F3` (`BGE-v2-m3`, `D0`)** | `0.893` | **`0.419`** | **`0.946`** | — | — | — | — | — | — |

**Pool-Depth Sweep (`BGE-Reranker-v2-m3`, `k ∈ {10, 20, 40}`):** `k=10` and `k=20` cap `D3 MAG7 1C` at **`0.000`** (even for `G3`/`G4`), whereas widening to **`k=40`** lifts `G3` `D0` from `0.929 → 0.964`, `D3 MAG7 1C` from `0.000 → 0.333`, and `D3 S&P 500 1C` from `0.071 → 0.643`!

### 6.2 Exhaustive Cross-Encoder Throughput Gate (`H9`), Packing (`DR-12`) & Polarity Audit (`DR-06`)

| Reranker (Tesla T4 `14.6 GB`) | `sent→sent` (`pairs/s`) | `factor→sent` (`pairs/s`) | `factor→para` (`pairs/s`) | Peak VRAM | Est. `F2` 40-co CCU | Est. `F3` 40-co CCU | `D4 p10` Reversed-Polarity Inversions |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`BAAI/bge-reranker-v2-m3`** | **`273.5`** | **`91.9`** *(passes `>87` gate!)* | `57.1` | `1.55 GB` | **`23.7`** | `130.7` | `2 / 10` (`20%`) |
| **`Qwen/Qwen3-Reranker-0.6B`** | `49.7` | `23.1` *(fails gate)* | `17.8` | `6.41 GB` | `94.4` | `520.1` | **`0 / 10` (`0%`)** |
| **`Qwen/Qwen3-Reranker-4B`** *(4-bit)* | `6.2` | `3.1` *(fails gate)* | `2.2` | `5.33 GB` | `711.0` | `3,917.2` | `4 / 10` (`40%`) |

- **Packing Strategy Ablation on `G5` (`DR-12`):** At tight `B=512`, **`coverage`** achieves **`D0 EC = 0.929`**, crushing `top_k` (`0.750`, `+17.9 pp`), `round_robin` (`0.750`, `+17.9 pp`), and `mmr` (`0.786`, `+14.3 pp`), while matching `round_robin` at **`0.60`** on `D4` `1:N` splits (`2×` `top_k`/`mmr` `0.30`). At `B=1,024`, `coverage` reaches `D0 = 0.929`, `D4 = 0.983`, `D4 split = 1.00` (vs `mmr` `0.40`).
- **Polarity Inversion Warning (`DR-06`):** Even strong cross-encoders (`BGE-v2-m3` `20%`, 4-bit `Qwen3-4B` `40%`) can score a high-overlap reversed-polarity distractor higher than a faithful paraphrase; `Qwen3-Reranker-0.6B` (`0/10`) was uniquely clean, reinforcing that retrieval scores must **never** replace directional verification.

![Phase 3 Reranker Throughput F2 Gate and DR-12 Coverage Packing Ablation](figures/fig5_rerankers_f2_throughput_and_packing.png)

---

## 7. Phase 4 — End-to-End Fixed-Verifier Swap Across Two Independent Verifiers (`H10`, `H11`, `DR-02`)

We froze the entire verification stack (Definition v0 A–D prompt, JSON schema, greedy decoding `temperature=0.0`, prior factor presentation) and swapped **ONLY** the current-year evidence packet across 8 controlled conditions + `G5_plus_DR02_total_fallback` on **`D0 dev-v0` (`30` real items)** and **`D4_moves` (`20` controlled relocation/split/merge/1C probes)** using two independent frozen verifiers:
1. **Frontier API verifier:** `deepseek-chat` (400 calls via `src/llm/deepseek.py` across the identical 8 packet conditions)
2. **Open-weight local Colab GPU verifier:** `Qwen/Qwen2.5-7B-Instruct` 4-bit NF4 with exact `768`-token chunked KV-cache prefill up to `20,000` tokens ([study1_03_downstream_verifier_swap_colab_output.ipynb](../../../notebooks/study1_03_downstream_verifier_swap_colab_output.ipynb), `4.18` CCUs)

### 7.1 Dual-Verifier End-to-End Swap Table

| Packet Condition | `deepseek-chat` `D0` Macro-F1 | `deepseek-chat` `D0` Acc / `Part` Rec | `deepseek-chat` `PO-Surv` FalseTotal | `deepseek-chat` `D4` Move FPR* | `Qwen2.5-7B` `D0` Macro-F1 | `Qwen2.5-7B` `D0` Acc / `Part` Rec | `Qwen2.5-7B` `PO-Surv` FalseTotal | `Qwen2.5-7B` `D4` Move FPR* | Mean Input Tokens (DS / Qwen) | Token Reduction vs `A4` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`incomplete_ablation`** *(DR-02 proof)* | `0.042` | `6.7%` / `0.0%` | `100%` | `100%` | `0.205` | `30.0%` / `42.1%` | `20%` | `100%` | `1,135` / `1,277` | `92.6%` / `91.5%` |
| **`A0_incumbent`** *(frozen 1:1)* | `0.651` | `70.0%` / `52.6%` | **`100%`** | `90.0%` | `0.409` | `50.0%` / `63.2%` | **`100%`** | `100%` | `1,342` / `1,324` | `91.2%` / `91.2%` |
| **`A4_full_context`** *(full 1A+1C)* | `0.762` | `66.7%` / `47.4%` | `0.0%` | `5.0%` | `0.250` | `60.0%` / `94.7%` | `0.0%` | `90.0%` | **`15,305` / `15,014`** | `0.0%` *(baseline)* |
| **`B5_tuned_lexical`** *(pure CPU)* | **`0.873`** | **`83.3%` / `78.9%`** | **`0.0%`** | **`0.0%`** | **`0.558`** | **`70.0%` / `100%`** | **`0.0%`** | `100%` | `4,392` / `4,363` | **`71.3%` / `70.9%`** |
| **`G2_lex_rerank`** | `0.850` | `80.0%` / `73.7%` | **`0.0%`** | **`0.0%`** | `0.486` | `66.7%` / `100%` | **`0.0%`** | `100%` | `4,338` / `4,299` | **`71.7%` / `71.4%`** |
| **`G4_hybrid_rerank`** | `0.850` | `80.0%` / `73.7%` | **`0.0%`** | **`0.0%`** | `0.486` | `66.7%` / `100%` | **`0.0%`** | `95.0%` | `4,426` / `4,389` | **`71.1%` / `70.8%`** |
| **`G5_exact_hybrid_cov`** | `0.850` | `80.0%` / `73.7%` | **`0.0%`** | **`0.0%`** | `0.486` | `66.7%` / `100%` | **`0.0%`** | `95.0%` | `4,427` / `4,388` | **`71.1%` / `70.8%`** |
| **`G5 + DR-02 total fallback`** | **`0.850`** | `80.0%` / `73.7%` | **`0.0%`** | — | `0.259`† | `63.3%` / `100%` | **`0.0%`** | — | `5,619` / `4,911` | **`63.3%` / `67.3%`** |
| **`gold_oracle`** *(retrieval ceiling)* | **`0.900`** | **`86.7%` / `78.9%`** | **`0.0%`** | `5.0%` | **`0.594`** | `66.7%` / `94.7%` | **`0.0%`** | `100%` | `1,626` / `1,583` | `89.4%` / `89.5%` |

*†On `Qwen2.5-7B-Instruct`, `G5` predicted `total` on `1/30` item (a true total loss); routing that item to weak 7B `A4_full_context` flipped it to `partial` (lowering `f1_total` from `0.667` to `0.000`), demonstrating that the `DR-02` full-context fallback must use a frontier-capable verifier (where `deepseek-chat` retains `f1_total = 1.000` and `Macro-F1 = 0.850` while routing only `2/30` items).*

![H10/H11 End-to-End Fixed-Verifier Swap Across Open-Weight and API Verifiers](figures/fig6_end_to_end_verifier_swap.png)

### 7.2 Four-Condition Error Localization Insights

1. **Long-context attention dilution in `A4_full_context` is real and costly:** On `deepseek-chat`, **six real `partial` losses (`#15, #16, #18, #20, #23, #28`)** that `B5`, `G5`, AND `gold_oracle` ALL caught cleanly were missed as `none` under `A4_full_context` (`15,305` tokens), driving `A4` `Partial Recall` down to `47.4%` (`-31.5 pp` vs `B5`). Focused retrieval does not merely save `71%` of tokens — it **actively improves verifier accuracy**.
2. **Hardware memory wall of `A4` on `16 GB` GPUs (`DR-15`):** Naive `model.generate` on `16k`-token `A4` prompts immediately triggered a `19.84 GiB` OOM on Tesla T4 due to GQA falling back to `O(N²)` SDPA attention, requiring custom `768`-token chunked KV-cache prefill (`~75s/item`), whereas packetized retrieval ran natively in `~8 GB` VRAM at `~4×` lower latency.
3. **Separating retrieval error from verifier ceiling:** On `deepseek-chat`, verbatim quote grounding was **`100%`** across every retrieval condition, `PO-Surv FalseTotal` dropped `100% → 0.0%`, and the `0.027–0.050` Macro-F1 gap below `gold_oracle` (`0.900`) reflects just 1–2 borderline items (`#03, #06, #08`), while the remaining `0.100` gap below `1.000` (`#19, #22, #25, #29`) is pure verifier reasoning error untouched even by gold oracle text (addressed by Study 2).
4. **Why Study 1 and Study 2 are complementary:** On `Qwen2.5-7B-Instruct`, packetized retrieval still adds **`+30.8 pp`** Macro-F1 over `A4` (`0.558` vs `0.250`), yet the 7B model defaults to `partial` on intact moves (`D4 Move FPR = 95%–100%`) vs **`0.0%`** for `deepseek-chat`. Retrieval supplies the right evidence; a capable verifier is still required to avoid false-positive loss calls on intact reorganizations.

---

## 8. Colab Hardware, Runtime & CCU Accounting Ledger

All GPU experiments ran on isolated Colab CLI state (`--config .agent/colab-study1.json`, session `s1-t4`), leaving zero idle VMs running.

| Notebook / Stage | Hardware | Executed Scope | Wall Time | CCU Rate | Measured CCU Spend | Ending Balance |
|---|---|---|---:|---:|---:|---:|
| Starting balance | — | Pre-Study 1 baseline | — | — | `0.00` | `3,272.72` |
| **Phase 0 & Phase 1** | Local CPU | 85 pairs (13 issuers), 9 classical arms, 705-factor `D2` audit | ~12 min | `0.00/hr` | **`0.00`** | `3,272.72` |
| **Notebook 1** (`study1_01_*`) | Colab `Tesla T4` (`14.6 GB`) | 10-model tokenizer audit (`2,315` factors), **19 neural arms**, granularity + MRL sweeps, warmed throughput | ~2h 58m | `1.32/hr` | **`3.92`** | `3,268.80` |
| **Notebook 2** (`study1_02_*`) | Colab `Tesla T4` (`14.6 GB`) | `G1`–`G5`, 3 rerankers (`BGE-v2-m3`, `Qwen3-0.6B`, `Qwen3-4B`), `k=10/20/40`, exhaustive `F2`/`F3`, packing + polarity audits | ~3h 15m | `1.32/hr` | **`4.29`** | `3,264.51` |
| **Notebook 3** (`study1_03_*`) | Colab `Tesla T4` (`14.6 GB`) | Frozen `Qwen/Qwen2.5-7B-Instruct` 4-bit across 8 conditions + `DR-02` fallback (`400` total generations incl. 20k-tok `A4`) | ~3h 10m | `1.32/hr` | **`4.18`** | `3,260.33` |
| **DeepSeek Swap** | API (`deepseek-chat`) | Identical 8 conditions + `DR-02` fallback (`400` calls, `256` cached prefix tok/call) | ~4 min | API | `0.00` CCU | `3,260.33` |
| **TOTAL STUDY 1** | **Colab `s1-t4` (STOPPED)** | **3 Colab notebooks + local CPU + API verifier cross-check** | **~9h 23m GPU** | **`0.00/hr` now** | **`12.39` CCUs (`3.1%` of 400 cap)** | **`3,260.33` (`0` active VMs)** |

---

## 9. Scope Boundaries, Limitations & Gated Phase 5 Next Steps

1. **Exploratory vs. Confirmatory Distinction (`DR-04`, `DR-07`):** All `D0` (`n=30`), `D1` (`n=21`), `D3 MAG7 1C` (`n=12`), `D3 S&P 500 1C` (`n=28`), and `D4` (`n=120`) scores are **exploratory** (real `train`/expansion diagnostics and synthetic mechanistic probes). `AMZN`, `META`, and `TSLA` remained strictly quarantined and untouched.
2. **Sample size on `D0` (`n=28` surviving):** Paired differences between top arms (`B5 = 0.893` vs `C2/G3 = 0.964`, `2` items) are directionally consistent across `D1` (`0.810` vs `0.905`), `D3 MAG7 1C` (`0.083` vs `0.500`), and `D3 S&P 500 1C` (`0.321` vs `0.750–0.857`), but formal confirmatory promotion requires the blind human-annotated `D5`/`D6` splits (`n ≥ 200`).
3. **Prefix-caching economics reconciliation with Study 2:** Our `71.1%–71.3%` token reduction measures **uncached** input tokens (`4,392` vs `15,305`); with filing-level prefix caching (`Architecture C` in Study 2, where the `Item 1A + 1C` filing is cached once per issuer-year and reused across ~25 factors), net dollar cost advantage narrows, though packetized retrieval still wins strongly on **downstream Macro-F1 (`+8.8 to +11.1 pp` on `deepseek-chat`, `+23.6 to +30.8 pp` on `Qwen2.5-7B`)** by preventing long-context attention dilution.
4. **Phase 5 Gate (`D5`/`D6`):** Freeze Definition v1, complete blind-before-pooling human evidence annotation on expanded multi-sector `validation` (`D5`, including `~300+` independent exact-bypass audits for `DR-11` `<1%` Rule-of-3 clearance), select one frozen retrieval stack (`G3/G5` with `Qwen3-Embedding-0.6B` / `SPLADE` + `Qwen3-Reranker-0.6B` + `B5` + `DR-02` fallback), and run a single locked evaluation on unseen companies + 1 held-out GICS sector (`D6`).
