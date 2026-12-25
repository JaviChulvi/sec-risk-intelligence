# 03 — Issues, Risks & Adversarial Audit Tracker (`Study 1`)

This file is the live tracking ledger for Study 1 (`feat/study-dense-retrieval`). Every methodological, codebase, preprocessing, modeling, and Colab operational risk is tracked with a stable ID (`DR-01`–`DR-17`), severity, detection check, and closure criterion.

---

## 1. Severity Legend & Status Definitions

- **`P0` (Study-Invalidating / Data Integrity):** Causes circular evaluation, corrupts `extraction_version` hashes, breaks `Item 1C` scope, or leaks `validation`/`test`. Must be mitigated before Phase 1–2 results are trusted.
- **`P1` (Retrieval / Measurement Distortion):** Silently truncates evidence, poisons similarity via running footers or merged bullets, introduces length bias, or creates unfair candidate budgets.
- **`P2` (Packaging / Colab Ops / Reproducibility):** Risks breaking `cloud/` Lambda, hardcoding MAG7 CIKs, or wasting Colab CCUs.

Statuses: `OPEN` · `MITIGATING` · `BLOCKED (Gated)` · `CLOSED`

---

## 2. Master Issue & Risk Register (`DR-01`–`DR-17`)

### `P0` — Validity, Scope & Data-Integrity Killers

| ID | Issue / Risk | Root Trigger | Concrete Failure Symptom | Detection Check | Mitigation & Closure Criterion | Status |
|---|---|---|---|---|---|---|
| **`DR-01`** | **Circular ground truth** | Evaluating retrievers only on transitions selected by the incumbent matcher | Failures shared by the incumbent and candidate systems remain completely invisible | Compare independently sampled prior factors (`D2`) vs. incumbent transitions; audit unpooled passages | Implemented full `D2` (`705` MAG7 `train` factors), `D3` (`12` MAG7 + `28` S&P 500 post-2023 `1C` transitions), and `D4` (`120` synthetic counterfactuals) sampled independently of incumbent alignment. Blind human annotation on `D5`/`D6` remains gated for Phase 5. | `MITIGATING` |
| **`DR-02`** | **False absence from incomplete retrieval** | Top-`k` misses relocated/split evidence and downstream verifier predicts `total` loss | High false-positive loss rate on `relocated`, `split`, `merged_intact`, and `Item 1C` moves | 4-condition verifier swap (`gold` vs `full 1A+1C` vs `retrieved` vs `incomplete`); Move-FPR audit | Proven causally (`incomplete_ablation`: `D0 Macro-F1 = 0.042` DS / `0.205` Q7B, `100%` Move FPR). Packetized `B5`/`G5` eliminate `PO-Surv FalseTotal` (`100% → 0.0%`) on both verifiers, and `G5 + DR-02` fallback routes only `2/30` (`6.7%`) items on `deepseek-chat` (`Macro-F1 = 0.850`, `-63.3%` tokens). **Key catch:** fallback must use a frontier-capable verifier (routing to 7B `A4` degrades `f1_total`). | `CLOSED` |
| **`DR-03`** | **`EXTRACTION_SOURCES` hash & `transition_id` drift** | Editing `src/text_analysis/risk_factors.py` or `src/features/annual_risk_transition.py` mutates `extraction_version` (`b80af62d6785`) | Historical `transition_id`s break; joins against `dev-v0`, `pilot-24` (incl. PR `#28` transition `#13`), and S3 batches fail | Assert `extraction_version == "b80af62d6785"` unchanged in tests; build explicit `pilot-24` `#13` crosswalk | Frozen modules untouched; all Study 1 code lives in sibling modules (`item_1c_scope.py`, `retrieval_units.py`, `corpus_expansion.py`, `src/retrieval/`). Verified by unit test (`extraction_version == "b80af62d6785"`) and explicit `pilot-24` `#13` crosswalk (`outputs/study1/phase0_corpus_manifest.json`). | `CLOSED` |
| **`DR-04`** | **Split leakage & corpus-statistic contamination** | Fitting IDF, reranker weights, or thresholds on `AMZN`/`META`/`TSLA` or expanded `test` companies, or mixing `D4` synthetics into real metrics | Inflated generalization scores due to issuer boilerplate and shared adjacent filings | Automated CIK/accession disjointness check; descendant grouping for `D4`; train-only IDF verification | Enforced `AMZN`/`META`/`TSLA` blocklist in `corpus_expansion.py` + unit tests; train-only IDF fitted strictly on `AAPL/MSFT/GOOGL/NVDA`; `D4` reported strictly separately from `D0`/`D1`/`D3`; confirmatory `D5`/`D6` table kept blank/gated. | `CLOSED` |
| **`DR-05`** | **`Item 1C` pre-2023 cache-miss & crash trap** | Calling `src/data_extraction/edgar_crawler_adapter.py` (`L48–98`) with `item="1C"` on pre-2023 filings triggers full HTML re-extraction and raises `SecFilingError`; missing post-2023 `1C` creates false losses | Pipeline crashes on pre-2023 pairs or silently treats failed post-2023 `1C` extraction as empty text | Boundary-date unit tests (`2023-12-14` vs `2023-12-15`); cache-state immutability test; post-2023 `1C` coverage audit | Implemented `src/features/item_1c_scope.py` with strict `report_date >= 2023-12-15` pre-gating + unit tests. Verified across `98` real filings: `46/46` pre-cutoff marked `ineligible` with `0` crashes; `39/39` (`100%`) post-cutoff extracted (`24w` `JPM` MD&A cross-ref to `1,466w` `V`). | `CLOSED` |
| **`DR-06`** | **Semantic similarity mistaken for preservation** | Treating high cosine or reranker score (`0.95+`) as "no information loss" | Dropped figures, entities, negations, or `have experienced -> may experience` shifts pass unnoticed (`9/30` `dev-v0` items at `0.91–0.99` match) | Minimal-pair counterfactual suite (`D4` probes #5–#10) | Confirmed empirically on `D4 p10` reversed-polarity distractors: `BGE-Reranker-v2-m3` inverted `2/10` (`20%`) and 4-bit `Qwen3-Reranker-4B` inverted `4/10` (`40%`), whereas `Qwen3-Reranker-0.6B` scored `0/10`. Retrieval stays decoupled from directional LLM verification. | `CLOSED` |
| **`DR-07`** | **Unfrozen Definition v0 & zero `Item 1C` positives in `dev-v0`** | Making headline claims before Definition v1 freezes or claiming `Item 1C` success when `dev-v0` has `0` real `regulatory_restructure` cases | Unjustified generalization claims; empty strata hidden in aggregate averages | Stratum support table highlighting zero-count cells; Definition hash logged per run | Curated `12` real MAG7 + `28` real multi-sector S&P 500 `Item 1C` transitions (`D3`) proving `B6 SPLADE = 0.857` & `C2 Qwen3-0.6B = 0.750` vs `B5 = 0.321`. Confirmatory Macro-F1 claims remain gated on frozen Definition v1 + blind `D5`/`D6`. | `BLOCKED (Gated)` |

### `P1` — Chunking, Truncation, Fairness & Statistical Distortions

| ID | Issue / Risk | Root Trigger | Concrete Failure Symptom | Detection Check | Mitigation & Closure Criterion | Status |
|---|---|---|---|---|---|---|
| **`DR-08`** | **Merged semicolon-bullet "sentences"** | `SentenceTokenizer` (`src/text_analysis/sentences.py`) ignores bare `\n` in semicolon bullet lists | **38** observed merged `180–364`-word units in `dev-v0` dilute sentence embeddings and hide dropped bullets | Audit sentence-length distribution (`>150`w outliers) & `;\n` patterns before/after cleanup | Implemented offset-preserving bullet splitter in `src/features/retrieval_units.py` attaching `context_stem`. Split `881` MAG7 + `3,047` S&P 500 bullets, cutting `>150w` merged units by `78.8%` (`52→11`) & `77.7%` (`139→31`); clean view lifted `B5` `D0 EC@2,048` by `+3.6 pp` (`0.857→0.893`). | `CLOSED` |
| **`DR-09`** | **Running-footer contamination** | Non-bold running footers (e.g., `Apple Inc. \| 2024 Form 10-K \| 5`) survive in **`82/713`** extracted factors | Artificial lexical/dense cross-matches on repeated company/year/page strings across unrelated factors | Footer frequency audit & rank-shift check before vs. after masking | Masked `86` MAG7 + `11` S&P 500 validated running footers strictly in `indexed_text` inside `src/features/retrieval_units.py` while keeping `raw_text` & `SpanRef` offsets untouched; unit-tested that numeric lines are preserved. | `CLOSED` |
| **`DR-10`** | **Silent tokenizer truncation** | `40.0%` (`285/713`) of factors exceed `384` words (`~512` tok; max `4,054`w); `multilingual-e5-large-instruct`, `SEC-BERT`, `FinBERT`, `ColBERTv2`, `SPLADE` cap at `512` tok | Tail disclosures silently clipped before encoding; gold evidence lost invisibly | Log pre/post-tokenization lengths and % of gold spans clipped per checkpoint | Exact 10-tokenizer audit across `2,315` real factors measured silent native truncation: `multilingual-e5-large` `37.06%`, `FinBERT`/`SPLADE`/`ColBERTv2` `29.89%`, `SEC-BERT` `26.48%`, `e5-mistral-7b` `0.09%`, `8k+` models `0.00%`. All promoted routes run at sentence granularity (`0%` silent truncation). | `CLOSED` |
| **`DR-11`** | **Unsafe exact-match bypass** | Identical copied sentence changes meaning when its bullet stem, parent heading, or adjacent exception changes | Exact bypass suppresses genuine partial losses silently | Counterfactual probe (`D4` #12: changed bullet stem + identical bullets) + blinded human bypass audit | Implemented scope-verified bypass in `src/retrieval/classical.py`: removes `56.93%` (`5,917/10,393`) of `train` sentences, blocks `714` scope hazards, and achieves `0/20 (0.0%)` false bypasses on `D4 p12` vs `20/20 (100%)` naive. Blind human audit (`~300+` bypasses for `<1%` bound) gated for Phase 5. | `MITIGATING` |
| **`DR-12`** | **Unfair candidate budgets & dominant-match starvation** | Hybrid receives `2×` candidates (`top-20 + top-20`) vs single retriever (`top-20`), or 1 dominant successor eats all `2,048` packet tokens | Hybrid wins artificially on capacity, or split/relocated secondary evidence gets starved out of the packet | Log unique candidates entering reranker, final token counts, and per-prior-unit coverage | Enforced `rrf_fuse_equal_pool` (`k ∈ {10, 20, 40}` unique refill) and fixed redundancy-scaled `pack_evidence(strategy="coverage")`. Verified on `G5`: `coverage` beats `top_k` & `round_robin` by `+17.9 pp` on `D0` at `B=512` (`0.929` vs `0.750`) and doubles `D4` `1:N` split recovery (`0.60` vs `0.30`). | `CLOSED` |
| **`DR-13`** | **Length bias in unmatched-sentence detection** | Raw factor-level $\min_i \max_j s(p_i, c_j)$ mechanically decreases as factor sentence count grows (`3` vs `111` sentences) | Long intact factors trigger systematically higher false-positive partial-loss flags | Plot false-positive rate vs. prior sentence count on confirmed `none` factors | Measured on `215` intact `unchanged`/`editorial` MAG7 factors: `corr(n_sents, raw_max) = +0.4806`; false-positive rate (`raw_max >= 0.45`) jumps `10.8×` (`5.71%` at `≤10` sents → `61.90%` at `≥25` sents). Implemented length-calibrated combiner (`fit_length_calibration_slope`) in `src/retrieval/packing.py`. | `CLOSED` |
| **`DR-14`** | **Sector domain shift & `FinBERT` objective mismatch** | All 4 `train` companies are mega-cap tech (`AAPL/MSFT/GOOGL/NVDA`); `FinBERT` is sentiment-trained, not retrieval-trained | Overfitting to tech risk phrasing or falsely promoting a domain-branded model | Leave-one-company-out (LOCO) analysis on `train`; entity-masked probes; unseen-sector `D6` test | Expanded real corpus to `9` non-MAG7 S&P 500 firms across `7` GICS sectors; debunked `FinBERT` (`0.679`, worst of 19 arms); verified `FinanceMTEB/FinE5` is a weightless commercial stub and ran causal `FinLang/investopedia` vs `bge-base-en-v1.5`; unseen-sector `D6` remains gated for Phase 5. | `MITIGATING` |

### `P2` — Codebase Scalability, Packaging & Colab Operations

| ID | Issue / Risk | Root Trigger | Concrete Failure Symptom | Detection Check | Mitigation & Closure Criterion | Status |
|---|---|---|---|---|---|---|
| **`DR-15`** | **Colab ops, OOM & redundant re-encoding** | Encoding `4B`/`8B` models on `T4` `16 GB` OOMs; session eviction or uncached scripts re-encode `4.9M` tokens repeatedly | Wasted CCUs, irreproducible timings, incomplete partitions | Pre/post CCU balance check, `nvidia-smi` peak memory log, completed partition manifest | Isolated Colab CLI (`--config .agent/colab-study1.json`, `s1-t4`), `5.05×` global unique-text deduplication, 4-bit NF4 for `>=4B`, exact `768`-token chunked KV-cache prefill for 20k-token `A4`, per-model/condition checkpointing. Executed all 3 notebooks for **`12.39` CCUs total** (`3,272.72 → 3,260.33`); verified `0` active VMs. | `CLOSED` |
| **`DR-16`** | **MAG7 hardcoded `COMPANY_CIKS` blocks 40-company expansion** | `src/features/annual_risk_transition_corpus.py` (`L48–56`) hardcodes only the 7 MAG7 CIKs | Cannot ingest 40-company S&P 500 expansion without code change (and editing that file risks `b80af62d6785` hash drift) | Smoke test ticker→CIK resolution on non-MAG7 S&P 500 tickers | Implemented dynamic CIK resolution via `SecCompanyClient.company_reference()` in sibling `src/features/corpus_expansion.py` (`67/67` filings across `9` S&P 500 firms loaded cleanly). Documented real SEC ticker hazard: `XOM` now resolves to new holding-company CIK `0002115436` (0 historical 10-Ks), requiring predecessor-CIK mapping in Phase 5. | `CLOSED` |
| **`DR-17`** | **ML/GPU dependencies leaking into `cloud/` Lambda** | Adding `torch`/`transformers`/`sentence-transformers` to core `pyproject.toml` | Breaks pure-stdlib AWS Lambda deployment (`cloud/` & `src/features/information_loss_schema.py`) | CI/import test verifying `information_loss_schema.py` imports with stdlib only | Core `pyproject.toml` and `cloud/` untouched; `src/retrieval/` uses pure Python + `numpy` only; verified via unit test loading `information_loss_schema.py` under stdlib-only isolation (`test_study1_phase0.py`). | `CLOSED` |

---

## 3. Three Misleading Results to Guard Against

1. **"Dense embeddings recovered 5 of 7 removed factors!"** — Misleading unless compared against repaired lexical (`B1`/`B5`), since `4` of those `5` already show lexical `body_sim` of `0.68–0.92` once `HEADING_WEIGHT=0.50` and greedy `1:1` are fixed.
2. **"Our hybrid reached 99% Recall@10!"** — Misleading if `Recall@10` counts finding *any single* surviving passage for a multi-disclosure factor while missing a second relocated/split disclosure. Always lead with **Evidence Containment@2,048 (`EC@2,048`)** and **Unmatched-Unit AUPRC**.
3. **"100% accuracy on `Item 1C` regulatory restructuring!"** — Statistically meaningless on `dev-v0` (which has **0** real `Item 1C` positives). Report empty strata explicitly as unmeasured until real post-2023 `train` cyber cases (`D3`) and expanded splits (`D5`/`D6`) are scored.

---

## 4. Record of Independent Codex Adversarial Review

- **Reviewer:** OpenAI Codex CLI (`model: gpt-6.3-astra`, `reasoning effort: medium`, `sandbox: read-only`)
- **Date:** 2026-12-23
- **Session ID:** `01a2a51f-6a6c-7293-adc7-44345e7ce1ff`
- **Local scratch artifact (gitignored):** `.agent/scratch/study_designs/codex-study1-design.md`

### Disposition of Codex Findings

| Codex Finding / Proposal | Disposition | How Incorporated / Refined |
|---|---|---|
| **Reframe Study 1 as evidence-recovery & preservation bake-off** (query unit + full scope + coverage packing > raw encoder swap) | **Accepted (Core Thesis)** | Promoted to top-level thesis and ranked expected gains table (`README.md` §1, §3). |
| **Correction on `intfloat/multilingual-e5-large-instruct` (512-tok cap, NOT long-context)** & `lightonai/modernbert-embed-large` retrieval-tuned checkpoint | **Accepted (Factual Catch)** | Verified on Hugging Face and corrected in `01-option-discovery-and-model-universe.md` §3 Class C. |
| **Exact filing-local memory & cross-encoder arithmetic (`0.83 MiB` FP16/filing; `3.14M` factor-to-sentence vs `43.3M` sentence-to-sentence pairs)** | **Accepted (High Value)** | Used directly to eliminate FAISS (`§6` elimination ledger) and gate `F2` vs `F3` (`§5` sensitivity table). |
| **Factor-level `EC@2,048` tokens as primary Stage-1 metric** + coverage-aware packet optimization (`§4.4`) + deduplicated equal-budget fusion | **Accepted** | Adopted as primary Stage-1 metric and control protocol in `02-experimental-design-and-eval-protocol.md` §3–§4. |
| **Unsafe exact-bypass scope guardrails (`DR-11`) & raw-min length bias (`DR-13`)** | **Accepted** | Tracked explicitly with counterfactual probes (`D4` #12) and length-calibrated diagnostics. |
| **Include `A4` (full-context verifier without retrieval) as first-class control** | **Accepted & Cross-Linked** | Linked directly to Study 2's prefix-cached `Architecture C` so both studies reconcile token savings honestly. |
| **Additional codebase-specific extensions beyond Codex's 15 risks** | **Extended (`DR-16`, `DR-17`)** | Added exact repo integration contract (`02` §5) plus `DR-16` (`COMPANY_CIKS` MAG7 hardcoding vs `SecCompanyClient.company_reference()`) and `DR-17` (`cloud/` pure-stdlib Lambda boundary). |

---

## 5. Phased Execution Tracking Checklist

### Phase 0 — Integrity & Manifest (Local CPU, `0` CCU — DONE)
- [x] Freeze corpus manifest (`b80af62d6785`) and build `pilot-24` (`#13`) + `dev-v0` span reconciliation crosswalk (`DR-03`).
- [x] Implement `src/features/item_1c_scope.py` with strict `report_date >= 2023-12-15` pre-gating (`DR-05`) + unit tests.
- [x] Implement `src/features/retrieval_units.py` (bullet-aware offset-preserving splitter `DR-08` + retrieval-view footer masking `DR-09`) and `src/features/corpus_expansion.py` (`9` non-MAG7 S&P 500 firms / `67` filings across `7` GICS sectors, `DR-16`) while keeping `risk_factors.py` and `annual_risk_transition.py` untouched.
- [x] Measure exact per-checkpoint tokenizer truncation rates across `2,315` real factors (`DR-10`) and construct `D2`/`D3` + synthetic `D4` (`120` probes) `train` benchmark sets (`DR-01`, `DR-07`).

### Phase 1 — Classical Baseline Decomposition (Local CPU, `0` CCU — DONE)
- [x] Run `A0` (untouched vs cleaned view) → `B1` (non-exclusive, heading weight, 2-char tokens) → `B2` (`BM25+`) → `B3` (word+char TF-IDF) → `B4` (entity/figure index) → `B5` (exact diff + lexical).
- [x] Record exact incremental `EC@2,048`, `DR-11` bypass audit (`56.93%` safe removal, `0/20` on `p12`), `DR-13` length bias (`r=+0.4806`), and CPU runtime on `D0`–`D4`.

### Phase 2 — Neural Screening (Colab `Tesla T4`, `3.92` CCU — DONE)
- [x] Run `BGE-M3` (dense + sparse + multi-vector), `Qwen3-Embedding-0.6B/4B/8B`, `Arctic-Embed-L-v2`, `ModernBERT-Embed-Large`, `E5`, `FinLang/investopedia` vs `bge-base-en-v1.5` (after verifying `FinE5` stub), `SEC-BERT`/`FinBERT`, `SPLADE`, `ColBERTv2` (`19` neural arms in `studies/dense-retrieval/notebooks/01_dense_sparse_multivector_colab.ipynb`, `DR-15`).
- [x] Measure unique recall vs `B5` (`+42.9` to `+53.6 pp` on real S&P 500 `Item 1C`), granularity ablations (`H2`), and MRL/scale curves (`H12`).

### Phase 3 — Cross-Encoders & Exhaustive Feasibility (Colab `Tesla T4`, `4.29` CCU — DONE)
- [x] Benchmark `BGE-Reranker-v2-m3`, `Qwen3-Reranker-0.6B/4B` (`Jina-v2` logged incompatible with `transformers 5.27.1`) at `k=10/20/40` (`G2` vs `G3` vs `G4`/`G5`) and measure exhaustive `F2`/`F3` pairs/sec gate (`H9` refuted).
- [x] Test coverage-aware packing vs top-`k`/MMR/round-robin (`DR-12`, `+17.9 pp` at `B=512`) and reversed-polarity distractor audit (`D4 p10`, `DR-06`).

### Phase 4–5 — Downstream Verifier Swap (`4.18` CCU — DONE) & Confirmatory Test (GATED)
- [x] Run 8-condition fixed-verifier swap (`gold`, `A4` full context, retrieved `A0`/`B5`/`G2`/`G4`/`G5`, `incomplete`, plus `DR-02` fallback) across two independent verifiers (`Qwen/Qwen2.5-7B-Instruct` on Colab T4 + `deepseek-chat` API) on exploratory `D0` + `D4_moves` (`DR-02`, `H10`, `H11`); populate exploratory decision matrix in `02-experimental-design-and-eval-protocol.md` and full results report in `04-experimental-results.md`.
- [ ] **Gated (Phase 5):** Lock finalists on blind Definition v1 expanded `validation` (`D5`, including `~300+` blind exact-bypass audits for `DR-11`), execute single confirmatory run on unseen S&P 500 + held-out sector `test` (`D6`), and populate §7.2 of `02-experimental-design-and-eval-protocol.md`.
