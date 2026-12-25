# Study 1: Dense Embeddings & Full `Item 1A + 1C` Passage Retrieval vs. Tuned Lexical / Hybrid / Reranker Stacks

**Status:** Phases 0–4 executed end-to-end (`12.39` CCUs spent across 3 Colab GPU notebooks; `0` active VMs; zero `validation`/`test` data touched; Phase 5 `D5`/`D6` strictly gated)  
**Quick Spanish Guide:** [**`RESUMEN_ES.md`**](RESUMEN_ES.md) *(start here for a 5-minute executive overview for the team)*  
**Branch:** `JaviChulvi/study-dense-retrieval` (branched from `origin/main` @ `043337c`)  
**Track:** [`docs/context/tracks/modeling-evals.md`](../../docs/context/tracks/modeling-evals.md) & [`docs/context/tracks/segmentation-corpus.md`](../../docs/context/tracks/segmentation-corpus.md)  
**Companion Study:** Study 2 — Open-Weight LLM Benchmarks on Colab GPUs (tracked in separate PR/branch)

---

## 1. Executive Summary & Core Strategic Thesis

This study evaluates whether **dense neural embeddings, learned sparse encoders, late-interaction multi-vector models, and cross-encoder rerankers** searching across the **entire eligible year-`t` `Item 1A + Item 1C` disclosure** materially outperform a **repaired, tuned lexical alignment baseline** on annual SEC Form 10-K information-loss detection — both on **evidence retrieval completeness** and **downstream verifier Macro-F1 / token cost**.

### Core Thesis

> **Frame Study 1 as an *evidence-recovery and information-preservation* bake-off where dense embeddings are one competing mechanism — not a foregone winner. The biggest gains come first from fixing *what* is queried (sentences/clauses, not whole factors), *where* it searches (full `Item 1A + 1C`, non-exclusive many-to-many), and *how* the evidence packet is assembled (coverage-aware, deduplicated).**

The current matcher (`src/features/annual_risk_transition.py`) conflates three distinct tasks:
1. Finding the dominant successor of a risk factor (`1:1` matching).
2. Finding *every* surviving disclosure element across `Item 1A + 1C` (splits, merges, relocations, `Item 1C` moves).
3. Detecting whether specific disclosures vanished inside an otherwise intact factor (`generalization`, dropped figures/entities/occurred facts).

A naive "swap lexical matcher for dense whole-factor embeddings" would fail tasks #2 and #3 just as badly — and could easily lose to a tuned lexical + sentence-diff + reranker stack.

### Central Research Questions

1. At a **fixed evidence-token budget (`512 / 1,024 / 2,048 / 4,096` tokens)** and matched compute, does semantic retrieval recover materially more complete, decision-relevant evidence than a **tuned lexical + exact sentence-diff incumbent**, and does that reduce downstream LLM classification errors?
2. Because every query searches **only within the same company's year-`t` `Item 1A + 1C` (~360–425 sentences, ~125–150 paragraphs)**, when is retrieval unnecessary altogether — either via **conservative exact-match bypass** or via **full-context verification** (Study 2's prefix-cached `Architecture C`)?
3. At this filing-local scale (`0.83 MiB` of FP16 sentence vectors per filing), does **exhaustive local scoring** (`numpy` matmul or exhaustive cross-encoder) beat conventional multi-stage retrieval cascades?

---

## 2. Measured Corpus & Incumbent Failure Baseline (`origin/main` @ `043337c`)

Every design choice in Study 1 is anchored in measured repository numbers (modern iXBRL window `>=2019-01-01`, `extraction_version = b80af62d6785`, 27 `dev-v0` `current_item_1a/*.md` filings / 713 factors, 12 post-2023 `Item 1C` filings):

| Measured Property | Value on `origin/main` | Study 1 Design Implication |
|---|---|---|
| **Filing density (`>=2019`)** | `30.8` factors/filing (p50 `28`, p95 `48`, max `49`); `Item 1A` words p50 `10,806`, p95 `26,903`, max `29,808` | ~`360–425` target sentences / ~`125–150` paragraphs per company-year search space → **no FAISS/vector DB needed** |
| **Factor length tail** | min `72`, p50 `318`, mean `418.6`, p95 `971`, p99 `1,839`, **max `4,054` words** (~5,400 tokens) | **`40.0%` (285/713) exceed 384 words (~512 tok)** → naive factor-level 512-tok encoders (`FinBERT`, `SEC-BERT`, `E5 v1`) truncate 40% of factors |
| **Paragraph & `Item 1C` length** | Paragraph p50 `63`w, p95 `244`w, max `585`w (only `0.6%` >384w); `Item 1C` `370–1,256`w (`12–51` sentences) | Sentences & paragraphs fit cleanly inside every encoder without silent truncation |
| **40 S&P 500 × 6 pairs projection** | ~`280` filings, `240` pairs, `6,338–7,389` prior factors, `38k–44k` paragraphs, `105k–121k` sentences, `4.2–4.9M` unique tokens | Entire 40-company FP16 1,024-d sentence matrix is only **`~236 MiB`**; fits in RAM on any laptop or Colab VM |
| **Incumbent `prior_only` failures** | **5 of 7 `prior_only`** factors in `dev-v0` actually survived in `Item 1A` (`#06` body `0.8448`/head `0.1736`; `#14` body `0.9200`/head `0.0794`; `#26` N:1 merge blocked by 1:1 greedy) | **Tuned Lexical Incumbent (`B1`–`B5`) is mandatory** — much of the failure comes from `HEADING_WEIGHT=0.50`, `len>2` dropping `AI/EU/US/IP/5G/19/14`, and strict `1:1` exclusivity |
| **Splits & cross-factor moves** | `Pilot #15` (1:2 split → 1 false `removed` + 2 false `added`); `Pilot #23` (MSFT OpenAI `#10->#5`); `dev-v0 #12` (NVDA China `#7->#16`) | Search must be **non-exclusive many-to-many** across full `Item 1A + 1C` |
| **Subtle within-factor losses** | **9/30** `dev-v0` items (`#01, #09, #18–#20, #22–#23, #25, #29`) lose specifics at `match_score = 0.91–0.99` with positive word growth | Whole-factor similarity is blind to local deletions → requires **sentence/clause directional preservation** |
| **Hidden repo preprocessing bugs** | (1) `SentenceTokenizer` merges 38 semicolon-bullet lists (`180–364`w); (2) non-bold footers leak into **`82/713`** factors; (3) `edgar_crawler_adapter.py` `item="1C"` crashes pre-2023 filings; (4) `EXTRACTION_SOURCES` hashes `risk_factors.py`/`annual_risk_transition.py` | Build retrieval as a **sibling representation layer** over immutable spans without mutating `b80af62d6785` or breaking `transition_id`s |
| **`Item 1C` coverage gap** | `dev-v0` has **0** real positive `regulatory_restructure` (`1A -> 1C`) cases | Curate real 2023→2024 `train` cyber transitions + synthetic 1C stress probes before claiming 1C efficacy |

---

## 3. Ranked Expected Gains (Pre-Registered Priors)

| Priority | Intervention | Expected Impact | Prior Confidence |
|---:|---|---|---|
| **1** | **Remove 1:1 exclusivity & search full `Item 1A + 1C`** (`A0` → `B1`) | Recovers renamed successors, N:1 merges, 1:N splits, and cross-factor relocations immediately | High |
| **2** | **Shift from factor-level matching to sentence/clause directional alignment** | Exposes dropped entities, figures, and clauses inside `0.95+`-similarity intact factors | High |
| **3** | **Repair tokenization & add exact text/entity/figure alignment (`B2`–`B5`)** | Preserves `AI/EU/US/IP/5G` & 1–2 digit figures; cheaply resolves verbatim copies & exposes numeric shifts | High |
| **4** | **Coverage-aware evidence packet construction (under fixed token budget `B`)** | Prevents one dominant successor from consuming all retrieval tokens and starving split/secondary disclosures | High |
| **5** | **Cross-encoder joint scoring (`BGE-Reranker-v2-m3`, `Qwen3-Reranker`)** | Resolves boilerplate distractors and ambiguous near-duplicates | Medium |
| **6** | **Dense / learned sparse / late-interaction retrieval (`BGE-M3`, `Qwen3-Embedding`, `ColBERTv2`)** | Adds unique recall on heavily paraphrased relocations missed by lexical/char n-grams | Medium |
| **7** | **Scaling dense encoders (`0.6B` → `4B` → `8B`)** | Diminishing incremental semantic recall vs. compute cost | Low–Medium |
| **8** | **Vector DB / FAISS ANN indexing** | Near-zero benefit (exact `numpy` matmul takes `<0.5 ms`/filing with zero ANN recall loss) | High |

---

## 4. Recommended First 8-Arm Priority Contest & Phased Roadmap

Before sweeping all 25+ model/granularity cells, run an **8-arm diagnostic contest** on `train`:
1. **`A0` Frozen incumbent** (`annual_risk_transition.py` untouched)
2. **`A2` Vanilla BM25** (untuned passage baseline)
3. **`B5` Tuned lexical + exact sentence diff** (repaired tokenization, entity/figure index, many-to-many full `1A+1C`)
4. **`C1` `BAAI/bge-m3` dense sentence retrieval** (what does semantic encoding add?)
5. **`C2` `Qwen/Qwen3-Embedding-0.6B`** (what does instruction-aware dense retrieval add?)
6. **`G2` Tuned lexical → `BGE-Reranker-v2-m3`** (can a reranker eliminate the need for dense embeddings?)
7. **`G4` Tuned lexical ∪ dense RRF → identical reranker** (does dense add unique evidence after reranking?)
8. **`A4` Full-context verifier & `F2` exhaustive local scoring** (can retrieval be bypassed or simplified entirely?)

### Phased Execution & Colab Budget Envelope (`250` CCUs = `7.6%` of `3,277.95` Balance)

| Phase | Scope | Gate / Unblocked Now? | Exit Gate | Est. CCU Cap |
|---|---|---|---|---:|
| **Phase 0: Integrity & Manifest** | Local CPU: freeze manifest (`b80af62d6785`), reconcile `pilot-24` (`#13`) & `dev-v0`, measure tokenizer truncation across models, build offset-preserving bullet/footer-clean view, audit `1C` eligibility | **Unblocked now (0 GPU)** | Stable immutable span IDs, zero hash drift, verified `1C` date-gating | `10` |
| **Phase 1: Classical Incumbent Decomposition** | Local CPU: run `A0`–`A5` & `B1`–`B5` step-by-step decomposition on `dev-v0` + curated/sampled `train` | **Unblocked now (0 GPU)** | Reproducible tuned classical ceiling established | `0` |
| **Phase 2: Neural Screening (Dense/Sparse/Multi-Vector)** | Colab `T4`/`L4`: `BGE-M3` (dense/sparse/ColBERT), `Qwen3-Embedding-0.6B/4B/8B`, `Arctic-Embed-L-v2`, `ModernBERT-Embed-Large`, `E5`, `FinE5`/`SEC-BERT`/`FinBERT`, `SPLADE`, `ColBERTv2` | **Unblocked now** | Stage-1 `EC@2,048`, unique recall, truncation & exact CCU/M-token measured | `80` |
| **Phase 3: Cross-Encoders & Exhaustive Feasibility** | Colab `L4`/`A100`: `BGE-Reranker-v2-m3`, `Qwen3-Reranker-0.6B/4B`, `Jina-v2`; shortlist (`k=10/20/40`) vs exhaustive factor (`F2`) & residual (`F3`) throughput gate | **Unblocked now** | Decides whether Stage-1 retrieval is needed vs exhaustive local scoring | `75` |
| **Phase 4: End-to-End Verifier Swap** | Fixed LLM verifier (`Study 2` finalist or frontier) swapping ONLY the evidence packet (`A0`, `B5`, `G2`, `G4`, `G5`, `A4` full context, gold oracle) | **Exploratory now** | Measures real Macro-F1 gain, relocation FPR drop, and verifier token reduction | `50` |
| **Phase 5: Expanded Validation & Confirmatory Test** | Freeze finalists on blind Definition v1 `validation` → single locked run on unseen S&P 500 + held-out sector `test` | **Gated on Definition v1 & new split** | Final confirmatory decision table + contingency reserve (`35` CCU) | `35` *(reserve)* |
| **Total Initial Envelope** | | | **Provisional cap (`~7.6%` of `3,277.95` CCUs)** | **`250`** |

---

## 5. Study Document Index

0. [**Resumen Ejecutivo en Español (5 min)**](RESUMEN_ES.md) — TL;DR for teammates with headline findings, recommended pipeline, key charts, and direct links to the 3 executed Colab notebooks.
1. [**Option Discovery, Topology & 2026 Retrieval Model Universe**](01-option-discovery-and-model-universe.md) — Three-altitude framing, constraint audit (14 habitual constraints), filing-local memory math, complete model universe (`A`–`G`: lexical, sparse, dense, finance, late-interaction, cross-encoders, hybrids), granularity & bypass safety, length-bias math, Colab cost sensitivity envelopes, elimination ledger, and coverage checklist.
2. [**Experimental Design, Metrics & Evaluation Protocol**](02-experimental-design-and-eval-protocol.md) — Hypotheses (`H1`–`H12`), anti-circular ground-truth protocol (`D0`–`D6`, 14 real strata, 12 synthetic counterfactuals), `EC@2,048` primary metric + downstream verifier swap, matched-budget controls, pre-registered decision margins, repo integration contract (preserving `b80af62d6785`), Colab execution blueprint, and decision matrix.
3. [**Issues, Risks & Adversarial Audit Tracker**](03-issues-risks-and-tracker.md) — 17 ranked issues (`DR-01`–`DR-17`: `P0` validity/data-integrity killers, `P1` chunking/truncation/length-bias traps, `P2` Colab ops & packaging), three misleading-result guardrails, independent review ledger, and phased execution checklist.
4. [**Experimental Results & Synthesis (Phases 0–4)**](04-experimental-results.md) — Complete empirical verdicts (`H1`–`H12`), 13-company / 7-sector S&P 500 corpus & tokenizer truncation audit, Phase 1 classical ladder, Phase 2 19-arm neural screening, Phase 3 cross-encoders / exhaustive `F2`/`F3` / coverage packing, Phase 4 dual-verifier swap (`deepseek-chat` + `Qwen/Qwen2.5-7B-Instruct`), 6 embedded figures, and exact Colab CCU ledger.
