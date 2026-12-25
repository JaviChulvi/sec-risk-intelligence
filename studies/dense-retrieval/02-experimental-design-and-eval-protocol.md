# 02 — Experimental Design, Dual-Level Metrics & Evaluation Protocol

This document pre-registers Study 1's hypotheses, anti-circular ground-truth construction, dual-level metrics (Stage-1 evidence retrieval + End-to-End downstream verifier impact), matched-budget controls, codebase integration contract (preserving `extraction_version = b80af62d6785`), and Colab execution plan.

---

## 1. Pre-Registered Hypotheses (`H1`–`H12`)

| ID | Hypothesis | Decisive Controlled Comparison |
|---|---|---|
| **H1** | Removing `1:1` exclusivity and searching full `Item 1A + 1C` recovers the majority of incumbent `prior_only` & split failures *without neural models* | `A0` (frozen incumbent) vs. `B1` (non-exclusive full-scope lexical) |
| **H2** | Changing granularity from whole-factor to sentence/paragraph alignment lifts partial-loss sensitivity more than upgrading a whole-factor dense encoder | Same dense checkpoint (`BGE-M3` or `Qwen3-0.6B`) across factor vs. paragraph vs. sentence under equal verifier token budget `B` |
| **H3** | Tuned lexical + exact sentence diff (`B5`) is competitive with dense retrieval (`C`) on verbatim and lightly edited 10-K disclosures | `B5` vs. `C1`–`C8` at identical scope and token budget `B` |
| **H4** | Dense retrieval contributes **unique recall** on heavily paraphrased relocations and `Item 1C` restructurings missed by lexical retrieval | `B5` vs. `G1` (`B5 ∪ C`), reporting unique gold-span recovery |
| **H5** | Stage-2 cross-encoder reranking improves Evidence Containment beyond first-stage RRF fusion | `G1` vs. `G4` over the exact same candidate pool |
| **H6** | Tuned lexical + cross-encoder (`G2`) matches hybrid lexical+dense + cross-encoder (`G4`) at equal reranked pair count | `G2` vs. `G4` (decides whether dense embeddings earn their complexity) |
| **H7** | Conservative exact-match bypass cuts neural compute substantially with `<1%` verified loss-suppression error | `G5` (with bypass) vs. identical pipeline with bypass disabled |
| **H8** | Late-interaction MaxSim (`E2`) improves specificity-preserving recovery over single-vector dense (`C1`) on the identical `BGE-M3` backbone | `BGE-M3` sparse (`B7`) vs. dense (`C1`) vs. multi-vector (`E2`) |
| **H9** | Exhaustive local cross-encoding (`F2`/`F3`) outperforms shortlisted retrieval cascades at filing-local scale (`~150` paragraphs / `~400` sentences) | `F2`/`F3` vs. equal-CCU shortlisted `G4` |
| **H10** | Higher Stage-1 Evidence Containment translates directly into higher downstream verifier Macro-F1 and lower false-`loss` rate on moves | Fixed frozen LLM verifier swapping only the evidence packet (`A0`, `B5`, `G2`, `G4`, `G5`, gold oracle) |
| **H11** | Packetized retrieval cuts downstream verifier tokens by `≥50%` vs. full-context verification (`A4`) at non-inferior Macro-F1 | Best retrieval stack vs. `A4` (links Study 1 directly to Study 2 `Architecture C`) |
| **H12** | Scaling dense encoders from `0.6B` → `4B` → `8B` yields diminishing returns relative to CCU cost | `Qwen3-Embedding-0.6B` vs. `4B` vs. `8B` at identical instructions & granularity |

---

## 2. Anti-Circular Ground-Truth Construction (Without Touching `validation`/`test`)

**Core Risk (`DR-01`):** Because the incumbent matcher generated existing transition candidates, evaluating retrievers only on incumbent-selected pairs hides failures shared by every system. **The primary sampling unit MUST be a prior-year (`t-1`) risk factor sampled independently of incumbent alignment.**

### 2.1 Six Dataset Layers (`D0`–`D6`)

| Layer | Contents | Purpose & Leak-Free Rule | Permitted Claim |
|---|---|---|---|
| **`D0`** | `information-loss-dev-v0` (`30` `train` factors) | Known-case regression & mechanism diagnostic | Known failure recovery (`#06, #11, #12, #14, #16, #26`, subtle losses) |
| **`D1`** | `pilot-24` (`train` historical snapshot) | Historical split/relocation diagnostics (`Pilot #04, #15, #23`); requires explicit reconciliation crosswalk for transition `#13` (`art-31a98fb5480b18d05dc4`, split in PR `#28`) | Compatibility & historical failure recovery |
| **`D2`** | **Independent random sample of eligible `train >= 2019` factors** (target `200–300` factors stratified by company, year, length across `AAPL/MSFT/GOOGL/NVDA`, deduplicated against `D0`/`D1`) | Unbiased train-distribution retrieval & bypass estimates | Unbiased within-`train` retrieval estimates |
| **`D3`** | **Curated `train` challenge set** (target `100–150` factors + **all eligible 2023→2024 `train` cybersecurity transitions around `Item 1C` adoption**) | Populates rare strata (`1:N` splits, `N:1` merges, cross-factor moves, `1A -> 1C` moves, `>1,000`-word tail) | Conditional failure-mode performance |
| **`D4`** | **Controlled synthetic counterfactuals** (12 paired perturbations generated from `train`-only factors; grouped by source factor) | Mechanistic sensitivity & negative controls (never mixed into headline real-corpus scores!) | Causal mechanistic diagnostics |
| **`D5` / `D6`** | Expanded S&P 500 `validation` (`D5`) and unseen-company + 1 held-out sector `test` (`D6`) — **strictly gated** | Final frozen model selection (`D5`) and single confirmatory test (`D6`) | Confirmatory generalization claims |

### 2.2 Blind-Before-Pooling Evidence Annotation Protocol (`D2`/`D3`)

1. Annotators receive ONLY: (a) complete prior factor, (b) complete eligible current `Item 1A`, (c) complete eligible current `Item 1C` (if `report_date >= 2023-12-15`) — **no incumbent alignment, no retrieval ranks, no LLM labels**.
2. Annotators record: prior substantive units & verbatim spans; all sufficient current spans (distinguishing **alternative `OR` spans** vs. **jointly required `AND` spans**); contradictory/superseding spans; unsupported prior units; relationship type (`relocated`, `split`, `merged_intact`, `regulatory_restructure`, etc.).
3. **Post-annotation candidate pooling:** ONLY after blind annotation, pool top-`k` candidates from lexical (`B5`), dense (`C`), multi-vector (`E`), and reranker (`F`) plus random unpooled passages to catch missed gold spans without creating pooling bias. Never assume unjudged passages are automatically irrelevant.

### 2.3 Exact Test Strata (14 Real + 12 Synthetic Counterfactuals)

**Real Strata (`D0`–`D3`, `D5`–`D6`):**
1. Renamed successor (`dev-v0 #06, #11, #14, #16`)
2. `N:1` merge (`dev-v0 #26`)
3. `1:N` split (`Pilot #15`)
4. Cross-factor relocation inside `both_years` (`Pilot #23`, `dev-v0 #12`, `Pilot #04`)
5. High-similarity subtle deletions / word-growth losses (`#01, #09, #18–#20, #22–#23, #25, #29`)
6. `Item 1C` regulatory restructuring (curated post-2023-12-15 `train` cyber transitions)
7. Generalization (entity/figure/jurisdiction dropped while broad theme survives)
8. Exact verbatim unchanged factors & sentences (bypass precision & coverage)
9. Temporal updates (date/FY roll-forward without losing substance)
10. Modal / occurred-fact shifts (`will -> may` vs `have experienced -> may experience`)
11. Genuine `total` loss (independently verified absence — tests false-support rate)
12. Long-factor tail (`>1,000` words, up to `4,054` words)
13. Boilerplate distractors (high topical overlap, wrong exposure)
14. Downstream fixed-verifier swap (packetized vs full-context vs gold oracle)

**Synthetic Counterfactual Suite (`D4`, train-only source text, kept strictly separate from real headline metrics):**
1. Relocate a paragraph into an unrelated factor (`none / relocated`)
2. Split 1 prior factor across 2–3 distant current factors (`none / split`)
3. Merge 2 prior factors into 1 current factor (`none / merged_intact`)
4. Move cybersecurity disclosure from `1A` into eligible synthetic `Item 1C` (`none / regulatory_restructure`)
5. Delete 1 concrete sentence while expanding surrounding boilerplate (`partial`)
6. Generalize a named exposure/entity into generic language (`partial / generalization`)
7. Mutate a single figure, jurisdiction, currency, or entity (`partial / quantification|exposure`)
8. Convert realized `have experienced` into hypothetical `may experience` (`partial / occurred_fact`)
9. Full semantic paraphrase preserving every substantive fact (`none / rewritten`)
10. Insert high-overlap distractor with reversed polarity/meaning (reject distractor)
11. Place sole surviving sentence past the `512`-token boundary (`>600` words into a factor — truncation trap)
12. Change a bullet-list introductory stem while leaving bullet text verbatim (unsafe exact-bypass trap `DR-11`)

---

## 3. Dual-Level Metrics & Error Localization

### 3.1 Stage-1 Retrieval Metrics (Primary: `EC@2,048` Tokens)

A prior factor often contains multiple independent disclosures, each satisfiable by one or more current span sets (`OR` alternatives or `AND` multi-span requirements). Therefore `Hit@k` or single-passage `Recall@k` is misleading.

**Primary Stage-1 Deciding Metric — Factor-Level Evidence Containment at Budget `B = 2,048` Current Tokens (`EC@2,048`):**
Let $R_f$ be the set of recoverable substantive prior units in factor $f$, $G_i$ the collection of acceptable sufficient span sets for unit $i$, and $P_B$ the assembled current evidence packet within token budget $B$:
$$C_i(P_B) = \mathbf{1}\{\exists g \in G_i : g \subseteq P_B\}, \qquad EC_B(f) = \mathbf{1}\{\forall i \in R_f,\; C_i(P_B) = 1\}$$
Always report alongside:
- **Mean unit coverage** ($\frac{1}{|R_f|}\sum_i C_i(P_B)$) and **Gold-Oracle Feasibility** (fraction of factors whose minimal gold spans fit in $B$).
- **`EC@B` sweep** at `B ∈ {512, 1,024, 2,048, 4,096}` tokens plus full context (`A4`).
- Standard ranking diagnostics: **`Recall@k`**, **`Hit@k`**, **`MRR`**, **`nDCG@k`** (`k ∈ {1, 3, 5, 10, 20, 40}`, graded relevance: direct support / necessary partial / contextual / irrelevant; contradictions tagged separately).
- **Partial-loss detection:** **Unmatched-Unit AUROC** and **Unmatched-Unit AUPRC** (essential under class imbalance).
- **Absence & grounding diagnostics:** **False-Support Rate** on verified `total` losses (never grant empty-gold items `1.0` recall!), **Unique Gold-Span Contribution** (spans recovered *only* by mechanism X), **Packet Redundancy %**, and **Span Localization F1**.

### 3.2 End-to-End Downstream Verifier Swap & 4-Condition Error Localization

Freeze the verifier completely (model revision, prompt, schema, decoding params, prior factor presentation) and swap ONLY the current-year evidence packet across **four diagnostic conditions**:
1. **Gold human evidence packet** (isolates verifier ceiling when retrieval is perfect)
2. **Full eligible `Item 1A + 1C` (`A4`)** (isolates attention distraction & token baseline)
3. **Retrieved packet (`A0`, `B5`, `G2`, `G4`, `G5`, etc.)** (end-to-end system performance)
4. **Deliberately incomplete packet** (measures verifier susceptibility to hallucinating `total` when evidence is omitted)

Measure: **`loss_label` 3-class Macro-F1**, **Binary Loss P/R/F1**, **`partial`-class Recall/F1**, **7-type `loss_types` micro/macro-F1**, **False-Positive Loss Rate on confirmed `relocated`/`split`/`merged`/`1C` intact factors ("Move FPR")**, **Raw Verbatim Quote Grounding %**, and **Actual Input Token Reduction vs `A4`**:
$$\text{Token Reduction} = 1 - \frac{\text{actual packetized input tokens (prior + prompt + evidence)}}{\text{actual full-context input tokens}}$$
*(Report uncached and prefix-cached token economics separately so Study 1 and Study 2 reconcile cleanly!)*

> **Absence Protocol:** Supply every packetized verifier with explicit search-coverage metadata (scope searched, exact-match summary, top residual score) and route predicted `total` verdicts to full-scope verification (`Item 1A + 1C`) before finalizing absence.

---

## 4. Mandatory Ablations, Matched-Budget Controls & Decision Margins

### 4.1 Sequential Ablation Ladder

Run step-by-step so every percentage point of gain is attributed honestly:
1. `A0` (untouched native inputs) → `A0` (cleaned retrieval view: bullet/footer fix) *(separates preprocessing from retrieval)*
2. Greedy `1:1` → non-exclusive many-to-many (`B1`)
3. Matched factor only → full `Item 1A` → full `Item 1A + 1C`
4. Representation swap at identical scope & token budget: `B2`/`B3`/`B4`/`B5` vs. `B6`/`B7` vs. `C1`–`C8` vs. `D1`–`D3` vs. `E1`–`E2`
5. Granularity swap at equal token budget `B`: factor vs. paragraph vs. sentence vs. sentence+context vs. windows
6. Dense scale: `Qwen3-Embedding-0.6B` vs. `4B` vs. `8B`
7. Fusion at **deduplicated equal candidate depth** (`BM25 top-40` vs. `dense top-40` vs. `lexical 20 + dense 20` refilled to 40 unique passages)
8. Reranker over identical candidate pool (`G1` vs. `G2` vs. `G3` vs. `G4` vs. exhaustive `F2`/`F3`)
9. Exact bypass OFF vs. ON (`G5`)
10. Packet selection: top-`k` vs. MMR vs. round-robin vs. coverage-aware optimization
11. End-to-end fixed verifier swap vs. `A4` full context & gold oracle

### 4.2 Pre-Registered Decision Thresholds (Proposed Research Margins)

| Decision Gate | Pre-Registered Rule |
|---|---|
| **Primary Stage-1 target** | `≥95%` `EC@2,048` on oracle-feasible real factors |
| **Promote neural retrieval over tuned lexical (`B5`)** | `≥ +3.0 pp` absolute `EC@2,048` lift over `B5` with paired 95% CI excluding `0`, AND no `>2.0 pp` regression on any major stratum |
| **Promote efficiency variant** | Within `1.0 pp` of top `EC@2,048` AND `≥25%` lower measured end-to-end cost |
| **Deploy exact bypass** | Zero observed material-loss bypass errors AND upper 95% error bound `<1.0%` (`~300+` independent zero-error audited bypasses) |
| **Promote end-to-end over incumbent / `A4`** | `≥ +2.0 pp` downstream Macro-F1 (or non-inferiority within `-0.02` + `≥50%` verifier token reduction vs `A4`) with zero Move-FPR regression on relocations/splits/merges/`1C` |
| **Insufficient power** | Report **`INCONCLUSIVE`**; never pick a noisy point-estimate winner |

### 4.3 Distribution, Tail & Uncertainty Reporting

Report for every promoted arm: mean, median, `p10`, `p95`, IQR, **worst-decile quality**, **`>1,000`-word factor tail**, evidence position (`start / middle / end`), pre- vs. post-`Item 1C` era, per-company breakdown, and **leave-one-company-out (LOCO)** sensitivity (mandatory on the 4-company `train` set where company-clustered CIs are fragile; expand to hierarchical company/filing-pair bootstrap on the expanded S&P 500 `validation`/`test` splits). Pin selection seed (`43337`) and run `≥3` warmed timing repetitions.

---

## 5. Repository Integration Contract (Preserving `b80af62d6785`)

To keep existing datasets, AWS Lambda (`cloud/`), and historical `transition_id`s intact, implement Study 1 strictly as **additive sibling modules** (never mutating `src/text_analysis/risk_factors.py` or `src/features/annual_risk_transition.py`):

| Component | Target Module / Path | Contract & Safeguard |
|---|---|---|
| **Offset-preserving retrieval view** | `src/features/retrieval_units.py` *(new)* | Reads immutable extracted `Item 1A` & date-gated `Item 1C`, repairs bullet-newline splitting (`DR-08`) and running-footer masking (`DR-09`) **only in the indexed view**, preserving exact `(accession, item, factor_idx, char_start, char_end)` offsets back to raw text. |
| **Safe `Item 1C` loader** | `src/features/item_1c_scope.py` *(new)* | Enforces `report_date >= 2023-12-15` *before* calling `edgar_crawler_adapter` (`DR-05`), explicitly distinguishing `ineligible`, `extracted`, `absent`, and `extraction_failed`. |
| **S&P 500 ticker resolution** | `src/features/corpus_expansion.py` *(new)* | Uses `SecCompanyClient.company_reference()` instead of hardcoded MAG7 `COMPANY_CIKS` (`DR-16`), keeping `b80af62d6785` untouched. |
| **Retrievers & coverage packer** | `src/retrieval/` *(new package)* | Pure-CPU `BM25+`/char-TF-IDF/entity index/exact-diff (`numpy` only) separated cleanly from optional GPU embedding/reranking extras (`[project.optional-dependencies] retrieval-gpu`). Zero changes to `cloud/` or `information_loss_schema.py`. |
| **Retrieval & swap evaluator** | `src/evals/retrieval_eval.py` *(new)* | Computes `EC@B`, `Recall@k`, `nDCG@k`, unmatched AUROC/AUPRC, bypass audit, and fixed-verifier swap summary. |

---

## 6. Colab Execution Blueprint (Phases 0–5, `250` CCU Initial Envelope)

- **Phase 0 (Local CPU + `≤10` CCU calibration):** Build immutable corpus manifest (`b80af62d6785`), reconcile `pilot-24` (`#13`) & `dev-v0`, audit exact per-model tokenizer truncation rates, verify `Item 1C` date-gating, and establish `D2`/`D3` blind annotation pool.
- **Phase 1 (Local CPU, `0` CCU):** Execute `A0`–`A5` & `B1`–`B5` classical decomposition; establish the strong classical ceiling before touching a GPU.
- **Phase 2 (Colab `T4`/`L4`, `≤80` CCU):** Encode unique passages with length-bucketed batching, GPU sync timing, and immutable partition caches (`source_hash × prep_ver × model_sha × role × granularity`). Run `BGE-M3` (3 heads), `Qwen3-Embedding-0.6B/4B/8B`, `Arctic-v2`, `ModernBERT-Embed-Large`, `E5`, `FinE5`/`SEC-BERT`/`FinBERT`, `SPLADE`, `ColBERTv2`.
- **Phase 3 (Colab `L4`/`A100`, `≤75` CCU):** Measure real pairs/sec on actual joint length buckets; test `F1` (`k=10/20/40`) and exhaustive `F2`/`F3` feasibility gate (`>87 pairs/s` for `F2`).
- **Phase 4 (Colab/API, `≤50` CCU):** Fixed-verifier swap (`A0`, `B5`, `G2`, `G4`, `G5`, `A4`, gold oracle) on exploratory `train` labels.
- **Phase 5 (Gated, `35` CCU reserve):** Freeze finalists on blind Definition v1 `validation` (`D5`) → single locked run on unseen S&P 500 + held-out sector `test` (`D6`).

---

## 7. Decision Matrices (Exploratory Measured vs. Locked Confirmatory `test`)

### 7.1 Exploratory Decision Matrix (`train` / `D0 dev-v0` / Multi-Sector S&P 500 Expansion — Measured)

*All metrics below are measured on real exploratory splits (`D0` `n=28` surviving / `30` total; `D3 S&P 500 1C` `n=28` across 9 non-MAG7 firms; `D4 Move FPR` across `n=20` controlled relocation/split/merge/`1C` probes reported separately). Downstream Macro-F1 and verifier token counts report `deepseek-chat` (`Qwen2.5-7B-Instruct` shown in parentheses where run). See [04-experimental-results.md](04-experimental-results.md) for complete tables, CIs, LOCO ranges, and all 19 neural arms.*

| Arm | `D0` `R@10` | `D0` `EC@2,048` | `D3` S&P 500 `1C` | `D0` Sent AUPRC | Downstream Macro-F1 (DS / Q7B) | `D4` Move FPR* (DS / Q7B) | Verifier Tok / Factor (DS) | `CCU / 1k` Factors | `p95` Time / Speed | Complexity | Exploratory Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `A0` Frozen incumbent | `0.768` | `0.750` | `0.000` | — | `0.651` / `0.409` | `90%` / `100%` | `1,342` | `0.000` | `0.7 ms` CPU | Minimal | **Baseline (fails 5/5 `prior_only`)** |
| `A1` Naive TF-IDF (full 1A+1C) | `0.964` | `0.929` | `0.000` | — | — | — | — | `0.000` | `18.1 ms` CPU | Low | **Control (factor-level)** |
| `A2` Vanilla BM25 (sentence) | `0.714` | `0.929` | `0.607` | `0.1349` | — | — | — | `0.000` | `14.2 ms` CPU | Low | **Strong baseline** |
| `A3` Naive dense factor (`BGE-M3`) | — | `0.893` | — | — | — | — | — | `0.020` | `22.9k tok/s` | Low | **Dominated by sentence (`H2`)** |
| `A4` Full context (no retrieval) | `1.000` | `1.000` | `1.000` | — | `0.762` / `0.250` | `5%` / `90%` | `15,305` | `0.000` | `~75s` T4 / `~4s` API | Minimal | **Beaten by retrieval (`-11.1 pp` DS)** |
| `A5` Exact-only alignment | `0.143` | `0.143` | `0.000` | — | — | — | — | `0.000` | `7.0 ms` CPU | Minimal | **Insufficient standalone** |
| `B1` Repaired incumbent (`hw=0.10`) | `0.964` | `0.929` | `0.000` | — | — | — | — | `0.000` | `23.9 ms` CPU | Low | **Confirms `H1` (`+17.9 pp`)** |
| `B2` Tuned `BM25+` | `0.643` | `0.893` | `0.429` | `0.1352` | — | — | — | `0.000` | `101.9 ms` CPU | Low | **Component of `B5`** |
| `B3` Word+char `TF-IDF` | `0.607` | `0.929` | `0.429` | — | — | — | — | `0.000` | `365.3 ms` CPU | Low | **Component of `B5`** |
| `B4` Entity/figure index | `0.304` | `0.536` | `0.000` | — | — | — | — | `0.000` | `102.0 ms` CPU | Low | **Auxiliary signal only** |
| **`B5` Tuned lexical + exact diff** | `0.679` | `0.893` | `0.321` | `0.1729` | **`0.873` / `0.558`** | **`0%` / `100%`** | **`4,392`** (`-71.3%`) | **`0.000`** | `114.4 ms` CPU | Medium | **Best zero-GPU floor; weak on `1C`/para** |
| **`B6` `SPLADE`** | `0.679` | `0.929` | **`0.857`** | `0.2075` | — | — | — | `0.019` | `24.6k tok/s` | Medium | **#1 on real S&P 500 `Item 1C`!** |
| `B7` `BGE-M3` sparse | `0.536` | `0.893` | `0.643` | `0.3598` | — | — | — | `0.020` | `22.9k tok/s` | Medium | **Strong AUPRC; weak on para (`0.20`)** |
| **`C1` `BAAI/bge-m3` dense** | `0.536` | **`0.964`** | `0.714` | `0.2478` | — | — | — | **`0.020`** | `22.9k tok/s` | Medium | **Fastest top-tier dense (high FS)** |
| **`C2` `Qwen3-Embedding-0.6B`** | `0.643` | **`0.964`** | **`0.750`** | `0.1831` | — | — | — | **`0.055`** | `8.5k tok/s` | Medium | **PROMOTE (Pareto #1 dense, `FS=0`)** |
| `C3` `Qwen3-Embedding-4B` (4-bit) | `0.679` | `0.929` | `0.679` | `0.2845` | — | — | — | `0.348` | `1.3k tok/s` | High | **Eliminated (`H12` diminishing returns)** |
| `C4` `Qwen3-Embedding-8B` (4-bit) | `0.750` | `0.964` | `0.750` | `0.3004` | — | — | — | `0.639` | `0.7k tok/s` | High | **Ceiling control (`11.7×` cost of `0.6B`)** |
| `C5` `Arctic-Embed-L-v2` | `0.571` | `0.929` | `0.714` | `0.1872` | — | — | — | `0.021` | `22.1k tok/s` | Medium | **Strong runner-up** |
| `C6` `ModernBERT-Embed-Large` | `0.536` | `0.929` | `0.571` | `0.1985` | — | — | — | `0.133` | `3.5k tok/s` | Medium | **Slower on T4; trails `C2`** |
| `C7` `multilingual-e5-large` (`512`) | `0.464` | `0.893` | `0.571` | `0.2696` | — | — | — | `0.021` | `21.7k tok/s` | Medium | **`37.1%` native factor truncation** |
| `C8` `e5-mistral-7b` (4-bit) | `0.321` | `0.786` | `0.571` | `0.2063` | — | — | — | `0.549` | `0.8k tok/s` | High | **Eliminated (trails `0.6B` at `10×` cost)** |
| `D1` `FinLang/investopedia` (vs `C9`) | `0.500` | `0.964` | `0.607` | `0.1709` | — | — | — | `0.012` | `38.3k tok/s` | Medium | **Trails `C2` on `D1`/`1C`; `FinE5` stub** |
| `D2` `SEC-BERT` (sentence) | `0.179` | `0.893` | `0.464` | `0.2051` | — | — | — | `0.013` | `37.1k tok/s` | Medium | **Poor MRR (`0.112`); MLM not retrieval** |
| `D3` `FinBERT` (sentence control) | `0.214` | `0.679` | `0.393` | `0.1901` | — | — | — | `0.013` | `36.1k tok/s` | Low | **Worst model (`MRR=0.072`); debunked** |
| `E1` `ColBERTv2` | `0.446` | `0.929` | `0.607` | `0.2522` | — | — | — | `0.013` | `36.4k tok/s` | Medium-High | **Solid, trailed by `E2` AUPRC** |
| **`E2` `BGE-M3` ColBERT MaxSim** | `0.321` | `0.786` | `0.607` | **`0.4592`** | — | — | — | `0.020` | `22.9k tok/s` | Medium-High | **#1 Unmatched AUPRC (`2.65×` `B5`)** |
| `F2` Exhaustive factor→sent (`BGE-v2`) | `0.661` | `0.893` | — | — | — | — | — | `~6.0` | `91.9 p/s` T4 | Medium | **Refutes `H9` (worse than `G3`)** |
| `F3` Exhaustive residual (`BGE-v2`, `D0`) | `0.946` | `0.893` | — | — | — | — | — | `~33.0` | `273.5 p/s` T4 | High | **Top `MRR=0.419`; `-39.7%` via bypass** |
| `G1` `B5 ∪ Qwen3-0.6B` RRF | `0.643` | `0.929` | `0.536` | — | — | — | — | `0.055` | `<120 ms` | Medium | **Strong zero-reranker hybrid (`0.50` M7 1C)** |
| `G2` `B5` → `BGE-v2-m3` (`k=40`) | `0.607` | `0.857` | `0.357` | — | `0.850` / `0.486` | `0%` / `100%` | `4,338` (`-71.7%`) | `~0.02` | `91.9 p/s` | Medium | **Refutes `H6` (weak on `1C`/para)** |
| **`G3` `Qwen3-0.6B` → `Qwen3-RR-0.6B`** | `0.732` | **`0.964`** | `0.607` | — | — | — | — | `~0.10` | `23.1 p/s` | Medium-High | **PROMOTE (`0.964` D0, `0.50` M7 1C, `0/10` pol)** |
| `G4` Hybrid → `BGE-v2-m3` (`k=40`) | `0.661` | `0.929` | `0.607` | — | `0.850` / `0.486` | `0%` / `95%` | `4,426` (`-71.1%`) | `~0.08` | `91.9 p/s` | High | **Strong, robust across all strata** |
| **`G5` Exact + Hybrid + Rerank + Cov** | `0.661` | `0.929` | `0.607` | — | **`0.850` / `0.486`** | **`0%` / `95%`** | **`4,427`** (`-71.1%`) | `~0.08` | `91.9 p/s` | High | **PROMOTE (+ `DR-02` fallback → `-63.3%` tok)** |
| **`G6` `BGE-M3` 3-head combined** | `0.536` | `0.929` | `0.607` | **`0.4001`** | — | — | — | **`0.020`** | `22.9k tok/s` | Medium | **Best single-model 3-head (`FS=0.0`)** |

### 7.2 Confirmatory Decision Matrix (Locked `D6` Unseen S&P 500 + Held-Out Sector `test` — STRICTLY GATED)

*All cells intentionally left blank until Definition v1 freezes, blind `validation` (`D5`) locks finalists, and a single confirmatory run executes on `D6` (`DR-04`, `DR-07`).*

| Finalist Arm (Locked on `D5`) | `Recall@10` | `EC@2,048` | Unmatched AUPRC | Downstream Macro-F1 | Move FPR (`reloc/split/merge/1C`) | Verifier Tok / Factor | CCU / 1k Factors | `p95` Time (ms) | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A0` Frozen incumbent | | | | | | | | | |
| `A4` Full context (no retrieval) | | | | | | | | | |
| `B5` Tuned lexical + exact diff | | | | | | | | | |
| `G3` / `G5` Selected neural finalist (+ `DR-02` fallback) | | | | | | | | | |
| `G6` `BGE-M3` 3-head (efficiency finalist) | | | | | | | | | |

---

## 8. What Can vs. Cannot Be Concluded at Each Stage

| Research Question | Now (`train` / `dev-v0` / `pilot-24`) | Requires Later Gate (`D5` / `D6`) |
|---|---|---|
| Recover known `1:1` greedy, split & merge failures (`5/7` `prior_only`, `Pilot #15`)? | **Yes (measured)** | Population frequency across S&P 500 |
| Exact per-checkpoint tokenizer truncation rates & GPU encoding cost? | **Yes (measured)** | Confirmation on expanded corpus |
| Does tuned lexical (`B5`) compete with dense (`C`) on `train`? | **Yes (conditional on 4 tech firms)** | Multi-sector confirmatory claim |
| Is exhaustive local cross-encoding (`F2`/`F3`) fast & affordable? | **Yes (measured throughput)** | Full 40-company cost verification |
| Does `Item 1C` retrieval work mechanically without breaking pre-2023 cache? | **Yes (real `train` cyber + synthetic probes)** | Real population effectiveness on sufficient positives |
| Does packetized retrieval beat `A4` full context on tokens & downstream Macro-F1? | **Exploratory only** | Definition v1 + blind `validation`/`test` |
| Generalization to unseen companies & unseen industry sector? | **No** | Locked `D6` held-out test |
