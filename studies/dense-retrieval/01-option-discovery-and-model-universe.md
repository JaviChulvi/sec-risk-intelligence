# 01 — Option Discovery, Filing-Local Topology & 2026 Retrieval Model Universe

This document widens the retrieval design space across three altitudes, audits physical/contractual/habitual constraints, proves why filing-local search topology changes standard RAG engineering assumptions, inventories the complete 2026 model universe across seven mechanism classes (`A`–`G`), and records explicit prior expectations and an elimination ledger.

---

## 1. Three-Altitude Problem Framing

| Altitude | Question Being Answered | Candidate Mechanisms |
|---|---|---|
| **Mechanism** | Which text representation and scoring function best ranks candidate current passages? | `BM25+`, char+word `TF-IDF`, entity/figure postings, dense bi-encoders, `SPLADE`, `ColBERTv2` / `BGE-M3` MaxSim, cross-encoder rerankers |
| **Capability** | How do we establish where *every* concrete disclosure from a prior factor survives across year-`t` `Item 1A + 1C`? | Non-exclusive many-to-many alignment, exhaustive filing-pair similarity matrices, sentence/paragraph/window/proposition alignment, coverage-aware evidence packing |
| **Outcome** | How do we produce accurate documentary information-loss verdicts with the least compute and error? | **Conservative exact-preservation bypass**, residual-only retrieval, exhaustive cross-encoding without Stage 1, **no retrieval at all** (full-context prefix-cached verifier from Study 2) |

Framing at the **Outcome** altitude immediately exposes five non-obvious architectures that a standard "benchmark dense embeddings" study would ignore:
1. **No retrieval (`A4`):** pass full eligible `Item 1A + 1C` directly to the verifier (especially cheap when paired with Study 2's document-first KV prefix caching).
2. **No neural inference (`A5`/`B5`):** conservative verbatim alignment + tuned lexical/entity search over residuals.
3. **No factor-level matching:** align every prior sentence directly against the full current `Item 1A + 1C` sentence matrix.
4. **No Stage-1 retriever (`F2`/`F3`):** exhaustively score eligible passages with a cross-encoder over the ~125–150 paragraphs or ~360–425 sentences of a single filing.
5. **Single filing-pair matrix:** compute the entire `prior_units × current_units` similarity tensor **once per filing pair**, then slice evidence packets for all ~31 prior factors without redundant encoding.

---

## 2. Constraint Audit & Exact Topology Proof

### 2.1 Physical & Workload Constraints

| Constraint | Measured Scale (`origin/main`) | Engineering Consequence |
|---|---|---|
| **Long-factor tail** | p50 `318`w, p95 `971`w, max **`4,054`w** (~5,400 tokens); `40.0%` >384w | Must instrument exact tokenizer lengths and truncation per checkpoint; factor-only 512-tok encoders fail silently |
| **Filing-local candidate cardinality** | Only **`~30–50` factors**, **`~125–150` paragraphs**, or **`~360–425` sentences** in target year-`t` `Item 1A + 1C` | **Exact `numpy` matrix multiplication is trivial (`<0.5 ms`/filing):** `425 × 1,024` FP16 vectors = **`0.83 MiB`**; a full `425 × 425` FP32 similarity matrix = **`0.69 MiB`**; the entire 40-company `121k`-sentence corpus = **`236 MiB`** FP16! |
| **Prior-sentence fan-out** | Mean `13.8`, p95 `31`, max `111` sentences per prior factor | Factor-to-sentence cross-encoding (`~2.3M–3.1M` pairs over 40 companies) is feasible; unrestricted sentence-to-sentence cross-encoding (`~31.5M–43.3M` pairs) is NOT without residual filtering or a throughput gate |
| **Non-exclusive dispersion** | Disclosures split 1:N (`Pilot #15`), merge N:1 (`dev-v0 #26`), or relocate (`Pilot #23`, `dev-v0 #12`) | Retrieval must support independent many-to-many destinations |
| **True absence (`total` loss)** | Nearest-neighbor search *always* returns a top-1 match even when disclosure vanished | Retrieval scores alone cannot prove absence without calibration/verification |

### 2.2 Contractual & Codebase Constraints

- **Scope (`#32` A–D):** Search ONLY the same company's year-`t` `Item 1A` plus `Item 1C` when `report_date >= 2023-12-15`. Never cross-company or outside `1A+1C`.
- **Hash & ID immutability (`DR-03`):** `EXTRACTION_SOURCES` in `src/features/annual_risk_transition_corpus.py` hashes `risk_factors.py` and `annual_risk_transition.py` into `extraction_version` (`b80af62d6785`). Study 1 MUST NOT modify those files in ways that mutate `b80af62d6785` or invalidate existing `transition_id`s; build a **sibling retrieval layer** referencing immutable `(accession, item, factor_idx, char_start, char_end)` spans.
- **Verbatim integrity:** Preprocessing fixes (footer masking, bullet splitting, normalization) operate on a separate **retrieval view**, keeping raw source text strictly untouched for verbatim `evidence_prior` / `evidence_current` citation.
- **AWS Lambda boundary:** `cloud/` and `src/features/information_loss_schema.py` MUST remain pure Python stdlib; all PyTorch/Transformers/embedding dependencies stay isolated in an optional dependency extra / Colab environment.
- **Anti-leakage:** `AAPL`, `MSFT`, `GOOGL`, `NVDA` locked in `train`; `AMZN`, `META`, `TSLA` off-limits for tuning; `dev-v0` & `pilot-24` excluded permanently from final `test`.

### 2.3 Habitual Constraints Worth Breaking (14 Unlocked Candidates)

| Habitual Assumption | Candidate Unlocked by Breaking It |
|---|---|
| 1. "We need FAISS, Qdrant, or Milvus" | Exact `numpy` FP16/FP32 matmul per filing (`0.83 MiB`, `<0.5 ms`, zero ANN recall loss) |
| 2. "Embed whole risk factors as single vectors" | Sentence, paragraph, sliding-window, and atomic-proposition alignment |
| 3. "Every prior factor maps to 1 successor (`1:1` greedy)" | Independent many-to-many alignment (`1:N` splits, `N:1` merges, relocations) |
| 4. "Headings deserve fixed 50% weight" | Body-dominant scoring (`heading_weight ∈ {0, 0.10, 0.25}`) with heading as optional context |
| 5. "Dense embeddings replace BM25" | Complementary lexical (`BM25+`/char TF-IDF/entity index) ∪ dense reciprocal rank fusion |
| 6. "A `Fin-` or `SEC-` model beats generalist retrieval encoders" | Test `FinE5`/`SEC-BERT`/`FinBERT` explicitly against retrieval-trained generalists (`BGE-M3`, `Qwen3-Embedding`, `Arctic-v2`) |
| 7. "Every factor requires GPU neural inference" | Conservative exact-match alignment bypass + residual-only neural retrieval |
| 8. "Cross-encoders are strictly Stage-2 rerankers" | Exhaustive local paragraph (`~150`) or factor-to-sentence (`~400`) cross-encoding (`F2`/`F3`) |
| 9. "Top-`k` passages is the right output interface" | **Coverage-aware evidence packing** maximizing distinct prior-disclosure coverage under fixed token budget `B` |
| 10. "High cosine similarity (`0.95+`) means no loss" | Directional unmatched-sentence preservation checks (`u_i`) + entity/number diffing |
| 11. "More retrieved context always helps the LLM" | Token-constrained evidence selection (`512/1024/2048/4096`) + distraction controls |
| 12. "Sentences are the smallest useful unit" | Clause-level / bullet-item / atomic-proposition alignment (fixing Punkt bullet merging) |
| 13. "Global corpus size dictates retrieval architecture" | Filing-local candidate matrices (~400 units per search) |
| 14. "One query vector per factor is enough" | Multi-query retrieval: score each unresolved prior sentence/clause independently |

---

## 3. Complete 2026 Model & Mechanism Universe (`A`–`G`)

### Class A — Frozen Incumbent & Naive / Boundary Controls

| ID | Candidate | Mechanism | Recorded Prior Expectation |
|---|---|---|---|
| **`A0`** | **Frozen Incumbent** | Exact current `src/features/annual_risk_transition.py` (`HEADING_WEIGHT=0.50`, `MATCH_THRESHOLD=0.60`, greedy `1:1`, `len(tok)>2`) | Reproduces all documented failures (5/7 `prior_only` misses, `Pilot #15` split failure, cross-factor blind spots). Kept permanently frozen as attribution baseline. |
| **`A1`** | Naive Lexical | Unigram TF-IDF cosine over whole factors | Shows how much (or how little) the incumbent's custom heuristics earn. |
| **`A2`** | Vanilla BM25 | Standard untuned BM25 over eligible `1A+1C` passages | Strong baseline for verbatim/lightly edited disclosures; misses heavy paraphrases. |
| **`A3`** | Naive Dense Factor | Single embedding per whole factor, cosine top-1 | Captures broad topical rename, fails on 1:N splits and subtle within-factor deletions (`0.98` cosine hides missing clauses). |
| **`A4`** | **Full-Context Verifier (No Retrieval)** | Pass complete eligible `Item 1A + 1C` directly to verifier (links directly to Study 2 `Architecture C` shared-prefix) | Zero retrieval omission; tests whether retrieval actually earns its keep on quality and token savings. |
| **`A5`** | Exact-Only Alignment | Conservative normalized verbatim matching with abstention on unresolved residuals | Very high precision on copied content; quantifies exact residual fraction needing search. |

### Class B — Tuned Lexical & Learned Sparse Retrieval *(Principal Classical Challenger)*

**Dense embeddings MUST beat `B5` at matched token/compute budgets to earn promotion.**

| ID | Candidate | Mechanism & Implementation Notes | Recorded Prior Expectation |
|---|---|---|---|
| **`B1`** | Repaired Incumbent | Drop greedy `1:1`, sweep `heading_weight ∈ {0, 0.10, 0.25, 0.50}`, retain 2-char domain tokens (`AI, EU, US, UK, IP, 5G, Q4`) & 1–2 digit numbers (`19, 14, 40, 7`) | Immediately recovers 4–5 of the 5 surviving `prior_only` factors in `dev-v0` at zero GPU cost. |
| **`B2`** | Tuned `BM25` / `BM25+` | Filing-local & train-corpus IDF passage ranking (`k1 ∈ {0.6, 1.2, 1.8}`, `b ∈ {0, 0.4, 0.75, 1.0}`, `δ ∈ {0.5, 1, 2}`); verify `BM25+` absent-term behavior in unit tests | Strong exact-detail retriever; struggles when vocabulary shifts cleanly (e.g., `"cyber incident"` → `"unauthorized intrusion"`). |
| **`B3`** | Word + Character `TF-IDF` | Word `1–2`-grams + character `3–5`/`4–6`-grams | Robust to inflection, hyphenation (`e-commerce`/`ecommerce`), and punctuation noise. |
| **`B4`** | Entity & Figure Inverted Index | Exact postings preserving named entities, jurisdictions, dates, percentages, currency amounts, negations, and tense markers (`have experienced` vs `may experience`) — keeping raw values (never collapsing `$14M` and `$40M`) | High sensitivity to `quantification`, `exposure`, and `occurred_fact` drops. |
| **`B5`** | **Exact Sentence Diff + `B2`/`B3`/`B4`** | Align verbatim sentences conservatively, then search only unresolved residuals across full `1A+1C` | **Strongest pure-CPU classical baseline.** Expected to be hard to beat on copied/lightly edited 10-Ks. |
| **`B6`** | **`SPLADE`** (`naver/splade-cocondenser-ensembledistil`) | Learned sparse term expansion (512-tok limit → run on sentences/paragraphs only) | Recovers synonym paraphrases while keeping exact lexical matching. |
| **`B7`** | **`BAAI/bge-m3` Sparse Head** | Learned lexical weights from the same 8k backbone as `C1` & `E2` | Cleanest controlled comparison isolating sparse vs. dense vs. multi-vector on one checkpoint. |

### Class C — Generalist Dense Bi-Encoders (2026)

| ID | Hugging Face Checkpoint | Context / Dim / Pooling | License | Target Colab GPU | Recorded Prior Expectation & Control Notes |
|---|---|---|---|---|---|
| **`C1`** | `BAAI/bge-m3` | `8,192` tok, `1,024`-d, multifunction (dense + sparse + multi-vector) | MIT | `T4` / `L4` | **Anchor multifunction control.** Runs dense, sparse (`B7`), and ColBERT (`E2`) from one model. |
| **`C2`** | `Qwen/Qwen3-Embedding-0.6B` | `8k–32k` tok, `1,024`-d, last-token pooling, instruction-aware, MRL | Apache 2.0 | `T4` / `L4` | **Primary efficiency dense challenger.** Fast encoding on `L4`, strong asymmetric query-passage framing. |
| **`C3`** | `Qwen/Qwen3-Embedding-4B` | `32k` tok, `2,560`-d, instruction-aware, MRL | Apache 2.0 | `L4` / `A100` | Mid-scale semantic recall check vs `C2` (`0.6B`). |
| **`C4`** | `Qwen/Qwen3-Embedding-8B` | `32k` tok, `4,096`-d, instruction-aware, MRL | Apache 2.0 | `A100` (16 GB FP16 weights alone → does NOT fit T4) | High-capacity ceiling; expected diminishing returns vs `0.6B`/`4B` at this domain. |
| **`C5`** | `Snowflake/snowflake-arctic-embed-l-v2.0` | `8,192` tok, `1,024`-d | Apache 2.0 | `T4` / `L4` | Strong independent long-context encoder family; competitive paragraph-level accuracy. |
| **`C6`** | `lightonai/modernbert-embed-large` | `8,192` tok, retrieval-tuned ModernBERT-large, MRL | Apache 2.0 | `T4` / `L4` | High-throughput encoder-only architecture; distinctly better than raw non-retrieval ModernBERT base. |
| **`C7`** | `intfloat/multilingual-e5-large-instruct` | **`512` tok** *(short-passage control — NOT long-context!)*, `1,024`-d | MIT | `T4` / `L4` | Strong sentence/bounded-paragraph baseline; explicitly tests whether 512-tok encoders suffice once chunked to sentences. |
| **`C8`** | `intfloat/e5-mistral-7b-instruct` | `4,096` tok practical cap, `4,096`-d | MIT | `A100` | Historical 7B decoder-embedding reference + exact base control for `FinE5` (`D1`). |

> **Long-Context Reality Check:** `32k` context solves *input truncation*, **NOT** *information dilution*. A `4,054`-word factor compressed into a single vector still hides a deleted 20-word disclosure inside a `0.98` cosine similarity.

### Class D — Finance & SEC-Domain Encoders *(Domain-Branding vs. Retrieval-Training Test)*

| ID | Hugging Face Checkpoint | Context / Objective | Experimental Role & Expected Behavior |
|---|---|---|---|
| **`D1`** | `FinanceMTEB/FinE5` | `4,096` tok, E5-Mistral-7B finance retrieval tune | **Legitimate finance retrieval challenger.** Compare directly against `C8` (`e5-mistral-7b-instruct`) to isolate financial fine-tuning lift. |
| **`D2`** | `nlpaueb/sec-bert-base` | **`512` tok**, SEC-filing MLM pretraining (NOT contrastive retrieval-trained) | **Domain-vocabulary control.** Compare naive factor encoding (first 512 tok — truncating ~40% of factors!) vs. sentence-level mean-pooled embeddings. |
| **`D3`** | `ProsusAI/finbert` | **`512` tok**, financial sentiment classifier | **Negative control for "Fin-" branding.** Sentiment training objective is misaligned with documentary retrieval; included explicitly to test (and likely debunk) the naive assumption that FinBERT is optimal for 10-K passage matching. |

### Class E — Late-Interaction Multi-Vector Retrieval

| ID | Checkpoint | Mechanism | Expected Strength & Failure Mode |
|---|---|---|---|
| **`E1`** | `colbert-ir/colbertv2.0` | Token-level MaxSim: $S(q, d) = \sum_{i \in q} w_i \max_{j \in d} \langle q_i, d_j \rangle$ (512 tok → sentences/paragraphs) | **High promise for specificity + paraphrase:** entity, jurisdiction, number, and paraphrased consequence each match independently without mean-pooling dilution. |
| **`E2`** | `BAAI/bge-m3` *(ColBERT multi-vector head)* | 8,192-tok token-level MaxSim | Directly compares MaxSim (`E2`) vs. dense (`C1`) vs. sparse (`B7`) on the **identical backbone**. **Watch failure mode:** bag-of-tokens MaxSim can score high when all terms appear in the *wrong relational binding* (e.g., `"restrictions in China and sales in Europe"` vs `"restrictions on European sales to China"`). |

### Class F — Cross-Encoder & Joint-Scoring Rerankers

| ID | Checkpoint | License | Modes Tested | Expected Trade-Off |
|---|---|---|---|---|
| **`F-m3`** | `BAAI/bge-reranker-v2-m3` | Apache 2.0 | `F1` shortlist (`k=10/20/40`), `F2` exhaustive factor-to-passage, `F3` exhaustive residual-sentence | Primary accessible joint scorer (`568M` params); fast on `T4`/`L4`. |
| **`F-q06`** | `Qwen/Qwen3-Reranker-0.6B` | Apache 2.0 | `F1`, `F2`, `F3` | Lightweight instruction-aware yes/no log-softmax reranker; best candidate for exhaustive local scoring (`F2`). |
| **`F-q4`** | `Qwen/Qwen3-Reranker-4B` | Apache 2.0 | `F1` shortlist (`k=10/20/40`), gated `F2` | Highest expected joint-scoring ceiling; too slow for unrestricted `43M`-pair `F3`. |
| **`F-jina`** | `jinaai/jina-reranker-v2-base-multilingual` | `CC-BY-NC-4.0` *(non-commercial — research comparator only)* | `F1` shortlist | Independent cross-encoder family; flag non-commercial license explicitly. |

> **Crucial Semantic Distinction:** Rerankers are trained for **topical relevance**, NOT **directional entailment/preservation**. A new sentence saying `"restrictions were imposed"` is *highly relevant* to a prior sentence saying `"no restrictions exist"` even though it contradicts it. Final preservation decisions belong to the downstream verifier (or NLI/directional check), not raw reranker score alone.

### Class G — Composed Hybrids & Reference Architecture

| ID | Pipeline Composition | Hypothesis Tested |
|---|---|---|
| **`G1`** | Tuned Lexical (`B5`) ∪ Dense (`C`) via RRF ($RRF(d) = \sum_m \frac{w_m}{c + r_m(d)}$, $c \in \{10, 30, 60\}$) | Does fusion add unique recall over equal-budget single retrievers? |
| **`G2`** | Tuned Lexical (`B5`) → Cross-Encoder (`F1`) | **Key cost-killer test:** can strong lexical + reranker eliminate dense embeddings entirely? |
| **`G3`** | Dense (`C`) → identical Cross-Encoder (`F1`) | Isolates Stage-1 dense vs lexical under identical reranking. |
| **`G4`** | Tuned Lexical ∪ Dense RRF → Cross-Encoder (`F1`) | Standard high-recall two-stage hybrid. |
| **`G5`** | **Reference Candidate:** Conservative Exact Alignment → Residual (`B5` ∪ `C`) → Cross-Encoder → **Coverage-Aware Packet Selection** | Best expected balance of completeness, speed, and token efficiency. |
| **`G6`** | Single-backbone `BAAI/bge-m3` (`Dense + Sparse + Multi-Vector`) | Eliminates running multiple neural models while testing all three paradigms. |
| **`G7`** | Exact Alignment → Exhaustive Residual Cross-Encoder (`F3`) | Tests whether Stage-1 retrieval can be deleted completely once verbatim sentences are bypassed. |
| **`G8`** | Sentence Alignment → Directional Unmatched-Unit Scoring (`u_i`) → Fixed Verifier | Directly targets subtle within-factor deletions (`#01, #09, #18–#20, #22–#23, #25, #29`). |

---

## 4. Granularity, Exact Bypass Safety & Unmatched-Sentence Detection

### 4.1 Granularity as an Independent Axis

Test **six representations** under **equal final verifier token budgets** (`512`, `1,024`, `2,048`, `4,096` tokens — NEVER equal numerical `k` alone, which hands paragraphs `4–5×` more text than sentences):
1. Whole factor (`~30–50`/filing)
2. Parent paragraph (`~125–150`/filing)
3. Sentence alone (`~360–425`/filing)
4. **Sentence + heading + ±1 neighbor sentence** (or **retrieve by sentence → return parent paragraph**, expected sweet spot)
5. Fixed token sliding windows (`128 / 256 / 512` tokens with controlled stride)
6. Human-annotated atomic propositions (upper-bound diagnostic oracle on a train subset)

### 4.2 Conservative Exact Preservation Bypass (`DR-11`)

An offset-preserving normalized view (whitespace/footer-cleaned while keeping raw offsets untouched) can bypass neural retrieval for verbatim copied sentences **ONLY when surrounding scope is unchanged**. **Never auto-bypass when:**
- The sentence is a bullet item whose introductory stem changed.
- Negation, an exception clause, or a scope-limiting qualifier outside the sentence changed.
- The parent factor heading changed scope (e.g., `"U.S. Operations"` → `"International Operations"`).
- The sentence is generic boilerplate with multiple ambiguous occurrences.
- An adjacent current sentence supersedes or contradicts it, or tense shifted (`have experienced` → `may experience`).

Measure **bypass coverage** and **bypass false-negative rate** independently; under the Rule of Three, proving `<1%` bypass error rate at 95% confidence requires `~300` independent zero-error audited bypasses (more under filing clustering).

### 4.3 Directional Unmatched-Sentence Detection & Length-Bias Correction (`DR-13`)

For each prior unit $p_i$ against all eligible current units $c_j$:
$$a_i = \max_j s(p_i, c_j), \qquad u_i = 1 - \widehat{P}(\text{preserved} \mid a_i, x_i)$$
where $x_i$ includes entity/figure overlap, top-1/top-2 gap, unit length, and scope consistency.
- **Warning (`DR-13`):** Naive factor-level $U_{\max}(f) = \max_i u_i$ (equivalently $\min_i \max_j s(p_i, c_j)$) is **mechanically biased by factor length**: a 111-sentence factor has far more chances to emit an incidental low-similarity boilerplate sentence than a 3-sentence factor. Compare $\max_i u_i$ against **worst-decile mean**, **count/proportion above threshold**, and **length-calibrated logistic/tree combiner** trained strictly on `train`.

### 4.4 Coverage-Aware Evidence Packing (Not Naive Top-`k`)

Instead of grabbing top-`k` passages for a factor (which often packs 8 copies of one surviving theme and starves a split disclosure), maximize distinct prior-unit coverage within verifier token budget $B$:
$$\max_{S:\,\operatorname{tokens}(S) \le B} \sum_{i \in f} w_i \max_{d \in S} r(p_i, d) - \lambda\,\operatorname{redundancy}(S)$$
with equal substantive unit weights $w_i = 1$ (respecting frozen team decision D: no materiality scale in v1), compared directly against ordinary top-`k`, round-robin per prior unit, and MMR.

---

## 5. Colab Compute Arithmetic & Cost Sensitivity Envelopes

Workload scale across **40 S&P 500 companies × 6 pairs (`~280` filings, `240` pairs, `~7,389` prior factors)**:
- Unique non-overlapping source text: **`4.2–4.9M` tokens** (`105k–121k` sentences, `38k–44k` paragraphs).
- Factor-to-paragraph pairs: **`0.79M–1.11M`**; Factor-to-sentence pairs: **`2.28M–3.14M`**.
- Unrestricted sentence-to-sentence pairs (`13.8` prior sentences/factor × `425` target): **`31.5M–43.3M`**.
- Shortlisted top-20 reranking: **`127k–148k`** pairs (factor queries) or **`1.75M–2.04M`** pairs (all prior sentences before exact bypass).

> **Illustrative Sensitivity Table (NOT GPU Benchmarks):** Formulas $C_{\text{embed}} = \frac{T}{3600 v_g} h_g$ and $C_{\text{joint}} = \frac{P}{3600 r_g} h_g$ evaluated at hypothetical throughputs to expose compute feasibility before spending a single CCU:

| Expanded-Corpus Workload (40 Companies) | Assumed Rate | GPU Hours | `T4` CCU (`1.1–1.8/h`) | `L4` CCU (`1.5–4.8/h`) | `A100` CCU (`5.4–9.6/h`) | Feasibility Verdict |
|---|---:|---:|---:|---:|---:|---|
| Embed `4.9M` unique tokens (fast) | `10k tok/s` | `0.14 h` | `0.15–0.25` | `0.20–0.65` | `0.74–1.31` | **Trivial** (~$0.05) |
| Embed `4.9M` unique tokens (heavy 4B–8B) | `1k tok/s` | `1.36 h` | `1.50–2.45` | `2.04–6.53` | `7.35–13.07` | **Very cheap** (<$1.30) |
| Rerank `148k` top-20 factor pairs | `100 pairs/s` | `0.41 h` | `0.45–0.74` | `0.62–1.97` | `2.22–3.95` | **Very cheap** (<$0.40) |
| Exhaustive factor→sentence (`3.14M` pairs) | `100 pairs/s` | `8.72 h` | `9.59–15.70` | `13.08–41.87` | `47.10–83.73` | **Viable contender (`F2`)** |
| Exhaustive sentence→sentence (`43.3M` pairs) | `100 pairs/s` | `120.3 h` | `132–217` | `180–577` | `650–1,155` | **Requires bypass + throughput gate (`F3`)** |
| Exhaustive sentence→sentence (4B reranker) | `10 pairs/s` | `1,203 h` | `1,323–2,165` | `1,804–5,773` | `6,495–11,547` | **Infeasible without Stage-1 filter** |

*Note:* Encoding unique passages once is cheap, but asymmetric instruction prefixes, sliding-window overlaps, and multi-checkpoint sweeps multiply token counts — always budget per-checkpoint and cache artifacts by `(source_hash, prep_version, model_sha, role, granularity)`.

---

## 6. Elimination Ledger (Dropped on Paper — Not Measured Defeats)

| Candidate | Dropped / Deferred Because | Would Return If |
|---|---|---|
| **FAISS / Qdrant / vector DB** | Only `~360–425` target sentences per filing (`0.83 MiB` FP16); exact `numpy` matmul is `<0.5 ms` with zero ANN recall loss. | Exact search exceeds `>10%` of end-to-end runtime or search expands to cross-company corpus. |
| **Cross-company global retrieval** | Violates frozen documentary scope (must match same company's year-`t` `1A+1C`). | Separate research question asks about industry peer benchmarking. |
| **Mandatory greedy `1:1` assignment** | Structurally incapable of modeling `1:N` splits and `N:1` merges (`dev-v0 #26`, `Pilot #15`). | Kept frozen exclusively as `A0` historical control. |
| **Whole-factor 512-token deployment (`FinBERT`/`SEC-BERT` factor-only)** | `40%` of factors exceed `384` words (`~512` tokens), silently clipping tail disclosures. | Sentence/bounded-paragraph chunking resolves truncation AND beats generalist encoders. |
| **Unrestricted `4B`/`8B` exhaustive sentence-to-sentence cross-encoding** | `~43M` pairs at `10 pairs/s` burns `1,800–11,500` CCUs (exceeding balance). | Exact bypass removes `>80%` of sentences AND measured throughput exceeds `>300 pairs/s`. |
| **LLM-extracted atomic propositions as default Stage-1** | Adds an expensive, error-prone LLM stage before retrieval even begins. | Human proposition oracle shows `>5 pp` containment headroom over sentence alignment. |
| **Contrastive fine-tuning of custom 10-K bi-encoder** | Insufficient blind human pairs and unfrozen Definition v1 risk overfitting to MAG7 tech vocabulary. | Definition v1 freezes AND `≥1,000` diverse multi-sector human evidence pairs exist. |
| **`H100`-first embedding runs** | `≥15 CCU/hr` offers poor economics when `T4`/`L4` encode `4.9M` tokens in `<1` hour for `<$0.50`. | Phase 3 exhaustive `4B` reranker proves lower total CCUs on `H100` than `L4`/`A100`. |

---

## 7. Discovery Coverage Checklist

- [x] **Three altitudes covered:** Mechanism (`A`–`G`), Capability (many-to-many, coverage packing, directional preservation), Outcome (exact bypass, exhaustive local scoring, no-retrieval full context `A4`).
- [x] **Naive & strong incumbents included:** Frozen `A0`, naive `A1`–`A3`, tuned lexical + exact diff `B5`, and full-context `A4`.
- [x] **Seven distinct retrieval paradigms represented:** Untuned lexical (`A`), tuned lexical/learned sparse (`B`), long-context generalist dense (`C`), finance-domain (`D`), late-interaction MaxSim (`E`), cross-encoders (`F`), composed hybrids (`G`).
- [x] **512-token models audited honestly:** Corrected `multilingual-e5-large-instruct` as short-passage (`512` tok) control alongside `SEC-BERT`/`FinBERT`.
- [x] **Exact topology math verified:** No unnecessary vector-DB complexity; exhaustive factor-to-sentence vs. sentence-to-sentence arithmetic explicitly separated.
- [x] **Elimination ledger recorded** with explicit return conditions.
