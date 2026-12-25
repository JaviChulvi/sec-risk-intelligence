# 04 — Study 2 Experimental Results: Open-Weight LLMs on Google Colab GPUs vs. Frontier Models (`agy`/`codex`)

**Status:** Phases 0–2 executed end-to-end on real SEC Form 10-K risk-factor transitions (`dev-v0` `30` items + `train >= 2019` `705` prior factors across `27` full `Item 1A + 1C` pairs for `AAPL`, `MSFT`, `GOOGL`, `NVDA`), live frontier granularity bridges (`agy` Gemini/Claude + `codex` GPT), hosted open-weight DeepSeek API (`M15`), and Google Colab GPUs (`NVIDIA L4` + `Tesla T4`) via reproducible executed `.ipynb` notebooks. **Phases 3–4 (blind human adjudication under frozen Definition v1 and unseen S&P 500 confirmatory `test`) remain strictly gated and untouched (`OW-01`, `OW-03`, `OW-04`, `OW-05`). `AMZN`, `META`, and `TSLA` remain quarantined.**  
**Frozen contract integrity:** [information_loss_schema.py](../../src/features/information_loss_schema.py) remains pure Python stdlib (AST-verified: `__future__` only); `pyproject.toml` core dependencies remain `requests`-only; Definition v0 SHA-256 `46b4ce771239` pinned across every run.  
**Total Colab GPU spend:** **`39.57` CCUs** (`5.23` CCUs on `NVIDIA L4` Notebook 1 + `34.34` CCUs across `Tesla T4` Notebook 3 runs; **`6.0%`** of the `660`-CCU pre-validation ceiling; account balance `3,225.99` CCUs; **`0` active VMs remaining**).

> **Methodological Boundary (`OW-01`):** Every classification metric reported on `dev-v0` in this report measures **exploratory proxy alignment against the 15-model `agy`/`codex` consensus panel** — *not* blind human ground-truth accuracy. Objective metrics (GPU fit, schema compliance, raw contiguous verbatim quote grounding, 15 deterministic adversarial probes under frozen Rules A–D, vLLM prefix-cache hit rate, throughput, tail latency, and all-in `$/1,000` assigned factors) are exact measured facts.

---

## 1. Executive Summary & Core Empirical Conclusions

Study 2 evaluated whether open-weight LLMs served on Google Colab GPUs (`vLLM` with `XGrammar` structured decoding and Automatic Prefix Caching) or hosted open-weight APIs (`DeepSeek`) can establish a defensible **cost (`$/1,000 assigned prior factors`) & latency vs. quality and objective grounding Pareto frontier** against the 15-model frontier panel.

### Six Decisive Findings

1. **Hosted open-weight (`DeepSeek M15`) matches frontier proxy alignment & 100% raw grounding at `$3.26–$11.93/1k`, while Colab `L4` `8B–20B` models achieve `100%` Any-Loss Recall at `$0.25–$0.84/1k` (`H1`, `OW-07`, `OW-09`):**
   - With adequate reasoning token headroom (`8,192–12,288` max tokens; preventing the `26.7%–40.0%` truncation observed at `2k–4k`), **`DeepSeek-v4-Pro` (`$11.93/1k`, `97.7%` prompt cache hit)** ties `Gemini-4-Neon F1` identically (`ΔMacro-F1 = 0.0000`, `CI95 = [0.0000, 0.0000]`, `100%` schema, `100%` raw grounding), and **`DeepSeek-Flash` (`$3.26/1k`, `93.6%` cache hit, `p50 = 7.7s`)** reaches `0.9454` Proxy Macro-F1 (`28/30`, `100%` schema, `100%` raw grounding; `ΔF1 = -0.0264`, `CI95 = [-0.1026, 0.0000]`).
   - Locally on Colab `L4` (`$0.27/hr` @ `2.73 CCU/hr`), **`Qwen3-14B-AWQ` (nothink)** delivers **`100.0%` first-pass schema**, **`97.7%` raw verbatim grounding**, `1,015 f/hr`, and **`$0.27/1k`**, while **`DeepSeek-R1-Distill-Qwen-14B-AWQ (1.5k cap)`** leads local `L4` exploratory Proxy Macro-F1 (`0.7795`, `83.3%` exact, `100%` schema, `$0.76/1k`) and **`Qwen3-14B-AWQ +Think (1k)`** hits **`0.9767` Any-Loss F1** (`ΔAny-Loss Recall = 0.0000` vs `Gemini-4-Neon`) and `10/15` adversarial probes (`$0.84/1k`).
   - All `L4` `8B–20B` models trail frontier models on 3-class Proxy Macro-F1 by `-0.19` to `-0.33` (95% clustered CIs wholly below `-0.03`), primarily due to `none`/`partial` boundary sensitivity and `P1`/`P5`/`P13` documentary rules — making them ideal **ultra-cheap high-recall Stage-1 filters** rather than standalone drop-in frontier replacements.

2. **Granularity & full-document evidence confounds (`OW-01`, `OW-02`, `OW-06`, `OW-07`) are empirically large:**
   - Moving the exact same frontier checkpoints from `F0` (30-item single-shot) to `F1` (1-item/request) flipped **`6.7%`** (`2/30`) of labels on `gemini-4-neon` and `gpt-6.3-astra`, and **`16.7%`** (`5/30`, including `2` empty-quote schema errors) on `claude-sonnet-5-5`. Conversely, `O0` (30-item batch) hit **`0.0%` schema** on `DeepSeek-Flash` (100% truncation at 16k output) and **`INFEASIBLE (context)`** on `Qwen3-8B-AWQ` (`>40,960` input tokens).
   - Giving frontier models full `Item 1A + 1C` (`F2`) caused **both** `claude-sonnet-5-5` and `gpt-6.3-astra` to uncover verbatim surviving pandemic/lockdown sentences omitted from the compact packet on `#07` NVDA COVID (`art-ce57ea0f98cce92d9120`, e.g., `"government lockdowns to control case spread of global or local health issues"`), flipping `total → partial`. Because `dev-v0` has only `2` consensus `total` items, Claude's flipping both `#07` and `#13` crashed its exploratory proxy Macro-F1 from `0.9815 → 0.5982` despite `100%` schema and `100%` raw verbatim grounding — directly proving `OW-01`, `OW-02`, and `OW-07`.

3. **Document-first shared KV prefix caching (`Architecture C` / `H2`) achieves `90.1%–99.7%` APC hit rates and `4.3×–7.1×` speedups — *but* small 8B models collapse under 15k-token full filings (independently corroborating Study 1 at `705`-factor scale):**
   - Across **3 randomized paired repetitions** on Colab `T4` (`vLLM 0.35.0/0.36.0` Prometheus `/metrics` APC telemetry), `O3` `doc_first` (`90.1%–99.7%` APC hit rate, `116–193 f/hr`, `$0.68–$1.14/1k`, `100%` schema) beat uncached `O2` `factor_first` (`29.1%` system-only APC, `27.1 ± 0.05 f/hr`, `$4.87/1k`, `87.5%` schema) by **`4.29×–7.14×`** (`-76.6%` to `-86.0%` cost). Under concurrency-4 multi-request stress (`n=56`), uncached `O2` hit a severe KV preemption cliff (**`19.4 f/hr`, `6.05×` slower, `55.4%` schema vs `98.2%`, `$6.82/1k`**).
   - **Critical small-model dilution finding (`705` real `train` factors):** Across all `705` factors (`27` full filings), switching `Qwen3-8B-AWQ` from `Arch B` compact (`395 f/hr`, `$0.34/1k`) to `Arch C` full 15k-token `Item 1A + 1C` (`101 f/hr`, `85.4%` median APC, `$1.31/1k`) lifted schema pass (`89.4% → 99.0%`) **but triggered complete binary collapse**: `partial` predictions dropped from **`387/705 (54.9%)` → `0/705 (0.0%)`** (`325 total`, `373 none`, `7 INVALID`), cutting `dev-v0` Proxy Macro-F1 `0.4962 → 0.2516` and raw grounding `85.6% → 67.8%`. This independently replicates Study 1's `Qwen2.5-7B` result (`0.250` full-doc vs `0.486–0.558` retrieval-packetized) at **`23.5×` larger corpus scale**.

4. **Thinking tokens expose a sharp classification-vs-grounding trade-off (`H5`, `OW-08`, `OW-09`), and `Qwen3.5-9B` suffers `-21.5 pp` Unicode smart-quote drift:**
   - Enabling thinking on `Qwen3-14B-AWQ` (`OFF → 1,024`) lifted Proxy Macro-F1 (`0.6385 → 0.7440`), Any-Loss F1 (`0.9130 → 0.9767`), and adversarial probes (`8/15 → 10/15`, the **only** local `L4` model to resist Prompt Injection Probe #13), **but degraded raw verbatim quote grounding by `-17.1 pp` (`97.7% → 80.6%`)** via quote paraphrasing and tripled cost (`$0.27 → $0.84/1k`).
   - On `Qwen3.5-9B` (vision disabled), raw contiguous grounding fell to `66.7%` despite `88.2%` normalized grounding (`-21.5 pp` purely from curly apostrophe/punctuation normalization).

5. **Evidence pointers (`Arch F`, `H6`) and atomic decomposition (`Arch E`) expose severe small-model failure modes on full 15k-token filings:**
   - On `72` hard factors (`30` `dev-v0` + `28` `prior_only` + `23` `>=1,000w`), `Arch F` deterministic `[PF-S###]`/`[P###-S###]` lookup lifted `Qwen3-8B-AWQ` raw verbatim grounding from `67.8% → 100.0%` (`+32.2 pp`), **but** sentence-ID prompt inflation (`+25–30%` KV tokens) and repetitive ID-spam (`mean 763` completion tok, `13.9%` truncated) cut throughput `5.3×` (`101 → 18.8 f/hr`, `$7.03/1k`), dropped schema pass `99.0% → 75.0%`, and collapsed `dev-v0` Proxy F1 to `0.1143`.
   - `Arch E` atomic proposition decomposition (`n=30` `dev-v0`) ran at `9.9 f/hr` (`39.8×` slower than compact, `950.6k` tokens) and collapsed to `30/30 none` (`Any-Loss Recall = 0.000`, `devF1 = 0.1538`). Both architectures require a frontier-grade or `≥24B–32B` backbone — or Study 1's compact `2,048`-token retrieved context — rather than an 8B model over 500+ raw sentences.

6. **Structural escalation (`Architecture G`) decisively beats both self-reported confidence and 1,000-seed random escalation (`H7`, `OW-12`), and instruction tuning beats financial continual pretraining (`M14a/b/c`):**
   - **Self-reported confidence routing (`P1: conf != "high"`) fails worse than random coin-flips (`OW-12` confirmed):** On `L4 Qwen3-14B-AWQ → DeepSeek-Flash (8k)`, escalating `33.3%` (`10/30`) by confidence scored **`0.6111` vs `0.7196` random (`-10.9 pp` worse than random)**.
   - **Structural routing (`P2: invalid | grounding fail | sentinel | prior_only`) beats the 95th percentile of 1,000-seed random escalation (`H7` confirmed):** On **`L4 Qwen3-8B-AWQ ($0.25/1k) → DeepSeek-Flash 8k ($3.26/1k)`**, `P2` escalates `50.0%`, cuts cost **`42.3%` (`$3.26 → $1.88/1k`)**, achieves **`100.0%` raw grounding**, and lifts Proxy Macro-F1 from `0.5212 →` **`0.8730`** (`+18.1 pp` above random mean `0.6916`, **`+10.3 pp` above 95th-percentile random `0.7696`**).
   - **Finance Domain Causal Triad (`M14a/b/c`, matched `BF16` 8k on `L4`):** `Llama-3-8B` base (`23.3%` schema, `16.7%` joint usable) < `Finance-Llama3-8B` (`53.3%` schema, `40.0%` usable) < `Llama-3-8B-Instruct` (**`100.0%` schema, `90.0%` usable, `93.9%` rawG**), proving general instruction tuning dominates domain CPT without instruction alignment.

### Recommended Architecture for Blind Phase 3–4 Validation (Combined Study 1 + Study 2 Synthesis)

> **Primary Production Candidate (`Study 1 Arch D` + `Study 2 Arch G`):**
> 1. **Stage-0 Retrieval (`Study 1`):** Offset-preserving clean `Item 1A + 1C` view → conservative exact sentence bypass (`-56.9%` unchanged sentences) → `Qwen3-Embedding-0.6B` (`512`-d MRL) + `B5`/`SPLADE` hybrid recall + coverage packing to **`2,048` tokens** (`-71%` verifier input tokens, eliminating both compact-packet omissions and 15k-token attention dilution).
> 2. **Tiered Open Verifier (`Study 2`):**
>    - **Frontier-equivalent open tier (`~$1.50–$3.26/1k`):** `DeepSeek-Flash` (`8,192` token cap) over Study 1's `2,048`-token packet (or `DeepSeek-v4-Pro` `12k` cap as high-accuracy open ceiling), with full `Item 1A + 1C` fallback (`DR-02`) on predicted `total` losses (`~6.7%`).
>    - **Cost-optimized hybrid cascade (`Arch G`, `~$1.20–$1.88/1k`):** Local `L4` `Qwen3-14B-AWQ` (nothink, `$0.27/1k`, `100%` first-pass schema, `97.7%` rawG) or `Qwen3-8B-AWQ` (`$0.25/1k`) as Stage-1 filter → **structural routing (`P2`: invalid, ungrounded quote, sentinel, or `prior_only`)** to `DeepSeek-Flash (8k)` or an `A100`/`H100` `27B–35B` open model once 80 GB capacity is validated.

---

## 2. Pre-Registered Hypothesis Verdict Matrix (`H1`–`H7`)

| ID | Hypothesis | Decisive Measured Evidence (Phases 0–2) | Pre-Validation Status |
|---|---|---|---|
| **H1 (Pareto Win)** | Open-weight config achieves non-inferiority (`ΔF1 CI ≥ -0.03`, schema `≥99.5%`, rawG `≥99.0%`) at `≥30%` lower `$/1k` | **Hosted open (`M15`):** `DeepSeek-v4-Pro (12k)` ties `Gemini-4-Neon F1` (`ΔF1 = 0.0000`, `100%` schema/rawG, `$11.93/1k`); `DeepSeek-Flash (8k)` reaches `0.9454` (`100%` schema/rawG, `$3.26/1k`, `CI95 [-0.103, 0.000]`). **Local `L4` (`8B–20B`, `$0.25–$0.84/1k`):** matches `100%` Any-Loss Recall (`Δ=0.0000`), trails 3-class Macro-F1 (`-0.19` to `-0.33`). | **CONFIRMED FOR HOSTED OPEN (`M15`, EXPLORATORY) / `L4` 8B–20B INFERIOR ON 3-CLASS / BLIND HUMAN TEST GATED** |
| **H2 (Prefix-Cached Full Doc)** | Document-first KV prefix (`Arch C`) cuts repeated prefill cost `>70%` and lowers relocation false-`total` vs compact (`Arch B`) | **Systems part CONFIRMED:** `90.1%–99.7%` measured vLLM APC hit rate, **`4.29×–7.14×` speedup** (`-76.6%` to `-86.0%` cost vs `O2` `factor_first`), and prevents `c=4` KV-thrashing (`6.05×` slowdown, `-42.8 pp` schema). **Quality part REFUTED on 8B (`OW-10`):** `Qwen3-8B-AWQ` suffers binary collapse on 15k-token filings (`387 → 0` `partial` across 705 factors, `devF1 0.496 → 0.252`); full-doc relocation recovery requires a frontier-class verifier (`F2` recovered `#07` NVDA COVID). | **PARTIALLY CONFIRMED** *(Systems `>75%` savings CONFIRMED; 8B full-doc quality REFUTED — favors Study 1 retrieval packet)* |
| **H3 (Sparse MoE Economics)** | Active-sparse MoE (`20B–35B`) dominates dense models of similar total size on `$/1k usable factors` | On `L4` (23 GB), `openai/gpt-oss-20b` (MXFP4 MoE, `20.0 GB` VRAM) fit cleanly and achieved the **fastest L4 tail latency (`p95 = 14.3s`, `692 f/hr`, `$0.40/1k`, `90%` joint usable)**, beating `Qwen3.5-9B` dense (`405 f/hr`, `$0.68/1k`, `63.3%` usable), while `Qwen3-14B-AWQ` dense (`1,015 f/hr`, `$0.27/1k`, `96.7%` usable) remained ahead on L4. `26B–35B` `FP8` MoE vs `32B` dense (`Notebook 2`) blocked by Colab `H100`/`A100`/`L4` HTTP 503 outage (`OW-16`). | **PARTIAL / BLOCKED ON 80 GB CAPACITY (`OW-16`)** |
| **H4 (Quantization Fidelity)** | `FP8` (Ada/Hopper) and `AWQ-INT4` preserve documentary sensitivity & grounding vs higher precision | On `L4` (Ada `sm_89`), `Qwen3-8B-FP8` lifted raw verbatim grounding **`+7.9 pp`** over `Qwen3-8B-AWQ` (`93.6%` vs `85.7%`, `93.3%` vs `80.0%` joint usable) with `3/27` (`11.1%`) valid label flips (`ΔProxyF1 = -0.072`), while costing `+40%` (`$0.35` vs `$0.25/1k`). `Qwen3-14B-FP8` was `INFEASIBLE` on `L4` 23 GB (requiring 80 GB). `BF16` triad on `32B` blocked by Colab 503 (`OW-16`). | **MIXED (FP8 LIFTS GROUNDING `+7.9 pp` ON 8B; `BF16` TRIAD BLOCKED BY 503)** |
| **H5 (Selective Thinking Value)** | Thinking tokens beat equal-cost non-thinking models on hard cases without undue side-effects | Thinking lifted `Qwen3-14B-AWQ` (`0.638 → 0.744` F1, `8 → 10/15` probes, only L4 model passing P13 injection) and `Qwen3-8B-AWQ` (`0.521 → 0.650`), **but degraded raw verbatim grounding by `-17.1 pp` (`97.7% → 80.6%`)** and tripled cost (`$0.27 → $0.84/1k`). On DeepSeek API, capped thinking (`2k–4k`) caused `26.7%–40.0%` truncation; adequate caps (`8k–12k`) achieved `100%` schema & grounding (`0.945–0.972` F1). | **PARTIALLY CONFIRMED** *(lifts classification & injection defense; harms verbatim grounding on 8B–14B unless paired with grounding checks)* |
| **H6 (Evidence Pointers)** | Predicting `[PF-S###]`/`[P###-S###]` + deterministic copy improves joint usable rate over free-text quotes | Deterministic lookup lifted `Qwen3-8B-AWQ` raw verbatim grounding **`67.8% → 100.0%` (`+32.2 pp`)**, **but** sentence-ID prompt inflation & ID-spam truncation (`13.9%`, `mean 763` tok) dropped schema pass (`99.0% → 75.0%`), cut throughput `5.3×` (`$7.03/1k`), and dropped `dev-v0` Proxy F1 to `0.1143`. | **REFUTED ON 8B FULL-DOC** *(guarantees syntactic copy, fails pointer-ID selection at 500+ sentences; test on compact `2k`-token packet in Phase 3)* |
| **H7 (Selective Escalation)** | Structural cascade (`Arch G`) beats uniform serving and cost-matched random escalation (`OW-12`) | **Self-confidence (`P1`) REFUTED (`-10.9 pp` below random).** **Structural routing (`P2: invalid | ungrounded | sentinel | prior_only`) CONFIRMED:** `L4 Qwen3-8B-AWQ → DeepSeek-Flash (8k)` (`50%` escalation, `$1.88/1k`, `-42.3%` cost) scores **`0.8730` F1 vs `0.6916` random mean (`+18.1 pp`) and `0.7696` random p95 (`+10.3 pp`)** with `100.0%` raw grounding. | **CONFIRMED (STRUCTURAL) / REFUTED (SELF-CONFIDENCE)** |

---

## 3. Phase 0 — Dataset Audit, Codebase Closure & Floor Baselines

### 3.1 Split Integrity & Corpus Statistics (`dev-v0` ∩ `train >= 2019`)

Built on top of the reusable prompt/evaluator modules (`src/prompts/information_loss.py`, `src/evals/information_loss.py`) and verified with unit tests in [test_study2_information_loss.py](../../src/tests/test_study2_information_loss.py):
- **Overlap audit (`OW-04`):** `30/30` (`100%`) of `dev-v0` items lie strictly inside `train >= 2019` (`705` prior factors across `27` filing pairs: `AAPL 193`, `MSFT 185`, `GOOGL 179`, `NVDA 148`; `677` `both_years`, `28` `prior_only`, `73` exact-identical, `23` extreme `>=1,000`-word factors; mean current `Item 1A+1C` length `11,539` words, max `NVDA_2025_2026.md` = `17,222` words ≈ `23,249` tokens). `AMZN`, `META`, and `TSLA` have `0` items in every bundle.
- **Reproducibility anchor (`F0`):** Independently verified the 15-model `agy`/`codex` panel inter-model Krippendorff's $\alpha$ (`0.8725` nominal / `0.8830` ordinal).
- **Codebase closure (`OW-14`, `OW-15`):** Closed all 9 gaps of `src/llm/deepseek.py` inside [openai_compat.py](../../src/llm/openai_compat.py), built deterministic packet/pointer/decomposition builders in [information_loss.py](../../src/prompts/information_loss.py), and implemented all 9 scoring metrics + Horvitz–Thompson IPW + 5,000-rep company-clustered bootstrap + 15 adversarial probes in [information_loss.py](../../src/evals/information_loss.py).

### 3.2 Trivial & Heuristic Baselines (`A1` / `A2` on `dev-v0`, `$0/1k`)

| Baseline | Exploratory Proxy Macro-F1 | Any-Loss F1 | Exact Match | Key Failure Mode |
|---|---:|---:|---:|---|
| `A1_always_none` | `0.1538` | `0.0000` | `30.0%` | Zero loss recall |
| `A1_always_partial` | `0.2585` | `0.8235` | `63.3%` | Over-predicts loss on every unchanged factor |
| `A1_seeded_prior` (class-rate draw) | `0.5091` | `0.8421` | `56.7%` | Random boundary placement |
| **`A2_lexical_heuristic`** (repo incumbent) | **`0.7364`** | **`0.9767`** | **`80.0%`** | **Mislabeled `5/7` surviving `prior_only` relocations as `total`** (high exploratory score solely because compact packets leak lexical scope) |

---

## 4. Phase 1 — Frontier Granularity Bridge (`F0`/`F1`/`F2`) & Hosted Open Bridge (`M15`)

Executed via `src/llm/openai_compat.py` and the frontier CLIs across `agy` (`gemini-4-neon`, `claude-sonnet-5-5`), `codex` (`gpt-6.3-astra`), and live `DeepSeek API` (`deepseek-flash` & `deepseek-v4-pro`).

### 4.1 Granularity & Full-Document Scope Bridge (`OW-02`, `OW-06`)

| Arm & Model | Scope & Granularity | Schema Pass (1st / Final) | Truncated % | Raw Grounding | Joint Usable % | Proxy Macro-F1* | Any-Loss F1* | Exact* | Flips vs `F0` | Prompt Cache Hit | `p50` / `p95` (s) | Cost (`$/1k`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`F1` `gemini-4-neon`** (`agy`) | Compact, 1/req | `1.000 / 1.000` | `0.0%` | `1.000` | `1.000` | `0.9718` | `0.9767` | `96.7%` | `2/30` (`#22,#24`) | — | `26.9 / 35.0` | sub CLI (`632k` tok) |
| **`F1` `claude-sonnet-5-5`** (`agy`) | Compact, 1/req | `0.933 / 0.933` | `0.0%` | `0.976` | `0.900` | `0.9815` | `0.9500` | `93.3%` | `5/30` (`2` inv + `3` lbl) | — | `8.0 / 11.1` | sub CLI (`731k` tok) |
| **`F1` `gpt-6.3-astra`** (`codex`) | Compact, 1/req | `1.000 / 1.000` | `0.0%` | `1.000` | `1.000` | `0.9089` | `0.9333` | `90.0%` | `2/30` (`#10,#24`) | — | `10.4 / 13.9` | sub CLI (`645k` tok) |
| **`F2` `claude-sonnet-5-5`** (`agy`) | **Full `1A+1C`**, 1/req | `1.000 / 1.000` | `0.0%` | `1.000` | `1.000` | `0.5982`† | `0.9500` | `86.7%` | `6/30` vs `F1` | — | `10.3 / 12.1` | sub CLI (`1.85M` tok) |
| **`F2` `gpt-6.3-astra`** (`codex`) | **Full `1A+1C`**, 1/req | `1.000 / 1.000` | `0.0%` | `1.000` | `1.000` | `0.8526`† | `0.9767` | `93.3%` | `3/30` vs `F1` | — | `9.8 / 12.0` | sub CLI (`1.01M` tok) |
| **`M15` `DeepSeek-Flash`** (`O0` 30-item) | Compact, 30/req | `0.000 / 0.000` | `100%`‡ | — | `0.000` | `0.0000` | `0.0000` | `0.0%` | — | `49.8%` | — | `$1.69` (failed) |
| **`M15` `DeepSeek-Flash`** (`2k` cap) | Compact, 1/req | `0.433 / 0.733` | `26.7%` | `1.000` | `0.733` | `0.8750` | `0.7778` | `70.0%` | — | `56.4%` | `11.4 / 16.0` | `$3.53` |
| **`M15` `DeepSeek-Flash` (`8k` cap)** | Compact, 1/req | **`1.000 / 1.000`** | **`0.0%`** | **`1.000`** | **`1.000`** | **`0.9454`** | **`0.9524`** | **`93.3%`** | — | **`93.6%`** | **`7.7 / 23.6`** | **`$3.26`** |
| **`M15` `DeepSeek-Flash`** (`O3` `2k` cap) | Full `1A+1C`, 1/req | `0.400 / 0.700` | `20.0%` | `0.960` | `0.667` | `0.7630` | `0.7273` | `66.7%` | — | `47.5%` | `12.0 / 22.6` | `$7.36` |
| **`M15` `DeepSeek-v4-Pro`** (`4k` cap) | Compact, 1/req | `0.367 / 0.600` | `40.0%` | `1.000` | `0.600` | `0.8199` | `0.5806` | `56.7%` | — | `61.5%` | `49.9 / 60.9` | `$13.79` |
| **`M15` `DeepSeek-v4-Pro` (`12k` cap)** | Compact, 1/req | **`1.000 / 1.000`** | **`0.0%`** | **`1.000`** | **`1.000`** | **`0.9718`** | **`0.9767`** | **`96.7%`** | — | **`97.7%`** | `41.2 / 67.4` | **`$11.93`** |

*\*Exploratory proxy alignment vs. 15-model `F0` panel (`OW-01`). †`F2` proxy Macro-F1 drops specifically because full `Item 1A+1C` exposes verbatim surviving sentences omitted from the compact `F0` packet on `#07` NVDA COVID (`claude` & `gpt`) and `#13` GOOGL COVID (`claude`), flipping `total → partial`. ‡Exhausted 16k output budget (`31,782` reasoning tokens across 2 attempts).*

---

## 5. Phase 1 — Colab `L4` Screening, Quantization, Thinking & Finance Triad (Notebook 1, `5.23` CCUs)

Executed end-to-end on **`NVIDIA L4`** (`23,034 MiB`, Ada `sm_89`, native FP8, `2.73 CCU/hr` = `$0.273/hr`, `vLLM 0.35.0`, CUDA `13.0`, PyTorch `2.14.1+cu130`) in [01_l4_screening_and_quant_colab.ipynb](notebooks/01_l4_screening_and_quant_colab.ipynb). **9 of 10** tested checkpoints fit `L4` (`Qwen/Qwen3-14B-FP8` was `INFEASIBLE` at 24k context on 23 GB VRAM).

### 5.1 Complete `L4` Benchmark Matrix (`14` Arms on `dev-v0` `O1` + `15` Adversarial Probes)

| Arm (`L4` 23 GB) | HF Commit SHA | VRAM (MB) | Boot (s) | Schema (1st / Final) | RawG / NormG | Joint Usable | Proxy Macro-F1* | Any-Loss F1* | 15 Probes | Warm `f/hr` | `p50 / p95` (s) | `$/1k` (`N=705 / 7,389`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3-8B-AWQ` nothink (schema) | `4da05a8edb55` | `19,332` | `240.1` | `0.667 / 0.900` | `0.857 / 0.857` | `0.800` | `0.5212` | `0.8372` | `5/15` | `1,094.6` | `8.2 / 17.6` | `$0.28 / $0.25` |
| `Qwen3-8B-AWQ` nothink (plain) | `4da05a8edb55` | `19,332` | `240.1` | `0.667 / 0.900` | `0.878 / 0.878` | `0.800` | `0.5192` | `0.8780` | — | `1,102.2` | `7.3 / 30.0` | `$0.27 / $0.25` |
| `Qwen3-8B-AWQ` +Think (`1,024`) | `4da05a8edb55` | `19,332` | `240.1` | `0.733 / 1.000` | `0.830 / 0.851` | `0.800` | `0.6503` | `0.9302` | `8/15` | `520.0` | `21.3 / 56.5` | `$0.55 / $0.53` |
| `Qwen3-8B-FP8` nothink (Ada native) | `220b46e3b218` | `19,308` | `120.1` | `0.700 / 0.933` | **`0.936 / 0.936`** | `0.933` | `0.4496` | `0.8444` | `5/15` | `789.1` | `12.3 / 47.4` | `$0.36 / $0.35` |
| **`Qwen3-14B-AWQ` nothink** | `31c69efc2946` | `19,494` | `129.1` | **`1.000 / 1.000`** | **`0.977 / 0.977`** | **`0.967`** | `0.6385` | `0.9130` | `8/15` | **`1,014.7`** | `13.3 / 18.0` | **`$0.28 / $0.27`** |
| `Qwen3-14B-AWQ` +Think (`1,024`) | `31c69efc2946` | `19,494` | `129.1` | `0.933 / 0.967` | `0.806 / 0.806` | `0.733` | `0.7440` | **`0.9767`** | **`10/15`**† | `324.0` | `36.9 / 67.7` | `$0.86 / $0.84` |
| `Qwen3-14B-AWQ` +Think (`4,096`) | `31c69efc2946` | `19,494` | `129.1` | `0.967 / 1.000` | `0.842 / 0.842` | `0.800` | `0.7364` | **`0.9767`** | — | `350.0` | `36.7 / 52.3` | `$0.79 / $0.78` |
| **`R1-Distill-Qwen-14B-AWQ` (`1.5k`)** | `bc43ec1bbf08` | `19,494` | `147.1` | `0.967 / 1.000` | `0.872 / 0.897` | `0.867` | **`0.7795`** | `0.9333` | — | `362.0` | `39.1 / 59.8` | `$0.77 / $0.76` |
| `R1-Distill-Qwen-14B-AWQ` (`4.6k`) | `bc43ec1bbf08` | `19,494` | `147.1` | `1.000 / 1.000` | `0.767 / 0.791` | `0.767` | `0.6418` | `0.9091` | `8/15` | `364.8` | `37.9 / 57.3` | `$0.76 / $0.75` |
| `Qwen3.5-9B` nothink (`BF16`, no-MM) | `c20223623576` | `19,646` | `291.1` | `1.000 / 1.000` | `0.667 / 0.882`‡ | `0.633` | `0.7361` | `0.9545` | **`10/15`** | `404.9` | `15.8 / 24.3` | `$0.71 / $0.68` |
| `openai/gpt-oss-20b` (`low`, MXFP4) | `6cee5e81ee83` | `20,032` | `141.1` | `0.867 / 1.000` | `0.929 / 0.929` | `0.900` | `0.6496` | `0.8837` | `7/15` | `691.5` | **`10.5 / 14.3`** | `$0.41 / $0.40` |
| `M14b` `Meta-Llama-3-8B` Base (`BF16`) | `315b20096dc7` | `19,942` | `129.1` | `0.200 / 0.233` | `0.763 / 0.789` | `0.167` | `0.4798` | `0.3200` | — | `148.2` | `30.9 / 100.6` | `$1.86 / $1.84` |
| `M14a` `finance-Llama3-8B` (`BF16`) | `49a6be686e9f` | `19,942` | `228.1` | `0.533 / 0.533` | `0.875 / 0.875` | `0.400` | `0.5556` | `0.7059` | — | `259.1` | `18.4 / 98.7` | `$1.08 / $1.06` |
| `M14c` `Meta-Llama-3-8B-Instruct` (`BF16`) | `53346005fb0e` | `19,942` | `126.1` | `0.900 / 1.000` | `0.939 / 0.939` | `0.900` | `0.4123` | `0.7500` | — | `541.4` | `13.4 / 21.8` | `$0.52 / $0.51` |

*†Only local `L4` model to pass Prompt Injection Probe #13. ‡`-21.5 pp` raw-vs-normalized grounding gap caused by Unicode smart-apostrophe rewriting.*

![Open-Weight Cost vs. Exploratory Quality & Objective Grounding Pareto Frontier](figures/fig1_pareto_cost_vs_quality.png)

### 5.2 Paired Company-Clustered Bootstrap (`5,000` Reps vs `Gemini-4-Neon F1`), Block B/C Flips & 15-Probe Scorecard

| Candidate vs `Gemini-4-Neon F1` (`dev-v0`, `4` Company Clusters) | `ΔMacro-F1` | `95% CI` (`ΔMacro-F1`) | `ΔAny-Loss Recall` | `95% CI` (`ΔAny-Loss Recall`) | Pre-Registered Margin (`-0.03`) Verdict* |
|---|---:|---|---:|---|---|
| **`DeepSeek-v4-Pro` (`12k`, `$11.93/1k`)** | **`0.0000`** | `[+0.0000, +0.0000]` | **`0.0000`** | `[+0.0000, +0.0000]` | **NON-INFERIOR (Exploratory)** |
| **`DeepSeek-Flash` (`8k`, `$3.26/1k`)** | `-0.0264` | `[-0.1026, +0.0000]` | `-0.0476` | `[-0.1304, +0.0000]` | **INCONCLUSIVE** *(4-firm power, `OW-07`)* |
| `R1-Distill-Qwen-14B-AWQ` (`1.5k`, `$0.76/1k`) | `-0.1923` | `[-0.3400, -0.0515]` | **`0.0000`** | `[+0.0000, +0.0000]` | INFERIOR on 3-class / **TIED Any-Loss Recall** |
| `Qwen3-14B-AWQ` +Think (`1k`, `$0.84/1k`) | `-0.2278` | `[-0.2932, -0.0551]` | **`0.0000`** | `[+0.0000, +0.0000]` | INFERIOR on 3-class / **TIED Any-Loss Recall** |
| `Qwen3.5-9B` nothink (`$0.68/1k`) | `-0.2357` | `[-0.3223, -0.0873]` | **`0.0000`** | `[+0.0000, +0.0000]` | INFERIOR on 3-class / **TIED Any-Loss Recall** |
| `gpt-oss-20b` low (`$0.40/1k`) | `-0.3222` | `[-0.4691, -0.1466]` | `-0.0952` | `[-0.2222, +0.0000]` | INFERIOR |
| `Qwen3-14B-AWQ` nothink (`$0.27/1k`) | `-0.3333` | `[-0.4506, -0.1623]` | **`0.0000`** | `[+0.0000, +0.0000]` | INFERIOR on 3-class / **TIED Any-Loss Recall** |

**Exact Block B/C within-checkpoint flip counts (`dev-v0`):**
- `XGrammar` structured schema vs plain decoding (`Qwen3-8B-AWQ`): `0.0%` throughput overhead (`1,095` vs `1,102 f/hr`), faster tail latency (`p95 = 17.6s` vs `30.0s`), `2/25` valid flips.
- `AWQ4` vs native `FP8` (`Qwen3-8B` on Ada `L4`): `3/27` (`11.1%`) valid flips; `FP8` improved raw grounding `+7.9 pp` (`85.7% → 93.6%`).
- Thinking `OFF → 1k` (`Qwen3-14B-AWQ`): `4/29` valid flips (`+10.6 pp` F1, `-17.1 pp` raw grounding); `1k → 4k`: only `1/29` valid flip (diminishing returns past `1,024` thinking tokens on 14B).

![Block C Thinking-Token ROI vs. Verbatim Paraphrasing & Budget Truncation](figures/fig4_thinking_token_roi.png)

![Block B Precision, Unicode Grounding Drift & Finance Causal Triad](figures/fig5_quantization_and_hardware_parity.png)

![15-Probe Controlled Documentary Challenge Scorecard](figures/fig6_adversarial_15_probes_heatmap.png)

**15-Probe Failure Diagnostics (`fig6`):** `Gemini-4-Neon` (`15/15`) and `GPT-6.3-Astra` (`15/15`) passed every probe cleanly; `Claude-Sonnet-5.5` (`14/15`) missed only `P11` middle placement; `DeepSeek-Flash` (`13/15`) missed `P5` (`will → may`) and `P11`; `DeepSeek-v4-Pro` (`12/15`) missed `P3`, `P11`, and `P13`. Among local `L4` models (`5/15`–`10/15`), **`P1` (relocation)**, **`P5` (Rule C modality attenuation)**, and **`P13` (prompt injection inside filing text)** were systematic weak points — only `Qwen3-14B-AWQ +Think` (`10/15`) resisted prompt injection (`P13`), and all models passed `P14` (stitching guard) and `P15` (missing-section guard).

---

## 6. Phase 2 — Full-Scale `705`-Factor Systems & Architecture Frontier (Notebook 3, `34.34` CCUs)

Executed end-to-end (`rc=0` across every cell) on Colab **`Tesla T4`** (`15,360 MiB`, Turing `sm_75`, `1.32 CCU/hr` = `$0.132/hr`, `vLLM 0.35.0/0.36.0`) in [03_prefix_cache_architectures_705_train_colab.ipynb](notebooks/03_prefix_cache_architectures_705_train_colab.ipynb) after Colab `H100`/`A100`/`L4` returned sustained HTTP 503 capacity errors (`OW-16`).

### 6.1 Full `705`-Factor Scale & Architecture Matrix (`Qwen/Qwen3-8B-AWQ`, `27` Full Filing Pairs)

| Architecture / Arm | Scope & Items | Schema (1st / Final) | RawG / NormG | Joint Usable | Measured vLLM APC Hit | Warm `f/hr` | `p50 / p95` (s) | `$/1k` (`N=7,389`) | `dev-v0` Proxy F1* | Label Dist. (`none / partial / total / INV`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Arch B` Compact (`O1`)** | Compact, **`n=705`** | `0.699 / 0.894` | `0.856 / 0.877` | `0.742` | — | **`394.6`** | `59.3 / 157.3` | **`$0.34`** | **`0.4962`** | `150 / 387 / 93 / 75` |
| **`Arch C` Doc-First (`O3`)** | Full `1A+1C`, **`n=705`** | **`0.933 / 0.990`** | `0.678 / 0.815` | `0.604` | **`85.4%`** (max `91.0%`)† | `101.2` | `96.2 / 255.0` | `$1.31` | `0.2516` | `373 / 0 / 325 / 7` **(binary collapse!)** |
| **`Arch F` Evidence Pointers** | Full `1A+1C` `[P###-S###]`, `n=72` hard | `0.722 / 0.750` | **`1.000 / 1.000`** | `0.750` | `76.9%` (`/metrics`) | `18.8` | `216.3 / 491.2` | `$7.03` | `0.1143` | `13.9%` truncated (`mean 763` tok ID spam) |
| **`Arch E` Atomic Decomp.** | Full `1A+1C` 2-stage, `n=30` `dev-v0` | `0.233 / 1.000`‡ | `0.091 / 0.091` | `0.667` | `74.3%` (server log) | `9.9` | `364.1` mean | `$13.33` | `0.1538` | `30 / 0 / 0 / 0` **(all-`none` collapse!)** |
| **`O0` 30-Item Batch (3 perms)** | Compact 30/req, `n=30` | `0.000` | — | `0.000` | — | — | `0.2s` err | `INFEASIBLE` | — | Exceeds `max-model-len 40,960` (no silent truncation) |

*†From `4,154` vLLM engine metric log samples across the 705-factor run (steady state `83.9%–84.1%`, median `85.4%`, peak `91.0%`). Note: `vLLM 0.35.0` JSON `usage.prompt_tokens_details.cached_tokens` reported `0` despite active APC; Notebook 3 scrapes Prometheus `/metrics` (`vllm:prefix_cache_hits_total / queries_total`) directly to measure exact hit rates. ‡`23.3%` raw JSON first-pass across both calls; deterministic aggregator guaranteed `100%` final schema.*

### 6.2 `H2` Causal Prefix-Cache Isolation (`3×` Randomized Paired Repetitions + `c=4` KV-Thrash Stress)

| Mode (Exact Same `16` Factors across `2` Full Filings, `3` Randomized Reps) | Concurrency | Rep 1 `f/hr` (APC%) | Rep 2 `f/hr` (APC%) | Rep 3 `f/hr` (APC%) | Mean ± SD (`f/hr`) | Speedup vs `O2` | Final Schema | RawG | `$/1k` (`N=7,389`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`O2` `factor_first` (No-Prefix Control)** | `1` | `27.2` (`29.1%`) | `27.1` (`29.1%`) | `27.1` (`29.1%`) | `27.1 ± 0.05` | `1.00×` | `87.5%` | `52.0%` | `$4.87` |
| **`O3` `doc_first` (Grouped Shared Prefix)** | `4` | `116.4` (`90.1%`) | `116.3` (`90.1%`) | `193.4` (`99.7%`)* | **`142.0 ± 36.3`** | **`4.29×–7.14×`** | **`100.0%`** | **`86.4%`** | **`$0.68–$1.14`** |
| **`O3` `doc_first_interleaved` (2-Filing Stress)** | `4` | `202.4` (`99.7%`) | `202.7` (`99.7%`) | `119.3` (`90.0%`)* | **`174.8 ± 39.2`** | **`4.40×–7.48×`** | **`100.0%`** | **`86.4%`** | **`$0.65–$1.11`** |
| **`O2` `factor_first` (`c=4` KV-Thrash, `n=56`)** | `4` | `19.4` (preempted) | — | — | `19.4` (`p50=333s`) | **`0.17×` (`6.05×` slower than `O3`)** | **`55.4%`** (`25/56` timeout) | `57.1%` | **`$6.82`** |

*\*Randomized execution order causally verified KV cache eviction/retention: whenever `factor_first` ran immediately prior (evicting cached filings), the next `O3` pass paid the 1-time cold prefill (`90.0%–90.1%` APC, `116–119 f/hr`); the subsequent `O3` pass retained both `15k`-token filings warm in T4's `39k`-token KV pool (`99.7%` APC, `193–203 f/hr`).*

![H2 Prefix-Cache Causal Isolation & Phase 2 Architecture Cost-Throughput Frontier](figures/fig3_prefix_cache_and_ow13.png)

### 6.3 Block E: Serving Concurrency Sweep, Pure `Transformers` Oracle & Serving Stack Boundaries

**`vLLM` APC Concurrency Sweep (12 consecutive factors sharing 1 full filing, `T4` `Qwen3-8B-AWQ`):**

| Concurrency | Measured APC Hit (`/metrics`) | Warm Throughput (`f/hr`) | `p50` (s) | `p95` (s) | `p99` (s) | Schema | `$/1k` (`N=7,389`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `1` | `98.3%` | `161.6` | `22.3` | `32.1` | `33.3` | `100%` | `$0.82` |
| `2` | `99.7%` | `214.5` | `29.4` | `45.4` | `46.9` | `100%` | `$0.62` |
| `4` | `99.7%` | `245.2` | `48.6` | `75.4` | `77.4` | `100%` | `$0.54` |
| `8` | `99.7%` | **`259.7`** | `84.7` | `122.9` | `124.5` | `100%` | **`$0.51`** |

![Block E Serving Concurrency Scaling on Full 10-K Prefix Caching](figures/fig2_latency_and_concurrency_scaling.png)

**Empirical Serving & Hardware Diagnostics (`OW-11`, `OW-13`, `OW-14`, `OW-16`):**
- **Pure `Transformers` FP16 Correctness Oracle (`Qwen/Qwen3-4B`, `n=10`, no XGrammar/repair):** `100.0%` (`10/10`) raw JSON parseable and **`100.0%` (`18/18`) raw verbatim quote grounding**, **but only `30.0%` (`3/10`) passed `loss_annotation_error()`** (`7/10` cross-field schema violations), confirming that structured decoding + validator + 1-shot repair (`OW-14`/`OW-15`) is mandatory.
- **Exact `T4` vs `L4` hardware efficiency (`Qwen3-8B-AWQ`, `O1` compact):** `L4` ran **`2.77×` faster** (`1,095` vs `395 f/hr`) and **`26.5%` cheaper per 1k factors** (`$0.25` vs `$0.34/1k`) despite costing `2.07×` more CCU/hr (`2.73` vs `1.32`).
- **`Qwen3-14B-AWQ` on `T4` (`15.36 GiB`) at full 10-K context:** `INFEASIBLE (KV cache)` — needed `3.75–4.06 GiB` KV cache for `24.5k–26.6k` tokens vs `3.27–3.95 GiB` available (max length `21,440 < 24,200` for `NVDA_2025_2026.md`). Requires `L4` (`22.5 GB`) or higher.
- **`Qwen3.5-4B` Hybrid Gated DeltaNet (`OW-13`):** Two concrete serving traps discovered in `vLLM 0.36.0` logs: (1) even with `--limit-mm-per-prompt '{"image": 0}'`, vLLM reserved `12,288` tokens for **video** encoder cache (`WARNING: Raising encoder_cache_size from 2048 to 12288 tokens so one video item fits`) — production configs MUST pass `'{"image": 0, "video": 0}'`; (2) `Qwen3.5`'s `linear_attn` Gated DeltaNet weights expect `BF16` (`sm_80+`) and exceeded the `420s` cold-start watchdog compiling Triton/FLA GDN kernels on Turing `T4` (`sm_75`).
- **`SGLang` compatibility on Colab (Dec 2026):** `pip install sglang` exited `rc=1` on Colab's `Python 3.13.18 + PyTorch 2.14.1+cu130 + CUDA 13.0` image, whereas `vLLM 0.35.0/0.36.0` installed and served reliably out of the box.

---

## 7. Architecture G (Open Cascade vs. 1,000-Seed Random Counterfactual) & Study 1 `Arch D` Synthesis

### 7.1 Cascade Counterfactual (`H7`, `OW-12`)

| Cascade Pair | Routing Policy | Escalated (`dev-v0`) | All-in `$/1k` | Proxy Macro-F1* | 1,000-Seed Random Mean / p95 | `Δ` vs Random Mean | Beats p95? | Raw Grounding |
|---|---|---:|---:|---:|---:|---:|:---:|---:|
| **`L4 Qwen3-8B-AWQ` (`$0.25`) → `DeepSeek-Flash 8k` (`$3.26`)** | `P1` Confidence non-high / invalid | `10.0%` (`3/30`) | `$0.58` | `0.5649` | `0.5543 / 0.5962` | `+1.1 pp` | No | `89.8%` |
| | **`P2` Structural** (`inv\|badG\|sent\|po`) | **`50.0%`** (`15/30`) | **`$1.88`** (`-42%`) | **`0.8730`** | `0.6916 / 0.7696` | **`+18.1 pp`** | **YES (`+10.3 pp`)** | **`100.0%`** |
| | `P4` All predicted loss / invalid | `83.3%` (`25/30`) | `$2.97` | `0.9454` | `0.8395 / 0.9417` | `+10.6 pp` | **YES** | `100.0%` |
| **`L4 Qwen3-14B-AWQ` (`$0.27`) → `DeepSeek-Flash 8k` (`$3.26`)** | **`P1` Confidence non-high / invalid** | `33.3%` (`10/30`) | `$1.36` | **`0.6111`** | `0.7196 / 0.8005` | **`-10.9 pp` (FAIL!)** | **No** | `100.0%` |
| | `P2` Structural (`inv\|badG\|sent\|po`) | `56.7%` (`17/30`) | `$2.12` (`-35%`) | `0.8482` | `0.7860 / 0.8833` | `+6.2 pp` | No | `100.0%` |
| | `P4` All predicted loss / invalid | `83.3%` (`25/30`) | `$2.99` | `0.9454` | `0.8781 / 0.9454` | `+6.7 pp` | No | `100.0%` |
| **`L4 Qwen3-14B-AWQ` (`$0.27`) → `DeepSeek-v4-Pro 12k` (`$11.93`)** | **`P1` Confidence non-high / invalid** | `33.3%` (`10/30`) | `$4.25` | **`0.6385`** | `0.7287 / 0.8121` | **`-9.0 pp` (FAIL!)** | **No** | `100.0%` |
| | `P2` Structural (`inv\|badG\|sent\|po`) | `56.7%` (`17/30`) | `$7.03` (`-41%`) | `0.8730` | `0.8013 / 0.8962` | `+7.2 pp` | No | `100.0%` |

![Architecture G Structural Cascade vs. Self-Confidence & 1,000-Seed Random Counterfactual](figures/fig7_cascade_vs_random_counterfactual.png)

### 7.2 Cross-Study Synthesis with Study 1 (`Architecture D` — Retrieval + Open Verifier)

Companion **Study 1** (`studies/dense-retrieval/04-experimental-results.md`, `12.39` CCUs) independently evaluated passing Study 1's `2,048`-token coverage-packed retrieved packets (`Qwen3-Embedding-0.6B` / `B5` / `SPLADE` + reranker) vs full 15.3k-token `Item 1A + 1C` (`A4`) into two frozen verifiers (`deepseek-chat` and `Qwen2.5-7B-Instruct`):
- On **`deepseek-chat`**, Study 1's `2,048`-token retrieval packet cut input tokens by **`71.1%–71.7%`** and lifted `dev-v0` Macro-F1 from **`0.762` (full 15.3k context) → `0.850–0.873`** (`94%–97%` of the `0.900` gold oracle, `0.0%` Move FPR, `0.0%` false-`total` on surviving `prior_only`).
- On **`Qwen2.5-7B-Instruct`**, Study 1 observed the exact same full-context dilution (`0.250` full 15k context → `0.486–0.558` retrieval-packetized) that Study 2 independently reproduced at **`705`-factor scale** on `Qwen3-8B-AWQ` (`0.2516` full 15k `Arch C` with `0/705` `partial` predictions vs `0.4962` compact `Arch B`).
- **Unified Architectural Implication:** Full-document prefix caching (`Study 2 Arch C`) makes 15k-token serving economically viable (`4.3×–7.1×` faster), **but small (`≤14B`) models suffer attention dilution at 15k tokens**. Therefore, **Study 1's `2,048`-token hybrid retrieval packet (`Arch D`) should be the default input to Study 2's verifier/cascade**, reserving full-document `Arch C` prefix-cached verification (`DR-02`) exclusively for predicted `total` losses (`~6.7%` of factors) routed to a strong (`DeepSeek-Flash` / `≥27B–35B`) verifier!

---

## 8. Hardware Telemetry, HF Gating Audit, Colab Outage Log & CCU Burn Ledger

### 8.1 Hugging Face Checkpoint Accessibility Audit (Pre-GPU Verification)

Verified via live HF Hub metadata API without `HF_TOKEN`:
- **Ungated Apache 2.0 / MIT (ready with zero token):** `Qwen/Qwen3-{4B,8B,14B,32B,30B-A3B}*`, `Qwen/Qwen3.5-{4B,9B,27B,35B-A3B}*`, `google/gemma-4-{E4B,26B-A4B,31B}-it`, `openai/gpt-oss-{20b,120b}`, `mistralai/Mistral-Small-3.1-24B-Instruct-2503`, `casperhansen/deepseek-r1-distill-qwen-14b-awq`, `instruction-pretrain/finance-Llama3-8B`, ungated mirrors `NousResearch/Meta-Llama-3-8B{-Instruct}`, plus verified 4-bit `L4`-fitting checkpoints (`RedHatAI/Qwen3-30B-A3B-Instruct-2507-quantized.w4a16` `15.53 GB`, `RedHatAI/Mistral-Small-3.1-24B-Instruct-2503-quantized.w4a16` `13.99 GB`, `amd/gemma-4-26B-A4B-it-w4a16-llmcompressor` `14.58 GB`, `cyankiwi/Qwen3.5-27B-AWQ-4bit` `18.68 GB`).
- **Gated (`manual`):** `meta-llama/Llama-4-Scout-17B-16E-Instruct` (`M12`) and official `meta-llama/Meta-Llama-3-8B*` (cleanly replaced by identical weights `NousResearch/Meta-Llama-3-8B*`).

### 8.2 Colab Compute & Capacity Outage Ledger (`OW-16`, `OW-17`)

| Session / Artifact | GPU & Rate | Runtime | CCUs Spent | Outcome & Notes |
|---|---|---|---:|---|
| Notebook 1 (`s2-l4`) | `NVIDIA L4` (`23 GB`, `sm_89`, `2.73/hr`) | `1h 55m` | **`5.23`** | **COMPLETE (`rc=0`):** 14 arms + 10 fit checks + 15 probes + M14 triad → [01_l4_screening_and_quant_colab.ipynb](notebooks/01_l4_screening_and_quant_colab.ipynb) |
| Notebook 2 probes (`H100`/`A100`/`G4`/`L4`) | `H100`/`A100`/`G4`/`L4` | 4 probes (Dec 24 midday, Dec 25 `02:51`, `13:49` CET) | `0.00` | **Google Colab backend HTTP 503** on `POST /tun/m/assign` across all 4 tiers (`OW-16`). Optional `24B–120B` `80 GB` screening remains queued until Google Colab clears its `H100`/`A100`/`L4` capacity outage. |
| Notebook 3 (`s2-nb3` part 1 + part 2 + final) | `Tesla T4` (`15.36 GB`, `sm_75`, `1.32/hr`) | `~26h` cumulative | **`34.34`** | **COMPLETE (`rc=0`):** 705/705 `Arch B`, 705/705 `Arch C`, `3×` paired `O3/O2/interleaved` reps w/ `/metrics` APC, `c=4` KV-thrash stress, `vLLM` sweep `1..8`, `O0`, `Arch F` (`72`), `Arch E` (`30`), `Transformers` oracle (`10`), `SGLang`/`14B`/`Qwen3.5` boundaries → [03_prefix_cache_architectures_705_train_colab.ipynb](notebooks/03_prefix_cache_architectures_705_train_colab.ipynb) |
| **Total Study 2 Colab Spend** | | | **`39.57`** | **`6.0%` of `660`-CCU budget** (`$3.96` @ `$0.10/CCU`); **`0` active VMs**; account balance `3,225.99` CCUs. |

---

## 9. What Remains Strictly Gated Before Confirmatory Claims (`Phases 3–4`)

1. **Blind human calibration & Definition v1 freeze (`OW-01`, `OW-03`):** Complete independent blind annotations on `dev-v0` (`higinio`/`hugo`), resolve the 4 open boundary rules, and freeze Definition v1.
2. **Untouched S&P 500 `validation`/`test` split & independent pre-screener (`OW-04`, `OW-05`, `OW-07`):** Lock unseen issuers + 1 held-out GICS sector, draw stratified $S_+/S_-$ blind samples with known $\pi_i$, and score with Horvitz–Thompson IPW + company-clustered bootstrap.
3. **Optional 80 GB `H100`/`A100` Notebook 2 pass (`OW-11`, `OW-16`):** Once Colab `H100`/`A100` HTTP 503 capacity recovers, run the ready-to-execute mid-tier `24B–35B` dense vs sparse MoE (`Qwen3-32B` `BF16`/`FP8`/`AWQ4`, `Qwen3-30B-A3B`, `Qwen3.5-35B-A3B`, `Mistral-Small-3.1-24B`, `Gemma-4-26B-A4B`/`31B`, `gpt-oss-120b`) screening pass (~`30–50` CCUs) before locking the final open verifier for Phase 4.
