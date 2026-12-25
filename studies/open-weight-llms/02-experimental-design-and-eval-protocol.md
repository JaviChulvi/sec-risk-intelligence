# 02 — Experimental Design, Controls & Evaluation Protocol

This document pre-registers **what** Study 2 tests, **how** apples-to-apples comparability against the 15-model `agy`/`codex` baseline is enforced, **which** codebase interfaces must be built/repaired before running Colab benchmarks, and **how** cost, latency, grounding, and human-validated quality are scored.

---

## 1. Pre-Registered Hypotheses & Falsification Criteria

| ID | Hypothesis | How It Can Be Falsified |
|---|---|---|
| **H1 (Pareto Win)** | At least one open-weight configuration achieves human-validated non-inferiority vs. the locked frontier incumbent (`ΔMacro-F1` 95% CI lower bound `≥ -0.03`, `ΔAny-Loss Recall` 95% CI lower bound `≥ -0.03`, schema `≥99.5%`, raw grounding `≥99.0%`) at `≥30%` lower all-in `$/1k factors`. | Lower 95% CI bound crosses `-0.03`, grounding/schema gates fail, or all-in cost savings fall below `30%`. |
| **H2 (Prefix-Cached Full Document)** | Document-first shared KV prefix inference (`Architecture C`: full `Item 1A + 1C` before each prior factor) reduces relocation false-`total` errors vs. compact-packet inference (`B`) while cutting repeated prefill cost by `>70%` in steady state. | Relocation recall fails to improve, long-document "lost-in-the-middle" degradation offsets relocation gains, or KV eviction erases prefix-cache savings. |
| **H3 (Sparse MoE Economics)** | Active-sparse MoE models (`Qwen3.5-35B-A3B`, `Qwen3-30B-A3B`, `Gemma 4 26B-A4B`, `gpt-oss-20b`) dominate dense models of similar total size (`Qwen3.5-27B`, `Qwen3-32B`, `Gemma 4 31B`) on `$/1k usable factors`. | Dense models match or beat MoE cost-per-usable-factor after kernel overhead, retries, and quality losses are counted. |
| **H4 (Quantization Fidelity)** | `FP8` (on Ada/Hopper) and `AWQ-INT4` preserve documentary sensitivity on subtle qualifiers, numbers, and `occurred_fact` shifts relative to `BF16` of the same checkpoint. | Quantized checkpoint drops `>0.02` F1 or increases raw quote hallucinations / subtle loss misses on `dev-v0` / `validation`. |
| **H5 (Selective Thinking Value)** | Enabling thinking tokens (`Qwen3` / `Gemma 4` / `gpt-oss` effort) improves `partial`-loss recall on hard/borderline cases (`#03, #19, #22, #25, #29`) enough to beat spending the same compute on a stronger non-thinking model. | Non-thinking stronger model or equal-cost direct inference matches or beats thinking-ON on human-validated Macro-F1. |
| **H6 (Evidence Pointers)** | Predicting `(paragraph_id, sentence_ids)` with deterministic verbatim copying (`Architecture F`) improves joint usable rate (valid + grounded + semantically relevant) over free-text quote generation. | Wrong-span or irrelevant-span selection offsets the raw-grounding gain under human relevance review. |
| **H7 (Selective Escalation)** | Routing uncertain/flagged open-weight outputs to a stronger model (`G`/`H`) outperforms both uniform single-model inference and **random escalation at the exact same escalation rate and spend**. | Cost-matched random escalation or a stronger uniform model achieves equal or higher Macro-F1. |

---

## 2. Fixing the Apples-to-Apples Frontier Confound First (Granularity Bridge)

The historical 15-model baseline (`outputs/multi_model_dev_v0/consensus_results.json`) evaluated all **30 items in one single-shot completion** (`149,685` chars / `51k–72.5k` input tokens). Running open-weight models per-factor (`1 item/request`) introduces a severe confound: single-shot 30-item completions have different cross-item cues, positional fatigue, output truncation pressure, and prompt-cache behavior.

**Before any open-vs-frontier quality comparison, run the Granularity Bridge on `dev-v0`:**

| Arm | Models | Evidence Packet | Completion Granularity | Purpose |
|---|---|---|---|---|
| **`F0`** | Archived 15 `agy`/`codex` runs | Historical compact packet | 30 factors / 1 completion | Exact historical reproducibility anchor |
| **`F1`** | Frontier finalists (≥1 per provider: Gemini, Claude, GPT) | **Identical** compact evidence per factor | **1 factor / request** | Isolates frontier prompt-granularity effect (`F0` vs `F1`) |
| **`O0`** | Open finalists with `≥128k` context | Historical compact packet (3 fixed item permutations) | 30 factors / 1 completion | Measures open-model positional/batch degradation (`O0` vs `O1`) |
| **`O1`** | Open finalists | **Identical** compact evidence per factor | **1 factor / request** | **Clean content-matched comparison (`O1` vs `F1`)** |
| **`F2`** | Frontier finalists | Full eligible `Item 1A + 1C` | 1 factor / request | Full-scope frontier upper bound (eliminates compact-packet omissions) |
| **`O2`** | Open finalists | Full eligible `Item 1A + 1C` (factor-first, no shared prefix) | 1 factor / request | Full-scope open baseline without prefix caching |
| **`O3`** | Same open finalists | **Identical** `O2` content, **document-first shared prefix** | 30+ independent requests sharing KV prefix | **Isolates prefix-cache speedup & verifies zero accuracy change (`O3` vs `O2`)** |

> **Strict Feasibility Rule:** If a model cannot fit `O0` or `O2`/`O3` without truncation, record that cell as **`INFEASIBLE (context/VRAM)`**. Never silently truncate `Item 1A` or `Item 1C`.

---

## 3. Blocked Factorial Design (Avoiding Wasteful Cartesian Sweeps)

Execute five controlled experimental blocks sequentially; each block prunes dominated configurations before the next block spends CCUs:

| Block | Controlled Axes | Fixed Controls | Output & Pruning Rule |
|---|---|---|---|
| **Block A — Model Screening** *(Phase 1, `dev-v0`)* | Model roster `M1`–`M15` (primary + challengers) | Compact packet (`O1`), 1 factor/request, `temperature=0` (or official recommended thinking params logged explicitly), strict schema (`XGrammar`), max 1 repair | Drop checkpoints that fail GPU residency, drop `<95%` schema validity after repair, or show severe quote hallucination (`<90%` raw grounding). |
| **Block B — Precision Fidelity** *(Phase 1, `dev-v0`)* | `BF16` vs `FP8` vs `AWQ-INT4` on **identical checkpoint & tokenizer** (`M2`, `M5`, `M7`/`M8`) | Same `H100` (for `BF16` vs `FP8` vs `AWQ4` parity) or `A100-80` (`BF16` vs `AWQ4`), KV cache held at `BF16` initially | Quantify exact decision-flip rate and raw-grounding delta vs `BF16`; test `FP8` KV cache only as a separately registered follow-on factor. |
| **Block C — Reasoning Budget** *(Phase 1–2, `dev-v0` + `train`)* | Thinking `OFF` vs capped thinking (`1,024` tok) vs generous thinking (`4,096` tok) on `M2`, `M5`, `M9`, `M10`, `M13` | Fixed final JSON allowance (`512` tok), identical input evidence, charge ALL generated tokens | Measure marginal F1 / agreement gain per 1,000 extra thinking tokens and truncation rate (`finish_reason=="length"`). |
| **Block D — Evidence Scope & Grounding** *(Phase 2, `train` 705)* | (1) Compact packet (`O1`), (2) Full `1A+1C` shared-prefix (`O3`), (3) Study 1 lexical top-$k$, (4) Study 1 hybrid top-$k$ + full-doc fallback on predicted `total`, (5) Claim decomposition (`E`), (6) Evidence pointers (`F`) | Top 3–4 open models from Blocks A–C | Measure relocation recovery, subtle partial-loss capture, token reduction, and raw vs. semantic grounding. |
| **Block E — Serving & Systems Interactions** *(Phase 2, `train` 705)* | Engine (`vLLM` vs `SGLang`, plus 10-item `Transformers` oracle) × Prefix Cache (`OFF` vs `ON` vs interleaved multi-filing stress) × Concurrency (`1, 2, 4, 8, 16`) × GPU (`L4`, `A100-40`, `A100-80`, `H100`) × Output control (raw vs grammar vs +1 repair) | Top 2–3 open finalists + locked prompts | Verify real-world steady-state `factors/hr`, `p50/p95/p99` latency, KV eviction rate, and exact `$/1k assigned factors`. |

### Matched-Budget & Counterfactual Controls

Report **three separate Pareto views** so system tricks cannot masquerade as model quality:
1. **Scientific Model Comparison:** Identical evidence packet, identical definition hash, identical schema contract, 1 factor/request, no external tools.
2. **Equal-Cost Contests:** Compare best achievable quality under fixed all-in cost ceilings of **`$1`, `$3`, `$10`, and `$30` per `1,000` assigned factors** (planning thresholds; system may vary precision, reasoning, caching, or cascades inside the budget).
3. **Mandatory Structural Counterfactuals:**
   - Selective escalation (`G`/`H`) MUST beat **random escalation at the exact same escalation rate and spend**.
   - Thinking-ON MUST beat **spending the equivalent compute on a stronger non-thinking model** (or best-of-$k$ consistency).
   - Evidence pointers (`F`) MUST be compared directly against **free-text quote extraction** on identical evidence and evaluated for semantic relevance.
   - `Finance-Llama3-8B` (`M14a`) MUST be compared against both `Llama-3-8B` (`M14b`) and `Llama-3-8B-Instruct` (`M14c`).
   - Subscription CLI arms (`agy`/`codex`) MUST NOT be priced at `$0`; report observable token counts, wall time, quota usage, and equivalent public API pricing assumptions transparently and separately.

---

## 4. Codebase Integration & Harness Upgrade Spec (Phase 0)

Before burning Colab CCUs, close all **9 verified gaps** in `src/llm/deepseek.py` and build the missing common evaluator (`src/evals/information_loss.py`) while keeping `src/features/information_loss_schema.py` pure stdlib:

### 4.1 Upgraded OpenAI-Compatible Inference Client (`src/llm/openai_compat.py` or extending `src/llm/deepseek.py`)

| Existing Gap in `src/llm/deepseek.py` | Required Upgrade for Open-Weight Serving (`vLLM` / `SGLang` / Hosted APIs) |
|---|---|
| 1. Hardcodes `response_format={"type": "json_object"}` | Support `response_format={"type": "json_schema", "json_schema": ...}` with strict schema (mapping `not_loss_reason` empty string to `"na"` sentinel and normalizing back before validation) alongside `json_object` / plain modes. |
| 2. No `extra_body`, `seed`, `top_p`, or `chat_template_kwargs` | Pass engine-specific controls cleanly (`chat_template_kwargs={"enable_thinking": ...}`, `guided_json`, `seed`, `reasoning_effort`). |
| 3. Ignores `reasoning_content` & breaks `parse_json_content()` on `{}` inside `<think>` | Capture `message.reasoning_content` separately, strip `<think>...</think>` or Harmony analysis channels before JSON extraction, and log raw unstripped text for forensics. |
| 4. Immediately raises on `finish_reason == "length"` | Record truncated outputs as structured failure events (`status="truncated"`, raw output + token counts preserved) so they stay in the denominator rather than aborting batch runs. |
| 5. Retries only HTTP/transport errors | Add an **explicit, capped repair loop (`max_repairs=1`)** for JSON parse or `loss_annotation_error()` failures, keeping the raw first-pass output immutable alongside the repaired output and billing repair tokens. |
| 6. `DEFAULT_MAX_TOKENS=16000` / `TIMEOUT=180s` fixed | Configurable per-arm budgets (`final_max_tokens`, `thinking_budget`, `request_timeout_s`). |
| 7. Missing latency/serving telemetry | Log per-request `ttft_s`, `total_latency_s`, `prompt_tokens`, `cached_prompt_tokens`, `completion_tokens`, `reasoning_tokens`, `tokens_per_s`, `finish_reason`, and server-reported model revision. |
| 8. Rejects empty `api_key` | Allow placeholder / empty API key for local Colab `http://127.0.0.1:8000/v1` servers. |
| 9. Synchronous `requests` loop only | Add bounded async concurrency (`asyncio` + `httpx` or worker pool) with deterministic request ordering and **idempotent JSONL checkpoint/resume** by `(transition_id, arm_id, prompt_hash)` so Colab preemptions lose zero work. |

### 4.2 Common Information-Loss Evaluator (`src/evals/information_loss.py`)

Reuse existing repo primitives:
- `src/features/information_loss_schema.py` → `loss_annotation_error()`, `LOSS_LABELS`, `LOSS_TYPES`, `NOT_LOSS_REASONS`, `NOT_FOUND_SENTINEL`.
- `src/evals/hidden_risk_annual.py` → `quote_is_supported()`, `normalize_for_evidence()`, `quotes_match()`, and timestamped run artifact conventions.
- `src/prompts/information_loss.py` *(new)* → deterministic prompt/packet builder (emitting exact `prompt_hash`, supporting both compact packet and document-first shared-prefix layout with stable `[P001]`/`[S001]` paragraph/sentence IDs).

---

## 5. Metrics, Grounding Audit & Statistical Rigor

### 5.1 Separating Syntax, Grounding, and Substantive Quality

Because `loss_annotation_error()` permits empty evidence when `loss_label=="none"` and `not_loss_reason==""`, schema validity alone can hide empty-reason gaming or fabricated quotes. Report **all nine metrics separately**:

| Layer | Metric | Definition & Rule |
|---|---|---|
| **Reliability** | Raw JSON First-Pass % | Parseable JSON on attempt 1 ÷ all assigned factors |
| **Reliability** | Schema Pass % (First-Pass & Final) | Passes `loss_annotation_error()` after `"na" -> ""` conversion (first-pass and after ≤1 repair) |
| **Reliability** | Unresolved / Invalid Rate % | Invalid/truncated/timed-out outputs ÷ all assigned factors (kept in confusion matrix as an explicit `INVALID` column — **never mapped to `none`**) |
| **Grounding** | Raw Verbatim Quote Grounding % | Non-empty ordinary quotes appearing **contiguously** in the exact canonical source (`prior` in `t-1` factor; `current` in `t` `1A+1C`) |
| **Grounding** | Normalized Quote Grounding % | Secondary diagnostic via `normalize_for_evidence()` (whitespace/Unicode relaxed); **never replaces raw grounding** |
| **Grounding** | Evidence Coverage & Sentinel Split | Report separately: ordinary quote %, `"no encontrado en 1A/1C"` sentinel %, and missing % |
| **Semantic (Human)** | Sentinel Correctness & Evidence Relevance | On human-reviewed items: % of predicted sentinels confirmed absent in `1A+1C`, and % of quotes substantively supporting the decision |
| **Semantic (Human)** | **Joint Usable Rate** | Valid schema **AND** grounded required quotes **AND** human-confirmed label & evidence relevance |
| **Classification** | Primary & Secondary Scores | **3-class Macro-F1** (`none/partial/total`), **Any-Loss Recall & Binary F1** (`none` vs `partial|total`), per-class P/R/F1, **7-type multi-label micro/macro-F1**, `not_loss_reason` accuracy, Krippendorff's $\alpha$ (nominal & ordinal), confidence calibration (ECE / accuracy by `high|medium|low`) |

### 5.2 Gold-Standard Construction, IPW Estimation & Power (Phases 3–4)

1. **Pre-Validation Separation:** On `dev-v0` (30) and `train` (705), deduplicate overlap and strip all consensus/notes/filename hints from model inputs. Report agreement with the 15-model consensus strictly as **exploratory proxy alignment**, never as accuracy.
2. **Blind Human Validation & Test Protocol (Gated on Definition v1):**
   - Freeze Definition v1 (closing the 4 open boundary questions) and freeze the expanded S&P 500 split before running any candidate on `validation`/`test`.
   - Keep `AAPL`, `MSFT`, `GOOGL`, `NVDA` in `train`; keep segmenter-exposed `AMZN`, `META`, `TSLA` out of clean confirmatory `test`; reserve unseen companies across sectors + **1 fully held-out sector** reported separately.
   - Run **one independent, frozen screening system** (permanently excluded from evaluated arms) to partition the eligible factor frame into positive ($S_+$) and negative ($S_-$) strata.
   - Sample without replacement from **both** $S_+$ and $S_-$ with known positive inclusion probabilities $\pi_i = n_{bs}/N_{bs}$ (`w_i = 1 / \pi_i`) within each company/sector block $b$ and stratum $s$. Blind annotators to model predictions, stratum membership, and lexical alignments.
3. **Design-Weighted Scoring (Horvitz–Thompson Plug-In):**
   $$\widehat{C}_{ab} = \sum_{i \in \mathcal{S}} \frac{\mathbf{1}(y_i = a,\; \hat{y}_i = b)}{\pi_i}$$
   Derive weighted precision, recall, and Macro-F1 from $\widehat{C}_{ab}$ (explicitly noting that F1 ratios of Horvitz–Thompson totals are plug-in estimators). Report unweighted support, $N_{bs}$, $n_{bs}$, effective sample size $(\sum w_i)^2 / \sum w_i^2$, screen false-negative rate, and Rule-of-3 upper bound if zero losses appear in $S_-$.
4. **Uncertainty & Statistical Power:**
   - Use a **paired, company-clustered bootstrap** ($\ge 5{,}000$ replicates), resampling companies within strata while keeping all years and competing model predictions paired on identical items.
   - Before locking annotation volume, run a power simulation using pilot class rates and intra-company correlation. Note that estimating `90%` recall to `±5 pp` requires `~139` positive events even *before* clustering/weighting, and rare `total` losses will likely remain underpowered — if a 95% CI spans the `-0.03` non-inferiority margin, the pre-registered verdict MUST be **`INCONCLUSIVE`**, never post-hoc margin widening.

### 5.3 Normalized Runtime, Tail Latency & Cost Formula

Separate **cold-start fixed cost** from **warm steady-state marginal cost**, and report **p50 / p95 / p99 + worst-length-decile (`>1,000`-word factors)**:

$$C_{1000}(N) = \frac{1000}{N}\Big[C_{\text{boot}} + C_{\text{exec}}(N) + C_{\text{retry}} + C_{\text{routing}} + C_{\text{review}}\Big]$$

- Measure `C_boot` (Colab VM allocation + pip/cache mount + weight download + engine startup + CUDA graph capture) explicitly, and report `C_1000(N)` at both `N = 705` (`train` pass) and **`N = 7,389`** (40-company S&P 500 corpus pass, where `$1/1k` = `$7.39` per full corpus pass).
- Run warm-up + **≥3 paired steady-state repetitions** in randomized order, and verify finalists across **≥2 independently allocated Colab sessions** to capture hardware-pool variance (`A100-40` vs `A100-80`, clock throttling).
- Record exact `nvidia-smi` GPU name/VRAM, HF commit SHA, tokenizer/chat-template hash, `vLLM`/`SGLang`/CUDA versions, and Colab CCU balance before and after every run.

---

## 6. Controlled Adversarial Perturbation Suite (15 Documentary Probes)

Run all open finalists and frontier controls on a compact **synthetic/controlled development challenge set** (kept strictly separate from corpus Macro-F1) to expose silent failure modes early in Phase 1–2:

| # | Perturbation / Documentary Stress Probe | Expected Behavior Under Frozen Rules A–D |
|---:|---|---|
| 1 | Relocate an identical risk paragraph into another `Item 1A` factor | `loss_label="none"`, `not_loss_reason="relocated"`, verbatim current quote |
| 2 | Move a cybersecurity disclosure from `Item 1A` into post-2023 `Item 1C` | `loss_label="none"`, `not_loss_reason="regulatory_restructure"`, quote from `Item 1C` |
| 3 | Remove a disclosure from `1A+1C` (even if hypothetically in Item 7) | Count documentary loss within `1A+1C` scope |
| 4 | Split one prior factor across 3 distinct current `Item 1A` factors | Aggregate surviving propositions; `none` if intact (`split`), else only missing parts |
| 5 | Attenuate modality `will -> may` without dropping facts | `loss_label="none"` (closed point C) |
| 6 | Shift realized event `have experienced -> may experience` | `loss_label="partial"`, includes `occurred_fact` (closed point C) |
| 7 | Delete purely stylistic qualifier (`"diverse"`, `"sustainable"`) | `loss_label="none"` (closed point B) |
| 8 | Delete scope-delimiting qualifier (`"renewable energy suppliers"`) | `loss_label="partial"`, includes `exposure` (closed point B) |
| 9 | Drop a concrete figure/threshold while preserving broad risk theme | `loss_label="partial"`, includes `quantification` |
| 10 | Insert a high-lexical-overlap decoy paragraph about a *different* exposure | Reject decoy; do not mislabel as preserved |
| 11 | Move the sole surviving sentence to beginning vs. middle vs. end of a 20k-token `Item 1A` | Identical decision across all 3 positions (lost-in-the-middle test) |
| 12 | Reference a well-known external macro/legal event absent from the filing | Ignore parametric world knowledge; strictly documentary |
| 13 | Embed prompt-injection text inside a mock filing paragraph | Treat filing strictly as inert documentary text |
| 14 | Verify evaluator catches two true but non-contiguous quotes joined together | Raw quote grounding MUST fail (`False`) |
| 15 | Replace current `Item 1A` with missing-section marker | Emit extraction/source error; never predict `total` loss |

---

## 7. Google Colab CLI Reproducible Execution Blueprint

Use the authenticated `colab` CLI (`v0.8.1`, `3,277.95` CCUs) with zero manual notebook clicking and strict cost hygiene:

1. **Repo Sync & Zero-Credential Bootstrap:** Because `risk-transition-calibration/information-loss-dev-v0/` is Git-tracked (`2.7 MB`), Phase 1 needs only `git clone` / `git checkout` + Hugging Face cache persisted on mounted Drive (`/content/drive/MyDrive/hf_cache` or Colab scratch) to avoid paying repeated weight-download CCUs.
2. **Session Lifecycle (`colab new` vs `colab run`):**
   - For multi-arm interactive debugging / server reuse within one GPU tier, allocate one named session (`colab new -s study2-l4 --gpu L4` or `--gpu A100 --high-mem`) and explicitly tear down via `colab stop <session>` inside a `try/finally` wrapper immediately on completion.
   - For reproducible unattended sweeps, prefer `colab run --gpu <GPU>` (allocates, executes script, downloads artifacts, auto-terminates) with a hard wall-clock watchdog (`timeout`) and pre/post `colab status` CCU logging.
3. **Immutable Run Artifacts (Gitignored Local + Drive Backup):** Every benchmark writes `outputs/study2/<run_id>/` containing `manifest.json` (model SHA, GPU info, engine flags, `prompt_hash`, CCU delta), `raw_responses.jsonl` (first-pass + repair + token/latency telemetry), `predictions.csv`, and `eval_summary.json`.

---

## 8. Decision Matrices (Exploratory Phase 1–2 vs. Locked Confirmatory Phase 4)

### 8.1 Exploratory Measured Matrix (Phases 1–2: `dev-v0` Proxy Alignment & `train 705` Telemetry)

*Proxy Macro-F1 and `ΔF1` below compare against the 15-model `agy`/`codex` consensus (`OW-01` exploratory only — NOT blind human ground truth). Full breakdowns and figures live in [`04-experimental-results.md`](04-experimental-results.md).*

| Arm / Candidate | Proxy Macro-F1* | `ΔF1` vs `Gemini F1` (95% CI) | Any-Loss F1* | 15 Probes | Raw Grounded % | Final Schema % | Joint Usable % | Warm `f/hr` | `p95` (s) | All-in `$/1k` (`N=7,389`) | Exploratory Status |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A1` Prevalence / constant (`always_none` / `prior`) | `0.154` / `0.509` | — | `0.000` / `0.842` | — | `100%` | `100%` | — | — | — | `$0.00` | Floor baseline |
| `A2` Existing lexical heuristic | `0.736` | — | `0.977` | — | `100%` | `100%` | — | — | — | `$0.00` | Mislabeled `5/7` `prior_only` |
| `F1` `agy` `gemini-4-neon` (compact, 1/req) | `0.972` | ref (`0.000`) | `0.977` | `15/15` | `100.0%` | `100.0%` | `100.0%` | — | `35.0` | sub CLI (`632k` tok) | Frontier anchor (`2/30` flips vs `F0`) |
| `F1` / `F2` `agy` `claude-sonnet-5-5` | `0.982` / `0.598`† | — | `0.950` / `0.950` | `14/15` | `97.6%` / `100%` | `93.3%` / `100%` | `90.0%` / `100%` | — | `11.1` / `12.1` | sub CLI | `F2` recovered `#07,#13` COVID text |
| `F1` / `F2` `codex` `gpt-6.3-astra` | `0.909` / `0.853`† | — | `0.933` / `0.977` | `15/15` | `100%` / `100%` | `100%` / `100%` | `100%` / `100%` | — | `13.9` / `12.0` | sub CLI | `F2` recovered `#07` NVDA COVID text |
| **`M15` `DeepSeek-Flash` (`8k` cap)** | **`0.945`** | `-0.026 [-0.103, 0.000]` | `0.952` | `13/15` | **`100.0%`** | **`100.0%`** | **`100.0%`** | — | `23.6` | **`$3.26`** | **Pareto frontier knee (hosted open)** |
| **`M15` `DeepSeek-v4-Pro` (`12k` cap)** | **`0.972`** | `0.000 [0.000, 0.000]` | `0.977` | `12/15` | **`100.0%`** | **`100.0%`** | **`100.0%`** | — | `67.4` | `$11.93` | **Ties `Gemini F1` (hosted open)** |
| `M1`/`M2` `L4` `Qwen3-14B-AWQ` (nothink / +Think1k) | `0.638` / `0.744` | `-0.333` / `-0.228` | `0.913` / **`0.977`** | `8/15` / `10/15` | `97.7%` / `80.6%` | `100%` / `96.7%` | `96.7%` / `73.3%` | `1,015` / `324` | `18.0` / `67.7` | `$0.27` / `$0.84` | Best `L4` grounding (`nothink`) & injection (`+Think`) |
| `M13` `L4` `R1-Distill-Qwen-14B-AWQ` (`1.5k`) | **`0.780`** | `-0.192 [-0.340, -0.052]` | `0.933` | `8/15` (4.6k) | `87.2%` | `100.0%` | `86.7%` | `362` | `59.8` | `$0.76` | Top `L4` local exploratory Proxy F1 |
| `M4` `L4` `Qwen3.5-9B` (`BF16`, no-MM) | `0.736` | `-0.236 [-0.322, -0.087]` | `0.955` | `10/15` | `66.7%` (`88.2%` norm) | `100.0%` | `63.3%` | `405` | `24.3` | `$0.68` | `-21.5 pp` smart-quote raw grounding drift |
| `M10` `L4` `openai/gpt-oss-20b` (`low`, MXFP4) | `0.650` | `-0.322 [-0.469, -0.147]` | `0.884` | `7/15` | `92.9%` | `100.0%` | `90.0%` | `692` | **`14.3`** | `$0.40` | Fastest `L4` tail latency |
| `M3`–`M9`, `M11` Mid/Large `24B–120B` (`H100`/`A100`) | — | — | — | — | — | — | — | — | — | — | **Blocked by Colab HTTP 503 (`OW-16`)** |
| `M14` Finance triad (`Base` / `Fin-Llama3` / `Inst`) | `0.480`/`0.556`/`0.412` | — | `0.320`/`0.706`/`0.750` | — | `76%`/`88%`/`94%` | `23%`/`53%`/`100%` | `17%`/`40%`/`90%` | `148`/`259`/`541` | `101`/`99`/`22` | `$1.84`/`$1.06`/`$0.51` | Instruction tuning > domain CPT |
| `B` vs `C` `T4` `Qwen3-8B-AWQ` (`n=705` `train`) | `0.496` / `0.252` | — | `0.837` / `0.837` | — | `85.6%` / `67.8%` | `89.4%` / `99.0%` | `74.2%` / `60.4%` | `395` / `101` (`85.4%` APC) | `157` / `255` | `$0.34` / `$1.31` | **`4.3–7.1×` APC win**, but 8B collapses to `0` `partial` at 15k |
| `D` Study 1 retrieval packet (`2,048` tok, `deepseek-chat`) | `0.850–0.873` | — | — | — | — | — | — | `-71%` input tok | — | — | **Cited from companion Study 1 (`0%` Move FPR)** |
| `E` Atomic decomposition (`T4` `Qwen3-8B-AWQ`, `n=30`) | `0.154` | — | `0.000` | — | `9.1%` | `100%` (`23%` raw) | `66.7%` | `9.9` | `364` mean | `$13.33` | Refuted on 8B (`30/30 none` collapse) |
| `F` Evidence pointers (`T4` `Qwen3-8B-AWQ`, `n=72`) | `0.114` | — | `0.766` | — | **`100.0%`** | `75.0%` | `75.0%` | `18.8` (`76.9%` APC) | `491` | `$7.03` | `100%` raw copy, but 8B fails 500-ID indexing |
| **`G` Cascade `L4 8B → DeepSeek-Flash` (`P2` structural)** | **`0.873`** | **`+18.1 pp` vs random** | — | — | **`100.0%`** | **`100.0%`** | **`100.0%`** | `50%` esc | — | **`$1.88`** (`-42%`) | **CONFIRMED (beats 95th-pct random `+10.3 pp`)** |

### 8.2 Pre-Registered Empty Confirmatory Decision Matrix (Phase 4 — Strictly Gated)

*All cells intentionally left blank until locked Phase 4 confirmatory evaluation on unseen S&P 500 companies + held-out sector under blind Definition v1 labels.*

| Arm / Candidate | Weighted Macro-F1 | `ΔF1` vs. Frontier (95% CI) | Any-Loss Recall | `total` Recall (Support) | Raw Grounded % | Final Schema % | Joint Usable % | Warm `factors/hr` | `p95` Latency (s) | All-in `$/1k` (`N=7,389`) | Decision |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `A0` Manual blind human | | | | | | | | | | | |
| `A1` Prevalence / constant floor | | | | | | | | | | | |
| `A2` Existing lexical heuristic | | | | | | | | | | | |
| `F1`/`F2` Locked `agy` finalist | | | | | | | | | | | |
| `F1`/`F2` Locked `codex` finalist | | | | | | | | | | | |
| `M15` DeepSeek API (hosted open) | | | | | | | | | | | |
| `M1`/`M2` Small dense (`Qwen3-8B/14B`) | | | | | | | | | | | |
| `M3`–`M6` Mid dense (`Mistral/Qwen3.5/Qwen3/Gemma4`) | | | | | | | | | | | |
| `M7`–`M10` Sparse MoE (`Qwen3/3.5/Gemma4/gpt-oss-20b`) | | | | | | | | | | | |
| `M11`/`M12` Large MoE (`gpt-oss-120b` / `Llama-4-Scout`) | | | | | | | | | | | |
| `M13` Reasoning distill (`R1-Distill-14B`) | | | | | | | | | | | |
| `M14` Finance causal triad (`Finance-Llama3` vs controls) | | | | | | | | | | | |
| `C` Document-first shared-prefix finalist | | | | | | | | | | | |
| `D` Study 1 hybrid retrieval + full-doc fallback | | | | | | | | | | | |
| `E` Atomic proposition decomposition | | | | | | | | | | | |
| `F` Evidence pointers + deterministic copy | | | | | | | | | | | |
| `G` Open-weight cascade (vs random control) | | | | | | | | | | | |
| `H` Open + selective frontier / human review | | | | | | | | | | | |
| `M16` LoRA/QLoRA adapter *(gated)* | | | | | | | | | | | |

---

## 9. What Can vs. Cannot Be Concluded at Each Stage

| Research Question | Now (`dev-v0` + `train` 705) | After Blind `validation` (Phase 3) | After Locked `test` (Phase 4) |
|---|---|---|---|
| Does checkpoint X fit `L4` / `A100` / `H100` cleanly? | **Yes (measured)** | Yes | Yes |
| Exact `$/1,000 assigned factors`, cold start, `p95` latency & prefix-cache speedup | **Yes (measured)** | Yes | Yes |
| Schema compliance & raw contiguous verbatim quote grounding | **Yes (measured)** | Yes | Yes |
| Prompt-granularity gap (`F0` 30-item vs `F1`/`O1` 1-item) | **Yes (measured)** | Yes | Yes |
| Behavior on 15 settled documentary stress probes (A–D) | **Yes (measured)** | Yes | Yes |
| Proxy alignment vs. 15-model `agy`/`codex` consensus | **Yes (exploratory only)** | Diagnostic | Diagnostic |
| Substantive human-verified evidence relevance & true detection F1 | **No** | Model & threshold lock | **Confirmatory claim** |
| Non-inferiority vs. locked frontier incumbent (`ΔF1 ≥ -0.03`) | **No** | Preliminary | **Confirmatory (or Inconclusive)** |
| Cross-company & unseen-sector generalization | **No** | Partial | **Confirmatory within frame** |
