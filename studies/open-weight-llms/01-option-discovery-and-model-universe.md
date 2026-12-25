# 01 — Option Discovery, Constraint Audit & 2026 Open-Weight Model Universe

This document applies structured bake-off discovery before locking any benchmark arm: widen at three altitudes, audit constraints to uncover non-obvious architectures, inventory the 2026 open-weight model and serving landscape against Google Colab GPU limits, record explicit prior expectations, and maintain an elimination ledger.

---

## 1. Three-Altitude Problem Framing

| Altitude | Question Being Answered | Mechanism Families in Scope |
|---|---|---|
| **Mechanism** | Which open-weight checkpoint, quantization format, reasoning setting, and inference engine achieve the best quality-per-CCU on Colab GPUs? | Dense (8B–32B), Active-Sparse MoE (20B–120B), Thinking-toggle vs. Reasoning Distills, `BF16` / `FP8` / `AWQ-INT4` / `MXFP4`, `vLLM` / `SGLang` + `XGrammar`/`Outlines` |
| **Capability** | How does the system verify whether *every* concrete risk element in a prior-year (`t-1`) factor survives anywhere inside current (`t`) `Item 1A + 1C`? | Full-document shared-prefix reading, Hybrid lexical+dense retrieval + fallback (Study 1), Atomic proposition decomposition, Evidence-pointer extraction + deterministic copy, Verbatim-unchanged pre-filtering |
| **Outcome** | How can researchers produce auditable, schema-valid, quote-grounded information-loss labels across 40+ S&P 500 companies (~7,400 factors) at minimal cost? | Fully automated open-weight pipeline, Open-weight cascade (small → large), Selective escalation to frontier or blind human review, Retaining manual / lexical workflows |

Treating Study 2 purely as a *Mechanism* bake-off ("pick the best Hugging Face checkpoint on the existing 150 KB compact packet") misses the two largest system levers at the *Capability* and *Outcome* altitudes: **shared-prefix full-document inference** and **deterministic evidence copying + selective escalation**.

---

## 2. Constraint Audit

### 2.1 Physical Constraints (Hard Reality)

| Constraint | Concrete Impact on Colab Execution |
|---|---|
| **Single-GPU VRAM ceiling** | Weights + KV cache + CUDA graphs + multimodal encoders (if not disabled) + activation buffers must coexist inside `16 GB` (`T4`), `~22.5 GB` (`L4`), `40 GB` (`A100-40`), or `80 GB` (`A100-80` / `H100`). |
| **Autoregressive decode latency** | Thinking traces (1k–4k tokens) and verbatim quote copying dominate wall-clock latency far more than prompt prefill once prefix caching is active. |
| **Memory-bandwidth & sparse kernel efficiency** | MoE models reduce FLOPs via active parameters (`3B–4B`), but **still require full VRAM residency for all total parameters (`21B–109B`)** and depend heavily on fused MoE kernels (`Marlin`, `DeepGEMM`, `Triton`). |
| **Ampere vs. Ada/Hopper FP8 hardware gap** | **`A100` (Ampere, sm_80) has NO native FP8 Tensor Cores** — running an FP8 checkpoint on `A100` falls back to software dequantization (`W8A16` Marlin), whereas **`L4` (Ada, sm_89) and `H100` (Hopper, sm_90) support native FP8 `W8A8`**. |
| **Multimodal & hybrid-attention overhead** | Several 2026 checkpoints (`Qwen3.5-*`, `Gemma 4`, `Mistral Small 3.1`) ship with vision encoders and/or hybrid attention (Gated DeltaNet / sliding-window). Vision encoders waste 2–4 GB VRAM unless explicitly disabled (`--limit-mm-per-prompt '{"image": 0}'`), and linear/recurrent layers change prefix-cache behavior compared to standard GQA. |
| **Colab runtime non-determinism** | Requested `--gpu A100` can allocate either `40 GB` or `80 GB` depending on pool availability; sessions can be preempted or evicted during long runs. |

### 2.2 Contractual & Methodological Constraints (Frozen Team Decisions)

1. **Denominator integrity:** Every prior-year (`t-1`) `Item 1A` factor enters evaluation; invalid/timed-out LLM outputs stay in the denominator as errors (never dropped or coerced to `none`).
2. **Documentary scope (`#32` A–D):** Search scope is full year-`t` `Item 1A` + `Item 1C` (for `report_date >= 2023-12-15`). Strictly documentary — news parked, no materiality scale in v1, non-risk qualifiers ignored unless delimiting exposure, `will -> may` is not loss while `have experienced -> may experience` IS `occurred_fact`.
3. **Exact schema contract (`src/features/information_loss_schema.py`):** Must remain pure stdlib for AWS Lambda compatibility (`cloud/`). Output keys (`loss_label`, `loss_types`, `not_loss_reason`, `evidence_prior`, `evidence_current`, `confidence`, `notes`) and cross-field invariants validated by `loss_annotation_error()`.
4. **Anti-leakage & anti-circularity:** `dev-v0` (30) and `pilot-24` are permanently excluded from final `test`. `AAPL`, `MSFT`, `GOOGL`, `NVDA` are locked in `train`; `AMZN`, `META`, `TSLA` were inspected during segmenter tuning (`#26`–`#27`), so clean `test` should consist of unseen S&P 500 companies + 1 held-out sector. Any pre-screener model used to stratify $S_+/S_-$ for blind human labeling MUST be excluded from the evaluated model set.
5. **Compute & licensing compliance:** Respect Colab ToS, the `3,277.95` CCU balance, and model licenses (prefer Apache 2.0 / MIT; explicitly flag restricted licenses such as Llama Community License or Gemma Terms of Use before any downstream redistribution).

### 2.3 Habitual Constraints Worth Breaking

| Habitual Assumption | Why It Is Habitual (Not Physical) | Non-Obvious Candidate Unlocked |
|---|---|---|
| 1. "Each prior-year factor needs its own independent prefill of current `Item 1A + 1C`" | Only true if the prior factor comes first in the prompt | **Architecture C:** Put `System Rubric + Current Item 1A (with paragraph IDs) + Item 1C` *first* so 1 prefill serves all ~31 factors per filing pair via prefix caching |
| 2. "The LLM must autoregressively copy exact verbatim quotes" | `loss_annotation_error()` requires verbatim quotes in the final record, not that the LLM generated every character | **Architecture F:** LLM predicts `[paragraph_id, sentence_ids]` pointers; deterministic Python copies verbatim spans directly from canonical markdown |
| 3. "Batching means packing 30 factors into one giant JSON response" | Conflates *prompt batching* (which causes cross-item contamination & output truncation) with *server batching* | **Continuous batching** of 30 independent single-factor requests sharing the same KV prefix |
| 4. "Every factor deserves the same reasoning effort" | Unchanged/verbatim factors (`~20–30%` of corpus) and clean lexical matches are easy; subtle partial losses are hard | **Deterministic verbatim pre-filter + Selective thinking/escalation** (non-thinking pass first; escalate only non-trivial or low-consensus items) |
| 5. "A single LLM call must judge the whole 1,000-word factor holistically" | 40% of factors exceed 512 tokens; holistic calls miss single dropped numbers or sub-clauses | **Architecture E:** Decompose prior factor into atomic risk propositions → verify each against `1A+1C` → aggregate deterministically |
| 6. "A model named `Finance-*` will beat generalist models on 10-K disclosures" | Most finance fine-tunes use older 8B bases, short 8k contexts, and noisy QA datasets that degrade strict JSON instruction following | **Causal domain-adaptation control:** Evaluate `Finance-Llama3-8B` directly against both `Llama-3-8B` (base) and `Llama-3-8B-Instruct` under identical settings |
| 7. "Model self-reported `confidence` is the right escalation signal" | Frontier & open LLMs are notoriously overconfident on missed relocations (`gpt-5.6-luna` 30/30 labels with broken quotes) | **Structural routing signals:** lexical mismatch, empty/sentinel `evidence_current`, quote-grounding failure, or two-model disagreement |

---

## 3. Candidate System Architectures (`A0`–`I`)

Keep **system architecture** distinct from **model weights** so gains are attributed accurately:

| ID | Architecture | Mechanism Summary | Recorded Prior Expectation |
|---|---|---|---|
| **A0** | Manual human workflow | Blind human annotation & adjudication | Gold reference; high human time cost (~20–30 h/person for ~750 items) |
| **A1** | Trivial & prevalence floors | Always-`none`, dev-majority (`partial`), seeded class-prior predictor | Exposes misleading accuracy under class imbalance |
| **A2** | Existing lexical heuristic | `src/features/annual_risk_transition.py` + `risk_change_classification.py` with an explicit frozen mapping to `{none, partial, total}` | Zero GPU cost; high false-`total` rate on relocations/splits (`5/7` in `dev-v0`) |
| **B** | Single-pass open LLM on compact packet | Direct per-factor inference over the historical compact evidence packet | Fast, cheap (`L4`-friendly), matches `dev-v0` inputs; bounded by compact-packet omissions |
| **C** | **Document-first shared-prefix full-scope LLM** | **Primary systems hypothesis:** Prefix = Rubric + full `Item 1A` + `Item 1C` (prefilled once/filing); suffix = independent prior factor | Eliminates lexical relocation blind spots while keeping prefill cost near-constant across ~31 factors |
| **D** | Study 1 hybrid retrieval + full-scope fallback | Top-$k$ passages from Study 1 (tuned BM25 + dense + rerank) → open LLM; any predicted `total` or sentinel triggers full-`1A+1C` fallback | Lower attention/KV cost on long filings (`>20k` words) without trusting retrieval alone for absence |
| **E** | Atomic proposition decomposition + aggregation | Split prior factor into verifiable claims/figures → check preservation → deterministic aggregation to `loss_label`/`loss_types` | Highest ceiling on subtle partial losses (`#01, #09, #18–#20, #23, #25, #29`); higher token budget |
| **F** | Evidence-pointer selection + deterministic copy | LLM emits structured label + `(source, paragraph_id, sentence_span)` → Python populates verbatim `evidence_prior`/`evidence_current` | Fixes autoregressive quote drift & saves decode tokens; must audit semantic span relevance |
| **G** | Open-weight cascade (Small → Large/Thinking) | Cheap non-thinking 8B–14B/MoE first pass → escalate flagged/uncertain items to 27B–35B thinking model | Strong equal-cost contender *only if* routing beats random escalation at identical spend |
| **H** | Open-weight + selective frontier / human review | Open model resolves high-precision items; borderline band routes to frontier API or blind human adjudicator | Practical production Pareto option; reported separately from pure open-weight systems |
| **I** | Task-specific LoRA / QLoRA adapter | Fine-tune best 8B–14B base on blind human `train` labels (**gated on Phase 3**) | Potential rubric precision gain; high risk of overfitting to issuer boilerplate or annotator quirks |

---

## 4. Colab Hardware & Memory Economics

### 4.1 Colab GPU Cost Model (`3,277.95` CCUs ≈ `$327.80` @ `$0.10/CCU`)

| GPU | Architecture | Usable VRAM | Native FP8 `W8A8`? | Indicative CCU/hr | Indicative `$/hr` | Max Hours on Full Balance | Primary Study Role |
|---|---|---:|:---:|---:|---:|---:|---|
| **`T4`** | Turing (`sm_75`) | `16 GB` | No (no BF16 either) | `1.1–1.8` | `$0.11–$0.18` | `1,821–2,980 h` | Avoid for LLM serving (FP16/INT4 only, slow); keep for Study 1 embeddings if needed |
| **`L4`** | Ada (`sm_89`) | `~22.5 GB` | **Yes** | `1.5–4.8` | `$0.15–$0.48` | `683–2,185 h` | High-efficiency screening & 8B–14B `AWQ4`/`FP8` + `gpt-oss-20b` (if kernels fit) |
| **`A100-40`** | Ampere (`sm_80`) | `40 GB` | **No** (`W8A16` fallback) | `5.4–9.6` | `$0.54–$0.96` | `341–607 h` | 14B `BF16` reference, 24B–30B `AWQ4` |
| **`A100-80`** | Ampere (`sm_80`) | `80 GB` | **No** (`W8A16` fallback) | `7.5–9.6+` | `$0.75–$0.96+` | `341–437 h` | **Reference `BF16` precision host** for 24B–32B dense & 26B–35B MoE |
| **`H100`** | Hopper (`sm_90`) | `80 GB` | **Yes** | `≥15.0` | `≥$1.50` | `≤219 h` | **Throughput & native FP8 host** for 26B–35B MoE, 32B FP8, and 109B–120B `INT4`/`MXFP4` |

> **Breakeven Economics Rule:** A more expensive GPU wins on cost-per-factor whenever its throughput ratio beats its CCU/hr ratio. At `15` vs. `4.8 CCU/hr`, an `H100` beats an `L4` on `$/1k factors` if it exceeds **`3.13×`** throughput; against an `A100-80` (`9.6 CCU/hr`), the breakeven is only **`1.56×`**.

### 4.2 Weight Residency Lower Bounds (Before KV Cache, Activations & Multimodal Encoders)

| Total Params | `BF16` (2 B/p) | `FP8` (1 B/p) | `INT4` / `AWQ4` / `MXFP4` (~0.55 B/p incl. scales) | Minimum Safe Colab GPU (`BF16` / `INT4`) |
|---:|---:|---:|---:|---|
| `8B` | `16 GB` | `8 GB` | `~4.5 GB` | `L4` (`INT4`/`FP8`) / `A100-40` (`BF16`) |
| `14B` | `28 GB` | `14 GB` | `~7.8 GB` | `L4` (`INT4`) / `A100-40` (`BF16`) |
| `21B–26B` | `42–52 GB` | `21–26 GB` | `~12–15 GB` | `L4` (tight `INT4` only) / `A100-80` (`BF16`) |
| `27B–35B` | `54–70 GB` | `27–35 GB` | `~16–20 GB` | `A100-40` (`INT4`) / `A100-80` (`BF16`) / `H100` (`FP8`) |
| `109B–120B` | `218–240 GB` | `109–120 GB` | `~60–68 GB` | `H100 80 GB` (`INT4`/`MXFP4` only, tight KV cache) |
| `671B` | `1,342 GB` | `671 GB` | `~365 GB` | **Infeasible on single Colab GPU** |

For standard GQA layers, KV cache per sequence is $M_{\text{KV}} = 2 L H_{\text{KV}} d_h T b$. At $T = 25{,}000$ tokens (full `Item 1A + 1C`) in `BF16` ($b=2$), a 32B GQA model uses ~`6–8 GB` of KV cache for a *single* shared prefix — comfortably fitting `A100-80` / `H100` with high concurrency, and fitting `L4` only for `8B–14B` quantized models or compact packets.

---

## 5. Complete 2026 Open-Weight Model Universe

Priority tags: **`P`** = Primary Phase 1–2 benchmark, **`C`** = Controlled challenger / causal control, **`G`** = Gated on Phase 1–3 evidence.

> **Illustrative Cost Disclaimer:** Zero Colab throughput runs have executed yet. The `Assumed factors/hr` and `Illustrative $/1k` columns below are **pre-experiment planning scenarios** using $C_{1000} = (1000 \times 0.10 \times r_{\text{CCU/h}}) / q_{\text{factors/h}}$ on compact packets (excluding cold start). Replace every range with measured telemetry in Phase 1.

| ID & Tier | Hugging Face Checkpoint | Mechanism & Context | License | Target Colab Serving Config | Indic. CCU/hr | Planning `factors/hr` | Illustr. `$/1k` | Recorded Prior Expectation & Primary Failure Risk |
|---|---|---|---|---|---:|---:|---:|---|
| **M1 `P`** *(Small Dense)* | `Qwen/Qwen3-8B` | 8B dense, GQA, native `enable_thinking` toggle, 32k–128k | Apache 2.0 | `L4` `AWQ4` / `FP8` (`vLLM`) | `1.5–4.8` | `400–1,200` | `$0.13–$1.20` | Cheapest usable neural floor & Stage-1 cascade candidate. Likely misses dispersed cross-factor evidence and subtle `generalization`. |
| **M2 `P`** *(Small Dense)* | `Qwen/Qwen3-14B` | 14B dense, GQA, native `enable_thinking` toggle, 32k–128k | Apache 2.0 | `L4` `AWQ4` + `A100-40` `BF16` ref | `1.5–4.8` | `250–800` | `$0.19–$1.92` | Strongest `L4` workhorse; clean within-family scale control vs `M1`/`M5`. Watch subtle quantifier drops (`#19/#25/#29`). |
| **M3 `C`** *(Mid Dense)* | `mistralai/Mistral-Small-3.1-24B-Instruct-2503` | 24B dense instruct (multimodal; disable vision), 128k | Apache 2.0 | `A100-40` `AWQ4` / `A100-80` `BF16` | `5.4–9.6` | `300–900` | `$0.60–$3.20` | Strong non-reasoning structured extractor; fast decode. May under-analyze multi-clause `occurred_fact` nuances without thinking. |
| **M4 `P`** *(Mid Dense)* | `Qwen/Qwen3.5-27B` | 27B dense hybrid (Gated DeltaNet + attention, multimodal; disable vision), 262k | Apache 2.0 | `A100-80` `BF16` / `H100` `FP8` | `5.4–9.6` | `200–700` | `$0.77–$4.80` | **Primary dense quality challenger.** Risk: hybrid-attention prefix-cache compatibility in `vLLM`/`SGLang` and reasoning verbosity. |
| **M5 `P`** *(Mid Dense)* | `Qwen/Qwen3-32B` | 32B dense pure GQA, native `enable_thinking` toggle, 32k–128k | Apache 2.0 | `A100-80` `BF16` / `H100` `FP8` | `5.4–9.6` | `150–500` | `$1.08–$6.40` | **Gold-standard pure-GQA control** for exact `enable_thinking` ON/OFF, `BF16` vs `FP8` vs `AWQ4`, and standard APC prefix caching. |
| **M6 `C`** *(Mid Dense)* | `google/gemma-4-31B-it` | 31B dense (multimodal; disable vision), 256k, configurable thinking | Apache 2.0 | `A100-80` `BF16` / `H100` `FP8` | `5.4–9.6` | `150–500` | `$1.08–$6.40` | **Exact dense counterpart to `M8` (`Gemma 4 26B-A4B`)** inside the Gemma 4 family; tests dense vs. MoE quality retention at 256k context. |
| **M7 `P`** *(Sparse MoE)* | `Qwen/Qwen3-30B-A3B` | 30.5B total / 3.3B active pure-GQA MoE, `enable_thinking`, 32k–128k | Apache 2.0 | `A100-40` `AWQ4` / `A100-80` `BF16` | `5.4–9.6` | `400–1,200` | `$0.45–$2.40` | Clean pure-GQA MoE baseline with stable prefix caching. Tests whether 3.3B active params sacrifice long-document recall vs `M5`. |
| **M8 `P`** *(Sparse MoE)* | `Qwen/Qwen3.5-35B-A3B` | 35B total / 3B active hybrid MoE (Gated DeltaNet + MoE, disable vision), 262k | Apache 2.0 | `H100` `FP8` / `A100-80` `BF16` | `≥15.0` | `700–2,000` | `$0.75–$2.14`* | **Primary throughput Pareto candidate.** Risk: hybrid DeltaNet state caching + fused MoE kernel maturity on Colab. |
| **M9 `P`** *(Sparse MoE)* | `google/gemma-4-26B-A4B-it` | 25.2B total / 3.8B active MoE (disable vision), 256k, configurable thinking | Apache 2.0 | `A100-80` `BF16` / `H100` `FP8` | `5.4–9.6` | `350–1,100` | `$0.49–$2.74` | **Independent model family** (non-Qwen) with long native 256k context & Apache 2.0. Check long-context middle recall and JSON compliance. |
| **M10 `P`** *(Sparse MoE)* | `openai/gpt-oss-20b` | 21B total / 3.6B active MoE, native `MXFP4`, effort `low/medium/high`, 128k | Apache 2.0 | `L4` (if MXFP4 kernel supported) else `A100`/`H100` | `1.5–4.8` | `150–600` | `$0.25–$3.20` | **Compact reasoning MoE** with Apache 2.0 license and explicit effort knob. Critical risk: Harmony response format parsing + `L4` MXFP4 kernel support. |
| **M11 `G`** *(Large MoE)* | `openai/gpt-oss-120b` | 117B total / 5.1B active MoE, native `MXFP4`, effort `low/medium/high`, 128k | Apache 2.0 | `H100 80 GB` native `MXFP4` | `≥15.0` | `100–400` | `$3.75–$15.00`* | **Highest-ceiling single-GPU open reasoning challenger** (`~63 GB` weights → ~15 GB KV headroom on H100). Gated on Phase 1 H100 fit check. |
| **M12 `G`** *(Large MoE)* | `meta-llama/Llama-4-Scout-17B-16E-Instruct` | 109B total / 17B active MoE, 10M native context (multimodal) | Llama 4 Community | `H100 80 GB` `INT4`/`AWQ4` | `≥15.0` | `100–400` | `$3.75–$15.00`* | Long-context stress comparator only; heavy residency (`~60 GB`), non-Apache license, and complex serving. Gated on license & fit verification. |
| **M13 `C`** *(Distilled Reasoning)* | `deepseek-ai/DeepSeek-R1-Distill-Qwen-14B` | 14B dense reasoning distill (mandatory `<think>...</think>`), 128k | MIT | `A100-40` `BF16` / `L4` `AWQ4` | `5.4–9.6` | `60–250` | `$2.16–$16.00` | Tests whether pure R1-style distillation resolves hard boundary cases (`#03/#19/#22`). High risk: runaway `<think>` loops exhausting `max_tokens` before JSON emission. |
| **M14a/b/c `C`** *(Finance Causal Control)* | `instruction-pretrain/finance-Llama3-8B` vs. `meta-llama/Meta-Llama-3-8B` vs. `Meta-Llama-3-8B-Instruct` | 8B dense finance instruction-pretraining vs. exact base & instruct controls, 8k ctx | Llama 3 Community | `L4` matched `BF16`/`INT4` | `1.5–4.8` | `300–1,000` | `$0.15–$1.60` | **Isolates domain pretraining from instruction tuning.** Expected: finance vocabulary helps slightly on terminology, but 8k context & weaker JSON compliance lose to `M2`/`M7`–`M10`. |
| **M15 `C`** *(Hosted Open-Weight Ref)* | DeepSeek API (`deepseek-chat` / `deepseek-reasoner` via existing `src/llm/deepseek.py`) | Frontier-scale open-weight MoE served externally (pay-per-token) | API reference | Hosted API (0 Colab CCUs) | N/A | API-bound | Measured API `$` | **Essential economic bridge** between self-hosted Colab GPUs and subscription `agy`/`codex`: reveals whether self-hosting beats serverless open-weight APIs at `7,389` factors. |
| **M16 `G`** *(Supervised Adapter)* | QLoRA / LoRA on winning 8B–14B base (`M2` or `M1`) | Rank-16/32 adapter trained ONLY on blind human `train` labels | Inherits base | `A100` train + `L4` `INT4` serve | `1.5–4.8` (serve) | `250–800` | `$0.19–$1.92` + train | **Strictly gated on Phase 3.** High risk of memorizing company boilerplate or small-sample annotator idiosyncrasies unless ≥300+ diverse blind labels exist. |

\* Illustrative H100 cost computed at `15 CCU/hr` floor; scales linearly if actual Colab H100 burn rate is higher.

### Why Reasoning Must Be Controlled Within Checkpoints

| Model Family | Valid Within-Model Reasoning Control | Invalid Comparison (Avoid) |
|---|---|---|
| `Qwen3` (`M1/M2/M5/M7`) | Exact same weights with `chat_template_kwargs={"enable_thinking": False}` vs `True` | Comparing Qwen3-32B thinking to Qwen3.5-27B non-thinking and blaming "thinking" |
| `Gemma 4` (`M6/M9`) | Supported official thinking mode OFF vs ON | Assuming default chat template disables reasoning without inspecting raw tokens |
| `gpt-oss` (`M10/M11`) | Official reasoning effort `low` vs `medium` vs `high` | Treating `low` effort as zero-reasoning |
| `DeepSeek-R1-Distill` (`M13`) | Varying thinking budget (`1,024` vs `4,096` tokens) with identical final-answer cap | Stripping `<think>` text post-hoc and claiming it ran without reasoning |

Every arm MUST bill **total generated tokens** (visible JSON + reasoning/thinking tokens + repair tokens).

---

## 6. Serving & Structured-Decoding Stack Matrix

| Component | Role in Study 2 | Key Configuration & Verification Notes | Primary Risk |
|---|---|---|---|
| **`vLLM`** | **Primary serving reference** | OpenAI-compatible `/v1/chat/completions`, `--enable-prefix-caching`, continuous batching, `--limit-mm-per-prompt '{"image": 0}'` for vision-capable checkpoints, explicit `--reasoning-parser` (`qwen3`, `deepseek_r1`, `openai_gptoss`, `gemma4`) | Hybrid-attention (`Qwen3.5`) APC compatibility; `A100` non-native FP8 silent fallback; GPU OOM under high `--max-num-seqs` |
| **`SGLang`** | **Independent serving challenger** | RadixAttention tree-based prefix caching (specifically designed for shared long-document prefixes) + structured decoding | Engine-specific reasoning parsers and Colab CUDA/FlashInfer wheel build latency |
| **`Transformers`** | **Correctness oracle (small subset)** | Run 10–30 items in pure `BF16` for finalists to confirm `vLLM`/`SGLang` chat-template rendering, tokenization, and quantization introduce zero silent bugs | Too slow for bulk benchmarking; diagnostic reference only |
| **`XGrammar`** *(in vLLM/SGLang)* | **Primary grammar-constrained decoder** | Compiles strict JSON Schema (`additionalProperties: false`, `"na"` sentinel for empty `not_loss_reason`) into token masks with minimal latency | Valid syntax can mask hallucinated quotes or cross-field invariant errors (e.g., `loss_label=="none"` with non-empty `loss_types`) |
| **`Outlines` / `Guidance`** | **Structured-decoding challenger** | Tested only where natively supported by the serving engine; never silently substitute backends | Compilation overhead on cold start; backend API drift |
| **Unconstrained JSON + 1-shot repair** | **Causal control** | Quantifies whether grammar constraints hurt reasoning quality ("schema tax") compared to free generation + deterministic parser + 1 repair retry | Retries consume extra tokens/CCUs and must be billed to the arm |

> **Packaging Constraint:** `pyproject.toml` core dependencies are `requests`-only (and `src/features/information_loss_schema.py` MUST stay pure stdlib for AWS Lambda). All GPU serving dependencies (`vllm`, `sglang`, `torch`, `transformers`, `xgrammar`) live exclusively in Colab bootstrap scripts or an optional dependency group — never in core `pyproject.toml`.

---

## 7. Elimination Ledger (Dropped on Paper — Not Measured Defeats)

| Dropped Candidate | Dropped Because | Would Return If |
|---|---|---|
| **Full `DeepSeek-R1` (671B MoE)** | Even at `INT4`, weights alone require `~365 GB` VRAM — physically impossible on any single Colab GPU (`≤80 GB`). | Multi-node / 8×H100 compute becomes available, or tracked strictly as a hosted API reference (`M15`). |
| **`70B`-class `BF16` dense models (e.g., Llama-3.3-70B BF16)** | Weights alone require `~140 GB` VRAM before KV cache. | A verified `AWQ4`/`FP8` 70B checkpoint outperforms 32B/35B-MoE finalists in a separate H100 feasibility probe. |
| **`T4` (`16 GB`) for LLM benchmarking** | Turing lacks native `BF16` & `FP8` Tensor Cores; `16 GB` cannot hold `25k`-token document KV cache + ≥14B weights. | Evaluated strictly as a fallback for `8B INT4` compact-packet inference if `L4` availability drops. |
| **30-factor single-shot completion as production default** | Requires `~85k–115k` context+output, mixes cross-item order effects, and causes correlated truncation failures on open models. | Retained strictly in the **Frontier Granularity Bridge (`O0`)**; would return to production only if matched trials prove non-inferiority and lower usable cost. |
| **CPU-only generative inference (`llama.cpp` CPU)** | Throughput for `7,389` factors × `10k–25k` context is orders of magnitude too slow for Colab session lifetimes. | Measured GPU cost exceeds budget and batch deadlines relax to weeks. |
| **Lexical `prior_only` → automatic `total` rule** | Directly falsified by `dev-v0`: **5 of 7** `prior_only` factors survived merged/renamed inside current `Item 1A`. | Never as an automatic decision rule; retained only as a routing feature for escalation/screening. |
| **Retrieval-only absence verdict (without full-scope fallback)** | Missing a passage in top-$k$ retrieval proves retrieval failure, not documentary absence in `1A+1C`. | Retrieval achieves validated `≥99.5%` containment recall AND still triggers full-scope fallback on predicted `total`. |
| **Training a model on 15-model consensus and evaluating against consensus** | Textbook circularity (`OW-01`); rewards imitating frontier panel blind spots. | Blind human `validation`/`test` labels exist AND distillation is framed explicitly as an open-vs-frontier distillation question. |
| **Full-parameter fine-tuning** | Insufficient blind human training labels and high overfitting risk to MAG7 boilerplate. | ≥2,000 diverse blind human labels exist AND LoRA (`M16`) saturates on validation. |
| **News-assisted / materiality-scaled loss scoring** | Out of frozen documentary scope (`#32`, 2026-12-19). | Team explicitly reopens scope in a separate follow-on study. |

---

## 8. Discovery Coverage Checklist

- [x] **Three altitudes covered:** Mechanism (weights/quant/engine), Capability (shared-prefix full doc, retrieval+fallback, claim decomposition, evidence pointers), Outcome (automation, cascades, selective human review, manual baseline).
- [x] **Naive & strong incumbents included:** Constant/prevalence baselines (`A1`), existing lexical heuristic (`A2`), 15-model frontier panel (`F0` + granularity-matched `F1`/`F2`), and hosted open-weight API (`M15`).
- [x] **Multiple independent open-weight families:** Qwen3, Qwen3.5, Gemma 4, OpenAI `gpt-oss`, Mistral Small 3.1, DeepSeek-R1-Distill, Llama 3/4.
- [x] **Causal controls isolated:** Dense vs. MoE (`Qwen3-32B` vs `Qwen3-30B-A3B`; `Gemma-4-31B` vs `Gemma-4-26B-A4B`), Finance vs. General (`Finance-Llama3-8B` vs `Llama-3-8B` & `Llama-3-8B-Instruct`), Thinking OFF vs. ON within identical weights, `BF16` vs. `FP8` vs. `AWQ4` within identical weights.
- [x] **Elimination ledger explicit** with return conditions (no silent drops).
- [ ] **Two pre-registration check-in rounds:** Complete one team review (Higinio/Hugo) after Definition v1 freezes to confirm no missing architecture or compliance constraint before Phase 3 spend.
