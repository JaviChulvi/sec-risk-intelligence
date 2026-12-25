# Study 2: Open-Weight LLM Benchmarks on Google Colab GPUs vs. Frontier Models (`agy`/`codex`)

**Status:** Phases 0–2 executed end-to-end (`39.57` Colab CCUs spent = `6.0%` of the `660`-CCU pre-validation ceiling; `0` active VMs; Phases 3–4 blind human validation strictly gated)  
**Branch:** `JaviChulvi/study-open-weight-llms`  
**Track:** [`docs/context/tracks/modeling-evals.md`](../../docs/context/tracks/modeling-evals.md)  
**Quick Summary (ES):** [`RESUMEN_ES.md`](RESUMEN_ES.md) · **Full Results:** [`04-experimental-results.md`](04-experimental-results.md)  
**Companion Study:** Study 1 — Dense Embeddings & Full `Item 1A + 1C` Passage Retrieval (`studies/dense-retrieval/`)

---

## 1. Executive Summary & Core Strategic Thesis

This study evaluates whether **open-weight LLMs served on Google Colab GPUs (`L4` / `A100` / `H100`)** can match or approach the quality of the 15-model frontier baseline (`agy` Gemini/Claude + `codex` GPT panel) on **annual SEC Form 10-K documentary information-loss detection**, while constructing a defensible **cost (`$/1,000 assigned prior factors`) and latency vs. Macro-F1 Pareto frontier**.

### Core Thesis

> **Whether open-weight LLMs win or lose on 10-K information-loss detection will be governed more by evidence coverage, document-level KV prefix reuse, and deterministic quote grounding than by raw parameter count.**

Three measured facts from `origin/main` drive this thesis:

1. **Evidence omissions mimic losses:** In `information-loss-dev-v0`, **5 of 7** lexically unmatched `prior_only` factors actually survived merged or renamed elsewhere inside current `Item 1A`. A 26B–32B open-weight model reading the full eligible disclosure (`Item 1A` + `Item 1C`) can outperform a frontier model fed an incomplete lexical packet.
2. **Document-first prefix caching unlocks full-document reading cheaply:** Each filing pair averages **`30.8` prior-year factors** (p50 `28`, max `49`) searching the **exact same** year-`t` `Item 1A + 1C` document (`10k–25k` tokens). Placing the invariant definition + full current `Item 1A + 1C` *before* each independent prior-factor query allows `vLLM` Automatic Prefix Caching (APC) or `SGLang` RadixAttention to prefill the current 10-K **once per filing pair instead of ~31 times** — a theoretical **96.8% reduction in repeated document prefill** without dropping a single sentence of evidence.
3. **Label agreement diverges from evidential reliability:** On `dev-v0`, `gpt-5.6-luna` achieved **30/30** label consensus agreement while failing raw verbatim quote grounding on **6/21** prior quotes and **5/25** current quotes (non-contiguous span stitching). Schema compliance, verbatim grounding, and substantive evidence relevance must be measured separately from label F1.

### Go / No-Go Boundaries Today

| Decision | Status | Basis |
|---|---|---|
| Engineering feasibility, throughput, GPU fit, schema & raw quote grounding on `dev-v0` (30) + `train` (705) | **GO** | `risk-transition-calibration/information-loss-dev-v0/` is Git-tracked (`2.7 MB`); Colab CLI (`3,277.95` CCUs) requires zero SEC/AWS setup |
| Prompt-granularity bridge (`30-item` vs. `1-item`), quantization, thinking-toggle, and prefix-caching ablations | **GO** | Measures real system deltas and frontier-baseline comparability confound before committing to final model selection |
| Confirmatory comparative accuracy / non-inferiority claims vs. frontier models | **NO-GO (Gated)** | `information_loss_dev_set_javi.csv` is consensus-informed (not blind); teammates still 0/30; Definition v0 has 4 open boundary questions before freezing v1; expanded S&P 500 split is pending |

---

## 2. Measured Frontier Baseline (`information-loss-dev-v0`)

All open-weight benchmarks anchor against the existing **15-model `medium`-effort frontier run** on `dev-v0` (30 `train` factors across `AAPL`, `MSFT`, `GOOGL`, `NVDA`, 2019–2026; single-shot over the 150 KB compact evidence packet):

- **Panel:** 6 `agy` models (`gemini-4-neon`, `gemini-4-carbon`, `gemini-helium`, `gemini-4-hydrogen`, `claude-opus-5-5`, `claude-sonnet-5-5`) + 9 `codex` models (`gpt-6.3-astra`, `gpt-6.2-astra`, `gpt-6.2-sol`, `gpt-6.1-terra`, `gpt-6.1-sol`, `gpt-6-astra`, `gpt-6-sol`, `gpt-6-luna`, `gpt-5.6-luna`).
- **Inter-model agreement (Krippendorff's $\alpha$):** `0.8725` nominal / `0.8830` ordinal overall (`agy`: `0.9364 / 0.9417`; `codex`: `0.8610 / 0.8725`). Cross-provider majority matches on **29/30** items; sole split is `#22` (AAPL App Store/DMA: `agy` 5 `none` / 1 `partial` vs. `codex` 9 `partial`).
- **Consensus distribution:** `19 partial`, `9 none` (3 unchanged, 3 rewritten, 2 more_specific, 1 temporal_update), `2 total` (`#07` NVDA COVID, `#13` GOOGL COVID). Agreement tiers: `21/30` unanimous (`15/15`), `8/30` strong (`12–14/15`), `1/30` majority (`10/15`, `#22`).
- **Reliability & latency signals from the panel:**
  - `14/15` models achieved **0 schema errors** (`gpt-6-luna` had 2 errors on `#14`/`#19` empty `evidence_current`).
  - `11/15` models achieved **100% raw verbatim quote grounding**; failures clustered in `gpt-6-luna` (`13/19` qP, `16/20` qC), `gpt-5.6-luna` (`15/21` qP, `20/25` qC), `gemini-4-hydrogen` (`22/24` qC), and `claude-sonnet-5-5` (`19/20` qP).
  - Reasoning overhead varied dramatically: `gemini-4-carbon` spent `33,185` thinking tokens (`377.6 s`) vs. `claude-sonnet-5-5` (`41.1 s`, `79.4k` total tokens).

> **Critical Warning (`OW-01`):** `α = 0.8725` measures *inter-model correlation on a 30-item dev set*, **not** human-validated detection accuracy. Never report agreement with frontier consensus as ground-truth accuracy.

---

## 3. Ranked Expected Gains (Where Leverage Actually Lives)

| Priority | Lever | Expected Impact | Why |
|---:|---|---|---|
| **1** | **Document-first shared KV prefix caching (`Item 1A + 1C` first, prior factor last)** | Up to **~96.8% reduction in repeated document prefill** + eliminates lexical relocation false-`total` errors | Exploits the ~30.8 factors/filing topology while giving the model full eligible documentary scope |
| **2** | **Mid-tier sparse MoE & 24–32B dense models (`Qwen3.5-35B-A3B`, `Qwen3-30B-A3B`, `Gemma 4 26B-A4B`, `Qwen3.5-27B`, `Qwen3-32B`, `gpt-oss-20b`)** | **5×–20× lower marginal cost per 1k factors** vs. frontier APIs while fitting on single Colab L4/A100/H100 GPUs | Modern 3B–4B active MoEs deliver strong structured extraction at high token/s once weights fit in VRAM |
| **3** | **Evidence-pointer extraction + deterministic verbatim copying (`Architecture F`)** | Drives raw verbatim grounding toward **99.5–100%** and cuts output decode tokens by ~35–55% | Removes autoregressive copy errors (the exact failure observed in `gpt-6-luna`/`gpt-5.6-luna`); still requires semantic relevance audit |
| **4** | **Grammar-constrained decoding (`XGrammar`/`Outlines`) + 1-shot schema repair** | Eliminates structural JSON/enum failures across 8B–35B models | Enforces closed keys and `"na"` sentinel deterministically; post-validator enforces cross-field invariants |
| **5** | **Selective escalation (cheap non-thinking open pass → thinking/larger open or frontier/human)** | Concentrates expensive reasoning tokens on the ~15–30% genuinely ambiguous/partial cases | Most unchanged and cleanly rewritten factors do not benefit from 2,000–4,000 thinking tokens |

---

## 4. Phased Roadmap & Colab Compute Budget (`3,277.95` CCUs Available)

| Phase | Scope & Data | Gate / Unblocked Now? | Exit Artifact | CCU Cap | Est. USD (@$0.10/CCU) |
|---|---|---|---|---:|---:|
| **Phase 0: Readiness & Harness** | Audit `dev-v0` (30) ∩ `train` (705), build `src/evals/information_loss.py` & upgraded OpenAI-compatible client, fix 9 gaps in `src/llm/deepseek.py` | **Unblocked now** | Reproducible manifest, validator + quote-grounding tests passing locally | `30` | `$3.00` |
| **Phase 1: Feasibility & Frontier Bridge** | Screen model roster on `dev-v0`; run **Granularity Bridge** (`F0/F1/O0/O1`); test quantization (`BF16`/`FP8`/`AWQ4`) & thinking ON/OFF | **Unblocked now** | Measured GPU fit, cold/warm throughput, schema/grounding pass rates, granularity delta | `180` | `$18.00` |
| **Phase 2: Architecture & Serving Scaling** | Run finalists on `train >= 2019` (`705` factors): document-first prefix caching (`vLLM` vs `SGLang`), full-1A+1C vs compact vs Study 1 hybrid retrieval, evidence pointers, selective escalation | **Unblocked now** | Measured engineering Pareto frontier (`$/1k factors` vs proxy quality & grounding), serving configs locked | `450` | `$45.00` |
| **Phase 3: Blind Human Validation** | Frozen Definition v1 + new S&P 500 split + independent pre-screener + two-stratum ($S_+/S_-$) blind human adjudication | **Gated on Definition v1 & blind labels** | Lock 1–2 open challengers, 1 frontier incumbent per provider, and escalation thresholds | `650` | `$65.00` |
| **Phase 4: Confirmatory Test** | Single locked run on untouched S&P 500 companies + 1 held-out sector | **Gated on Phase 3 lock** | Weighted Horvitz-Thompson Macro-F1, company-clustered 95% CIs, final Pareto frontier & non-inferiority verdict | `750` | `$75.00` |
| **Reserve** | Session restarts, slow reasoning tails, independent multi-session variance repeats, optional LoRA trial if Phase 3 shows systematic rubric error | **Conditional release** | Only drawn against logged Phase 1–4 triggers | `1,217.95` | `$121.80` |
| **Total** | | | **Only `660` CCUs (`$66`, ~20%) exposed pre-validation** | **`3,277.95`** | **`$327.80`** |

---

## 5. Study Document & Artifact Index

0. [**Resumen Ejecutivo (ES)**](RESUMEN_ES.md) — 1-page Spanish executive summary with top charts and reading order.
1. [**Option Discovery & 2026 Model Universe**](01-option-discovery-and-model-universe.md) — Three-altitude framing, constraint audit (physical/contractual/habitual), complete candidate architectures (`A0`–`I`), full 2026 open-weight model & serving stack matrix (`L4`/`A100`/`H100`, `BF16`/`FP8`/`AWQ4`, `vLLM`/`SGLang`), multimodal & hybrid-attention gotchas, elimination ledger, and coverage checklist.
2. [**Experimental Design, Controls & Evaluation Protocol**](02-experimental-design-and-eval-protocol.md) — Hypotheses (`H1`–`H7`), frontier granularity bridge (`F0/F1/O0/O1/F2/O2/O3`), blocked factorial design (`Blocks A–E`), matched-budget controls, schema/grounding/semantic scoring contract, `src/llm/` & `src/evals/` upgrade spec, two-stratum IPW + clustered bootstrap statistics, 15 adversarial probes, exploratory Phase 1–2 measured matrix, and blank pre-registered confirmatory Phase 4 matrix.
3. [**Issues, Risks & Adversarial Audit Tracker**](03-issues-risks-and-tracker.md) — 18 ranked issues (`OW-01`–`OW-18`: `P0` validity killers, `P1` engineering/eval distortions, `P2` Colab ops & codebase gaps), independent Codex adversarial review ledger (`gpt-6.3-astra`), and updated Phase 0–4 execution ledger.
4. [**Experimental Results & Pareto Frontier**](04-experimental-results.md) — Complete Phases 0–2 experimental report: frontier `F0`/`F1`/`F2` bridge, DeepSeek `M15`, 14 Colab `L4` arms + 15 adversarial probes, `705`-factor `T4` prefix-caching & architecture frontier (`Arch B/C/E/F/G`, `3×` paired reps, concurrency sweep, `Transformers` oracle), 7 publication figures in [`figures/`](figures/), and full CCU burn ledger (`39.57` CCUs).
5. **Executed Colab GPU Notebooks (`39.57` CCUs total):**
   - [`notebooks/01_l4_screening_and_quant_colab.ipynb`](notebooks/01_l4_screening_and_quant_colab.ipynb) — `NVIDIA L4` (`5.23` CCUs): 14 arms, Block B/C ablations, 15 probes & Finance causal triad.
   - [`notebooks/03_prefix_cache_architectures_705_train_colab.ipynb`](notebooks/03_prefix_cache_architectures_705_train_colab.ipynb) — `Tesla T4` (`34.34` CCUs): `705`-factor `Arch B` vs `Arch C`, `3×` paired reps with `/metrics` APC, concurrency sweep, `O0`, `Arch F`, `Arch E`, `Transformers` oracle & serving boundaries.
6. [**Session Note**](../../docs/context/sessions/2026-12-23-javi-study-open-weight-llms.md) — Compact teammate handoff note following `docs/context/sessions/README.md`.
