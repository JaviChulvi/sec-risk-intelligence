# 03 — Issues, Risks & Adversarial Audit Tracker (`Study 2`)

This file is the live tracking ledger for Study 2 (`feat/study-open-weight-llms`). Every prospective methodological, codebase, hardware, and operational risk has a stable ID (`OW-01`–`OW-18`), severity, concrete detection check, and closure criterion.

---

## 1. Severity Legend & Status Definitions

- **`P0` (Study-Invalidating):** Threatens scientific validity, causes circularity/leakage, or invalidates the comparative verdict. Must be mitigated *before* Phase 3–4 claims.
- **`P1` (Measurement / Engineering Distortion):** Biases the Pareto frontier, breaks comparability, or silently corrupts grounding/cost metrics. Must be closed *before* Phase 1–2 conclusions.
- **`P2` (Colab Ops / Reproducibility):** Risks wasted CCUs, dropped factors, or non-reproducible runs. Must be handled in Phase 0 harness setup.

Statuses: `OPEN` · `MITIGATING` · `BLOCKED (Gated)` · `CLOSED`

---

## 2. Master Issue & Risk Register (`OW-01`–`OW-18`)

### `P0` — Validity & Methodological Killers

| ID | Issue / Risk | Root Trigger | Concrete Failure Symptom | Detection Check | Mitigation & Closure Criterion | Status |
|---|---|---|---|---|---|---|
| **`OW-01`** | **Consensus-as-gold circularity** | Treating 15-model `agy`/`codex` consensus or consensus-informed `information_loss_dev_set_javi.csv` as ground truth | Open models are rewarded for reproducing shared frontier blind spots (e.g., `#22` provider split); inflated accuracy claims | Label provenance audit; compare blind teammate annotations (`higinio`/`hugo`) vs. consensus | Keep `dev-v0` strictly exploratory. Require frozen Definition v1 + blind dual human labels + adjudication before any accuracy/non-inferiority claim. | `BLOCKED (Gated)` |
| **`OW-02`** | **Compact-packet evidence omission** | Evaluating models only on lexical compact packets when surviving text moved elsewhere in `1A` or `1C` | Relocated/merged risk mislabeled `total` (observed in **5/7** `prior_only` factors in `dev-v0`) | Human evidence containment audit; false-absence rate on relocated items | **Empirically verified on `F2`:** both `claude-sonnet-5-5` & `gpt-6.3-astra` recovered omitted surviving text on `#07` NVDA COVID (`total → partial`). **Mitigated** via Study 1 `2,048`-tok hybrid retrieval (`Arch D`) + `DR-02` full-doc fallback (`Arch C`) on predicted `total` losses. | `MITIGATING` |
| **`OW-03`** | **Unfrozen Definition v0 drift** | Running benchmarks while 4 boundary rules remain open (COVID contradiction `replanteamiento §2` vs `definicion §6`, illustrative examples `#19/#25/#29`, `temporal_update` vs `occurred_fact` `#03/#22`, `total` vs `partial` `#07`) | Post-hoc rule tweaks artificially boost whichever model aligns with revised edge rules | Definition text SHA-256 hash logged in every run manifest; versioned adjudication log | Lock Definition v1 after blind `dev-v0` calibration; never alter confirmatory scoring rules after seeing validation/test outputs. | `BLOCKED (Gated)` |
| **`OW-04`** | **Company / boilerplate leakage across splits** | Tuning prompts or LoRA adapters on companies/filings overlapping `test`, or keeping segmenter-inspected `AMZN`/`META`/`TSLA` in confirmatory `test` | Inflated test F1 driven by issuer template recognition rather than real transfer | Accession & CIK intersection audit; near-duplicate factor text audit across splits | Lock `AAPL`/`MSFT`/`GOOGL`/`NVDA` in `train`; exclude `dev-v0` & `pilot-24` permanently; build confirmatory `test` from unseen S&P 500 companies + 1 held-out sector. | `BLOCKED (Gated)` |
| **`OW-05`** | **Pre-screening circularity & missing $S_-$ weights** | Using an evaluated LLM as the $S_+/S_-$ pre-screener, or spending 100% of human annotation budget on $S_+$ | Published recall ignores losses missed by the screener; biased population F1 | Screen provenance log; verify $\pi_i > 0$ in both $S_+$ and $S_-$; audit observed $S_-$ positives | Use one frozen, independent screener excluded from evaluated arms; sample both strata with known $\pi_i$; compute Horvitz–Thompson weighted totals + effective sample size. | `BLOCKED (Gated)` |
| **`OW-06`** | **Prompt-granularity confound (`30-item` vs `1-item`)** | Comparing historical single-shot 30-factor frontier runs (`F0`) directly against single-factor open-weight requests (`O1`) | Batching/order fatigue or cross-item context cues get misattributed to model capability | Run Frontier Granularity Bridge (`F0` vs `F1` and `O0` vs `O1` across 3 item permutations) | **CLOSED in Phase 1:** `F0 → F1` flipped `6.7%` (`2/30`) on `gemini-4-neon` & `gpt-6.3-astra` and `16.7%` (`5/30`) on `claude-sonnet-5-5`; `O0` failed (`0%` truncation on DeepSeek-Flash; `INFEASIBLE` >40k on `Qwen3-8B-AWQ`). All comparisons use apples-to-apples `1 item/req` (`F1` vs `O1`, `F2` vs `O3`). | `CLOSED` |
| **`OW-07`** | **Underpowered rare classes & company clustering** | Treating correlated multi-year factors from the same company as i.i.d., or claiming equivalence on 2 `total` examples | Deceptively narrow CIs and false non-inferiority claims | Per-class support table, effective sample size, leave-one-company-out sensitivity | **Implemented & demonstrated:** 5,000-rep paired company-clustered bootstrap live in `src/evals/information_loss.py`; correctly marks `DeepSeek-Flash` (`ΔF1 = -0.026`, `CI [-0.103, 0.000]`) `INCONCLUSIVE` on 4 companies & exposes 2-`total` volatility (`Claude F2`). Power lock gated on Phase 3. | `MITIGATING` |

### `P1` — Engineering, Serving & Evaluation Distortions

| ID | Issue / Risk | Root Trigger | Concrete Failure Symptom | Detection Check | Mitigation & Closure Criterion | Status |
|---|---|---|---|---|---|---|
| **`OW-08`** | **Schema-valid but ungrounded / irrelevant evidence** | Relying on `loss_annotation_error()` alone without checking contiguous source grounding or semantic relevance | `100%` schema pass with stitched/hallucinated quotes or real-but-irrelevant quotes | Raw substring check vs canonical markdown + separate normalized check + human relevance sample | **Implemented & quantified:** raw vs normalized grounding exposed `-17.1 pp` thinking paraphrasing (`Qwen3-14B`) & `-21.5 pp` Unicode smart-quote drift (`Qwen3.5-9B`); `Arch F` reached `100%` raw copy but exposed 8B ID-selection collapse (`H6`). Human relevance audit remains gated on Phase 3. | `MITIGATING` |
| **`OW-09`** | **Unaccounted reasoning & repair compute** | Allowing hidden thinking tokens or multi-retry loops without billing them to the arm's token/latency/cost totals | Thinking models appear "fast/cheap" or gain extra attempts unavailable to non-thinking baselines | Audit `reasoning_tokens`, `attempt_count`, `finish_reason=="length"` rate, and total wall time per arm | **CLOSED:** All tokens (input, reasoning, output, repair) billed in `openai_compat.py`; capped `max_repairs=1`; first-pass outputs preserved immutably; exposed `26.7%–40.0%` DeepSeek truncation at `2k–4k` caps vs `0%` at `8k–12k`. | `CLOSED` |
| **`OW-10`** | **Silent context truncation & lost-in-the-middle** | Full `Item 1A + 1C` (`10k–25k` tok) + prompt exceeds `max_model_len`, or attention degrades in middle of 20k-token filings | Accurate detection when surviving text is early in `Item 1A`, systematic misses in the middle/end (`#11` probe) | Pre-flight tokenized length audit; hard error on `prompt_tokens + max_tokens > max_model_len`; position-shift probe | **Mitigated & quantified:** zero silent truncations (`O0` & `T4` `14B-AWQ` logged `INFEASIBLE`); `P11` position-shift tested across all models; `705`-factor `Arch C` proved 8B attention dilution (`387 → 0` `partial`), confirming Study 1's `2,048`-tok retrieval packet (`Arch D`) as primary scope. | `MITIGATING` |
| **`OW-11`** | **Quantization / kernel / hardware confound (`A100` FP8 trap)** | Running FP8 checkpoints on `A100` (Ampere lacks native FP8 Tensor Cores) or mixing quantizers/KV precision across comparisons | Misleading latency or silent accuracy drop blamed on model architecture rather than software dequant/kernel mismatch | Verify GPU compute capability (`sm_80` vs `sm_89`/`sm_90`), vLLM quantization backend log, and `Transformers` oracle | **Partially verified:** Native `FP8` vs `AWQ4` measured on Ada `L4` (`sm_89`, `+7.9 pp` rawG, `3/27` flips); pure `Transformers` FP16 10-item oracle run on `T4` (`100%` rawG, `30%` schema); `T4` vs `L4` parity measured (`2.77×` faster, `-26.5%` $/1k on `L4`). `A100` vs `H100` `BF16`/`FP8` triad deferred until Colab 503 clears (`OW-16`). | `MITIGATING` |
| **`OW-12`** | **Overconfident routing in cascades (`G`/`H`)** | Escalating solely on self-reported `confidence == "low"` | Cheap model emits `"high"` confidence on missed relocations while escalating trivial cases | Risk–coverage curve; error rate among accepted items; random-escalation counterfactual | **CLOSED (Empirically Proven):** `P1` self-confidence scored **`-10.9 pp` WORSE than random** (`0.611` vs `0.720`); structural `P2` (`invalid\|badG\|sentinel\|prior_only`) beat 95th-pct random by **`+10.3 pp`** (`0.873` vs `0.770` at `$1.88/1k`). | `CLOSED` |
| **`OW-13`** | **Multimodal & hybrid-attention serving pitfalls** | Serving vision-capable (`Qwen3.5`, `Gemma 4`, `Mistral 3.1`) or hybrid-attention (`Qwen3.5` Gated DeltaNet) models with naive defaults | Vision tower eats 2–4 GB VRAM; video encoder cache steals KV tokens; hybrid linear layers stall/miss prefix hits | Inspect `vLLM` startup VRAM logs and actual `/metrics` APC hit rates | **Mitigated + New Trap Found:** `--limit-mm-per-prompt '{"image": 0}'` worked on `Qwen3.5-9B` (`L4`), **but `vLLM 0.36.0` logs revealed `12,288` tokens still reserved for video encoder cache** — production configs must disable BOTH `{"image": 0, "video": 0}`! Also confirmed `Qwen3.5` Triton/FLA GDN kernels require `sm_80+` (`BF16`) and time out on `T4` (`sm_75`). Direct `Qwen3.5` vs `Qwen3` APC hit comparison on `L4`/`H100` pending Colab 503 recovery. | `MITIGATING` |
| **`OW-14`** | **Missing client & evaluator infrastructure (9 `deepseek.py` gaps)** | `src/llm/deepseek.py` lacked `json_schema`, reasoning stripping, truncation capture, repair retry, telemetry, async concurrency; `src/evals/information_loss.py` missing | Parsing crashes on `<think>` braces, zero prefix-cache/TTFT metrics, sequential bottleneck | Unit tests covering `<think>` JSON parsing, `"na"` sentinel mapping, truncation logging, and `loss_annotation_error()` repair | **CLOSED:** Built `src/llm/openai_compat.py`, `src/prompts/information_loss.py`, `src/evals/information_loss.py` + Prometheus `/metrics` APC scraper; **32 unit tests passing**; `src/features/information_loss_schema.py` AST-verified pure stdlib. | `CLOSED` |
| **`OW-15`** | **Empty-enum JSON Schema rejection & cross-field invariants** | Structured decoders reject `""` inside JSON Schema `enum` lists; JSON Schema cannot express cross-field dependencies | `400 INVALID_ARGUMENT` errors on guided decoding, or schema-valid JSON violating `loss_annotation_error()` | Schema compilation test across `vLLM`/`XGrammar`, `agy`, `codex` + unit tests | **CLOSED:** `"na"` sentinel deterministically normalized to `""` before `loss_annotation_error()`; verified `0%` throughput tax for `XGrammar` on `L4` (`1,095` vs `1,102 f/hr`) vs `30%` schema pass on grammar-free `Transformers` oracle. | `CLOSED` |

### `P2` — Colab Operations, Economics & Reproducibility

| ID | Issue / Risk | Root Trigger | Concrete Failure Symptom | Detection Check | Mitigation & Closure Criterion | Status |
|---|---|---|---|---|---|---|
| **`OW-16`** | **Colab GPU pool variance, OOM & session preemption** | `--gpu A100` allocating 40 GB vs 80 GB, preemptions, or Google Colab HTTP 503 capacity outages | Dropped factors or blocked 80 GB mid-tier screening (`Notebook 2`) | Assigned vs completed factor reconciliation; failure logs; exact `nvidia-smi` log | **Mitigated + Logged Outage:** Idempotent JSONL checkpoint/resume lost `0` completed items across all `705`-factor runs. **Logged real Colab capacity outage:** `H100`/`A100`/`G4`/`L4` returned sustained HTTP 503 on `POST /tun/m/assign` across Dec 24–25 (after `L4` Notebook 1 succeeded); optional `80 GB` Notebook 2 screening deferred until capacity recovers. | `MITIGATING` |
| **`OW-17`** | **Unmeasured cold-start & idle CCU leakage** | Forgetting to stop `colab new` interactive sessions or omitting boot/download time from `$/1k` | Real CCU balance drains faster than benchmark throughput predicts | Pre/post `colab usage` balance check; separate `C_boot` and `C_exec(N)` logs | **CLOSED:** `EXIT` traps stopped every session cleanly (`Active assignments: 0`); total Study 2 burn **`39.57` CCUs (`6.0%` of `660` cap)**; full `C_1000(N)` reported at `N=705` and `N=7,389`. | `CLOSED` |
| **`OW-18`** | **Mutable checkpoints, aliases & unpriced subscriptions** | Referencing HF `main` without commit SHA, drifting frontier aliases, or pricing subscription CLIs at `$0` | Re-runs shift scores; Pareto frontier unfairly favors "free" CLIs | Manifest verification: pinned HF SHA, Definition SHA, engine/CUDA version, CLI token logs | **CLOSED:** Every HF checkpoint SHA, Definition SHA (`46b4ce771239`), CUDA `13.0`, PyTorch `2.14.1`, `vLLM 0.35.0/0.36.0`, and frontier CLI token counts logged explicitly in `04-experimental-results.md`. | `CLOSED` |

---

## 3. Record of Independent Codex Adversarial Review

- **Reviewer:** OpenAI Codex CLI (`model: gpt-6.3-astra`, `reasoning effort: medium`, `sandbox: read-only`)
- **Date:** 2026-12-23
- **Session ID:** `01a2a51e-7712-78a2-8654-d28e5999f7d9`
- **Local scratch artifact (gitignored):** `.agent/scratch/study_designs/codex-study2-design.md`

### Disposition of Codex Findings

| Codex Finding / Proposal | Disposition | How Incorporated / Refined |
|---|---|---|
| **Document-first shared KV prefix caching (`Architecture C`)** — putting full `Item 1A + 1C` before each prior factor (~96.8% theoretical prefill reduction) | **Accepted (High Value)** | Promoted to primary systems hypothesis (`H2`, `Architecture C`, Bridge arm `O3`). |
| **Frontier Granularity Bridge (`F0/F1/O0/O1/F2/O2/O3`)** to isolate 30-item vs 1-item confound | **Accepted (Critical)** | Made mandatory first experiment in Phase 1 (`OW-06`, §2 of `02-experimental-design-and-eval-protocol.md`). |
| **Evidence-pointer extraction + deterministic verbatim copying (`Architecture F`)** | **Accepted** | Added as candidate `F` (`H6`) with explicit semantic relevance audit so wrong-span pointers cannot mask as grounding success. |
| **Native `FP8 W8A8` hardware distinction (`A100` Ampere vs `L4` Ada / `H100` Hopper)** | **Accepted** | Captured in VRAM/GPU table and tracked as `OW-11`. |
| **Modern 2026 roster (`Qwen3.5-27B`, `Qwen3.5-35B-A3B`, `Gemma 4 26B-A4B`, `gpt-oss-20b/120b`, `Finance-Llama3-8B` triad)** | **Accepted & Extended** | Verified all HF IDs online; **extended** with (a) `google/gemma-4-31B-it` as exact dense Gemma counterpart, (b) hosted `DeepSeek API` (`M15`) as serverless open-weight economic bridge, (c) explicit multimodal VRAM (`--limit-mm-per-prompt`) & Gated DeltaNet prefix-cache risk (`OW-13`), and (d) explicit closure spec for all 9 `src/llm/deepseek.py` gaps (`OW-14`, `OW-15`). |
| **15-item adversarial documentary challenge set & Horvitz–Thompson plug-in ratio caveat** | **Accepted** | Incorporated verbatim into §5.2 and §6 of `02-experimental-design-and-eval-protocol.md`. |
| **Phased CCU budget exposing only `660` / `3,277.95` CCUs pre-validation** | **Accepted** | Adopted verbatim in `README.md` §4 so >79% of compute units remain protected until blind human validation is ready. |

---

## 4. Phased Execution Tracking Checklist

### Phase 0 — Readiness & Harness (`Cap: 30 CCUs`, **COMPLETE — `0` CCUs**)
- [x] Audit exact overlap between `dev-v0` (`30`) and `train >= 2019` (`705` factors) and emit immutable split manifest (`30/30` overlap, `0` quarantined issuers).
- [x] Implement upgraded OpenAI-compatible client (`src/llm/openai_compat.py`) closing `OW-14` & `OW-15`.
- [x] Implement `src/prompts/information_loss.py` and `src/evals/information_loss.py` (all 9 metrics, IPW, 5,000-rep company-clustered bootstrap, 15 adversarial probes).
- [x] Verify all unit tests pass locally (`32 passed`) and `src/features/information_loss_schema.py` remains pure stdlib.

### Phase 1 — Feasibility & Frontier Bridge (`Cap: 180 CCUs`, **COMPLETE FOR `L4` & API — `5.23` CCUs; 80 GB Notebook 2 deferred on Colab 503**)
- [x] Run Frontier Granularity Bridge (`F1`/`F2` on `gemini-4-neon`, `claude-sonnet-5-5`, `gpt-6.3-astra` vs archived `F0`) + Hosted Open `DeepSeek API (M15)`.
- [x] Run Block A/B/C screen on Colab `L4` (`14` arms, `10` fit checks, `AWQ4` vs native `FP8`, thinking sweeps, Finance causal triad `M14a/b/c`, 15 adversarial probes) in `notebooks/01_l4_screening_and_quant_colab.ipynb`.
- [ ] Run optional 80 GB `H100`/`A100` mid-tier `24B–120B` Dense vs MoE screening (Notebook 2) once Colab HTTP 503 capacity outage clears (`OW-16`).

### Phase 2 — Architecture & Scaling (`Cap: 450 CCUs`, **COMPLETE — `34.34` CCUs**)
- [x] Benchmark `Architecture B` (`705/705`) vs `Architecture C` (`705/705`, `85.4%` median APC) + `3×` randomized paired reps (`O3` vs `O2` vs interleaved, `4.3×–7.1×` speedup) + `c=4` KV-thrash stress (`6.05×` slowdown) + `vLLM` concurrency sweep (`1..8`) + `O0` feasibility check in `notebooks/03_prefix_cache_architectures_705_train_colab.ipynb`.
- [x] Benchmark `Architecture F` evidence pointers (`n=72`), `Architecture E` atomic decomposition (`n=30`), pure `Transformers` FP16 oracle (`n=10`), `Architecture G` cascade vs 1,000-seed random counterfactual (`H7`, `OW-12`), and integrate Study 1 `Architecture D` retrieval synthesis.
- [x] Generate all 7 publication-grade figures (`studies/open-weight-llms/figures/`) and complete report (`04-experimental-results.md` + `RESUMEN_ES.md`).

### Phase 3–4 — Blind Validation & Confirmatory Test (`Cap: 650 + 750 CCUs`, Gated)
- [ ] Wait for blind `dev-v0` adjudication (`higinio`/`hugo`), frozen Definition v1, and frozen expanded S&P 500 split (`OW-01`, `OW-03`, `OW-04`).
- [ ] Run power simulation, independent pre-screener, and blind two-stratum human validation (`OW-05`, `OW-07`).
- [ ] Lock finalists on `validation`, execute single confirmatory run on `test`, and populate empty decision matrix in `02-experimental-design-and-eval-protocol.md`.
