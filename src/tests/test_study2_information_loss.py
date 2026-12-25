"""Unit tests for Study 2 inference client, prompt builders, and evaluator."""

from __future__ import annotations

import ast
import csv
import json
from pathlib import Path
from typing import Any

import pytest

from src.evals.information_loss import (
    build_adversarial_probes_15,
    check_current_document_preflight,
    check_quote_grounding,
    check_raw_contiguous_quote,
    compute_cost_per_1k,
    evaluate_ipw_stratified,
    evaluate_predictions,
    krippendorff_alpha,
    paired_company_bootstrap,
    predict_a1_constant,
    predict_a1_seeded_prior,
    predict_a2_lexical_heuristic,
    score_adversarial_probes,
)
from src.llm.openai_compat import (
    OpenAICompatClient,
    OpenAICompatConfig,
    extract_json_object,
    run_batch_checkpointed,
    strip_reasoning_wrappers,
)
from src.prompts.information_loss import (
    SINGLE_ITEM_JSON_SCHEMA,
    aggregate_propositions_to_annotation,
    build_batch30_messages,
    build_compact_item_messages,
    build_full_doc_messages,
    build_pointer_messages,
    index_current_document,
    index_prior_factor,
    normalize_model_annotation,
    resolve_pointer_annotation,
    resolve_pointer_quote,
    validate_model_annotation,
)


DEV_CSV = Path("risk-transition-calibration/information-loss-dev-v0/information_loss_dev_set.csv")


class _FakeResponse:
    def __init__(self, status_code: int, payload: dict[str, Any] | None = None, lines: list[str] | None = None) -> None:
        self.status_code = status_code
        self.ok = 200 <= status_code < 300
        self._payload = payload or {}
        self._lines = lines or []
        self.text = json.dumps(self._payload)

    def json(self) -> dict[str, Any]:
        return self._payload

    def iter_lines(self, decode_unicode: bool = True):
        for line in self._lines:
            yield line

    def close(self) -> None:
        pass


class _FakeSession:
    def __init__(self, responses: list[_FakeResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def post(self, url: str, headers: dict[str, str], json: dict[str, Any], timeout: int, stream: bool = False):
        self.calls.append({"url": url, "headers": headers, "json": json, "stream": stream})
        return self._responses.pop(0)


def test_information_loss_schema_remains_pure_stdlib() -> None:
    src = Path("src/features/information_loss_schema.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    assert imports <= {"__future__"}


def test_strip_reasoning_and_extract_json_handles_braces_in_think_and_harmony() -> None:
    qwen_out = (
        '<think>Consider {"draft": true} vs {"loss_label": "none"} before deciding.</think>\n'
        '```json\n{"transition_id": "t1", "loss_label": "partial", "loss_types": ["quantification"], '
        '"not_loss_reason": "na", "evidence_prior": "38%", "evidence_current": "no encontrado en 1A/1C", '
        '"confidence": "high", "rationale": "Falta la cifra."}\n```'
    )
    visible, reasoning = strip_reasoning_wrappers(qwen_out)
    assert "<think>" not in visible
    assert "draft" in reasoning
    parsed, err = extract_json_object(qwen_out)
    assert err == ""
    assert parsed is not None
    assert parsed["loss_label"] == "partial"

    harmony_out = (
        '<|channel|>analysis<|message|>Checking {internal: 1} reasoning.<|end|>'
        '<|start|>assistant<|channel|>final<|message|>{"loss_label": "none", "loss_types": [], '
        '"not_loss_reason": "na", "evidence_prior": "", "evidence_current": "", '
        '"confidence": "high", "rationale": "Idéntico."}<|return|>'
    )
    parsed_h, err_h = extract_json_object(harmony_out)
    assert err_h == ""
    assert parsed_h is not None and parsed_h["loss_label"] == "none"

    truncated_think = "<think>Still thinking about factors {x: 1} without closing"
    parsed_t, err_t = extract_json_object(truncated_think)
    assert parsed_t is None and err_t != ""


def test_openai_compat_client_json_schema_repair_telemetry_and_local_empty_key() -> None:
    # Attempt 1 breaks cross-field schema invariant (loss_label=none with non-empty loss_types).
    # Attempt 2 repairs cleanly.
    bad_first = _FakeResponse(
        200,
        {
            "model": "Qwen/Qwen3-8B",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "reasoning_content": "Internal chain of thought.",
                        "content": json.dumps(
                            {
                                "transition_id": "art-1",
                                "loss_label": "none",
                                "loss_types": ["exposure"],
                                "not_loss_reason": "na",
                                "evidence_prior": "",
                                "evidence_current": "",
                                "confidence": "high",
                                "rationale": "Bad first pass.",
                            }
                        ),
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 1000,
                "completion_tokens": 120,
                "total_tokens": 1120,
                "prompt_tokens_details": {"cached_tokens": 800},
                "completion_tokens_details": {"reasoning_tokens": 60},
            },
        },
    )
    good_second = _FakeResponse(
        200,
        {
            "model": "Qwen/Qwen3-8B",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {
                                "transition_id": "art-1",
                                "loss_label": "none",
                                "loss_types": [],
                                "not_loss_reason": "na",
                                "evidence_prior": "",
                                "evidence_current": "",
                                "confidence": "high",
                                "rationale": "Repaired pass.",
                            }
                        ),
                    },
                }
            ],
            "usage": {
                "prompt_tokens": 1150,
                "completion_tokens": 80,
                "total_tokens": 1230,
                "prompt_cache_hit_tokens": 1000,
            },
        },
    )
    session = _FakeSession([bad_first, good_second])
    client = OpenAICompatClient(
        OpenAICompatConfig(base_url="http://127.0.0.1:8000/v1", model="Qwen/Qwen3-8B", api_key=""),
        session=session,
    )
    res = client.complete_json_with_repair(
        [{"role": "user", "content": "Evaluate"}],
        validator=validate_model_annotation,
        max_repairs=1,
        response_format_mode="json_schema",
        json_schema=SINGLE_ITEM_JSON_SCHEMA,
        extra_body={"chat_template_kwargs": {"enable_thinking": True}},
    )
    assert res.status == "repaired"
    assert res.attempt_count == 2
    assert res.first_pass_valid_json is True
    assert "sin pérdida" in res.first_pass_schema_error
    assert res.final_schema_error == ""
    assert res.first_pass.reasoning_content == "Internal chain of thought."
    # First-pass output remains immutable and all tokens across both passes are billed.
    assert res.first_pass.parsed_json["loss_types"] == ["exposure"]
    assert res.parsed["loss_types"] == []
    assert res.total_prompt_tokens == 2150
    assert res.total_cached_prompt_tokens == 1800
    assert res.total_completion_tokens == 200
    assert res.total_reasoning_tokens == 60
    assert "Authorization" not in session.calls[0]["headers"]
    assert session.calls[0]["json"]["chat_template_kwargs"] == {"enable_thinking": True}
    assert session.calls[0]["json"]["response_format"]["type"] == "json_schema"


def test_openai_compat_captures_truncation_and_streaming_ttft() -> None:
    trunc_resp = _FakeResponse(
        200,
        {
            "model": "deepseek-r1-14b",
            "choices": [{"finish_reason": "length", "message": {"content": "<think>still going..."}}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 512, "total_tokens": 1012},
        },
    )
    client = OpenAICompatClient(
        OpenAICompatConfig(base_url="http://127.0.0.1:8000/v1", model="deepseek-r1-14b"),
        session=_FakeSession([trunc_resp]),
    )
    res = client.complete_json_with_repair(
        [{"role": "user", "content": "Evaluate"}],
        max_repairs=0,
        response_format_mode="plain",
    )
    assert res.status == "truncated"
    assert res.first_pass.finish_reason == "length"
    assert res.parsed is None

    stream_lines = [
        'data: {"model":"qwen3","choices":[{"delta":{"reasoning_content":"step 1"}}]}',
        'data: {"model":"qwen3","choices":[{"delta":{"content":"{\\"a\\": 1}"},"finish_reason":"stop"}]}',
        'data: {"model":"qwen3","choices":[],"usage":{"prompt_tokens":100,"completion_tokens":10,"total_tokens":110,"prompt_tokens_details":{"cached_tokens":90}}}',
        "data: [DONE]",
    ]
    stream_client = OpenAICompatClient(
        OpenAICompatConfig(base_url="http://127.0.0.1:8000/v1", model="qwen3"),
        session=_FakeSession([_FakeResponse(200, lines=stream_lines)]),
    )
    att = stream_client.chat_attempt([{"role": "user", "content": "hi"}], stream=True, response_format_mode="plain")
    assert att.status == "ok"
    assert att.ttft_s is not None and att.ttft_s >= 0.0
    assert att.cached_prompt_tokens == 90
    assert att.reasoning_content == "step 1"


def test_checkpoint_resume_is_idempotent_and_preserves_order(tmp_path: Path) -> None:
    cp = tmp_path / "run.jsonl"
    items = [{"id": "a", "h": "h1"}, {"id": "b", "h": "h2"}, {"id": "c", "h": "h3"}]
    calls: list[str] = []

    def worker(it: dict[str, Any]) -> dict[str, Any]:
        calls.append(it["id"])
        return {"value": it["id"].upper()}

    # Pre-populate item 'b' as if resumed after preemption.
    cp.write_text(json.dumps({"item_id": "b", "arm_id": "arm1", "prompt_hash": "h2", "value": "B"}) + "\n")
    out = run_batch_checkpointed(
        items,
        arm_id="arm1",
        item_id_fn=lambda x: x["id"],
        prompt_hash_fn=lambda x: x["h"],
        worker_fn=worker,
        checkpoint_path=cp,
        concurrency=2,
    )
    assert [r["item_id"] for r in out] == ["a", "b", "c"]
    assert set(calls) == {"a", "c"}
    # Second run does zero work.
    calls.clear()
    out2 = run_batch_checkpointed(
        items,
        arm_id="arm1",
        item_id_fn=lambda x: x["id"],
        prompt_hash_fn=lambda x: x["h"],
        worker_fn=worker,
        checkpoint_path=cp,
        concurrency=2,
    )
    assert calls == []
    assert out2 == out


def test_prompt_builders_doc_first_prefix_and_pointer_grounding() -> None:
    doc = (
        "# SYNTH · 10-K 2025\n\n"
        "## [1] First risk heading.\n\nAlpha sentence one. Alpha sentence two.\n\n"
        "## [2] Second risk heading.\n\nBeta sentence one. Beta sentence two.\n"
    )
    item1 = {
        "transition_id": "t-1",
        "ticker": "SYNTH",
        "prior_report_date": "2024-12-31",
        "current_report_date": "2025-12-31",
        "comparison_scope": "both_years",
        "prior_factor_order": "1",
        "prior_heading": "First risk heading.",
        "prior_body": "Alpha sentence one. Dropped 42% exposure clause.",
        "current_factor_order": "1",
        "current_heading": "First risk heading.",
        "current_body": "Alpha sentence one. Alpha sentence two.",
    }
    item2 = {**item1, "transition_id": "t-2", "prior_heading": "Second risk heading.", "prior_body": "Beta sentence one."}

    m1_doc, _ = build_full_doc_messages(item1, doc, layout="doc_first")
    m2_doc, _ = build_full_doc_messages(item2, doc, layout="doc_first")
    # System prompt identical and document prefix in user prompt byte-identical across factors!
    assert m1_doc[0]["content"] == m2_doc[0]["content"]
    prefix_end = m1_doc[1]["content"].index("=== FIN DOCUMENTO AÑO t ===")
    assert m1_doc[1]["content"][:prefix_end] == m2_doc[1]["content"][:prefix_end]

    m1_fac, _ = build_full_doc_messages(item1, doc, layout="factor_first")
    assert m1_fac[1]["content"].startswith("=== FACTOR DE RIESGO")

    # Pointer indexing & verbatim resolution guarantee 100% raw contiguous grounding.
    _, p_doc, c_doc, _ = build_pointer_messages(item1, doc)
    prior_ids = [p_doc.spans[-1].span_id]
    curr_ids = [s.span_id for s in c_doc.spans if "Alpha sentence one" in s.text or "Alpha sentence two" in s.text]
    resolved = resolve_pointer_annotation(
        {
            "transition_id": "t-1",
            "loss_label": "partial",
            "loss_types": ["quantification"],
            "not_loss_reason": "na",
            "evidence_prior_ids": prior_ids,
            "evidence_current_ids": curr_ids,
            "current_not_found": False,
            "confidence": "high",
            "rationale": "Falta 42%.",
        },
        prior_doc=p_doc,
        current_doc=c_doc,
        item=item1,
    )
    assert validate_model_annotation(resolved) == ""
    assert check_raw_contiguous_quote(resolved["evidence_prior"], p_doc.raw_text)
    assert check_raw_contiguous_quote(resolved["evidence_current"], doc)

    # Batch permutations preserve all items cleanly.
    msgs0, ord0, h0 = build_batch30_messages([item1, item2], {"t-1": doc, "t-2": doc}, permutation_seed=0)
    msgs1, ord1, h1 = build_batch30_messages([item1, item2], {"t-1": doc, "t-2": doc}, permutation_seed=1)
    assert len(ord0) == 2 and len(ord1) == 2
    assert h0 != h1
    assert "t-1" in msgs0[1]["content"] and "t-2" in msgs1[1]["content"]

    # Architecture E deterministic aggregation.
    agg = aggregate_propositions_to_annotation(
        item1,
        [
            {"prop_id": "p1", "element_type": "risk", "claim": "Alpha", "verbatim_prior_quote": "Alpha sentence one."},
            {"prop_id": "p2", "element_type": "quantification", "claim": "42%", "verbatim_prior_quote": "Dropped 42% exposure clause."},
        ],
        {
            "verdicts": [
                {"prop_id": "p1", "status": "preserved", "loss_type": "na", "evidence_current": "Alpha sentence one."},
                {"prop_id": "p2", "status": "lost", "loss_type": "quantification", "evidence_current": "no encontrado en 1A/1C"},
            ],
            "not_loss_reason": "na",
            "confidence": "high",
            "rationale": "Se pierde la cifra 42%.",
        },
    )
    assert agg["loss_label"] == "partial"
    assert agg["loss_types"] == ["quantification"]
    assert validate_model_annotation(agg) == ""


def test_evaluator_invalid_denominator_grounding_ipw_bootstrap_and_probes() -> None:
    items = [
        {"transition_id": "i1", "prior_heading": "H1", "prior_body": "Alpha 10% risk.", "comparison_scope": "both_years"},
        {"transition_id": "i2", "prior_heading": "H2", "prior_body": "Beta unchanged.", "comparison_scope": "both_years"},
        {"transition_id": "i3", "prior_heading": "H3", "prior_body": "Gamma COVID gone.", "comparison_scope": "prior_only"},
    ]
    prior_texts = {it["transition_id"]: f"{it['prior_heading']}\n{it['prior_body']}" for it in items}
    current_texts = {"i1": "Alpha risk.", "i2": "Beta unchanged.", "i3": "Unrelated factor."}
    refs = {
        "i1": {"loss_label": "partial", "loss_types": ["quantification"], "not_loss_reason": ""},
        "i2": {"loss_label": "none", "loss_types": [], "not_loss_reason": ""},
        "i3": {"loss_label": "total", "loss_types": ["exposure"], "not_loss_reason": ""},
    }
    preds = {
        "i1": {
            "parsed": {
                "transition_id": "i1",
                "loss_label": "partial",
                "loss_types": ["quantification"],
                "not_loss_reason": "na",
                "evidence_prior": "Alpha 10% risk.",
                "evidence_current": "Alpha risk.",
                "confidence": "high",
                "rationale": "Drops 10%.",
            },
            "status": "ok",
            "first_pass_valid_json": True,
            "first_pass_schema_error": "",
        },
        "i2": {
            "parsed": {
                "transition_id": "i2",
                "loss_label": "none",
                "loss_types": [],
                "not_loss_reason": "na",
                "evidence_prior": "",
                "evidence_current": "",
                "confidence": "high",
                "rationale": "Identical.",
            },
            "status": "ok",
            "first_pass_valid_json": True,
            "first_pass_schema_error": "",
        },
        # i3 truncated -> must stay in denominator as INVALID!
        "i3": {"parsed": None, "status": "truncated", "first_pass_valid_json": False, "first_pass_schema_error": "truncated"},
    }
    ev = evaluate_predictions(items, preds, prior_texts=prior_texts, current_texts=current_texts, references_by_id=refs)
    assert ev["n_assigned"] == 3
    assert ev["reliability"]["invalid_count"] == 1
    assert ev["classification"]["confusion_matrix"]["total"]["INVALID"] == 1.0
    assert ev["classification"]["confusion_matrix"]["total"]["none"] == 0.0
    assert ev["grounding"]["raw_overall_rate"] == 1.0

    # IPW with Rule-of-3 when S- has zero positives.
    ipw = evaluate_ipw_stratified(
        [
            {"gold_label": "partial", "pred_label": "partial", "inclusion_prob": 0.5, "stratum": "S+"},
            {"gold_label": "none", "pred_label": "none", "inclusion_prob": 0.5, "stratum": "S+"},
            {"gold_label": "none", "pred_label": "none", "inclusion_prob": 0.1, "stratum": "S-"},
            {"gold_label": "none", "pred_label": "none", "inclusion_prob": 0.1, "stratum": "S-"},
            {"gold_label": "none", "pred_label": "none", "inclusion_prob": 0.1, "stratum": "S-"},
        ]
    )
    assert ipw["macro_f1"] == 1.0
    assert ipw["screen_s_neg_positives"] == 0
    assert ipw["rule_of_3_upper_bound_s_neg"] == 1.0

    # Paired company bootstrap non-inferiority on identical predictions.
    boot = paired_company_bootstrap(
        [
            {"company": "C1", "gold_label": "partial", "cand_pred": "partial", "ref_pred": "partial"},
            {"company": "C2", "gold_label": "none", "cand_pred": "none", "ref_pred": "none"},
            {"company": "C3", "gold_label": "total", "cand_pred": "total", "ref_pred": "total"},
        ],
        n_replicates=200,
    )
    assert boot["verdict"] == "NON_INFERIOR"
    assert boot["delta_macro_f1"] == 0.0

    # Cost formula check
    assert compute_cost_per_1k(n_factors=1000, c_boot_usd=0.50, c_exec_usd_per_factor=0.002) == 2.5

    # Adversarial probes 14 & 15 self-checks
    probes = build_adversarial_probes_15()
    assert len({p["probe_number"] for p in probes}) == 15
    p14 = next(p for p in probes if p["probe_number"] == 14)
    assert check_raw_contiguous_quote(p14["stitched_quote"], p14["source_text"]) is False
    p15 = next(p for p in probes if p["probe_number"] == 15)
    assert check_current_document_preflight(p15["current_item_1a_text"]) != ""


def test_dev_v0_baselines_a1_and_a2_run_cleanly() -> None:
    rows = list(csv.DictReader(DEV_CSV.open(encoding="utf-8")))
    assert len(rows) == 30
    prior_texts = {r["transition_id"]: f"{r['prior_heading']}\n{r['prior_body']}" for r in rows}
    current_texts = {r["transition_id"]: Path(r["current_item_1a_file"]).read_text(encoding="utf-8") for r in rows}

    for preds in (
        predict_a1_constant(rows, label="none"),
        predict_a1_constant(rows, label="partial"),
        predict_a1_seeded_prior(rows, seed=42),
        predict_a2_lexical_heuristic(rows, current_texts=current_texts),
    ):
        ev = evaluate_predictions(rows, preds, prior_texts=prior_texts, current_texts=current_texts)
        assert ev["reliability"]["final_schema_pass_rate"] == 1.0
        assert ev["grounding"]["raw_overall_rate"] == 1.0
