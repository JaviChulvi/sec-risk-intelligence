"""OpenAI-compatible inference client for open-weight serving (vLLM/SGLang) and APIs.

Closes all nine Study 2 harness gaps (OW-14, OW-15):
1. Structured ``json_schema``, ``json_object``, and plain decoding modes.
2. Arbitrary ``extra_body`` (``chat_template_kwargs``, ``reasoning_effort``, ``seed``, ``top_p``).
3. Separate ``reasoning_content`` capture and ``<think>``/Harmony/Gemma stripping without
   corrupting raw text or failing on braces inside reasoning traces.
4. Graceful capture of ``finish_reason == "length"`` (stays in evaluation denominator).
5. Capped 1-shot schema/JSON repair preserving immutable first-pass raw outputs and billing
   all tokens across both attempts.
6. Per-arm configurable token/timeout budgets.
7. Per-request latency, TTFT (when streaming), ``cached_prompt_tokens``, ``reasoning_tokens``,
   and throughput telemetry.
8. Empty/placeholder API keys for local Colab OpenAI-compatible servers.
9. Bounded multi-threaded concurrency with idempotent JSONL checkpoint/resume keyed by
   ``(item_id, arm_id, prompt_hash)``.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Sequence

import requests

from src.settings import load_dotenv


ResponseFormatMode = Literal["json_schema", "json_object", "plain"]

DEFAULT_TIMEOUT_SECONDS = 240
DEFAULT_MAX_TOKENS = 2048

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_UNCLOSED_THINK_RE = re.compile(r"<think>.*\Z", re.DOTALL | re.IGNORECASE)
_GEMMA_THOUGHT_RE = re.compile(
    r"(?:<\|thought\|>.*?<\|thought\|>|<unused94>thought.*?<unused95>)",
    re.DOTALL | re.IGNORECASE,
)
_HARMONY_FINAL_RE = re.compile(
    r"<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|\Z)",
    re.DOTALL,
)
_HARMONY_ANALYSIS_RE = re.compile(
    r"<\|channel\|>analysis<\|message\|>.*?(?:<\|end\|>|<\|start\|>)",
    re.DOTALL,
)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class OpenAICompatConfig:
    base_url: str
    model: str
    api_key: str = ""
    timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS
    default_extra_body: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InferenceAttempt:
    attempt_index: int
    status: str  # ok | truncated | empty | http_error | transport_error | json_error
    raw_content: str
    cleaned_content: str
    reasoning_content: str
    finish_reason: str | None
    server_model: str | None
    prompt_tokens: int
    cached_prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    total_tokens: int
    ttft_s: float | None
    total_latency_s: float
    tokens_per_s: float | None
    http_status: int | None = None
    error: str = ""
    parsed_json: dict[str, Any] | None = None
    schema_error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ValidatedCompletion:
    status: str  # ok | repaired | truncated | json_error | schema_error | error
    first_pass: InferenceAttempt
    repair_pass: InferenceAttempt | None
    parsed: dict[str, Any] | None
    first_pass_valid_json: bool
    first_pass_schema_error: str
    final_schema_error: str
    attempt_count: int
    total_prompt_tokens: int
    total_cached_prompt_tokens: int
    total_completion_tokens: int
    total_reasoning_tokens: int
    total_tokens: int
    total_latency_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "first_pass": self.first_pass.to_dict(),
            "repair_pass": self.repair_pass.to_dict() if self.repair_pass else None,
            "parsed": self.parsed,
            "first_pass_valid_json": self.first_pass_valid_json,
            "first_pass_schema_error": self.first_pass_schema_error,
            "final_schema_error": self.final_schema_error,
            "attempt_count": self.attempt_count,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_cached_prompt_tokens": self.total_cached_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_reasoning_tokens": self.total_reasoning_tokens,
            "total_tokens": self.total_tokens,
            "total_latency_s": round(self.total_latency_s, 4),
        }


def strip_reasoning_wrappers(text: str) -> tuple[str, str]:
    """Separate inline reasoning wrappers (<think>, Harmony, Gemma) from final text.

    Returns ``(visible_text, extracted_inline_reasoning)``. Never mutates the original
    string stored by callers.
    """
    if not text:
        return "", ""

    inline_thoughts: list[str] = []

    harmony_final = _HARMONY_FINAL_RE.search(text)
    if harmony_final:
        for match in _HARMONY_ANALYSIS_RE.finditer(text):
            inline_thoughts.append(match.group(0).strip())
        return harmony_final.group(1).strip(), "\n".join(inline_thoughts).strip()

    cleaned = text
    for pattern in (_THINK_BLOCK_RE, _GEMMA_THOUGHT_RE):
        for match in pattern.finditer(cleaned):
            inline_thoughts.append(match.group(0).strip())
        cleaned = pattern.sub("", cleaned)

    unclosed = _UNCLOSED_THINK_RE.search(cleaned)
    if unclosed:
        inline_thoughts.append(unclosed.group(0).strip())
        cleaned = cleaned[: unclosed.start()]

    return cleaned.strip(), "\n".join(inline_thoughts).strip()


def extract_json_object(content: str) -> tuple[dict[str, Any] | None, str]:
    """Parse a JSON object from model output after stripping reasoning wrappers and fences.

    Returns ``(parsed_dict, error_message)``.
    """
    visible, _ = strip_reasoning_wrappers(content)
    if not visible:
        return None, "Empty visible content after stripping reasoning wrappers."

    candidates: list[str] = [visible]
    fenced = _CODE_FENCE_RE.findall(visible)
    if fenced:
        candidates = list(reversed(fenced)) + candidates

    for candidate in candidates:
        candidate = candidate.strip()
        if not candidate:
            continue
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj, ""
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    decoded_dicts: list[dict[str, Any]] = []
    pos = 0
    while True:
        start = visible.find("{", pos)
        if start == -1:
            break
        try:
            obj, end = decoder.raw_decode(visible, start)
            if isinstance(obj, dict):
                decoded_dicts.append(obj)
            pos = max(end, start + 1)
        except json.JSONDecodeError:
            pos = start + 1

    if decoded_dicts:
        # Prefer the last top-level dict (models sometimes emit scratch dicts before final JSON).
        return decoded_dicts[-1], ""

    return None, "Visible content did not contain a valid JSON object."


def _extract_usage_fields(usage: dict[str, Any] | None) -> tuple[int, int, int, int, int]:
    if not isinstance(usage, dict):
        return 0, 0, 0, 0, 0
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    total_tokens = int(usage.get("total_tokens") or (prompt_tokens + completion_tokens))

    prompt_details = usage.get("prompt_tokens_details") or {}
    cached_prompt = int(
        prompt_details.get("cached_tokens")
        or usage.get("prompt_cache_hit_tokens")
        or 0
    )

    completion_details = usage.get("completion_tokens_details") or {}
    reasoning_tokens = int(
        completion_details.get("reasoning_tokens")
        or usage.get("reasoning_tokens")
        or 0
    )
    return prompt_tokens, cached_prompt, completion_tokens, reasoning_tokens, total_tokens


class OpenAICompatClient:
    """Thread-safe OpenAI-compatible client supporting vLLM, SGLang, and hosted APIs."""

    def __init__(
        self,
        config: OpenAICompatConfig,
        session: requests.Session | None = None,
    ) -> None:
        if not config.base_url:
            raise ValueError("base_url must be non-empty.")
        if not config.model:
            raise ValueError("model must be non-empty.")
        self.config = config
        self._fixed_session = session
        self._thread_local = threading.local()

    @classmethod
    def from_local_server(
        cls,
        model: str,
        base_url: str = "http://127.0.0.1:8000/v1",
        *,
        api_key: str = "EMPTY",
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
        default_extra_body: dict[str, Any] | None = None,
    ) -> "OpenAICompatClient":
        return cls(
            OpenAICompatConfig(
                base_url=base_url,
                model=model,
                api_key=api_key,
                timeout_seconds=timeout_seconds,
                default_extra_body=dict(default_extra_body or {}),
            )
        )

    @classmethod
    def from_env_deepseek(
        cls,
        env_path: Path | str = ".env",
        *,
        model: str | None = None,
        base_url: str | None = None,
        timeout_seconds: int = DEFAULT_TIMEOUT_SECONDS,
    ) -> "OpenAICompatClient":
        load_dotenv(env_path)
        api_key = os.environ.get("DEEPSEEK_API_KEY", "")
        resolved_model = model or os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
        resolved_url = base_url or os.environ.get("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
        if not api_key:
            raise RuntimeError("Missing DEEPSEEK_API_KEY in environment or .env.")
        return cls(
            OpenAICompatConfig(
                base_url=resolved_url,
                model=resolved_model,
                api_key=api_key,
                timeout_seconds=timeout_seconds,
            )
        )

    def _session(self) -> requests.Session:
        if self._fixed_session is not None:
            return self._fixed_session
        session = getattr(self._thread_local, "session", None)
        if session is None:
            session = requests.Session()
            self._thread_local.session = session
        return session

    def _chat_url(self) -> str:
        base = self.config.base_url.rstrip("/")
        if base.endswith("/chat/completions"):
            return base
        return f"{base}/chat/completions"

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _build_payload(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: int,
        temperature: float | None,
        top_p: float | None,
        seed: int | None,
        response_format_mode: ResponseFormatMode,
        json_schema: dict[str, Any] | None,
        json_schema_name: str,
        extra_body: dict[str, Any] | None,
        stream: bool,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "stream": stream,
        }
        if stream:
            payload["stream_options"] = {"include_usage": True}
        if temperature is not None:
            payload["temperature"] = temperature
        if top_p is not None:
            payload["top_p"] = top_p
        if seed is not None:
            payload["seed"] = seed

        if response_format_mode == "json_schema":
            if not json_schema:
                raise ValueError("json_schema is required when response_format_mode='json_schema'.")
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": json_schema_name,
                    "strict": True,
                    "schema": json_schema,
                },
            }
        elif response_format_mode == "json_object":
            payload["response_format"] = {"type": "json_object"}

        merged_extra = {**self.config.default_extra_body, **(extra_body or {})}
        for key, value in merged_extra.items():
            payload[key] = value
        return payload

    def chat_attempt(
        self,
        messages: list[dict[str, str]],
        *,
        attempt_index: int = 1,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float | None = 0.0,
        top_p: float | None = None,
        seed: int | None = 42,
        response_format_mode: ResponseFormatMode = "json_object",
        json_schema: dict[str, Any] | None = None,
        json_schema_name: str = "information_loss_annotation",
        extra_body: dict[str, Any] | None = None,
        stream: bool = False,
        transport_retries: int = 2,
    ) -> InferenceAttempt:
        """Execute a single chat completion attempt, capturing telemetry without raising."""
        payload = self._build_payload(
            messages,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            response_format_mode=response_format_mode,
            json_schema=json_schema,
            json_schema_name=json_schema_name,
            extra_body=extra_body,
            stream=stream,
        )
        url = self._chat_url()
        headers = self._headers()

        for retry in range(transport_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = self._session().post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.config.timeout_seconds,
                    stream=stream,
                )
            except requests.RequestException as exc:
                elapsed = time.perf_counter() - t0
                if retry < transport_retries:
                    time.sleep(min(2**retry, 8))
                    continue
                return InferenceAttempt(
                    attempt_index=attempt_index,
                    status="transport_error",
                    raw_content="",
                    cleaned_content="",
                    reasoning_content="",
                    finish_reason=None,
                    server_model=None,
                    prompt_tokens=0,
                    cached_prompt_tokens=0,
                    completion_tokens=0,
                    reasoning_tokens=0,
                    total_tokens=0,
                    ttft_s=None,
                    total_latency_s=elapsed,
                    tokens_per_s=None,
                    http_status=None,
                    error=f"Transport error: {exc}",
                )

            if resp.status_code in {429, 500, 502, 503, 504} and retry < transport_retries:
                resp.close()
                time.sleep(min(2**retry, 8))
                continue

            if not resp.ok:
                elapsed = time.perf_counter() - t0
                body_preview = resp.text[:800]
                if self.config.api_key:
                    body_preview = body_preview.replace(self.config.api_key, "[redacted]")
                return InferenceAttempt(
                    attempt_index=attempt_index,
                    status="http_error",
                    raw_content="",
                    cleaned_content="",
                    reasoning_content="",
                    finish_reason=None,
                    server_model=None,
                    prompt_tokens=0,
                    cached_prompt_tokens=0,
                    completion_tokens=0,
                    reasoning_tokens=0,
                    total_tokens=0,
                    ttft_s=None,
                    total_latency_s=elapsed,
                    tokens_per_s=None,
                    http_status=resp.status_code,
                    error=f"HTTP {resp.status_code}: {body_preview}",
                )

            if stream:
                return self._consume_stream(resp, t0=t0, attempt_index=attempt_index)
            return self._consume_json(resp, t0=t0, attempt_index=attempt_index)

        # Unreachable safeguard.
        return InferenceAttempt(
            attempt_index=attempt_index,
            status="transport_error",
            raw_content="",
            cleaned_content="",
            reasoning_content="",
            finish_reason=None,
            server_model=None,
            prompt_tokens=0,
            cached_prompt_tokens=0,
            completion_tokens=0,
            reasoning_tokens=0,
            total_tokens=0,
            ttft_s=None,
            total_latency_s=0.0,
            tokens_per_s=None,
            error="Exhausted retries.",
        )

    def _consume_json(
        self,
        resp: requests.Response,
        *,
        t0: float,
        attempt_index: int,
    ) -> InferenceAttempt:
        elapsed = time.perf_counter() - t0
        try:
            raw = resp.json()
        except json.JSONDecodeError as exc:
            return InferenceAttempt(
                attempt_index=attempt_index,
                status="http_error",
                raw_content=resp.text[:2000],
                cleaned_content="",
                reasoning_content="",
                finish_reason=None,
                server_model=None,
                prompt_tokens=0,
                cached_prompt_tokens=0,
                completion_tokens=0,
                reasoning_tokens=0,
                total_tokens=0,
                ttft_s=None,
                total_latency_s=elapsed,
                tokens_per_s=None,
                http_status=resp.status_code,
                error=f"Invalid HTTP JSON response: {exc}",
            )

        choices = raw.get("choices") or []
        choice = choices[0] if choices else {}
        message = choice.get("message") or {}
        raw_content = message.get("content") or ""
        api_reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        finish_reason = choice.get("finish_reason")
        server_model = raw.get("model")
        p_tok, c_hit, c_tok, r_tok, t_tok = _extract_usage_fields(raw.get("usage"))
        visible, inline_reasoning = strip_reasoning_wrappers(raw_content)
        reasoning_combined = "\n".join(x for x in (api_reasoning.strip(), inline_reasoning) if x)
        tok_s = (c_tok / elapsed) if (c_tok > 0 and elapsed > 0) else None

        if finish_reason == "length":
            status = "truncated"
            err = "Response truncated (finish_reason='length')."
        elif not visible.strip():
            status = "empty"
            err = "Empty visible content."
        else:
            status = "ok"
            err = ""

        return InferenceAttempt(
            attempt_index=attempt_index,
            status=status,
            raw_content=raw_content,
            cleaned_content=visible,
            reasoning_content=reasoning_combined,
            finish_reason=finish_reason,
            server_model=server_model,
            prompt_tokens=p_tok,
            cached_prompt_tokens=c_hit,
            completion_tokens=c_tok,
            reasoning_tokens=r_tok,
            total_tokens=t_tok,
            ttft_s=None,
            total_latency_s=elapsed,
            tokens_per_s=round(tok_s, 2) if tok_s is not None else None,
            http_status=resp.status_code,
            error=err,
        )

    def _consume_stream(
        self,
        resp: requests.Response,
        *,
        t0: float,
        attempt_index: int,
    ) -> InferenceAttempt:
        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        finish_reason: str | None = None
        server_model: str | None = None
        usage: dict[str, Any] | None = None
        ttft_s: float | None = None

        try:
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                line = raw_line.strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if chunk.get("model"):
                    server_model = chunk["model"]
                if chunk.get("usage"):
                    usage = chunk["usage"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta") or {}
                d_content = delta.get("content") or ""
                d_reason = delta.get("reasoning_content") or delta.get("reasoning") or ""
                if (d_content or d_reason) and ttft_s is None:
                    ttft_s = time.perf_counter() - t0
                if d_content:
                    content_parts.append(d_content)
                if d_reason:
                    reasoning_parts.append(d_reason)
        finally:
            resp.close()

        elapsed = time.perf_counter() - t0
        raw_content = "".join(content_parts)
        api_reasoning = "".join(reasoning_parts)
        p_tok, c_hit, c_tok, r_tok, t_tok = _extract_usage_fields(usage)
        visible, inline_reasoning = strip_reasoning_wrappers(raw_content)
        reasoning_combined = "\n".join(x for x in (api_reasoning.strip(), inline_reasoning) if x)
        tok_s = (c_tok / elapsed) if (c_tok > 0 and elapsed > 0) else None

        if finish_reason == "length":
            status = "truncated"
            err = "Response truncated (finish_reason='length')."
        elif not visible.strip():
            status = "empty"
            err = "Empty visible content."
        else:
            status = "ok"
            err = ""

        return InferenceAttempt(
            attempt_index=attempt_index,
            status=status,
            raw_content=raw_content,
            cleaned_content=visible,
            reasoning_content=reasoning_combined,
            finish_reason=finish_reason,
            server_model=server_model,
            prompt_tokens=p_tok,
            cached_prompt_tokens=c_hit,
            completion_tokens=c_tok,
            reasoning_tokens=r_tok,
            total_tokens=t_tok,
            ttft_s=round(ttft_s, 4) if ttft_s is not None else None,
            total_latency_s=elapsed,
            tokens_per_s=round(tok_s, 2) if tok_s is not None else None,
            http_status=resp.status_code,
            error=err,
        )

    def complete_json_with_repair(
        self,
        messages: list[dict[str, str]],
        *,
        validator: Callable[[dict[str, Any]], str] | None = None,
        max_repairs: int = 1,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float | None = 0.0,
        top_p: float | None = None,
        seed: int | None = 42,
        response_format_mode: ResponseFormatMode = "json_object",
        json_schema: dict[str, Any] | None = None,
        json_schema_name: str = "information_loss_annotation",
        extra_body: dict[str, Any] | None = None,
        stream: bool = False,
        transport_retries: int = 2,
    ) -> ValidatedCompletion:
        """Run attempt 1, parse & validate JSON, and optionally issue at most ``max_repairs``."""
        first = self.chat_attempt(
            messages,
            attempt_index=1,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=seed,
            response_format_mode=response_format_mode,
            json_schema=json_schema,
            json_schema_name=json_schema_name,
            extra_body=extra_body,
            stream=stream,
            transport_retries=transport_retries,
        )

        first_parsed: dict[str, Any] | None = None
        first_json_err = ""
        first_schema_err = ""
        if first.status in {"ok", "truncated"} and first.raw_content:
            first_parsed, first_json_err = extract_json_object(first.raw_content)
            if first_parsed is not None and validator is not None:
                first_schema_err = validator(first_parsed)
        else:
            first_json_err = first.error or first.status

        first_enriched = InferenceAttempt(
            **{
                **first.to_dict(),
                "parsed_json": first_parsed,
                "schema_error": first_schema_err or first_json_err,
            }
        )
        first_valid_json = first_parsed is not None and first.status == "ok"
        first_valid_all = first_valid_json and not first_schema_err

        if first_valid_all or max_repairs <= 0 or first.status in {"http_error", "transport_error"}:
            if first_valid_all:
                final_status = "ok"
            elif first.status == "truncated":
                final_status = "truncated"
            elif first.status in {"http_error", "transport_error"}:
                final_status = "error"
            elif first_parsed is None:
                final_status = "json_error"
            else:
                final_status = "schema_error"
            return ValidatedCompletion(
                status=final_status,
                first_pass=first_enriched,
                repair_pass=None,
                parsed=first_parsed if first_valid_all else first_parsed,
                first_pass_valid_json=first_valid_json,
                first_pass_schema_error=first_schema_err or first_json_err,
                final_schema_error=first_schema_err or first_json_err,
                attempt_count=1,
                total_prompt_tokens=first.prompt_tokens,
                total_cached_prompt_tokens=first.cached_prompt_tokens,
                total_completion_tokens=first.completion_tokens,
                total_reasoning_tokens=first.reasoning_tokens,
                total_tokens=first.total_tokens,
                total_latency_s=first.total_latency_s,
            )

        # Single capped repair turn preserving first_pass immutably and billing all tokens.
        repair_reason = first_schema_err or first_json_err or first.error
        prior_excerpt = (first.cleaned_content or first.raw_content)[:2400]
        repair_messages = [
            *messages,
            {"role": "assistant", "content": prior_excerpt or "(empty)"},
            {
                "role": "user",
                "content": (
                    "Tu respuesta anterior incumplió el esquema o formato JSON requerido.\n"
                    f"Error exacto: {repair_reason}\n"
                    "Devuelve ÚNICAMENTE el objeto JSON corregido, completo y válido, sin texto adicional."
                ),
            },
        ]
        second = self.chat_attempt(
            repair_messages,
            attempt_index=2,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            seed=(seed + 1) if seed is not None else None,
            response_format_mode=response_format_mode,
            json_schema=json_schema,
            json_schema_name=json_schema_name,
            extra_body=extra_body,
            stream=stream,
            transport_retries=transport_retries,
        )

        second_parsed: dict[str, Any] | None = None
        second_json_err = ""
        second_schema_err = ""
        if second.status in {"ok", "truncated"} and second.raw_content:
            second_parsed, second_json_err = extract_json_object(second.raw_content)
            if second_parsed is not None and validator is not None:
                second_schema_err = validator(second_parsed)
        else:
            second_json_err = second.error or second.status

        second_enriched = InferenceAttempt(
            **{
                **second.to_dict(),
                "parsed_json": second_parsed,
                "schema_error": second_schema_err or second_json_err,
            }
        )
        second_valid_all = second_parsed is not None and second.status == "ok" and not second_schema_err
        if second_valid_all:
            final_status = "repaired"
            final_err = ""
            final_parsed = second_parsed
        else:
            final_err = second_schema_err or second_json_err or second.error
            final_parsed = second_parsed if second_parsed is not None else first_parsed
            if second.status == "truncated":
                final_status = "truncated"
            elif second.status in {"http_error", "transport_error"}:
                final_status = "error"
            elif second_parsed is None:
                final_status = "json_error"
            else:
                final_status = "schema_error"

        return ValidatedCompletion(
            status=final_status,
            first_pass=first_enriched,
            repair_pass=second_enriched,
            parsed=final_parsed,
            first_pass_valid_json=first_valid_json,
            first_pass_schema_error=first_schema_err or first_json_err,
            final_schema_error=final_err,
            attempt_count=2,
            total_prompt_tokens=first.prompt_tokens + second.prompt_tokens,
            total_cached_prompt_tokens=first.cached_prompt_tokens + second.cached_prompt_tokens,
            total_completion_tokens=first.completion_tokens + second.completion_tokens,
            total_reasoning_tokens=first.reasoning_tokens + second.reasoning_tokens,
            total_tokens=first.total_tokens + second.total_tokens,
            total_latency_s=first.total_latency_s + second.total_latency_s,
        )


def load_checkpoint_jsonl(
    path: Path | str,
    *,
    arm_id: str | None = None,
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """Load completed records keyed by ``(item_id, arm_id, prompt_hash)``."""
    checkpoint_path = Path(path)
    records: dict[tuple[str, str, str], dict[str, Any]] = {}
    if not checkpoint_path.exists():
        return records
    with checkpoint_path.open("r", encoding="utf-8") as stream:
        for line in stream:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (
                str(record.get("item_id", "")),
                str(record.get("arm_id", "")),
                str(record.get("prompt_hash", "")),
            )
            if arm_id is not None and key[1] != arm_id:
                continue
            records[key] = record
    return records


def run_batch_checkpointed(
    items: Sequence[dict[str, Any]],
    *,
    arm_id: str,
    item_id_fn: Callable[[dict[str, Any]], str],
    prompt_hash_fn: Callable[[dict[str, Any]], str],
    worker_fn: Callable[[dict[str, Any]], dict[str, Any]],
    checkpoint_path: Path | str,
    concurrency: int = 1,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> list[dict[str, Any]]:
    """Execute ``worker_fn`` over ``items`` with bounded concurrency and idempotent JSONL resume.

    Preserves deterministic input ordering in the returned list. Already-persisted
    ``(item_id, arm_id, prompt_hash)`` rows are reused without re-querying the server.
    """
    if concurrency < 1:
        raise ValueError("concurrency must be >= 1.")

    cp_path = Path(checkpoint_path)
    cp_path.parent.mkdir(parents=True, exist_ok=True)
    existing = load_checkpoint_jsonl(cp_path, arm_id=arm_id)
    results_by_key: dict[tuple[str, str, str], dict[str, Any]] = dict(existing)

    pending: list[tuple[tuple[str, str, str], dict[str, Any]]] = []
    ordered_keys: list[tuple[str, str, str]] = []
    for item in items:
        key = (item_id_fn(item), arm_id, prompt_hash_fn(item))
        ordered_keys.append(key)
        if key not in results_by_key:
            pending.append((key, item))

    total = len(items)
    completed = total - len(pending)
    write_lock = threading.Lock()

    def _run_one(key: tuple[str, str, str], item: dict[str, Any]) -> tuple[tuple[str, str, str], dict[str, Any]]:
        payload = worker_fn(item)
        record = {
            "item_id": key[0],
            "arm_id": key[1],
            "prompt_hash": key[2],
            **payload,
        }
        return key, record

    def _persist(key: tuple[str, str, str], record: dict[str, Any]) -> None:
        nonlocal completed
        with write_lock:
            with cp_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
            results_by_key[key] = record
            completed += 1
            if progress_callback is not None:
                progress_callback(completed, total, key[0])

    if concurrency == 1:
        for key, item in pending:
            k, rec = _run_one(key, item)
            _persist(k, rec)
    else:
        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = [executor.submit(_run_one, key, item) for key, item in pending]
            for future in as_completed(futures):
                k, rec = future.result()
                _persist(k, rec)

    return [results_by_key[key] for key in ordered_keys]
