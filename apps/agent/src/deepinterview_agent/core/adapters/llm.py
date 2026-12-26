"""LLM adapter factory + real adapters (lazy-imported SDKs).

``get_llm(settings)`` returns the deterministic :class:`MockLLM` unless an LLM
provider is selected *and* its API key is present; otherwise it logs a warning
and falls back to the mock. Real adapters import their SDK inside methods so the
module imports cleanly with no SDK installed.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from weakref import WeakSet

from ..logging import get_logger
from .base import LLMAdapter
from .mock import MockLLM

if TYPE_CHECKING:
    from ..config import Settings

log = get_logger(__name__)

# Per-call ceiling so a stalled provider call can never hang a pipeline forever
# (the prep graph's per-node try/except only fires once the call RETURNS).
_DEFAULT_TIMEOUT_SEC = 90.0


def _schema_prompt(system: str, schema: type) -> str:
    """Append the JSON Schema to the system prompt (provider-agnostic).

    Both Gemini's ``response_schema`` and OpenAI's strict structured outputs
    reject free-form maps like our ``LocalizedText = dict[str, str]``
    (additionalProperties), so the reliable cross-provider pattern is JSON mode
    + the schema in the prompt + Pydantic validation of the result.
    """
    schema_json = json.dumps(schema.model_json_schema())
    return (
        f"{system}\n\nReturn ONLY a single JSON value that conforms to this "
        f"JSON Schema (no markdown, no commentary):\n{schema_json}"
    )


def _loads_json(text: str) -> Any:
    """Parse JSON from an LLM response, tolerating ```json fences, stray prose, and
    *trailing* "Extra data".

    The keystone failure this fixes: the question planner has the largest schema,
    so its real Gemini response is the biggest — and a complete JSON object was
    sometimes FOLLOWED by extra content (a second object / trailing commentary).
    Plain ``json.loads`` raises ``Extra data`` on that, and the old greedy
    ``\\{.*\\}`` fallback spanned to the LAST brace (swallowing the trailing junk
    into invalid JSON), so every plan silently fell back to the generic mock —
    an interview that asks one question literally titled "mock". ``raw_decode``
    returns the FIRST complete JSON value and ignores anything after it.
    """
    import re

    t = (text or "").strip()
    # Strip reasoning blocks BEFORE looking for JSON. Local reasoning models
    # (Qwen3 via Ollama) routinely return "<think>…</think>" inline in content,
    # and the tolerant scan below takes the FIRST '{' it sees — so a brace
    # anywhere in the model's scratchpad would be decoded instead of the answer.
    # Cloud models don't emit these tags, so this is a no-op for them.
    t = re.sub(r"<(think|thinking)>.*?</\1>", "", t, flags=re.DOTALL | re.IGNORECASE).strip()
    # An unterminated block means the reply was cut off mid-thought; everything
    # after the opening tag is scratchpad, never the answer.
    t = re.sub(r"<(think|thinking)>.*\Z", "", t, flags=re.DOTALL | re.IGNORECASE).strip()
    # Strip a wrapping ```json ... ``` / ``` ... ``` markdown fence, if present.
    if t.startswith("```"):
        t = re.sub(r"^```[^\n]*\n?", "", t)
        t = re.sub(r"\n?```\s*$", "", t).strip()
    # Fast path: a single clean JSON value.
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    # Tolerant path: decode the first complete JSON value starting at the first
    # '{' or '[', ignoring any trailing data (raw_decode is "Extra data"-safe).
    decoder = json.JSONDecoder()
    for i, ch in enumerate(t):
        if ch in "{[":
            try:
                obj, _end = decoder.raw_decode(t, i)
                return obj
            except json.JSONDecodeError:
                continue
    raise json.JSONDecodeError("no JSON value found in LLM response", t, 0)


class QuotaExhaustedError(RuntimeError):
    """Non-retriable provider quota exhaustion (e.g., daily RPD limit)."""


class TruncatedLLMResponseError(ValueError):
    """Provider stopped on MAX_TOKENS before finishing the structured output."""


def _is_gemini_3(model: str) -> bool:
    return (model or "").strip().lower().startswith("gemini-3")


def _extract_status_code(exc: Exception) -> int | None:
    code = getattr(exc, "code", None)
    if isinstance(code, int) and code > 0:
        return code
    resp = getattr(exc, "response", None)
    status_code = getattr(resp, "status_code", None)
    if isinstance(status_code, int) and status_code > 0:
        return status_code
    return None


def _is_daily_quota_error(exc: Exception) -> bool:
    """True when a 429 indicates exhausted daily quota rather than transient RPM."""
    text = f"{exc} {getattr(exc, 'details', '')} {getattr(exc, 'message', '')}".lower()
    return any(
        marker in text
        for marker in (
            "perday",
            "per_day",
            "generaterequestsperday",
            "limit: 0",
            "quota exceeded for metric",
            "daily limit",
        )
    )


def _is_transient_retryable(exc: Exception) -> bool:
    if isinstance(exc, (TimeoutError, asyncio.TimeoutError)):
        return False
    code = _extract_status_code(exc)
    if code in (503, 504):
        return True
    if code == 429:
        return not _is_daily_quota_error(exc)
    text = str(exc).lower()
    if "429" in text or "resource_exhausted" in text:
        return not _is_daily_quota_error(exc)
    return "503" in text or "504" in text or "unavailable" in text


def _check_not_truncated(resp: Any) -> None:
    """Raise TruncatedLLMResponseError if Gemini stopped due to MAX_TOKENS."""
    candidates = getattr(resp, "candidates", None) or []
    if not candidates:
        return
    reason = getattr(candidates[0], "finish_reason", None)
    if reason is None:
        return
    reason_name = getattr(reason, "name", None) or str(reason)
    if "MAX_TOKENS" in str(reason_name).upper():
        raise TruncatedLLMResponseError(
            f"Gemini response truncated (finish_reason={reason_name})"
        )


class GeminiLLM:
    """Google Gemini via ``google-genai`` (lazy import)."""

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
        *,
        max_output_tokens: int | None = None,
        thinking_budget: int | None = None,
        thinking_level: str | None = None,
        max_retries: int = 0,
        schema_max_output_tokens: dict[str, int] | None = None,
    ) -> None:
        # No default model: ids retire fast, so the current id lives in ONE
        # place (Settings.gemini_model) and must be passed in explicitly.
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_sec
        self._max_output_tokens = max_output_tokens
        self._thinking_budget = thinking_budget
        self._thinking_level = thinking_level
        self._max_retries = max(0, int(max_retries))
        self._schema_max_output_tokens = dict(schema_max_output_tokens or {})

    def _client(self) -> Any:
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover - depends on optional SDK
            raise RuntimeError(
                "google-genai is not installed; install the 'gemini' extra."
            ) from exc
        return genai.Client(api_key=self._api_key)

    def _build_config(
        self,
        *,
        system: str,
        json_mode: bool = False,
        schema_name: str = "",
    ) -> dict[str, Any]:
        config: dict[str, Any] = {"system_instruction": system}
        if json_mode:
            config["response_mime_type"] = "application/json"
        max_tokens = self._schema_max_output_tokens.get(schema_name, self._max_output_tokens)
        if max_tokens is not None:
            config["max_output_tokens"] = int(max_tokens)
        if _is_gemini_3(self._model):
            if self._thinking_level:
                config["thinking_config"] = {"thinking_level": self._thinking_level}
        elif self._thinking_budget is not None:
            config["thinking_config"] = {"thinking_budget": int(self._thinking_budget)}
        return config

    async def _generate_with_policy(self, *, contents: str, config: dict[str, Any]) -> Any:
        client = self._client()
        deadline = time.monotonic() + self._timeout
        attempt = 0
        while True:
            remaining = max(0.1, deadline - time.monotonic())
            try:
                resp = await asyncio.wait_for(
                    client.aio.models.generate_content(
                        model=self._model,
                        contents=contents,
                        config=config,
                    ),
                    timeout=remaining,
                )
                _check_not_truncated(resp)
                return resp
            except Exception as exc:
                if _is_daily_quota_error(exc):
                    raise QuotaExhaustedError(
                        f"Gemini daily quota exhausted for {self._model}: {exc}"
                    ) from exc
                if attempt >= self._max_retries or not _is_transient_retryable(exc):
                    raise
                backoff = random.uniform(1.0, 2.0)
                if (deadline - time.monotonic()) <= (backoff + 2.0):
                    raise
                attempt += 1
                log.warning(
                    "GeminiLLM: transient error (%s); retrying once in %.2fs",
                    exc,
                    backoff,
                )
                await asyncio.sleep(backoff)

    async def complete_text(self, *, system: str, user: str) -> str:
        config = self._build_config(system=system, json_mode=False)
        resp = await self._generate_with_policy(contents=user, config=config)
        return resp.text or ""

    async def complete_json(self, *, system: str, user: str, schema: type) -> Any:
        # JSON mode + schema-in-prompt (see _schema_prompt for why not
        # ``response_schema``).
        schema_name = getattr(schema, "__name__", "")
        config = self._build_config(
            system=_schema_prompt(system, schema),
            json_mode=True,
            schema_name=schema_name,
        )
        resp = await self._generate_with_policy(contents=user, config=config)
        return schema.model_validate(_loads_json(resp.text or "{}"))


class OpenAILLM:
    """OpenAI — and any OpenAI-compatible server — via the ``openai`` SDK.

    ``base_url`` is what makes the local path possible: pointed at Ollama's
    ``/v1`` it drives the whole prep/post pipeline with no cloud key. See
    :class:`OllamaLLM`.
    """

    def __init__(
        self,
        api_key: str,
        model: str,
        timeout_sec: float = _DEFAULT_TIMEOUT_SEC,
        base_url: str | None = None,
    ) -> None:
        # No default model — see GeminiLLM.__init__; Settings.openai_model is
        # the single source of truth.
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_sec
        self._base_url = base_url

    def _client(self) -> Any:
        try:
            from openai import AsyncOpenAI
        except ImportError as exc:  # pragma: no cover - depends on optional SDK
            raise RuntimeError(
                "openai is not installed; install the 'openai' extra."
            ) from exc
        return AsyncOpenAI(api_key=self._api_key, base_url=self._base_url)

    async def complete_text(self, *, system: str, user: str) -> str:
        client = self._client()
        resp = await asyncio.wait_for(
            client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            ),
            timeout=self._timeout,
        )
        return resp.choices[0].message.content or ""

    async def complete_json(self, *, system: str, user: str, schema: type) -> Any:
        # JSON mode + schema-in-prompt, NOT strict structured outputs: OpenAI's
        # strict mode rejects free-form maps (additionalProperties) like our
        # ``LocalizedText = dict[str, str]``, which would silently break the
        # question planner (every plan falling back to mock). Same pattern as
        # the Gemini adapter; Pydantic validates the result either way.
        client = self._client()
        resp = await asyncio.wait_for(
            client.chat.completions.create(
                model=self._model,
                messages=[
                    {"role": "system", "content": _schema_prompt(system, schema)},
                    {"role": "user", "content": user},
                ],
                response_format={"type": "json_object"},
            ),
            timeout=self._timeout,
        )
        return schema.model_validate(_loads_json(resp.choices[0].message.content or "{}"))


class OllamaLLM(OpenAILLM):
    """A local Ollama server through its OpenAI-compatible ``/v1`` endpoint.

    Ollama needs no credential, so a non-empty placeholder key is passed (the
    SDK requires *something*). Behaviourally this differs from the cloud path in
    one way that matters: **it retries once when the response doesn't parse.**

    Why only here. Small local models are markedly worse at emitting strict JSON
    than Gemini/GPT, and this pipeline's largest schema (``QuestionPlan``) is
    also its keystone — when it fails, ``prep.nodes.question_planner`` silently
    swaps in the generic mock plan and the candidate sits through an interview
    whose questions are titled "mock". That exact failure has shipped before.
    One cheap retry with a blunter instruction converts most near-misses
    (a stray preamble, a truncated trailing brace) into a usable plan; the cloud
    adapters stay single-shot so their latency and cost are unchanged.
    """

    _RETRY_NUDGE = (
        "Your previous reply could not be parsed as JSON. Reply with the JSON "
        "value ONLY — no explanation, no markdown fence, no <think> block."
    )

    async def complete_json(self, *, system: str, user: str, schema: type) -> Any:
        try:
            return await super().complete_json(system=system, user=user, schema=schema)
        except Exception as exc:  # noqa: BLE001 - any parse/validation miss earns one retry
            log.warning("OllamaLLM: unparseable JSON (%s); retrying once.", exc)
            return await super().complete_json(
                system=f"{system}\n\n{self._RETRY_NUDGE}", user=user, schema=schema
            )


_MOCK_KINDS = frozenset(
    {
        "mock_configured",
        "mock_missing_key",
        "mock_unknown_provider",
        "mock_direct",
    }
)
# Weak reference registry of test-double instances authorized ONLY from test
# modules while pytest is active. Never inspectable/spoofable via attributes.
_AUTHORIZED_TEST_DOUBLES: WeakSet[Any] = WeakSet()


def _caller_is_test_module() -> bool:
    """True only when called directly from test code outside deepinterview_agent src."""
    frame = inspect.currentframe()
    try:
        caller = frame.f_back.f_back if frame and frame.f_back else None
        if caller is None:
            return False
        mod_name = caller.f_globals.get("__name__", "") or ""
        filename = (caller.f_code.co_filename or "").replace("\\", "/")
        if mod_name.startswith("deepinterview_agent.") or "/src/deepinterview_agent/" in filename:
            return False
        name = Path(filename).name
        return (
            "/tests/" in filename
            or name.startswith("test_")
            or name.endswith("_test.py")
            or name in {"conftest.py", "prep_doubles.py"}
            or mod_name.startswith("test_")
            or ".tests." in mod_name
        )
    finally:
        del frame


def _register_test_double_for_tests(adapter: Any) -> Any:
    """Authorize an injected test double strictly from test code under pytest.

    Production application modules, non-pytest runtimes, and built-in
    ``MockLLM`` / ``MockSearch`` instances are explicitly refused.
    """
    from .mock import MockSearch

    if "pytest" not in sys.modules or not _caller_is_test_module():
        raise PermissionError(
            "Test-double authorization is restricted to test code running under pytest."
        )
    if isinstance(adapter, (MockLLM, MockSearch)):
        raise TypeError("Built-in MockLLM/MockSearch instances cannot be marked as test doubles.")
    _AUTHORIZED_TEST_DOUBLES.add(adapter)
    return adapter


def _unwrap_adapter(adapter: Any) -> Any:
    inner = adapter
    while getattr(inner, "_inner", None) is not None:
        inner = inner._inner
    return inner


def describe_mock_instance(adapter: Any, *, default_reason: str) -> AdapterInfo:
    """Classify a built-in MockLLM / MockSearch instance (always mock)."""
    kind = getattr(adapter, "_adapter_kind", "mock_direct")
    if kind not in _MOCK_KINDS:
        kind = "mock_direct"
    return AdapterInfo(
        adapter_kind=kind,  # type: ignore[arg-type]
        provider=getattr(adapter, "_provider", "mock") or "mock",
        model="",
        fallback_reason=getattr(adapter, "_fallback_reason", None) or default_reason,
    )


def is_authorized_test_double(adapter: Any) -> bool:
    """True only when running under pytest and this exact instance was test-authorized."""
    if "pytest" not in sys.modules:
        return False
    try:
        return adapter in _AUTHORIZED_TEST_DOUBLES
    except TypeError:
        return False


@dataclass(frozen=True)
class AdapterInfo:
    """Identity metadata distinguishing real, factory/direct mock, test-double, and custom adapters."""

    adapter_kind: Literal[
        "real",
        "mock_configured",
        "mock_missing_key",
        "mock_unknown_provider",
        "mock_direct",
        "test_double",
        "custom",
    ]
    provider: str
    model: str = ""
    fallback_reason: str | None = None

    @property
    def is_mock(self) -> bool:
        return self.adapter_kind in _MOCK_KINDS

    @property
    def is_real_or_test_double(self) -> bool:
        return self.adapter_kind in ("real", "test_double")


def describe_llm_adapter(adapter: Any) -> AdapterInfo:
    """Return structured identity for an LLM adapter (unwrapping TracedLLM)."""
    inner = _unwrap_adapter(adapter)
    if isinstance(inner, MockLLM):
        return describe_mock_instance(inner, default_reason="Direct MockLLM instance.")
    if isinstance(inner, GeminiLLM):
        return AdapterInfo(adapter_kind="real", provider="gemini", model=inner._model)
    if isinstance(inner, OllamaLLM):
        return AdapterInfo(adapter_kind="real", provider="ollama", model=inner._model)
    if isinstance(inner, OpenAILLM):
        return AdapterInfo(adapter_kind="real", provider="openai", model=inner._model)
    if is_authorized_test_double(inner):
        return AdapterInfo(
            adapter_kind="test_double",
            provider=getattr(inner, "_provider", type(inner).__name__) or type(inner).__name__,
            model=getattr(inner, "_model", "") or "",
        )
    return AdapterInfo(
        adapter_kind="custom",
        provider=type(inner).__name__,
        model=getattr(inner, "_model", "") or "",
        fallback_reason=f"Unverified custom LLM adapter {type(inner).__name__!r} is not permitted in Real Mode.",
    )


def get_llm(settings: Settings) -> LLMAdapter:
    """Choose an LLM adapter from settings, falling back to the mock."""
    provider = (settings.llm_provider or "mock").lower()
    if provider == "mock":
        return MockLLM(
            _adapter_kind="mock_configured",
            _provider="mock",
            _fallback_reason="LLM_PROVIDER is set to 'mock'.",
        )
    timeout = getattr(settings, "llm_call_timeout_sec", _DEFAULT_TIMEOUT_SEC)
    if provider == "gemini":
        if settings.gemini_api_key:
            return GeminiLLM(
                settings.gemini_api_key,
                settings.gemini_model,
                timeout,
                max_retries=1,
            )
        log.warning("llm_provider=gemini but gemini_api_key is missing; using MockLLM.")
        return MockLLM(
            _adapter_kind="mock_missing_key",
            _provider="gemini",
            _fallback_reason="GEMINI_API_KEY is missing for LLM_PROVIDER=gemini.",
        )
    if provider == "openai":
        if settings.openai_api_key:
            return OpenAILLM(settings.openai_api_key, settings.openai_model, timeout)
        log.warning("llm_provider=openai but openai_api_key is missing; using MockLLM.")
        return MockLLM(
            _adapter_kind="mock_missing_key",
            _provider="openai",
            _fallback_reason="OPENAI_API_KEY is missing for LLM_PROVIDER=openai.",
        )
    if provider in {"ollama", "vllm", "llamacpp", "lmstudio", "local"}:
        # Local: a base URL takes the place of an API key. Everything else in
        # the factory contract is unchanged — missing config still degrades to
        # the mock rather than failing the pipeline.
        if settings.ollama_base_url:
            return OllamaLLM(
                settings.local_api_key,
                settings.ollama_model,
                timeout,
                base_url=settings.ollama_base_url,
            )
        log.warning("llm_provider=%s but ollama_base_url is missing; using MockLLM.", provider)
        return MockLLM(
            _adapter_kind="mock_missing_key",
            _provider=provider,
            _fallback_reason=f"OLLAMA_BASE_URL is missing for LLM_PROVIDER={provider}.",
        )
    log.warning("Unknown llm_provider=%r; using MockLLM.", provider)
    return MockLLM(
        _adapter_kind="mock_unknown_provider",
        _provider=provider,
        _fallback_reason=f"Unknown LLM_PROVIDER={provider!r}.",
    )


def get_score_llm(settings: Settings) -> LLMAdapter:
    """Choose the low-latency LLM adapter for post-interview scoring.

    For Gemini, uses ``settings.gemini_model_score`` (falling back to
    ``gemini_model`` if unset) with model-appropriate thinking controls,
    output-token ceilings, and bounded retry handling. For mock/OpenAI/local
    providers, delegates to ``get_llm(settings)``.
    """
    provider = (settings.llm_provider or "mock").lower()
    if provider == "gemini" and settings.gemini_api_key:
        model = (getattr(settings, "gemini_model_score", "") or "").strip() or settings.gemini_model
        timeout = min(
            float(getattr(settings, "llm_call_timeout_sec", _DEFAULT_TIMEOUT_SEC)),
            float(getattr(settings, "score_stage_timeout_sec", 60.0)),
        )
        eval_max = int(getattr(settings, "gemini_score_eval_max_output_tokens", 2048))
        report_max = int(getattr(settings, "gemini_score_report_max_output_tokens", 4096))
        thinking_level = getattr(settings, "gemini_score_thinking_level", "minimal")
        thinking_budget = int(getattr(settings, "gemini_score_thinking_budget", 0))
        max_retries = max(0, min(1, int(getattr(settings, "score_llm_max_retries", 1))))
        return GeminiLLM(
            settings.gemini_api_key,
            model,
            timeout,
            max_output_tokens=report_max,
            thinking_budget=thinking_budget,
            thinking_level=thinking_level,
            max_retries=max_retries,
            schema_max_output_tokens={
                "_BatchEvalResponse": eval_max,
                "CompetencyScore": eval_max,
            },
        )
    return get_llm(settings)
