"""Regression tests for the real-LLM JSON response parser (no SDK / API key).

Pins the production bug found by the full-stack real-provider e2e: the question
planner — the largest schema, so the biggest real Gemini response — returned a
valid JSON object FOLLOWED BY extra data, which the old ``json.loads`` + greedy
``{.*}`` fallback rejected, silently falling back to the generic mock plan (every
interview asked one question titled "mock"). These tests run on the deterministic
mock plan shape, so they catch a regression in CI without any provider key.
"""

from __future__ import annotations

from deepinterview_agent.core.adapters.llm import _loads_json
from deepinterview_agent.core.adapters.mock import build_mock
from deepinterview_agent.shared_models import QuestionPlan


def test_loads_clean_object() -> None:
    assert _loads_json('{"a": 1}') == {"a": 1}


def test_loads_clean_array() -> None:
    assert _loads_json('[1, 2, 3]') == [1, 2, 3]


def test_loads_strips_json_fence() -> None:
    assert _loads_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert _loads_json('```\n{"a": 1}\n```') == {"a": 1}


def test_loads_first_value_when_trailing_extra_data() -> None:
    """THE failure class: a complete object, then 'Extra data' json.loads rejects."""
    assert _loads_json('{"a": 1}\n{"b": 2}') == {"a": 1}
    assert _loads_json('{"a": 1}\n\nNote: hope this helps!') == {"a": 1}


def test_loads_object_after_leading_prose() -> None:
    assert _loads_json('Here is your JSON:\n{"a": 1}') == {"a": 1}


def test_question_plan_survives_trailing_extra_data() -> None:
    """A realistic QuestionPlan payload with a duplicate trailing object still
    validates to the FIRST (complete) plan — not a mock fallback."""
    plan = build_mock(QuestionPlan)
    payload = plan.model_dump_json() + '\n\n{"note": "duplicate emission"}'
    parsed = QuestionPlan.model_validate(_loads_json(payload))
    assert parsed.model_dump() == plan.model_dump()


# --- reasoning-block stripping (the local/Qwen3 path) -------------------------


def test_loads_json_strips_think_block() -> None:
    """A <think> block must be removed BEFORE the first-brace scan.

    Qwen3 via Ollama routinely emits its scratchpad inline in `content`. The
    tolerant parser below takes the FIRST '{' it finds, so a brace anywhere in
    that scratchpad would be decoded as the answer — yielding a valid-looking
    but wrong object, or a parse failure that drops the pipeline to the mock.
    """
    raw = '<think>Maybe {"decoy": 1} would work? No.</think>\n{"real": true}'
    assert _loads_json(raw) == {"real": True}


def test_loads_json_strips_unterminated_think_tail() -> None:
    """A reply cut off mid-thought has no closing tag; the tail is never JSON."""
    raw = '{"real": true}\n<think>now let me double check {"decoy": 2}'
    assert _loads_json(raw) == {"real": True}


def test_loads_json_think_block_is_case_and_tag_insensitive() -> None:
    assert _loads_json('<THINKING>{"decoy": 1}</THINKING>{"real": 1}') == {"real": 1}


def test_loads_json_leaves_cloud_responses_untouched() -> None:
    """No <think> tags means byte-identical behaviour for Gemini/OpenAI."""
    assert _loads_json('{"a": 1}') == {"a": 1}
    assert _loads_json('```json\n{"a": 1}\n```') == {"a": 1}


# --- GeminiLLM thinking config, truncation guard, and bounded 429 policy ----


def test_gemini_llm_thinking_config_per_model_family() -> None:
    import asyncio
    from types import SimpleNamespace

    from pydantic import BaseModel

    from deepinterview_agent.core.adapters.llm import GeminiLLM

    class _Mini(BaseModel):
        ok: bool

    captured: list[dict] = []

    class _FakeModels:
        async def generate_content(self, *, model, contents, config):
            captured.append({"model": model, "config": config})
            return SimpleNamespace(text='{"ok": true}', candidates=[])

    class _FakeClient:
        aio = SimpleNamespace(models=_FakeModels())

    g3 = GeminiLLM(
        "key",
        "gemini-3.5-flash-lite",
        max_output_tokens=4096,
        thinking_budget=0,
        thinking_level="minimal",
        schema_max_output_tokens={"_BatchEvalResponse": 2048},
    )
    g3._client = lambda: _FakeClient()  # type: ignore[method-assign]
    asyncio.run(g3.complete_json(system="s", user="u", schema=_Mini))
    assert captured[-1]["config"]["thinking_config"] == {"thinking_level": "minimal"}
    assert captured[-1]["config"]["max_output_tokens"] == 4096

    g25 = GeminiLLM(
        "key",
        "gemini-2.5-flash",
        max_output_tokens=2048,
        thinking_budget=0,
        thinking_level="minimal",
    )
    g25._client = lambda: _FakeClient()  # type: ignore[method-assign]
    asyncio.run(g25.complete_json(system="s", user="u", schema=_Mini))
    assert captured[-1]["config"]["thinking_config"] == {"thinking_budget": 0}
    assert captured[-1]["config"]["max_output_tokens"] == 2048


def test_gemini_llm_rejects_max_tokens_truncation() -> None:
    import asyncio
    from types import SimpleNamespace

    import pytest
    from pydantic import BaseModel

    from deepinterview_agent.core.adapters.llm import (
        GeminiLLM,
        TruncatedLLMResponseError,
    )

    class _Mini(BaseModel):
        ok: bool

    class _FakeModels:
        async def generate_content(self, *, model, contents, config):
            return SimpleNamespace(
                text='{"ok": true}',
                candidates=[SimpleNamespace(finish_reason="MAX_TOKENS")],
            )

    llm = GeminiLLM("key", "gemini-3.5-flash-lite", max_output_tokens=2048)
    llm._client = lambda: SimpleNamespace(aio=SimpleNamespace(models=_FakeModels()))  # type: ignore[method-assign]

    with pytest.raises(TruncatedLLMResponseError):
        asyncio.run(llm.complete_json(system="s", user="u", schema=_Mini))


def test_gemini_llm_bounded_retry_vs_daily_quota_fail_fast(monkeypatch) -> None:
    import asyncio
    from types import SimpleNamespace

    import pytest

    from deepinterview_agent.core.adapters.llm import GeminiLLM, QuotaExhaustedError

    async def _no_sleep(_sec):
        return None

    monkeypatch.setattr(asyncio, "sleep", _no_sleep)

    class _FakeErr(Exception):
        def __init__(self, code: int, msg: str):
            super().__init__(msg)
            self.code = code
            self.message = msg

    # Transient RPM 429 retries at most once (2 calls total) then succeeds.
    transient_calls = 0

    class _TransientModels:
        async def generate_content(self, *, model, contents, config):
            nonlocal transient_calls
            transient_calls += 1
            if transient_calls == 1:
                raise _FakeErr(429, "429 RESOURCE_EXHAUSTED: rate limit per minute")
            return SimpleNamespace(text="recovered", candidates=[])

    llm = GeminiLLM("key", "gemini-3.5-flash-lite", timeout_sec=30.0, max_retries=1)
    llm._client = lambda: SimpleNamespace(aio=SimpleNamespace(models=_TransientModels()))  # type: ignore[method-assign]
    assert asyncio.run(llm.complete_text(system="s", user="u")) == "recovered"
    assert transient_calls == 2

    # Daily quota exhaustion fails fast with 0 retries.
    daily_calls = 0

    class _DailyModels:
        async def generate_content(self, *, model, contents, config):
            nonlocal daily_calls
            daily_calls += 1
            raise _FakeErr(
                429,
                "429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel limit: 0",
            )

    llm2 = GeminiLLM("key", "gemini-3.5-flash-lite", timeout_sec=30.0, max_retries=1)
    llm2._client = lambda: SimpleNamespace(aio=SimpleNamespace(models=_DailyModels()))  # type: ignore[method-assign]
    with pytest.raises(QuotaExhaustedError):
        asyncio.run(llm2.complete_text(system="s", user="u"))
    assert daily_calls == 1
