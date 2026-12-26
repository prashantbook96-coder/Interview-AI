"""Offline tests for the deterministic mock adapters + local provider selection."""

import asyncio
from types import SimpleNamespace

from deepinterview_agent.core.adapters.llm import (
    GeminiLLM,
    OllamaLLM,
    describe_llm_adapter,
    get_llm,
)
from deepinterview_agent.core.adapters.mock import (
    MockEmbeddings,
    MockLLM,
    MockSearch,
    build_mock,
)
from deepinterview_agent.core.adapters.search import (
    TavilySearch,
    describe_search_adapter,
    get_search,
)
from deepinterview_agent.core.tracing import TracedLLM
from deepinterview_agent.shared_models import (
    InterviewContext,
    QuestionPlan,
    ScoreCard,
)


def _run(coro):
    return asyncio.run(coro)


def test_build_mock_question_plan_is_valid() -> None:
    plan = build_mock(QuestionPlan)
    assert isinstance(plan, QuestionPlan)
    assert len(plan.questions) >= 1
    q = plan.questions[0]
    assert q.text["en"] == "mock"
    assert 1 <= q.difficulty <= 5
    assert len(q.rubric) >= 1
    assert len(q.followups) >= 1


def test_mock_llm_complete_json_schema_valid() -> None:
    plan = _run(MockLLM().complete_json(system="s", user="u", schema=QuestionPlan))
    assert isinstance(plan, QuestionPlan)

    ctx = _run(MockLLM().complete_json(system="s", user="u", schema=InterviewContext))
    assert isinstance(ctx, InterviewContext)
    # Defaulted fields stay at their defaults.
    assert ctx.cursor == 0
    assert ctx.answers == []
    assert ctx.scorecard is None

    sc = _run(MockLLM().complete_json(system="s", user="u", schema=ScoreCard))
    assert isinstance(sc, ScoreCard)
    assert sc.language_report.summary == "mock"


def test_mock_llm_complete_json_deterministic() -> None:
    a = _run(MockLLM().complete_json(system="s", user="u", schema=QuestionPlan))
    b = _run(MockLLM().complete_json(system="s", user="u", schema=QuestionPlan))
    assert a.model_dump() == b.model_dump()


def test_mock_llm_complete_text_is_str() -> None:
    text = _run(MockLLM().complete_text(system="s", user="u"))
    assert isinstance(text, str) and text


def test_mock_search_deterministic() -> None:
    a = _run(MockSearch().search("acme payments"))
    b = _run(MockSearch().search("acme payments"))
    assert [r.model_dump() for r in a] == [r.model_dump() for r in b]
    assert len(a) >= 1


def test_mock_embeddings_deterministic_and_dim() -> None:
    a = _run(MockEmbeddings().embed(["hello", "world"]))
    b = _run(MockEmbeddings().embed(["hello", "world"]))
    assert a == b
    assert len(a) == 2
    assert all(len(v) == MockEmbeddings.DIM for v in a)
    # Different text -> different vector.
    assert a[0] != a[1]


# --- local provider selection (the offline half of the "no cloud keys" path) ---
#
# These pin the FACTORY, not the servers: constructing an adapter performs no
# network I/O, so they stay hermetic and run in plain CI (no extras needed).
# What must not regress is the contract that a misconfigured local provider
# degrades to the mock instead of raising — and, just as importantly, that a
# correctly configured one does NOT silently stay on the mock.


def _settings(**overrides):
    """Real Settings with env ignored, so a developer's .env can't sway a test."""
    base = {
        "llm_provider": "mock",
        "ollama_base_url": "http://localhost:11434/v1",
        "ollama_model": "qwen3:8b",
        "local_api_key": "local",
        "llm_call_timeout_sec": 90.0,
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_get_llm_ollama_returns_local_adapter() -> None:
    """LLM_PROVIDER=ollama + a base URL selects the local adapter, not the mock.

    The failure this guards against is silent: a local provider that falls
    through to MockLLM still "works", and every generated question comes back
    titled "mock" (see the _loads_json docstring in core/adapters/llm.py).
    """
    llm = get_llm(_settings(llm_provider="ollama"))
    assert isinstance(llm, OllamaLLM)
    assert llm._base_url == "http://localhost:11434/v1"
    assert llm._model == "qwen3:8b"
    # No cloud credential is involved: the key is the non-empty placeholder the
    # openai SDK requires, never a real one.
    assert llm._api_key == "local"


def test_get_llm_ollama_without_base_url_falls_back_to_mock() -> None:
    llm = get_llm(_settings(llm_provider="ollama", ollama_base_url=""))
    assert isinstance(llm, MockLLM)


def test_ollama_llm_retries_once_on_unparseable_json() -> None:
    """A small local model's first reply is often unparseable; one retry saves it.

    Gemini/GPT are single-shot; this retry exists only on the local path, where
    the keystone QuestionPlan call is the one most likely to come back wrapped
    in prose or a <think> block.
    """
    calls: list[str] = []
    llm = OllamaLLM("local", "qwen3:8b", 90.0, base_url="http://x/v1")

    async def _fake(_self, *, system: str, user: str, schema: type):
        calls.append(system)
        if len(calls) == 1:
            raise ValueError("Expecting value: line 1 column 1 (char 0)")
        return build_mock(schema)

    # Patch the inherited OpenAI implementation the subclass delegates to.
    import deepinterview_agent.core.adapters.llm as llm_mod

    original = llm_mod.OpenAILLM.complete_json
    llm_mod.OpenAILLM.complete_json = _fake  # type: ignore[assignment]
    try:
        out = _run(llm.complete_json(system="s", user="u", schema=QuestionPlan))
    finally:
        llm_mod.OpenAILLM.complete_json = original  # type: ignore[assignment]

    assert isinstance(out, QuestionPlan)
    assert len(calls) == 2, "expected exactly one retry"
    assert "could not be parsed as JSON" not in calls[0], "first call stays clean"
    assert "could not be parsed as JSON" in calls[1], "retry must add the nudge"


def test_describe_adapters_distinguishes_real_factory_mock_and_custom(monkeypatch) -> None:
    import sys
    import types

    import pytest

    from deepinterview_agent.core.adapters.llm import _register_test_double_for_tests

    # Directly instantiated MockLLM / MockSearch are ALWAYS mock, never custom.
    direct_llm = describe_llm_adapter(MockLLM())
    assert direct_llm.adapter_kind == "mock_direct"
    assert direct_llm.is_mock is True
    assert direct_llm.is_real_or_test_double is False

    direct_search = describe_search_adapter(MockSearch())
    assert direct_search.adapter_kind == "mock_direct"
    assert direct_search.is_mock is True
    assert direct_search.is_real_or_test_double is False

    # Built-in mocks cannot be authorized as test doubles.
    with pytest.raises(TypeError):
        _register_test_double_for_tests(MockLLM())
    with pytest.raises(TypeError):
        _register_test_double_for_tests(MockSearch())

    # Unmarked custom adapters & spoofed attributes classify as custom (blocked in Real Mode).
    class _SpoofedCustomLLM:
        _adapter_kind = "test_double"
        __deepinterview_test_double__ = True

    custom_info = describe_llm_adapter(_SpoofedCustomLLM())
    assert custom_info.adapter_kind == "custom"
    assert custom_info.is_mock is False
    assert custom_info.is_real_or_test_double is False

    # Controlled test doubles register the exact instance from test code under pytest.
    class _MarkedDoubleLLM:
        _provider = "test_double"

    td_instance = _MarkedDoubleLLM()
    _register_test_double_for_tests(td_instance)
    td_info = describe_llm_adapter(td_instance)
    assert td_info.adapter_kind == "test_double"
    assert td_info.is_mock is False
    assert td_info.is_real_or_test_double is True

    # Unregistered instances of the same class remain blocked as "custom".
    assert describe_llm_adapter(_MarkedDoubleLLM()).adapter_kind == "custom"

    # Simulated production code inside deepinterview_agent.* cannot authorize a test double.
    def _prod_template():
        return reg(target)  # noqa: F821 - globals supplied via FunctionType

    prod_call = types.FunctionType(
        _prod_template.__code__.replace(
            co_filename="/app/src/deepinterview_agent/prep/unauthorized_caller.py"
        ),
        {
            "__name__": "deepinterview_agent.prep.unauthorized_caller",
            "reg": _register_test_double_for_tests,
            "target": _MarkedDoubleLLM(),
        },
    )
    with pytest.raises(PermissionError):
        prod_call()

    # Non-pytest runtime rejects both registration and lookup.
    monkeypatch.delitem(sys.modules, "pytest", raising=False)
    assert describe_llm_adapter(td_instance).adapter_kind == "custom"
    with pytest.raises(PermissionError):
        _register_test_double_for_tests(_MarkedDoubleLLM())
    monkeypatch.setitem(sys.modules, "pytest", types.ModuleType("pytest"))

    mock_cfg = get_llm(_settings(llm_provider="mock"))
    assert describe_llm_adapter(mock_cfg).adapter_kind == "mock_configured"
    assert describe_llm_adapter(mock_cfg).is_mock is True
    assert describe_llm_adapter(TracedLLM(mock_cfg, provider="mock")).adapter_kind == "mock_configured"

    missing_key = get_llm(_settings(llm_provider="gemini", gemini_api_key=None))
    info_missing = describe_llm_adapter(missing_key)
    assert info_missing.adapter_kind == "mock_missing_key"
    assert info_missing.provider == "gemini"
    assert info_missing.is_mock is True

    unknown = get_llm(_settings(llm_provider="bogus_vendor"))
    assert describe_llm_adapter(unknown).adapter_kind == "mock_unknown_provider"
    assert describe_llm_adapter(unknown).is_mock is True

    real_gem = GeminiLLM("k", "gemini-3.6-flash", 30.0)
    info_gem = describe_llm_adapter(TracedLLM(real_gem, provider="gemini"))
    assert info_gem.adapter_kind == "real"
    assert info_gem.provider == "gemini"
    assert info_gem.is_mock is False
    assert info_gem.is_real_or_test_double is True

    search_mock = get_search(_settings(search_provider="mock"))
    assert describe_search_adapter(search_mock).adapter_kind == "mock_configured"
    search_missing = get_search(_settings(search_provider="tavily", tavily_api_key=None))
    assert describe_search_adapter(search_missing).adapter_kind == "mock_missing_key"
    assert describe_search_adapter(TavilySearch("t")).adapter_kind == "real"
