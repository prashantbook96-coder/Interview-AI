"""Regression tests for the livekit-COUPLED pieces of the WP-5 worker.

Unlike ``test_live.py`` (which pins the pure ``live.state`` machine), this module
imports ``deepinterview_agent.worker`` — which imports ``livekit.agents`` at load
time — so it SKIPS cleanly wherever the optional ``livekit`` extra is absent
(plain CI venv) and RUNS inside the worker docker image (``uv sync --extra
livekit``). Everything stays offline and deterministic: no provider construction
here performs network I/O (verified against the installed plugin source — the
Deepgram ``STT.__init__`` only validates kwargs and builds an ``STTOptions``
dataclass), and the ``InterviewContext`` comes from the WP-6 prep pipeline with
the mock adapters forced by ``conftest.py``.

What is pinned, and why it must not regress:

* ``wire_transcript_capture`` — the shutdown-time answer recovery
  (``state.reconstruct_answers``) can only recover what this wiring captured,
  tagged with the question active when it was spoken. If the
  ``conversation_item_added`` hookup or its question_id tagging breaks, sessions
  with real speech silently land on ``no_answers`` ("no report") again.
* ``_deepgram_stt`` / ``build_stt`` — plugin kwargs are passed positionally by
  name into ``deepgram.STT``; a plugin signature drift would raise at session
  start and break EVERY interview. The language→model routing (non-English →
  nova-2) exists because nova-3 streams NO Vietnamese transcripts (confirmed
  live 2026-06-10), and the per-model ``endpointing_ms`` split (25 vs 300)
  keeps Vietnamese answers from being chopped into fragments.
* ``entrypoint``'s REAL ``_on_shutdown`` closure — driven end-to-end with every
  livekit-coupled seam faked (no room, no providers, no network). This is the
  write-back that fixed the production "no report" bug, and it only exists as
  a closure: ``state.reconstruct_answers`` must run BEFORE ``has_answers`` is
  computed, the live-result POST must carry the ``no_answers`` hint only for
  truly answer-less sessions, the API→repo fallback order (and the
  save_context-failure → ``error`` branch) must hold, the payload built from
  python-mode ``ctx.model_dump()`` must stay JSON-encodable AND parse as the
  API's ``LiveResultRequest``, and scoring must fire only after a successful
  persist of a session with real answers.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

pytest.importorskip("livekit.agents")

from deepinterview_agent import worker
from deepinterview_agent.api.session import LiveResultRequest
from deepinterview_agent.core.deps import build_deps
from deepinterview_agent.live import state
from deepinterview_agent.live.state import InterviewUserdata
from deepinterview_agent.prep import run_prep
from deepinterview_agent.shared_models import (
    InterviewContext,
    LanguageMode,
    PrepRequest,
)
from prep_doubles import with_test_prep_deps

# --- helpers (same construction as tests/test_live.py) -----------------------


def _build_context() -> InterviewContext:
    """Run the offline prep pipeline and load the resulting InterviewContext."""
    deps = with_test_prep_deps(build_deps())
    req = PrepRequest(
        cv_url="https://example.com/cv.pdf",
        jd_text="Senior Backend Engineer building distributed payment systems in Python.",
        company="ExampleCorp",
        language_mode=LanguageMode(primary="en", mixed=False),
    )
    session_id = asyncio.run(run_prep(req, deps))
    ctx = asyncio.run(deps.repo.load_context(session_id))
    assert ctx is not None
    return ctx


def _userdata_two_sections() -> InterviewUserdata:
    """Userdata whose plan has a second question in a different section.

    The mock plan carries exactly one question (section ``intro``); a second
    one lets the tests observe the question_id tag CHANGE when the cursor
    advances.
    """
    ctx = _build_context()
    first = ctx.plan.questions[0]
    second = first.model_copy(update={"id": "q_behavioral", "section": "behavioral"})
    ctx.plan.questions.append(second)
    return InterviewUserdata(ctx=ctx, session_id=ctx.session_id)


class FakeAgentSession:
    """Minimal stand-in for the ``AgentSession`` event surface the worker uses.

    ``wire_transcript_capture`` registers via the EventEmitter decorator form
    ``@session.on("conversation_item_added")`` — i.e. ``.on(event)`` with no
    callback returns a decorator (mirrors ``livekit.agents``' ``EventEmitter.on``,
    which also accepts ``.on(event, callback)`` directly). ``emit`` then fires
    the registered handlers synchronously, exactly like the SDK does.
    """

    def __init__(self) -> None:
        self.handlers: dict[str, list[Callable[..., Any]]] = {}

    def on(
        self, event: str, callback: Callable[..., Any] | None = None
    ) -> Callable[..., Any]:
        if callback is not None:
            self.handlers.setdefault(event, []).append(callback)
            return callback

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.handlers.setdefault(event, []).append(fn)
            return fn

        return decorator

    def emit(self, event: str, ev: Any) -> None:
        for handler in self.handlers.get(event, []):
            handler(ev)


def _item_event(role: Any, text: Any) -> SimpleNamespace:
    """A fake ``conversation_item_added`` event: ``ev.item.role`` / ``.text_content``."""
    return SimpleNamespace(item=SimpleNamespace(role=role, text_content=text))


# --- wire_transcript_capture --------------------------------------------------


def test_wire_transcript_capture_tags_turns() -> None:
    """Committed turns land in userdata.transcript tagged with the ACTIVE question.

    This tag is what ``state.reconstruct_answers`` keys on at shutdown — lose it
    and unsaved answers can no longer be recovered per question.
    """
    ud = _userdata_two_sections()
    q1 = state.current_question(ud)
    assert q1 is not None

    session = FakeAgentSession()
    worker.wire_transcript_capture(session, ud)
    assert session.handlers.get("conversation_item_added"), (
        "wire_transcript_capture must register on conversation_item_added"
    )

    session.emit(
        "conversation_item_added",
        _item_event("user", "I traced a race condition in our ledger writer."),
    )
    assert ud.transcript == [
        {
            "role": "user",
            "text": "I traced a race condition in our ledger writer.",
            "question_id": q1.id,
        }
    ]

    # Advance the cursor to the second question: subsequent turns must carry
    # the NEW question's id, not the stale one.
    state.advance(ud)
    session.emit(
        "conversation_item_added",
        _item_event("assistant", "Tell me about a time you led a team."),
    )
    assert ud.transcript[-1] == {
        "role": "assistant",
        "text": "Tell me about a time you led a team.",
        "question_id": "q_behavioral",
    }
    assert len(ud.transcript) == 2


def test_wire_transcript_capture_ignores_non_turns() -> None:
    """Events without a user/assistant role or without text must not append."""
    ud = _userdata_two_sections()
    session = FakeAgentSession()
    worker.wire_transcript_capture(session, ud)

    session.emit("conversation_item_added", _item_event(None, "text with no role"))
    session.emit("conversation_item_added", _item_event("user", ""))
    session.emit("conversation_item_added", _item_event("user", None))
    session.emit("conversation_item_added", _item_event("assistant", ""))
    session.emit("conversation_item_added", _item_event("system", "function call noise"))

    assert ud.transcript == []


# --- Deepgram STT construction + routing --------------------------------------


def test_deepgram_stt_kwargs_are_valid() -> None:
    """Both tuned kwarg sets must CONSTRUCT against the installed plugin.

    ``_deepgram_stt`` passes its kwargs straight into ``deepgram.STT``; a plugin
    signature drift (renamed/removed kwarg) raises here instead of at the start
    of every live session. Construction is offline: the plugin ``__init__`` only
    validates and stores options, so a dummy ``api_key="x"`` suffices. Also pins
    the documented per-model endpointing split: nova-3 rides the semantic EOU
    model (25ms), nova-2 needs Deepgram's own 300ms silence window so languages
    with within-utterance pauses (e.g. Vietnamese) aren't fragmented.
    """
    pytest.importorskip("livekit.plugins.deepgram")

    stt_en = worker._deepgram_stt("en", "nova-3", api_key="x")
    stt_vi = worker._deepgram_stt("vi", "nova-2", api_key="x")

    assert stt_en._opts.model == "nova-3"
    assert stt_en._opts.language == "en"
    assert stt_en._opts.endpointing_ms == 25

    assert stt_vi._opts.model == "nova-2"
    assert stt_vi._opts.language == "vi"
    assert stt_vi._opts.endpointing_ms == 300
    # smart_format=True applies to both tiers (language-native number/date
    # formatting).
    assert stt_vi._opts.smart_format is True
    assert stt_en._opts.smart_format is True

    # numerals stays on the nova-3 tier only: the nova-2 tier keeps a minimal
    # flag set because unsupported combos fail SILENTLY with zero transcripts
    # (the exact vi failure mode debugged live 2026-06-10).
    assert stt_en._opts.numerals is True
    assert stt_vi._opts.numerals is False


def test_build_stt_language_routing() -> None:
    """build_stt routes language → model: vi→nova-2, en→nova-3, mixed→multi/nova-3.

    nova-3 streams NO Vietnamese transcripts (confirmed live 2026-06-10), so
    every non-English/multi language MUST route to nova-2; code-switching
    sessions use Deepgram's "multi" on nova-3.
    """
    pytest.importorskip("livekit.plugins.deepgram")
    settings = SimpleNamespace(stt_provider="deepgram", deepgram_api_key="x")

    vi = worker.build_stt(settings, "vi")
    assert (vi._opts.model, str(vi._opts.language)) == ("nova-2", "vi")

    en = worker.build_stt(settings, "en")
    assert (en._opts.model, str(en._opts.language)) == ("nova-3", "en")

    mixed = worker.build_stt(settings, "vi", mixed=True)
    assert (mixed._opts.model, str(mixed._opts.language)) == ("nova-3", "multi")


# --- the REAL _on_shutdown closure (entrypoint driven with faked seams) --------
#
# ``_on_shutdown`` is a closure inside ``worker.entrypoint``; it cannot be
# imported, only registered. So these tests run the genuine ``entrypoint`` with
# every livekit-coupled collaborator replaced by an offline fake (the session,
# room, director, guard, providers, and httpx), capture the callback it
# registers via ``ctx.add_shutdown_callback``, mutate the live state exactly as
# a real call would, and then invoke the callback. Whatever ordering bug is
# reintroduced inside the closure fails HERE, not in production.

_SPOKEN = (
    "I led the incident response when our payments ledger started double-charging "
    "customers, traced it to a race between the retry worker and the settlement "
    "job, and added an idempotency key on every write."
)


class _RecordingHttpx:
    """Stand-in for ``httpx.AsyncClient``: records POSTs, never touches the network.

    ``json.dumps`` runs at the exact boundary where the real client serializes
    ``json=`` — so a non-JSON-encodable field (datetime/enum) sneaking into the
    worker's python-mode ``ctx.model_dump()`` payload fails here exactly as it
    would in production.
    """

    def __init__(self, live_result_ok: bool = True) -> None:
        self.posts: list[tuple[str, Any]] = []
        self.live_result_ok = live_result_ok

    def urls(self) -> list[str]:
        return [url for url, _ in self.posts]

    def client_cls(self) -> type:
        recorder = self
        dumps = json.dumps

        class _Client:
            def __init__(self, *args: Any, **kwargs: Any) -> None: ...

            async def __aenter__(self) -> _Client:  # noqa: PYI034 - minimal test double
                return self

            async def __aexit__(self, *exc: object) -> bool:
                return False

            async def post(
                self, url: str, json: Any = None, headers: Any = None
            ) -> SimpleNamespace:
                dumps(json)  # what the real client does with json=
                recorder.posts.append((url, json))
                if url.endswith("/live-result") and not recorder.live_result_ok:
                    raise RuntimeError("api unreachable")
                return SimpleNamespace(status_code=200)

        return _Client


class _RecordingRepo:
    """Wraps the real repo, recording the direct-store calls the fallback makes."""

    def __init__(self, inner: Any, fail_save_context: bool = False) -> None:
        self.inner = inner
        self.calls: list[tuple[str, str]] = []
        self.fail_save_context = fail_save_context

    async def save_transcript(self, session_id: str, turns: list[dict]) -> None:
        self.calls.append(("save_transcript", session_id))
        await self.inner.save_transcript(session_id, turns)

    async def save_context(self, session_id: str, ctx: Any) -> None:
        self.calls.append(("save_context", session_id))
        if self.fail_save_context:
            raise RuntimeError("store down")
        await self.inner.save_context(session_id, ctx)

    async def update_status(self, session_id: str, status: str) -> None:
        self.calls.append((f"update_status:{status}", session_id))
        await self.inner.update_status(session_id, status)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)


class _FakeRoom(FakeAgentSession):
    """Bare room surface: ``.on`` decorators plus the identity fields read by
    ``wire_audio_path_logging`` / ``_session_id_from_room`` (metadata=None →
    the session id is the room name)."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.name = name
        self.metadata = None
        self.remote_participants: dict[str, Any] = {}


class _FakeJobContext:
    def __init__(self, room: _FakeRoom) -> None:
        self.room = room
        self.proc = SimpleNamespace(userdata={})
        self.shutdown_callbacks: list[Callable[[], Any]] = []

    async def connect(self) -> None:
        return None

    def add_shutdown_callback(self, cb: Callable[[], Any]) -> None:
        self.shutdown_callbacks.append(cb)


class _FakeLifecycle:
    """Stands in for Director / SessionGuard: sync start(), async aclose()."""

    def __init__(self, *args: Any, **kwargs: Any) -> None: ...

    def start(self) -> None: ...

    async def aclose(self) -> None: ...


class _FakeUsageCollector:
    def collect(self, m: Any) -> None: ...

    def get_summary(self) -> dict:
        return {}


def _drive_entrypoint(
    monkeypatch: pytest.MonkeyPatch,
    *,
    live_result_ok: bool = True,
    fail_save_context: bool = False,
    fail_trace_close: bool = False,
) -> SimpleNamespace:
    """Run the real ``worker.entrypoint`` offline and capture its shutdown closure.

    Only livekit/network seams are faked; the persistence ordering, the
    has_answers decision, the payload construction and the scoring trigger all
    run the REAL closure code. Returns the registered shutdown callback, the
    live userdata, and the http/repo recorders.
    """
    interview_ctx = _build_context()
    session_id = interview_ctx.session_id

    rec_http = _RecordingHttpx(live_result_ok=live_result_ok)
    rec_repo = _RecordingRepo(build_deps().repo, fail_save_context=fail_save_context)
    deps = replace(build_deps(), repo=rec_repo)

    async def _fake_load(sid: str, settings: Any) -> Any:
        assert sid == session_id
        return interview_ctx

    sessions: list[FakeAgentSession] = []

    class _FakeSession(FakeAgentSession):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__()
            self.kwargs = kwargs
            sessions.append(self)

        async def start(self, *args: Any, **kwargs: Any) -> None:
            return None

    monkeypatch.setattr(worker, "_load_context_via_api", _fake_load)
    monkeypatch.setattr(worker, "build_deps", lambda settings=None: deps)
    monkeypatch.setattr(worker, "AgentSession", _FakeSession)
    monkeypatch.setattr(
        worker, "Interviewer", lambda userdata: SimpleNamespace(userdata=userdata)
    )
    monkeypatch.setattr(worker, "Director", _FakeLifecycle)
    monkeypatch.setattr(worker, "SessionGuard", _FakeLifecycle)
    monkeypatch.setattr(
        worker, "metrics", SimpleNamespace(UsageCollector=_FakeUsageCollector)
    )
    for factory in ("build_stt", "build_llm", "build_tts", "build_vad"):
        monkeypatch.setattr(worker, factory, lambda *a, **k: None)
    monkeypatch.setattr(worker, "build_turn_handling", lambda *a, **k: {})
    monkeypatch.setattr(worker, "build_room_options", lambda *a, **k: None)
    monkeypatch.setattr(httpx, "AsyncClient", rec_http.client_cls())
    if fail_trace_close:
        class _FailingTrace:
            def __enter__(self) -> str:
                return "tr_failing"

            def __exit__(self, *exc: object) -> None:
                raise ValueError("trace token was created in a different Context")

        monkeypatch.setattr(worker, "start_trace", lambda *a, **k: _FailingTrace())

    job_ctx = _FakeJobContext(_FakeRoom(session_id))
    asyncio.run(worker.entrypoint(job_ctx))

    assert len(job_ctx.shutdown_callbacks) == 1, (
        "entrypoint must register exactly one shutdown callback"
    )
    assert len(sessions) == 1
    userdata = sessions[0].kwargs["userdata"]
    assert userdata.session_id == session_id

    return SimpleNamespace(
        shutdown=job_ctx.shutdown_callbacks[0],
        userdata=userdata,
        http=rec_http,
        repo=rec_repo,
        session_id=session_id,
    )


def test_shutdown_recovers_unsaved_answers_before_deciding_has_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """THE production-bug ordering, in the real closure: real speech with NO
    save_answer call must reach the live-result payload as a recovered answer
    with status hint None — and scoring must fire AFTER the persist. Deleting
    or reordering ``state.reconstruct_answers`` (or computing ``has_answers``
    before it) flips the payload to ``no_answers`` and kills the score POST."""
    drive = _drive_entrypoint(monkeypatch)
    ud = drive.userdata
    q1 = state.current_question(ud)
    assert q1 is not None

    state.add_turn(ud, "assistant", "Tell me about a hard production bug you fixed.")
    state.add_turn(ud, "user", _SPOKEN)
    assert ud.ctx.answers == [], "precondition: the model never called save_answer"

    asyncio.run(drive.shutdown())

    assert len(drive.http.posts) == 2, "exactly: live-result persist, then score"
    url, payload = drive.http.posts[0]
    assert url.endswith(f"/api/session/{drive.session_id}/live-result")
    assert payload["status"] is None, (
        "recovered speech counts as answers — no terminal no_answers hint"
    )
    answers = payload["context"]["answers"]
    assert [a["question_id"] for a in answers] == [q1.id]
    assert answers[0]["transcript"] == _SPOKEN
    # Persist first, score second — and only against this session.
    score_url, score_body = drive.http.posts[1]
    assert score_url.endswith("/api/score")
    assert score_body == {"session_id": drive.session_id}
    # The API persist succeeded, so the direct-repo fallback must stay untouched.
    assert drive.repo.calls == []


def test_shutdown_continues_persist_and_scoring_when_trace_close_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Optional tracing failures must not strand an answered session at ready."""
    drive = _drive_entrypoint(monkeypatch, fail_trace_close=True)
    state.add_turn(drive.userdata, "user", _SPOKEN)

    asyncio.run(drive.shutdown())

    assert drive.http.urls()[0].endswith("/live-result")
    assert drive.http.urls()[-1].endswith("/api/score")


def test_shutdown_payload_is_json_encodable_and_parses_as_live_result_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The worker builds its payload with python-mode ``ctx.model_dump()`` and
    hands it to httpx ``json=``: it must stay ``json.dumps``-encodable AND
    validate as the API's ``LiveResultRequest`` (the worker→API wire contract).
    A datetime/enum field added to InterviewContext breaks this first."""
    drive = _drive_entrypoint(monkeypatch)
    ud = drive.userdata
    state.add_turn(ud, "user", _SPOKEN)
    state.save_answer(
        ud,
        transcript=_SPOKEN,
        started_at="2026-06-11T09:00:00Z",
        ended_at="2026-06-11T09:02:00Z",
    )

    asyncio.run(drive.shutdown())

    url, payload = drive.http.posts[0]
    assert url.endswith("/live-result")
    json.dumps(payload)  # the fake client also dumps at the boundary
    req = LiveResultRequest.model_validate(payload)
    assert req.transcript == ud.transcript
    assert [a.transcript for a in req.context.answers] == [_SPOKEN]
    assert req.status is None


def test_shutdown_silent_call_sends_no_answers_hint_and_skips_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A call with no user speech must POST the terminal ``no_answers`` hint and
    must NOT trigger scoring (which would read an answer-less context)."""
    drive = _drive_entrypoint(monkeypatch)
    state.add_turn(drive.userdata, "assistant", "Hello? Are you still there?")

    asyncio.run(drive.shutdown())

    url, payload = drive.http.posts[0]
    assert url.endswith("/live-result")
    assert payload["status"] == "no_answers"
    assert payload["context"]["answers"] == []
    assert not any(u.endswith("/api/score") for u in drive.http.urls())


def test_shutdown_blank_saved_answers_still_count_as_no_answers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``has_answers`` uses the non-empty-transcript rule, not list truthiness:
    a lone ``save_answer("")`` with no recoverable speech keeps the
    ``no_answers`` hint and skips scoring (no all-zeros card downstream)."""
    drive = _drive_entrypoint(monkeypatch)
    state.save_answer(drive.userdata, transcript="", started_at="", ended_at="")

    asyncio.run(drive.shutdown())

    assert drive.http.posts[0][1]["status"] == "no_answers"
    assert not any(u.endswith("/api/score") for u in drive.http.urls())


def test_shutdown_falls_back_to_repo_when_api_post_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """API-first, direct-repo second: when the live-result POST raises, the
    fallback persists transcript THEN context (answers included) to the shared
    store, leaves the status untouched for an answered session, and scoring
    still fires off the successful repo persist."""
    drive = _drive_entrypoint(monkeypatch, live_result_ok=False)
    ud = drive.userdata
    q1 = state.current_question(ud)
    assert q1 is not None
    state.add_turn(ud, "user", _SPOKEN)

    asyncio.run(drive.shutdown())

    # The API path was attempted FIRST...
    assert drive.http.urls()[0].endswith("/live-result")
    # ...then the repo fallback persisted everything, in write order.
    assert drive.repo.calls == [
        ("save_transcript", drive.session_id),
        ("save_context", drive.session_id),
    ]
    repo = build_deps().repo  # the memory singleton behind the recorder
    persisted = asyncio.run(repo.load_context(drive.session_id))
    assert persisted is not None
    assert [a.question_id for a in persisted.answers] == [q1.id]
    assert persisted.answers[0].transcript == _SPOKEN
    # has_answers is True -> the fallback must NOT flip the status to no_answers.
    assert repo.get_status(drive.session_id) == "ready"
    # Repo persist succeeded for an answered session -> scoring still triggered.
    assert drive.http.urls()[-1].endswith("/api/score")


def test_shutdown_repo_save_context_failure_marks_error_and_skips_scoring(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The only ready→error transition on the live path: when BOTH the API POST
    and the fallback ``save_context`` fail, answers were NOT persisted — the
    session is marked ``error`` (honest report, not zeros) and scoring is
    skipped (it would score the answer-less prep-time context)."""
    drive = _drive_entrypoint(monkeypatch, live_result_ok=False, fail_save_context=True)
    state.add_turn(drive.userdata, "user", _SPOKEN)

    asyncio.run(drive.shutdown())

    assert ("update_status:error", drive.session_id) in drive.repo.calls
    assert build_deps().repo.get_status(drive.session_id) == "error"
    assert not any(u.endswith("/api/score") for u in drive.http.urls())


# --- local providers: the "no cloud model keys" path --------------------------
#
# Construction-only, like the Deepgram tests above: none of these plugin
# __init__s perform network I/O (each only builds an AsyncClient), so the whole
# block stays offline. Every assertion here pins a failure mode that is SILENT
# in production — wrong audio branch, wrong language token, a cloud provider
# quietly substituted for the local one.


def _local_settings(**overrides):
    base = {
        "llm_provider": "mock",
        "stt_provider": "mock",
        "tts_provider": "mock",
        "ollama_base_url": "http://localhost:11434/v1",
        "ollama_model": "qwen3:8b",
        "ollama_model_live": "",
        "whisper_base_url": "http://localhost:8000/v1",
        "whisper_model": "Systran/faster-whisper-small",
        "kokoro_base_url": "http://localhost:8880/v1",
        "kokoro_model": "tts-1",
        "kokoro_voice": "",
        "kokoro_response_format": "pcm",
        "local_api_key": "local",
        "local_provider_timeout_sec": 30.0,
        "gemini_api_key": None,
        "openai_api_key": None,
        "deepgram_api_key": None,
        "soniox_api_key": None,
        "elevenlabs_api_key": None,
        "elevenlabs_model": "eleven_flash_v2_5",
        "cartesia_api_key": None,
        "deepgram_tts_model": "aura-2-andromeda-en",
        "gemini_tts_model": "gemini-2.5-flash-preview-tts",
    }
    base.update(overrides)
    return SimpleNamespace(**base)


def test_build_llm_ollama_points_at_local_server() -> None:
    """LLM_PROVIDER=ollama must build a local client, never the keyless default.

    worker.build_llm's last resort is ``openai.LLM()`` — which talks to
    api.openai.com. If the ollama branch is ever removed or reordered, the
    "runs locally" path silently becomes a cloud call.
    """
    pytest.importorskip("livekit.plugins.openai")
    llm = worker.build_llm(_local_settings(llm_provider="ollama"))
    assert str(llm._client.base_url).startswith("http://localhost:11434")
    assert llm._opts.model == "qwen3:8b"


def test_build_llm_local_live_tier_overrides_the_prep_model() -> None:
    """OLLAMA_MODEL_LIVE must win on the turn path when it is set.

    The prep model is sized for a pipeline nobody is waiting on; the live loop
    needs time-to-first-token. If this override is ever dropped, the split
    silently collapses back to one model and the latency work is undone with no
    error to notice.
    """
    pytest.importorskip("livekit.plugins.openai")
    llm = worker.build_llm(
        _local_settings(llm_provider="ollama", ollama_model_live="qwen3:1.7b")
    )
    assert llm._opts.model == "qwen3:1.7b"
    assert str(llm._client.base_url).startswith("http://localhost:11434")


def test_build_llm_local_live_tier_falls_back_when_unset() -> None:
    """Unset means "same model as prep" — never an empty model id.

    The default is empty on purpose (a smaller default would 404 for anyone who
    pulled only the prep model), so the fallback is what keeps every existing
    local install working. Passing "" through to the plugin would break the
    turn path for exactly the users who changed nothing.
    """
    pytest.importorskip("livekit.plugins.openai")
    llm = worker.build_llm(_local_settings(llm_provider="ollama", ollama_model_live=""))
    assert llm._opts.model == "qwen3:8b"


def test_build_stt_whisper_wraps_in_stream_adapter() -> None:
    """openai.STT is a BATCH client; unwrapped it cannot drive a live session.

    Its capabilities are streaming=use_realtime (False here), so it must be
    wrapped in the SDK's StreamAdapter, which VAD-segments the mic and re-exposes
    streaming=True. Without the wrapper AgentSession has no streaming STT.
    """
    pytest.importorskip("livekit.plugins.openai")
    from livekit.plugins import openai as lk_openai

    stt = worker.build_stt(_local_settings(stt_provider="whisper"), "en", vad=SimpleNamespace())
    assert stt.capabilities.streaming is True
    assert isinstance(stt.wrapped_stt, lk_openai.STT)
    assert stt.wrapped_stt.capabilities.streaming is False
    assert str(stt.wrapped_stt._client.base_url).startswith("http://localhost:8000")


def test_build_stt_whisper_code_switching_uses_detect_language() -> None:
    """mixed=True must NOT send "multi" — that is a Deepgram model name.

    _stt_lang returns "multi" for code-switching sessions. Whisper rejects it and
    returns NO transcripts at all — the same silent failure class as the
    nova-3+vi bug. Whisper's own mechanism is detect_language.
    """
    pytest.importorskip("livekit.plugins.openai")
    stt = worker.build_stt(
        _local_settings(stt_provider="whisper"), "vi", mixed=True, vad=SimpleNamespace()
    )
    assert stt.wrapped_stt._opts.detect_language is True
    assert str(stt.wrapped_stt._opts.language) != "multi"


def test_build_tts_kokoro_uses_the_audio_branch_not_sse() -> None:
    """The model id decides the transport, and the wrong one is SILENT.

    openai.TTS routes to AudioChunkedStream only for models in
    AUDIO_STREAM_MODELS; anything else goes to SSEChunkedStream, which parses
    "data:" lines. Kokoro returns raw audio, so that branch emits no frames and
    raises nothing — the agent simply never speaks.
    """
    pytest.importorskip("livekit.plugins.openai")
    from livekit.plugins.openai.tts import AUDIO_STREAM_MODELS

    tts = worker.build_tts(_local_settings(tts_provider="kokoro"), "en")
    assert tts._wrapped_tts._opts.model in AUDIO_STREAM_MODELS
    assert tts._wrapped_tts._opts.response_format == "pcm"
    # Wrapped for sentence-at-a-time synthesis: openai.TTS is non-streaming, so
    # unwrapped the agent would buffer a whole answer before speaking.
    assert tts.capabilities.streaming is True


def test_build_tts_kokoro_coerces_a_model_that_would_be_silent() -> None:
    tts = worker.build_tts(_local_settings(tts_provider="kokoro", kokoro_model="kokoro"), "en")
    assert tts._wrapped_tts._opts.model == "tts-1"


def test_build_tts_kokoro_picks_the_voice_from_the_language() -> None:
    """Kokoro encodes language in the voice-id prefix, so voice IS language."""
    en = worker.build_tts(_local_settings(tts_provider="kokoro"), "en")
    ja = worker.build_tts(_local_settings(tts_provider="kokoro"), "ja")
    assert en._wrapped_tts._opts.voice == "af_heart"
    assert ja._wrapped_tts._opts.voice == "jf_alpha"
    # An explicit KOKORO_VOICE always wins.
    pinned = worker.build_tts(
        _local_settings(tts_provider="kokoro", kokoro_voice="bf_emma"), "en"
    )
    assert pinned._wrapped_tts._opts.voice == "bf_emma"


def test_build_tts_kokoro_beats_the_cloud_language_reroute() -> None:
    """An explicit local selection must never be upgraded to a paid vendor.

    build_tts reroutes languages Cartesia can't speak to ElevenLabs/Gemini. A
    stray ELEVENLABS_API_KEY in .env must not turn the "100% local" path into a
    cloud call for a language Kokoro DOES speak.
    """
    tts = worker.build_tts(
        _local_settings(tts_provider="kokoro", elevenlabs_api_key="x"), "ja"
    )
    assert tts._wrapped_tts._opts.voice == "jf_alpha"


def test_build_tts_kokoro_falls_back_for_a_language_it_cannot_speak() -> None:
    """Kokoro has no Vietnamese voice; speaking vi with an English one is worse
    than honestly falling through to the cloud chain."""
    pytest.importorskip("livekit.plugins.elevenlabs")
    from livekit.plugins import elevenlabs

    tts = worker.build_tts(_local_settings(tts_provider="kokoro", elevenlabs_api_key="x"), "vi")
    assert isinstance(tts, elevenlabs.TTS), "vi must reroute to a voice that speaks it"


def test_build_conn_options_only_widens_for_local_providers() -> None:
    """The SDK's 10s per-request ceiling kills local turns before the first token.

    Cloud path must keep the SDK default (None), or this change would silently
    alter production timeout behaviour for every existing deployment.
    """
    assert worker.build_conn_options(_local_settings()) is None
    assert worker.build_conn_options(_local_settings(llm_provider="gemini")) is None

    opts = worker.build_conn_options(_local_settings(llm_provider="ollama"))
    assert opts is not None
    assert opts.llm_conn_options.timeout == 30.0
    assert opts.stt_conn_options.timeout == 30.0
    # A local endpoint that is down stays down: don't wedge the turn on retries.
    assert opts.llm_conn_options.max_retry == 1


def test_unreachable_local_providers_names_the_url_and_env_var() -> None:
    """A local server that isn't running is the local path's missing API key.

    Without this the candidate joins and only THEN does the first turn fail.
    """
    settings = _local_settings(llm_provider="ollama", ollama_base_url="http://127.0.0.1:1/v1")
    problems = worker._unreachable_local_providers(settings)
    assert len(problems) == 1
    assert "OLLAMA_BASE_URL" in problems[0]
    assert "http://127.0.0.1:1/v1" in problems[0]

    # Blank URL is reported as missing config, not as a connection failure.
    blank = worker._unreachable_local_providers(
        _local_settings(tts_provider="kokoro", kokoro_base_url="")
    )
    assert blank == ["KOKORO_BASE_URL (TTS_PROVIDER=kokoro)"]

    # All-cloud selection probes nothing.
    assert worker._unreachable_local_providers(_local_settings(llm_provider="gemini")) == []


def test_local_provider_values_are_case_insensitive_and_aliased() -> None:
    """The provider value names a CONTRACT, not a vendor — and case must not matter.

    Two things this pins. First, the builders once compared the raw string while
    preflight lowercased it, so ``STT_PROVIDER=Whisper`` passed the credential
    check and then fell through to the DEEPGRAM default — a cloud call on the
    "no cloud keys" path. Second, any server speaking the OpenAI shape works
    (Whisper, Qwen3-ASR, vLLM, LM Studio), so each stage accepts aliases and the
    neutral value ``local``.
    """
    from livekit.plugins import openai as lk_openai

    for value in ("whisper", "Whisper", "QWEN3-ASR", "qwen-asr", "local", " speaches "):
        stt = worker.build_stt(
            _local_settings(stt_provider=value), "en", vad=SimpleNamespace()
        )
        assert isinstance(stt.wrapped_stt, lk_openai.STT), f"{value!r} must stay local"
        assert str(stt.wrapped_stt._client.base_url).startswith("http://localhost:8000")

    for value in ("ollama", "Ollama", "vllm", "lmstudio", "local"):
        llm = worker.build_llm(_local_settings(llm_provider=value))
        assert str(llm._client.base_url).startswith("http://localhost:11434"), value

    for value in ("kokoro", "Kokoro", "local"):
        tts = worker.build_tts(_local_settings(tts_provider=value), "en")
        assert tts._wrapped_tts._opts.voice == "af_heart", value

    # And an unknown value must NOT be treated as local.
    assert worker._unreachable_local_providers(_local_settings(stt_provider="deepgram")) == []


# --- explicit dispatch: session id resolution (issue #67) ----------------------
#
# The web token now carries an explicit RoomAgentDispatch whose metadata holds
# {"session_id": ...}. The worker must prefer it over room metadata/name —
# otherwise a dispatched job for room X could resolve the wrong session when
# room metadata is absent or stale, and the interview would load no context
# (worker aborts → "Connecting your interviewer…" forever).


def _job_ctx(room_name: str, *, job_metadata=None, room_metadata=None):
    room = _FakeRoom(room_name)
    room.metadata = room_metadata
    ctx = _FakeJobContext(room)
    ctx.job = SimpleNamespace(metadata=job_metadata)
    return ctx


def test_session_id_prefers_dispatch_job_metadata() -> None:
    ctx = _job_ctx(
        "sess_room",
        job_metadata='{"session_id": "sess_dispatch"}',
        room_metadata='{"session_id": "sess_room_meta"}',
    )
    assert worker._session_id_from_room(ctx) == "sess_dispatch"


def test_session_id_falls_back_to_room_metadata_then_name() -> None:
    assert (
        worker._session_id_from_room(
            _job_ctx("sess_room", room_metadata='{"session_id": "sess_meta"}')
        )
        == "sess_meta"
    )
    assert worker._session_id_from_room(_job_ctx("sess_room")) == "sess_room"


def test_session_id_tolerates_malformed_job_metadata() -> None:
    ctx = _job_ctx("sess_room", job_metadata="not-json")
    assert worker._session_id_from_room(ctx) == "sess_room"


def test_worker_agent_name_default_matches_web_token() -> None:
    """Worker and web must agree on the dispatch name.

    The web token requests `LIVEKIT_AGENT_NAME` (default
    "deepinterview-interviewer") via roomConfig.agents; the worker registers
    under the same name. A mismatch means the dispatch matches nothing and the
    interviewer never joins.
    """
    from deepinterview_agent.core.config import Settings

    assert Settings().livekit_agent_name == "deepinterview-interviewer"


def test_load_context_with_retry_waits_for_prep(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Joining while prep is still running must not abort the job.

    The interview page is joinable in `prep` status, so the first fetch can
    legitimately see "no ready context". The worker must poll until the plan
    lands instead of returning with no agent in the room (issue #67).
    """
    ctx = _build_context()
    calls = {"n": 0}

    async def _flaky(sid: str, settings: Any) -> Any:
        calls["n"] += 1
        return None if calls["n"] < 3 else ctx

    monkeypatch.setattr(worker, "_load_context_via_api", _flaky)
    got = asyncio.run(
        worker._load_context_with_retry("sess_x", SimpleNamespace(), timeout_sec=30.0)
    )
    assert got is ctx
    assert calls["n"] == 3


def test_load_context_with_retry_gives_up(monkeypatch: pytest.MonkeyPatch) -> None:
    async def _never(sid: str, settings: Any) -> Any:
        return None

    monkeypatch.setattr(worker, "_load_context_via_api", _never)
    got = asyncio.run(
        worker._load_context_with_retry("sess_x", SimpleNamespace(), timeout_sec=0.1)
    )
    assert got is None


# --- direct Gemini TTS selection & credential validation ---------------------


def test_build_tts_gemini_selects_gemini_directly_for_english_and_hindi() -> None:
    """TTS_PROVIDER=gemini must construct GeminiTTS directly for en and hi."""
    pytest.importorskip("livekit.plugins.google.beta")
    from livekit.plugins.google.beta import GeminiTTS

    for lang in ("en", "hi"):
        tts = worker.build_tts(
            _local_settings(
                tts_provider="gemini",
                gemini_api_key="x",
                cartesia_api_key=None,
                elevenlabs_api_key="y",
            ),
            lang,
        )
        assert isinstance(tts, GeminiTTS)
        assert tts.model == "gemini-2.5-flash-preview-tts"

    custom = worker.build_tts(
        _local_settings(
            tts_provider=" Gemini ",
            gemini_api_key="x",
            gemini_tts_model="gemini-3.1-flash-tts-preview",
        ),
        "en",
    )
    assert isinstance(custom, GeminiTTS)
    assert custom.model == "gemini-3.1-flash-tts-preview"


def test_build_tts_gemini_raises_when_unavailable_instead_of_cartesia_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When TTS_PROVIDER=gemini cannot be built, fail loudly instead of falling back to Cartesia."""
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        worker.build_tts(
            _local_settings(tts_provider="gemini", gemini_api_key=None),
            "en",
        )

    real_import = __import__

    def _fail_google_beta(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "livekit.plugins.google.beta":
            raise ImportError("simulated missing plugin")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", _fail_google_beta)
    with pytest.raises(RuntimeError, match="livekit-plugins-google"):
        worker.build_tts(
            _local_settings(tts_provider="gemini", gemini_api_key="x"),
            "hi",
        )


def test_require_live_providers_gemini_tts_validation() -> None:
    """TTS_PROVIDER=gemini validates GEMINI_API_KEY and never requires CARTESIA_API_KEY."""
    worker._require_live_providers(
        _local_settings(
            llm_provider="gemini",
            stt_provider="deepgram",
            tts_provider="gemini",
            gemini_api_key="g",
            deepgram_api_key="d",
            cartesia_api_key=None,
        )
    )

    with pytest.raises(RuntimeError) as exc_info:
        worker._require_live_providers(
            _local_settings(
                llm_provider="mock",
                stt_provider="deepgram",
                tts_provider=" Gemini ",
                gemini_api_key=None,
                deepgram_api_key="d",
                cartesia_api_key=None,
            )
        )
    msg = str(exc_info.value)
    assert "GEMINI_API_KEY (TTS_PROVIDER=gemini)" in msg
    assert "CARTESIA_API_KEY" not in msg

    with pytest.raises(RuntimeError, match=r"CARTESIA_API_KEY \(TTS_PROVIDER=cartesia\)"):
        worker._require_live_providers(
            _local_settings(
                llm_provider="mock",
                stt_provider="mock",
                tts_provider="cartesia",
                cartesia_api_key=None,
            )
        )


# --- Milestone 5.2A: MultilingualModel registration & language-aware TTS ------


def test_register_turn_detector_is_registered_and_idempotent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Importing worker registers the multilingual EOU runner once without duplicate init."""
    turn_detector = pytest.importorskip("livekit.plugins.turn_detector.multilingual")
    from livekit.agents.inference_runner import _InferenceRunner

    method = turn_detector._EUORunnerMultilingual.INFERENCE_METHOD
    assert method in _InferenceRunner.registered_runners

    register_calls = 0
    real_register = _InferenceRunner.register_runner

    def _spy_register(cls_runner: Any) -> None:
        nonlocal register_calls
        register_calls += 1
        real_register(cls_runner)

    monkeypatch.setattr(_InferenceRunner, "register_runner", _spy_register)
    assert worker.register_turn_detector() is True
    assert worker.register_turn_detector() is True
    assert register_calls == 0

    # If the runner were absent before main(), register_turn_detector restores it once.
    saved = _InferenceRunner.registered_runners.pop(method)
    try:
        assert worker.register_turn_detector() is True
        assert worker.register_turn_detector() is True
        assert register_calls == 1
        assert _InferenceRunner.registered_runners[method] is saved
    finally:
        _InferenceRunner.registered_runners[method] = saved


def test_prewarm_loads_silero_vad_once_without_duplicate_init(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """prewarm preserves Silero VAD behavior and skips reloading on repeat calls."""
    from livekit.plugins import silero

    loads = 0
    sentinel_vad = object()

    def _fake_load(*args: Any, **kwargs: Any) -> Any:
        nonlocal loads
        loads += 1
        return sentinel_vad

    monkeypatch.setattr(silero.VAD, "load", _fake_load)
    proc = SimpleNamespace(userdata={})

    worker.prewarm(proc)  # type: ignore[arg-type]
    worker.prewarm(proc)  # type: ignore[arg-type]

    assert loads == 1
    assert proc.userdata["vad"] is sentinel_vad


def test_build_turn_handling_uses_multilingual_model_with_executor_and_falls_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """build_turn_handling enables MultilingualModel only when an executor exists."""
    turn_detector = pytest.importorskip("livekit.plugins.turn_detector.multilingual")
    from livekit.agents.inference_runner import _InferenceRunner
    from livekit.agents.job import _JobContextVar

    # Outside a JobContext (no executor): must safely fall back to endpointing.
    no_ctx = worker.build_turn_handling("en")
    assert no_ctx == {
        "interruption": {"min_words": 3},
        "endpointing": {"min_delay": 1.2, "max_delay": 4.0},
    }

    # Inside a JobContext with an executor: selects MultilingualModel for English.
    fake_executor = object()
    fake_ctx = SimpleNamespace(inference_executor=fake_executor)
    token = _JobContextVar.set(fake_ctx)  # type: ignore[arg-type]
    try:
        en_handling = worker.build_turn_handling("en")
        assert en_handling["interruption"] == {"min_words": 3}
        assert isinstance(en_handling["turn_detection"], turn_detector.MultilingualModel)
        assert en_handling["turn_detection"]._executor is fake_executor
        assert "endpointing" not in en_handling

        # Hindi stays on the documented silence endpointing window.
        hi_handling = worker.build_turn_handling("hi")
        assert hi_handling == {
            "interruption": {"min_words": 3},
            "endpointing": {"min_delay": 1.2, "max_delay": 4.0},
        }

        # Missing runner registration also falls back cleanly instead of failing mid-call.
        method = turn_detector._EUORunnerMultilingual.INFERENCE_METHOD
        saved = _InferenceRunner.registered_runners.pop(method)
        try:
            monkeypatch.setattr(worker, "register_turn_detector", lambda: False)
            fallback = worker.build_turn_handling("en")
            assert fallback == {
                "interruption": {"min_words": 3},
                "endpointing": {"min_delay": 1.2, "max_delay": 4.0},
            }
        finally:
            _InferenceRunner.registered_runners[method] = saved
    finally:
        _JobContextVar.reset(token)


def test_build_tts_deepgram_selects_streaming_tts_for_english() -> None:
    """TTS_PROVIDER=deepgram builds streaming deepgram.TTS with configured English voice."""
    deepgram = pytest.importorskip("livekit.plugins.deepgram")

    tts = worker.build_tts(
        _local_settings(
            tts_provider="deepgram",
            deepgram_api_key="dg-key",
            gemini_api_key=None,
            cartesia_api_key=None,
        ),
        "en",
    )
    assert isinstance(tts, deepgram.TTS)
    assert tts.capabilities.streaming is True
    assert tts.model == "aura-2-andromeda-en"

    custom = worker.build_tts(
        _local_settings(
            tts_provider=" Deepgram ",
            deepgram_api_key="dg-key",
            deepgram_tts_model="aura-2-asteria-en",
        ),
        "en-US",
    )
    assert isinstance(custom, deepgram.TTS)
    assert custom.capabilities.streaming is True
    assert custom.model == "aura-2-asteria-en"


def test_build_tts_deepgram_routes_hindi_to_gemini_not_english_voice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under TTS_PROVIDER=deepgram, Hindi preserves GeminiTTS and never invokes deepgram.TTS."""
    deepgram = pytest.importorskip("livekit.plugins.deepgram")
    google_beta = pytest.importorskip("livekit.plugins.google.beta")

    def _forbid_deepgram(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Hindi must never be routed to English-only deepgram.TTS")

    monkeypatch.setattr(deepgram, "TTS", _forbid_deepgram)

    tts = worker.build_tts(
        _local_settings(
            tts_provider="deepgram",
            deepgram_api_key="dg-key",
            gemini_api_key="gem-key",
        ),
        "hi",
    )
    assert isinstance(tts, google_beta.GeminiTTS)
    assert tts.model == "gemini-2.5-flash-preview-tts"


def test_build_tts_deepgram_errors_on_missing_credentials_plugin_and_language(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No silent fallback on missing Deepgram/Gemini credentials, plugin, or unsupported lang."""
    # Missing Deepgram credential for English:
    with pytest.raises(RuntimeError, match="DEEPGRAM_API_KEY"):
        worker.build_tts(
            _local_settings(
                tts_provider="deepgram",
                deepgram_api_key=None,
                gemini_api_key="gem-key",
                cartesia_api_key="cart-key",
            ),
            "en",
        )

    # Missing Gemini credential for Hindi under Deepgram language routing:
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        worker.build_tts(
            _local_settings(
                tts_provider="deepgram",
                deepgram_api_key="dg-key",
                gemini_api_key=None,
            ),
            "hi",
        )

    # Unsupported language under TTS_PROVIDER=deepgram (neither 'en' nor 'hi'):
    with pytest.raises(RuntimeError, match="Unsupported language"):
        worker.build_tts(
            _local_settings(
                tts_provider="deepgram",
                deepgram_api_key="dg-key",
                gemini_api_key="gem-key",
            ),
            "vi",
        )

    # Unsupported bogus language under TTS_PROVIDER=gemini:
    with pytest.raises(RuntimeError, match="does not support language"):
        worker.build_tts(
            _local_settings(
                tts_provider="gemini",
                gemini_api_key="gem-key",
            ),
            "xx",
        )

    # Missing livekit.plugins.deepgram plugin fails loudly without fallback:
    real_import = __import__

    def _fail_deepgram(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "livekit.plugins" or name.startswith("livekit.plugins.deepgram"):
            raise ImportError("simulated missing deepgram plugin")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr("builtins.__import__", _fail_deepgram)
    with pytest.raises(RuntimeError, match="livekit-plugins-deepgram"):
        worker.build_tts(
            _local_settings(
                tts_provider="deepgram",
                deepgram_api_key="dg-key",
                gemini_api_key="gem-key",
                cartesia_api_key="cart-key",
            ),
            "en",
        )


def test_require_live_providers_deepgram_validation() -> None:
    """_require_live_providers validates Deepgram key and Hindi Gemini key cleanly."""
    worker._require_live_providers(
        _local_settings(
            llm_provider="gemini",
            stt_provider="deepgram",
            tts_provider="deepgram",
            gemini_api_key="g",
            deepgram_api_key="d",
        ),
        language="hi",
    )

    with pytest.raises(RuntimeError, match=r"DEEPGRAM_API_KEY \(TTS_PROVIDER=deepgram\)"):
        worker._require_live_providers(
            _local_settings(
                llm_provider="mock",
                stt_provider="mock",
                tts_provider="deepgram",
                deepgram_api_key=None,
            )
        )

    with pytest.raises(RuntimeError, match=r"GEMINI_API_KEY \(Hindi TTS under TTS_PROVIDER=deepgram\)"):
        worker._require_live_providers(
            _local_settings(
                llm_provider="mock",
                stt_provider="mock",
                tts_provider="deepgram",
                deepgram_api_key="d",
                gemini_api_key=None,
            ),
            language="hi",
        )


def test_build_tts_cartesia_and_elevenlabs_preserve_hindi_selection() -> None:
    """Existing Cartesia and ElevenLabs branches preserve explicit Hindi language tags."""
    cartesia = pytest.importorskip("livekit.plugins.cartesia")
    elevenlabs = pytest.importorskip("livekit.plugins.elevenlabs")

    assert worker._TTS_LANG["hi"] == "hi"

    tts_cartesia_hi = worker.build_tts(
        _local_settings(tts_provider="cartesia", cartesia_api_key="c"),
        "hi",
    )
    assert isinstance(tts_cartesia_hi, cartesia.TTS)
    assert str(tts_cartesia_hi._opts.language) == "hi"

    tts_eleven_hi = worker.build_tts(
        _local_settings(tts_provider="elevenlabs", elevenlabs_api_key="e"),
        "hi",
    )
    assert isinstance(tts_eleven_hi, elevenlabs.TTS)
    assert str(tts_eleven_hi._opts.language) == "hi"


def test_build_instructions_enforces_adaptive_evaluation_and_followups() -> None:
    """Dana's turn instructions must enforce answer evaluation, concise correction, and adaptive follow-ups."""
    from deepinterview_agent.live.interviewer import build_instructions

    ctx = _build_context()
    ud = state.InterviewUserdata(ctx=ctx, session_id=ctx.session_id)
    instructions = build_instructions(ud)

    assert "Dana" in instructions
    assert "evaluate whether it is strong, partially correct, incorrect, or vague" in instructions
    assert "clarify the missing concept" in instructions
    assert "save_answer" in instructions
    assert "get_next_question" in instructions


def test_coding_round_on_enter_falls_back_to_direct_say_on_llm_failure() -> None:
    """CodingRoundAgent must deliver the planned coding question via session.say if generate_reply fails."""
    from deepinterview_agent.live.handoffs import CodingRoundAgent

    ctx = _build_context()
    q_intro = ctx.plan.questions[0]
    q_coding = q_intro.model_copy(
        update={
            "id": "q_code_1",
            "section": "coding",
            "text": {"en": "Implement a two-heap running median structure."},
        }
    )
    ctx.plan.questions.append(q_coding)
    ud = state.InterviewUserdata(ctx=ctx, session_id=ctx.session_id)

    class _FailHandle:
        interrupted = False

        def done(self) -> bool:
            return True

        def exception(self) -> Exception:
            return RuntimeError("429 Too Many Requests")

        def interrupt(self) -> None:
            pass

        async def wait_for_playout(self) -> None:
            return None

    class _FakeSession:
        def __init__(self, userdata) -> None:
            self.userdata = userdata
            self.said: list[tuple[str, bool]] = []

        def generate_reply(self, **kwargs):
            return _FailHandle()

        def say(self, text: str, *, add_to_chat_ctx: bool = True):
            self.said.append((text, add_to_chat_ctx))

    agent = CodingRoundAgent(ud)
    fake_session = _FakeSession(ud)
    agent._activity = type("Act", (), {"session": fake_session})()  # type: ignore[attr-defined]

    asyncio.run(agent.on_enter())

    assert ud.ctx.cursor == 1  # advanced from intro to coding
    assert len(fake_session.said) == 1
    assert "Implement a two-heap running median structure." in fake_session.said[0][0]
    assert fake_session.said[0][1] is True


def test_coding_round_on_enter_respects_candidate_interruption() -> None:
    """If the candidate interrupts during coding-round opener, do not emit duplicate fallback speech."""
    from deepinterview_agent.live.handoffs import CodingRoundAgent

    ctx = _build_context()
    ctx.plan.questions[0] = ctx.plan.questions[0].model_copy(
        update={"section": "coding", "text": {"en": "Solve LRU Cache."}}
    )
    ud = state.InterviewUserdata(ctx=ctx, session_id=ctx.session_id)

    class _InterruptedHandle:
        interrupted = True

        def done(self) -> bool:
            return True

        def exception(self) -> Exception | None:
            return RuntimeError("cancelled")

        async def wait_for_playout(self) -> None:
            raise TimeoutError

    class _FakeSession:
        def __init__(self, userdata) -> None:
            self.userdata = userdata
            self.said: list[str] = []

        def generate_reply(self, **kwargs):
            return _InterruptedHandle()

        def say(self, text: str, **kwargs):
            self.said.append(text)

    agent = CodingRoundAgent(ud)
    fake_session = _FakeSession(ud)
    agent._activity = type("Act", (), {"session": fake_session})()  # type: ignore[attr-defined]

    asyncio.run(agent.on_enter())
    assert fake_session.said == []
