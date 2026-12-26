"""Offline tests for the WP-7 scoring pipeline (MockLLM / MemoryRepository).

These run ``run_prep`` to get a ready session, seed a couple of answers onto the
persisted ``InterviewContext``, then run ``run_score`` end-to-end with the
deterministic default adapters — no API keys, no network.

Note on seeding: answers are appended via ``load_context -> ctx.answers.append
-> save_context``, NOT ``repo.append_answer``. For ``MemoryRepository`` only the
``context`` blob is re-read by ``load_context``; ``append_answer`` writes to a
separate row field that scoring never sees, so it would silently score every
question as unanswered.
"""

from __future__ import annotations

import asyncio

from deepinterview_agent.core.deps import build_deps
from deepinterview_agent.post import run_score
from deepinterview_agent.prep import run_prep
from deepinterview_agent.shared_models import (
    AnswerRecord,
    InterviewContext,
    LanguageMode,
    PrepRequest,
    ScoreCard,
    ScoreRequest,
)
from prep_doubles import with_test_prep_deps


def _request(primary: str = "en", mixed: bool = False) -> PrepRequest:
    return PrepRequest(
        cv_url="https://example.com/cv.pdf",
        jd_text="Senior Backend Engineer building distributed payment systems in Python.",
        company="ExampleCorp",
        language_mode=LanguageMode(primary=primary, mixed=mixed),
    )


def _answer_for(question_id: str, n: int) -> AnswerRecord:
    return AnswerRecord(
        question_id=question_id,
        transcript=(
            f"Well, um, for question {n} I would start by clarifying the requirements, "
            "then I designed a service that, you know, handled retries and idempotency."
        ),
        started_at="2026-06-08T09:00:00Z",
        ended_at="2026-06-08T09:02:00Z",
        duration_sec=120.0,
    )


def _seed_answers(session_id: str, deps, count: int = 3) -> InterviewContext:
    """Append up to ``count`` answers (matching real plan question ids) and persist."""
    ctx = asyncio.run(deps.repo.load_context(session_id))
    assert ctx is not None
    questions = ctx.plan.questions
    assert questions, "prep should yield at least one planned question"
    for i, question in enumerate(questions[:count], start=1):
        ctx.answers.append(_answer_for(question.id, i))
    asyncio.run(deps.repo.save_context(session_id, ctx))
    return ctx


def _prepare_session(deps) -> tuple[str, InterviewContext]:
    session_id = asyncio.run(run_prep(_request(), with_test_prep_deps(deps)))
    ctx = _seed_answers(session_id, deps)
    return session_id, ctx


def _assert_valid_scorecard(sc: ScoreCard, ctx: InterviewContext) -> None:
    assert isinstance(sc, ScoreCard)

    # competency_scores non-empty and every score within range.
    assert sc.competency_scores, "expected at least one competency score"
    for cs in sc.competency_scores:
        assert 0.0 <= cs.score <= 5.0, f"score {cs.score} out of 0..5"
        assert cs.level in {"weak", "developing", "solid", "strong"}

    # overall_score is a clamped mean.
    assert 0.0 <= sc.overall_score <= 5.0

    # Loop contract: every competency maps to a planned question's target_competency.
    plan_competencies = {q.target_competency for q in ctx.plan.questions}
    for cs in sc.competency_scores:
        assert cs.competency in plan_competencies, (
            f"competency {cs.competency!r} not in plan target_competencies"
        )

    # weak_competencies is a subset of the scored competencies.
    scored = {cs.competency for cs in sc.competency_scores}
    assert set(sc.weak_competencies) <= scored

    # A model answer per planned question.
    answered_ids = {ma.question_id for ma in sc.model_answers}
    assert answered_ids == {q.id for q in ctx.plan.questions}

    # Language report is well-formed.
    assert 0.0 <= sc.language_report.fluency_score <= 5.0
    assert 0.0 <= sc.language_report.clarity_score <= 5.0
    assert sc.language_report.filler_word_count >= 0


def test_run_score_produces_valid_scorecard() -> None:
    deps = build_deps()
    session_id, ctx = _prepare_session(deps)

    sc = asyncio.run(run_score(ScoreRequest(session_id=session_id), deps))

    _assert_valid_scorecard(sc, ctx)
    # Session was marked complete.
    assert deps.repo.get_status(session_id) == "complete"
    # The scorecard round-trips through validation.
    assert ScoreCard.model_validate(sc.model_dump()) == sc


def test_run_score_competencies_map_to_plan() -> None:
    deps = build_deps()
    session_id, ctx = _prepare_session(deps)

    sc = asyncio.run(run_score(ScoreRequest(session_id=session_id), deps))

    plan_competencies = {q.target_competency for q in ctx.plan.questions}
    assert plan_competencies, "plan must define target competencies"
    # Every scored competency is drawn from the plan (the Prep Coach loop contract).
    assert {cs.competency for cs in sc.competency_scores} <= plan_competencies
    # weak_competencies likewise stay inside the scored competency space.
    assert set(sc.weak_competencies) <= {cs.competency for cs in sc.competency_scores}


def test_run_score_is_stable_on_rerun() -> None:
    deps = build_deps()
    session_id, ctx = _prepare_session(deps)

    first = asyncio.run(run_score(ScoreRequest(session_id=session_id), deps))
    second = asyncio.run(run_score(ScoreRequest(session_id=session_id), deps))

    # Deterministic offline: identical structure and values across runs.
    assert first.model_dump() == second.model_dump()
    _assert_valid_scorecard(second, ctx)
    assert deps.repo.get_status(session_id) == "complete"


def test_run_score_handles_missing_context() -> None:
    deps = build_deps()
    # An unknown session has no persisted context -> a valid, empty error card.
    sc = asyncio.run(run_score(ScoreRequest(session_id="sess_does_not_exist"), deps))

    assert isinstance(sc, ScoreCard)
    assert sc.competency_scores == []
    assert sc.weak_competencies == []
    assert sc.overall_score == 0.0
    assert sc.coverage_pct == 0.0
    assert ScoreCard.model_validate(sc.model_dump()) == sc


def test_run_score_skips_when_no_answers() -> None:
    """A context that exists but has ZERO answers is flagged ``no_answers`` and
    NOT scored into a misleading all-zeros ``complete`` card (the root-cause fix)."""
    deps = build_deps()
    # run_prep yields a ready session with a plan but no answers seeded.
    session_id = asyncio.run(run_prep(_request(), with_test_prep_deps(deps)))
    ctx = asyncio.run(deps.repo.load_context(session_id))
    assert ctx is not None and ctx.answers == []

    sc = asyncio.run(run_score(ScoreRequest(session_id=session_id), deps))

    # A well-formed empty card is returned (for the direct API caller)...
    assert isinstance(sc, ScoreCard)
    assert sc.competency_scores == []
    assert sc.overall_score == 0.0
    assert sc.coverage_pct == 0.0
    assert ScoreCard.model_validate(sc.model_dump()) == sc
    # ...but the session is flagged no_answers, NOT marked complete.
    assert deps.repo.get_status(session_id) == "no_answers"


def test_run_score_skips_when_all_answers_are_blank() -> None:
    """Answers whose transcripts are ALL empty/whitespace count as NO answers.

    The guard is ``not any((a.transcript or '').strip() ...)`` — NOT a bare
    ``if not ctx.answers``. A session whose only records are ``save_answer("")``
    calls (the model fired the tool with empty text, no recoverable speech)
    must land on ``no_answers`` with NO persisted scorecard, never flow into
    evaluate and ship a misleading all-zeros 'complete' card."""
    deps = build_deps()
    session_id = asyncio.run(run_prep(_request(), with_test_prep_deps(deps)))
    ctx = asyncio.run(deps.repo.load_context(session_id))
    assert ctx is not None
    question_id = ctx.plan.questions[0].id
    for blank in ("", "   "):
        ctx.answers.append(
            AnswerRecord(
                question_id=question_id, transcript=blank, started_at="", ended_at=""
            )
        )
    asyncio.run(deps.repo.save_context(session_id, ctx))
    assert ctx.answers, "precondition: the answers list itself is non-empty"

    sc = asyncio.run(run_score(ScoreRequest(session_id=session_id), deps))

    # A well-formed empty card is returned for the direct caller...
    assert isinstance(sc, ScoreCard)
    assert sc.competency_scores == []
    assert sc.overall_score == 0.0
    assert sc.coverage_pct == 0.0
    # ...the session is flagged no_answers (NOT complete), nothing persisted.
    assert deps.repo.get_status(session_id) == "no_answers"
    assert deps.repo._rows[session_id].scorecard is None


def test_run_score_reports_partial_coverage() -> None:
    """Unanswered questions lower coverage_pct and never count as weak."""
    deps = build_deps()
    session_id, ctx = _prepare_session(deps)  # seeds 3 answers

    sc = asyncio.run(run_score(ScoreRequest(session_id=session_id), deps))

    answered_ids = {a.question_id for a in ctx.answers if a.transcript and a.transcript.strip()}
    total = len(ctx.plan.questions)
    expected = len(answered_ids) / total if total else 1.0
    assert abs(sc.coverage_pct - expected) < 1e-9

    # A competency we never probed must not appear as weak or even as a score.
    answered_comps = {q.target_competency for q in ctx.plan.questions if q.id in answered_ids}
    assert set(sc.weak_competencies) <= answered_comps
    assert {cs.competency for cs in sc.competency_scores} <= answered_comps


def test_run_score_errors_when_evaluate_stage_fails(monkeypatch) -> None:
    """Total evaluate failure must NOT persist a zero-score 'complete' card.

    Per-question failures are isolated inside ``evaluate``; if the WHOLE stage
    dies, an answered interview must not read as scoring 0.0. The session is
    marked errored (retriable — /api/score can re-run from the same context),
    a valid card is still returned, and nothing is persisted.
    """
    deps = build_deps()
    session_id, _ctx = _prepare_session(deps)

    from deepinterview_agent import post

    async def _boom(*args, **kwargs):
        raise RuntimeError("provider exploded")

    monkeypatch.setattr(post, "evaluate", _boom)

    sc = asyncio.run(run_score(ScoreRequest(session_id=session_id), deps))

    assert isinstance(sc, ScoreCard)
    assert sc.competency_scores == []  # evaluation produced nothing
    assert sc.degraded is True
    assert sc.scoring_warnings
    assert ScoreCard.model_validate(sc.model_dump()) == sc
    assert deps.repo.get_status(session_id) == "scoring_failed"
    assert deps.repo._rows[session_id].scorecard is None  # nothing persisted
    view = asyncio.run(deps.repo.get_session_view(session_id))
    assert view is not None
    assert view.interview_status == "completed"
    assert view.scoring_status == "failed"
    assert view.report_available is False


def test_run_score_degrades_when_a_late_stage_fails(monkeypatch) -> None:
    """A failing NARRATIVE stage yields a persisted DEGRADED card, never complete.

    Competency scores survived, so the card is persisted in degraded form
    with explicit warning metadata rather than masked as full success.
    """
    deps = build_deps()
    session_id, _ctx = _prepare_session(deps)

    from deepinterview_agent import post

    async def _boom(*args, **kwargs):
        raise RuntimeError("provider exploded")

    monkeypatch.setattr(post, "generate_report", _boom)

    sc = asyncio.run(run_score(ScoreRequest(session_id=session_id), deps))

    assert isinstance(sc, ScoreCard)
    assert sc.competency_scores  # evaluated numbers preserved
    assert sc.degraded is True
    assert sc.scoring_warnings
    assert ScoreCard.model_validate(sc.model_dump()) == sc
    assert deps.repo.get_status(session_id) == "degraded"
    view = asyncio.run(deps.repo.get_session_view(session_id))
    assert view is not None
    assert view.interview_status == "completed"
    assert view.scoring_status == "degraded"
    assert view.report_available is True


def _seed_five_question_session(deps, *, answered_count: int = 5) -> tuple[str, InterviewContext]:
    session_id = asyncio.run(run_prep(_request(), with_test_prep_deps(deps)))
    ctx = asyncio.run(deps.repo.load_context(session_id))
    assert ctx is not None and ctx.plan.questions
    base_q = ctx.plan.questions[0]
    ctx.plan.questions = [
        base_q.model_copy(
            update={
                "id": f"q{i}",
                "target_competency": f"Competency {i}",
                "text": {"en": f"Describe system challenge {i}."},
            }
        )
        for i in range(1, 6)
    ]
    ctx.answers = [_answer_for(f"q{i}", i) for i in range(1, answered_count + 1)]
    asyncio.run(deps.repo.save_context(session_id, ctx))
    return session_id, ctx


def test_batch_eval_and_model_answers_five_questions_wave1_concurrent(monkeypatch) -> None:
    """Five answered questions run in 1 batch eval + 1 coach + 1 batch model answers
    concurrently in Wave 1, followed by 1 narrative call in Wave 2 (4 calls total)."""
    import time

    from deepinterview_agent.core.adapters.llm import QuotaExhaustedError  # noqa: F401
    from deepinterview_agent.shared_models import LanguageReport

    deps = build_deps()
    session_id, _ctx = _seed_five_question_session(deps, answered_count=5)

    active = 0
    max_active = 0
    calls: list[str] = []

    class _FakeScoreLLM:
        async def complete_text(self, *, system: str, user: str) -> str:
            calls.append("complete_text")
            return "single text fallback"

        async def complete_json(self, *, system: str, user: str, schema: type):
            nonlocal active, max_active
            active += 1
            max_active = max(max_active, active)
            calls.append(schema.__name__)
            try:
                await asyncio.sleep(0.05)
                if schema.__name__ == "_BatchEvalResponse":
                    return schema.model_validate(
                        {
                            "evaluations": [
                                {
                                    "question_id": f"q{i}",
                                    "score": 3.0 + (i * 0.2),
                                    "evidence": f"Candidate explained retries for q{i}.",
                                }
                                for i in range(1, 6)
                            ]
                        }
                    )
                if schema is LanguageReport:
                    return LanguageReport(
                        fluency_score=4.0,
                        filler_word_count=2,
                        clarity_score=4.2,
                        code_switching_notes="None",
                        pronunciation_notes="Clear",
                        summary="Clear spoken responses.",
                    )
                if schema.__name__ == "_BatchModelAnswers":
                    return schema.model_validate(
                        {
                            "model_answers": [
                                {"question_id": f"q{i}", "answer": f"Structured answer {i}."}
                                for i in range(1, 6)
                            ]
                        }
                    )
                return schema.model_validate(
                    {
                        "strengths": ["Strong design depth"],
                        "weaknesses": ["Add metrics"],
                        "next_steps": ["Drill scale math"],
                        "summary": "Solid five-question performance.",
                    }
                )
            finally:
                active -= 1

    monkeypatch.setattr(deps, "score_llm", _FakeScoreLLM())
    t0 = time.perf_counter()
    sc = asyncio.run(run_score(ScoreRequest(session_id=session_id), deps))
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.19, f"expected concurrent Wave 1 (<0.19s), took {elapsed:.3f}s"
    assert max_active == 3  # evaluate batch + coach + model_answers batch ran concurrently
    assert calls.count("_BatchEvalResponse") == 1
    assert calls.count("_BatchModelAnswers") == 1
    assert calls.count("LanguageReport") == 1
    assert calls.count("_ReportNarrative") == 1
    assert len(calls) == 4
    assert len(sc.competency_scores) == 5
    assert [cs.competency for cs in sc.competency_scores] == [f"Competency {i}" for i in range(1, 6)]
    assert [ma.question_id for ma in sc.model_answers] == [f"q{i}" for i in range(1, 6)]
    assert sc.degraded is False
    assert sc.scoring_warnings == []
    assert deps.repo.get_status(session_id) == "complete"


def test_batch_validation_rejects_bad_items_and_targets_fallback_only(monkeypatch) -> None:
    """Duplicate, unknown, out-of-range, non-finite, blank-evidence, and missing IDs
    are rejected and recovered via targeted single-question fallback ONLY for those IDs."""
    deps = build_deps()
    session_id, _ctx = _seed_five_question_session(deps, answered_count=4)  # q5 unanswered!

    fallback_qids: list[str] = []
    answer_fallback_qids: list[str] = []

    class _FlakyBatchLLM:
        async def complete_text(self, *, system: str, user: str) -> str:
            # Extract question id from user prompt for targeted model-answer fallback.
            for line in user.splitlines():
                if "Describe system challenge " in line:
                    answer_fallback_qids.append(line.strip())
            return "Recovered individual model answer."

        async def complete_json(self, *, system: str, user: str, schema: type):
            if schema.__name__ == "_BatchEvalResponse":
                return schema.model_validate(
                    {
                        "evaluations": [
                            # q1 valid
                            {"question_id": "q1", "score": 4.0, "evidence": "Valid q1 evidence."},
                            # q2 duplicated -> ambiguous, must trigger fallback
                            {"question_id": "q2", "score": 4.0, "evidence": "Dup 1"},
                            {"question_id": "q2", "score": 1.0, "evidence": "Dup 2"},
                            # q3 out of range (> 5.0) -> must trigger fallback
                            {"question_id": "q3", "score": 6.5, "evidence": "Too high"},
                            # q4 blank evidence -> must trigger fallback
                            {"question_id": "q4", "score": 3.0, "evidence": "   "},
                            # unknown ID + unanswered q5 -> must be ignored
                            {"question_id": "q_fake", "score": 5.0, "evidence": "Invented"},
                            {"question_id": "q5", "score": 5.0, "evidence": "Never answered"},
                        ]
                    }
                )
            if schema.__name__ == "CompetencyScore":
                # Targeted single-question fallback only for q2, q3, q4.
                for i in range(1, 6):
                    if f"Competency {i}" in user:
                        fallback_qids.append(f"q{i}")
                if "Competency 4" in user:
                    raise RuntimeError("q4 fallback failed")
                return schema.model_validate(
                    {
                        "competency": "ignored",
                        "score": 3.5,
                        "evidence": "Targeted fallback evidence.",
                        "level": "weak",
                    }
                )
            if schema.__name__ == "_BatchModelAnswers":
                return schema.model_validate(
                    {
                        "model_answers": [
                            {"question_id": "q1", "answer": "Batch answer q1."},
                            {"question_id": "q2", "answer": ""},  # blank -> fallback
                            {"question_id": "q3", "answer": "Dup A"},
                            {"question_id": "q3", "answer": "Dup B"},
                            # q4 missing -> fallback
                        ]
                    }
                )
            if schema.__name__ == "LanguageReport":
                return schema.model_validate(
                    {
                        "fluency_score": 4.0,
                        "filler_word_count": 1,
                        "clarity_score": 4.0,
                        "code_switching_notes": "",
                        "pronunciation_notes": "",
                        "summary": "Clear",
                    }
                )
            return schema.model_validate(
                {
                    "strengths": ["Clear structure"],
                    "weaknesses": ["One gap"],
                    "next_steps": ["Review q4"],
                    "summary": "Mostly solid.",
                }
            )

    monkeypatch.setattr(deps, "score_llm", _FlakyBatchLLM())
    sc = asyncio.run(run_score(ScoreRequest(session_id=session_id), deps))

    # q1 accepted from batch; q2/q3/q4 sent to fallback; q5 unanswered & skipped.
    assert set(fallback_qids) == {"q2", "q3", "q4"}
    assert "q1" not in fallback_qids
    assert "q5" not in fallback_qids
    # q1, q2, q3 succeeded; q4 failed fallback -> NOT fabricated, marked degraded.
    assert [cs.competency for cs in sc.competency_scores] == [
        "Competency 1",
        "Competency 2",
        "Competency 3",
    ]
    assert sc.competency_scores[1].level == "solid"  # re-derived from 3.5, not "weak"
    assert sc.degraded is True
    assert any("q4" in w for w in sc.scoring_warnings)
    assert deps.repo.get_status(session_id) == "degraded"
    # Model answers preserved batch q1 + recovered q2, q3, q4; never drafted unanswered q5.
    assert [ma.question_id for ma in sc.model_answers] == ["q1", "q2", "q3", "q4"]
    assert len(answer_fallback_qids) == 3


def test_quota_exhausted_fails_fast_without_persisting_blank_card(monkeypatch) -> None:
    """Daily quota failure marks scoring_failed without fallback storms or blank cards."""
    from deepinterview_agent.core.adapters.llm import QuotaExhaustedError

    deps = build_deps()
    session_id, _ctx = _seed_five_question_session(deps, answered_count=5)

    eval_attempts = 0

    class _QuotaLLM:
        async def complete_text(self, *, system: str, user: str) -> str:
            raise QuotaExhaustedError("daily RPD exhausted")

        async def complete_json(self, *, system: str, user: str, schema: type):
            nonlocal eval_attempts
            if schema.__name__ in {"_BatchEvalResponse", "CompetencyScore"}:
                eval_attempts += 1
            raise QuotaExhaustedError("daily RPD exhausted")

    monkeypatch.setattr(deps, "score_llm", _QuotaLLM())
    sc = asyncio.run(run_score(ScoreRequest(session_id=session_id), deps))

    assert eval_attempts == 1  # zero per-question fallback storms!
    assert sc.competency_scores == []
    assert sc.degraded is True
    assert deps.repo.get_status(session_id) == "scoring_failed"
    assert deps.repo._rows[session_id].scorecard is None


def test_scoring_status_transitions_through_in_progress_to_complete(monkeypatch) -> None:
    """run_score transitions status to 'scoring' while Wave 1 runs."""
    deps = build_deps()
    session_id, _ctx = _prepare_session(deps)
    seen_statuses: list[str] = []

    orig_update = deps.repo.update_status

    async def _recording_update(sid: str, status: str) -> None:
        seen_statuses.append(status)
        await orig_update(sid, status)

    monkeypatch.setattr(deps.repo, "update_status", _recording_update)
    asyncio.run(run_score(ScoreRequest(session_id=session_id), deps))

    assert seen_statuses == ["scoring", "complete"]
