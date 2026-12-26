"""Offline tests for prep progress + the GET /api/session read model.

Exercises ``run_prep`` (inline) end-to-end with the deterministic adapters and
asserts the progress steps, the assembled SessionView, and the rejection path
for wholly meaningless input — all without network or API keys.
"""

from __future__ import annotations

import asyncio

from deepinterview_agent.api.views import PROGRESS_STEPS, SessionView
from deepinterview_agent.core.deps import build_deps
from deepinterview_agent.prep import run_prep
from deepinterview_agent.shared_models import LanguageMode, PrepRequest
from prep_doubles import with_test_prep_deps

_ALL_STEPS = set(PROGRESS_STEPS)


def _good_request() -> PrepRequest:
    return PrepRequest(
        cv_url="https://example.com/cv.pdf",
        jd_text="Senior Backend Engineer building distributed payment systems in Python.",
        company="ExampleCorp",
        language_mode=LanguageMode(primary="en", mixed=False),
    )


def _garbage_request() -> PrepRequest:
    return PrepRequest(
        cv_url="asdasdasdasdasdasdasd",
        jd_text="!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!",
        company="ExampleCorp",
        language_mode=LanguageMode(primary="en", mixed=False),
    )


def test_run_prep_records_all_five_progress_steps() -> None:
    deps = with_test_prep_deps(build_deps())
    session_id = asyncio.run(run_prep(_good_request(), deps))

    view = asyncio.run(deps.repo.get_session_view(session_id))
    assert isinstance(view, SessionView)
    assert view.status == "ready"
    # All five agents reported completion; order is non-deterministic (fan-out).
    assert set(view.progress) == _ALL_STEPS
    assert len(view.progress) == 5, "no duplicate progress entries"


def test_get_session_view_carries_context_when_ready() -> None:
    deps = with_test_prep_deps(build_deps())
    session_id = asyncio.run(run_prep(_good_request(), deps))

    view = asyncio.run(deps.repo.get_session_view(session_id))
    assert view is not None
    assert view.context is not None
    assert view.context.session_id == session_id
    assert view.context.plan.questions, "ready context must carry a plan"
    assert set(view.progress) == _ALL_STEPS


def test_get_session_view_unknown_returns_none() -> None:
    deps = build_deps()
    view = asyncio.run(deps.repo.get_session_view("sess_nope"))
    assert view is None


def test_run_prep_rejects_garbage_cv_and_jd() -> None:
    deps = build_deps()
    # Must not crash even though both core inputs are meaningless.
    session_id = asyncio.run(run_prep(_garbage_request(), deps))

    view = asyncio.run(deps.repo.get_session_view(session_id))
    assert view is not None
    assert view.status == "rejected"
    assert view.prep_warnings, "rejection must surface human-readable warnings"
    assert view.context is None
    # No graph ran -> no progress recorded.
    assert view.progress == []


def test_run_prep_junk_company_warns_but_completes() -> None:
    deps = with_test_prep_deps(build_deps())
    req = PrepRequest(
        cv_url="Jane Doe, backend engineer, 8 years Python microservices at fintech scale.",
        jd_text="Senior Backend Engineer building distributed payment systems in Python.",
        company="$",
        language_mode=LanguageMode(primary="en", mixed=False),
    )
    session_id = asyncio.run(run_prep(req, deps))

    view = asyncio.run(deps.repo.get_session_view(session_id))
    assert view is not None
    assert view.status == "ready"
    assert any("company name" in w for w in view.prep_warnings)
    # company_research still ran (short-circuited) and reported progress.
    assert set(view.progress) == _ALL_STEPS
    # Empty-but-valid company intel (no fabricated knowledge).
    assert view.context is not None
    assert view.context.company.summary == ""


def test_session_view_separated_lifecycle_and_legacy_compatibility() -> None:
    from deepinterview_agent.core.adapters.mock import build_mock
    from deepinterview_agent.shared_models import AnswerRecord, InterviewContext, ScoreCard

    ctx_empty = build_mock(InterviewContext).model_copy(update={"answers": []})
    ctx_answered = build_mock(InterviewContext).model_copy(
        update={
            "answers": [
                AnswerRecord(
                    question_id=ctx_empty.plan.questions[0].id,
                    transcript="Candidate detailed response.",
                    started_at="",
                    ended_at="",
                )
            ]
        }
    )
    sc_full = build_mock(ScoreCard)
    sc_degraded_legacy = sc_full.model_copy(
        update={"strengths": [], "weaknesses": [], "model_answers": []}
    )
    sc_zero_legacy = sc_full.model_copy(
        update={"competency_scores": [], "strengths": [], "weaknesses": [], "model_answers": []}
    )

    # Ready without answers -> not started
    v_ready = SessionView(session_id="s1", status="ready", context=ctx_empty)
    assert (v_ready.interview_status, v_ready.scoring_status, v_ready.report_available) == (
        "not_started",
        "skipped",
        False,
    )

    # Interview complete -> scoring pending, not available yet
    v_ic = SessionView(session_id="s2", status="interview_complete", context=ctx_answered)
    assert (v_ic.interview_status, v_ic.scoring_status, v_ic.report_available) == (
        "completed",
        "pending",
        False,
    )

    # Scoring in progress
    v_scoring = SessionView(session_id="s3", status="scoring", context=ctx_answered)
    assert (v_scoring.interview_status, v_scoring.scoring_status, v_scoring.report_available) == (
        "completed",
        "in_progress",
        False,
    )

    # Complete with full scorecard -> succeeded + report_available
    v_done = SessionView(session_id="s4", status="complete", context=ctx_answered, scorecard=sc_full)
    assert (v_done.interview_status, v_done.scoring_status, v_done.report_available) == (
        "completed",
        "succeeded",
        True,
    )

    # Legacy complete missing narrative -> degraded + report_available
    v_legacy_deg = SessionView(
        session_id="s5", status="complete", context=ctx_answered, scorecard=sc_degraded_legacy
    )
    assert (
        v_legacy_deg.interview_status,
        v_legacy_deg.scoring_status,
        v_legacy_deg.report_available,
    ) == ("completed", "degraded", True)

    # Legacy complete with zero answers & zero scores -> no_answers
    v_legacy_empty = SessionView(
        session_id="s6", status="complete", context=ctx_empty, scorecard=sc_zero_legacy
    )
    assert (
        v_legacy_empty.interview_status,
        v_legacy_empty.scoring_status,
        v_legacy_empty.report_available,
    ) == ("no_answers", "skipped", False)

    # Legacy error with answers vs without answers
    v_legacy_err_ans = SessionView(session_id="s7", status="error", context=ctx_answered)
    assert (
        v_legacy_err_ans.interview_status,
        v_legacy_err_ans.scoring_status,
        v_legacy_err_ans.report_available,
    ) == ("completed", "failed", False)

    v_legacy_err_no_ans = SessionView(session_id="s8", status="error", context=ctx_empty)
    assert (
        v_legacy_err_no_ans.interview_status,
        v_legacy_err_no_ans.scoring_status,
        v_legacy_err_no_ans.report_available,
    ) == ("failed", "skipped", False)

    # Explicit scoring_failed status
    v_sf = SessionView(session_id="s9", status="scoring_failed", context=ctx_answered)
    assert (v_sf.interview_status, v_sf.scoring_status, v_sf.report_available) == (
        "completed",
        "failed",
        False,
    )


def test_session_view_legacy_unknown_and_explicit_prep_lifecycles() -> None:
    from deepinterview_agent.core.adapters.mock import build_mock
    from deepinterview_agent.shared_models import InterviewContext, PrepIssue

    # Legacy serialized payload with zero 5.3.1 lifecycle fields must stay legacy_unknown.
    legacy_raw = build_mock(InterviewContext).model_dump()
    for legacy_key in (
        "execution_mode",
        "prep_status",
        "personalization_status",
        "prep_issues",
        "minimal_profile",
    ):
        legacy_raw.pop(legacy_key, None)
    legacy_raw["company"].pop("status", None)
    legacy_raw["job"].pop("extraction_status", None)
    legacy_ctx = InterviewContext.model_validate(legacy_raw)
    assert legacy_ctx.execution_mode == "legacy_unknown"
    assert legacy_ctx.prep_status == "legacy_unknown"
    assert legacy_ctx.personalization_status == "legacy_unknown"
    assert legacy_ctx.company.status == "legacy_unknown"
    assert legacy_ctx.job.extraction_status == "legacy_unknown"

    v_legacy = SessionView(session_id="s_legacy", status="ready", context=legacy_ctx)
    assert (
        v_legacy.execution_mode,
        v_legacy.prep_status,
        v_legacy.personalization_status,
        v_legacy.company_status,
    ) == ("legacy_unknown", "legacy_unknown", "legacy_unknown", "legacy_unknown")

    # Explicit Real Mode complete session projects faithfully.
    real_ctx = legacy_ctx.model_copy(
        update={
            "execution_mode": "real",
            "prep_status": "partial",
            "personalization_status": "complete",
            "company": legacy_ctx.company.model_copy(update={"status": "skipped"}),
            "prep_issues": [
                PrepIssue(kind="input_warning", stage="validation", message="note")
            ],
        }
    )
    v_real = SessionView(session_id="s_real", status="ready", context=real_ctx)
    assert (
        v_real.execution_mode,
        v_real.prep_status,
        v_real.personalization_status,
        v_real.company_status,
    ) == ("real", "partial", "complete", "skipped")
    assert len(v_real.prep_issues) == 1

    # Pending / rejected / failed without context:
    assert SessionView(session_id="s_p", status="prep").prep_status == "pending"
    assert SessionView(session_id="s_r", status="rejected").prep_status == "rejected"
    v_err = SessionView(session_id="s_e", status="error")
    assert (v_err.prep_status, v_err.personalization_status) == ("failed", "none")
