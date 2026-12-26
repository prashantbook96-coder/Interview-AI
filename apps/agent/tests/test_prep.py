"""Offline tests for the WP-6 prep pipeline (LangGraph + MockLLM).

These exercise ``run_prep`` end-to-end with the deterministic default adapters
(MockLLM / MockSearch / MemoryRepository), so they require no API keys and no
network. The CV URL points at an unreachable host on purpose, to confirm
``fetch_cv`` tolerates an offline fetch and the pipeline still completes.
"""

from __future__ import annotations

import asyncio

from deepinterview_agent.core.deps import build_deps
from deepinterview_agent.prep import run_prep
from deepinterview_agent.shared_models import InterviewContext, LanguageMode, PrepRequest
from prep_doubles import TestDoublePrepLLM, with_test_prep_deps


def _request(primary: str = "en", mixed: bool = False) -> PrepRequest:
    return PrepRequest(
        cv_url="https://example.com/cv.pdf",
        jd_text="Senior Backend Engineer building distributed payment systems in Python.",
        company="ExampleCorp",
        language_mode=LanguageMode(primary=primary, mixed=mixed),
    )


def test_run_prep_produces_ready_interview_context() -> None:
    deps = with_test_prep_deps(build_deps())
    session_id = asyncio.run(run_prep(_request(), deps))

    assert session_id
    assert session_id.startswith("sess_")

    ctx = asyncio.run(deps.repo.load_context(session_id))
    assert ctx is not None
    assert isinstance(ctx, InterviewContext)
    assert ctx.session_id == session_id

    # Every sub-document is present and valid (model_validate ran on load).
    assert ctx.candidate is not None
    assert ctx.job is not None
    assert ctx.company is not None
    assert ctx.gap is not None
    assert ctx.plan is not None

    # The plan must carry at least one well-formed question.
    assert ctx.plan.questions, "expected a non-empty question plan"
    for q in ctx.plan.questions:
        assert 1 <= q.difficulty <= 5, f"difficulty {q.difficulty} out of 1..5"
        assert q.text.get("en"), "question text must include an 'en' entry"
        assert q.followups, "each question needs >= 1 seeded followup"
        assert q.target_competency, "each question needs a target_competency"
        assert q.rubric, "each question needs >= 1 rubric item"

    # Session status was flipped to ready (MemoryRepository inspection helper).
    assert deps.repo.get_status(session_id) == "ready"


def test_run_prep_pins_language_mode_for_non_english() -> None:
    deps = with_test_prep_deps(build_deps())
    session_id = asyncio.run(run_prep(_request(primary="vi", mixed=True), deps))

    ctx = asyncio.run(deps.repo.load_context(session_id))
    assert ctx is not None
    # run_prep pins the plan's language_mode to the request.
    assert ctx.plan.language_mode.primary == "vi"
    assert ctx.plan.language_mode.mixed is True


def test_run_prep_maps_search_results_into_company_citations() -> None:
    deps = with_test_prep_deps(build_deps())
    session_id = asyncio.run(run_prep(_request(), deps))

    ctx = asyncio.run(deps.repo.load_context(session_id))
    assert ctx is not None
    # MockSearch returns results, which the company_research node maps to citations.
    assert ctx.company.citations, "expected company citations from search results"
    for c in ctx.company.citations:
        assert c.title
        assert c.url


class _RecordingKnowledge:
    """Knowledge adapter spy: records ingest calls so a test can assert that prep
    closed the WP-8 loop with the right key + documents."""

    def __init__(self) -> None:
        self.ingests: list[tuple[str, list[str]]] = []

    async def search(self, user_id: str, query: str, lang: str):
        return ("", [])

    async def ingest(self, user_id: str, files: list[str]) -> str:
        self.ingests.append((user_id, list(files)))
        return f"trk-{user_id}-{len(files)}"


def test_run_prep_ingests_materials_keyed_by_session_id(monkeypatch) -> None:
    """Prep must ingest the CV/JD/company intel into the knowledge store keyed by
    session_id — the SAME key the Study Coach retrieves with — so the grounded
    coach loop is reachable (the WP-8 acceptance was structurally unmet before)."""
    deps = with_test_prep_deps(build_deps())
    recorder = _RecordingKnowledge()
    monkeypatch.setattr(deps, "knowledge", recorder)

    session_id = asyncio.run(run_prep(_request(), deps))

    assert recorder.ingests, "prep must ingest the prep materials"
    key, files = recorder.ingests[0]
    # Keyed by session_id (not user.id) — aligns ingest with the coach's query key.
    assert key == session_id
    blob = "\n\n".join(files)
    assert "CANDIDATE CV" in blob
    assert "JOB DESCRIPTION" in blob
    # The actual JD content is carried through, not just a header.
    assert "distributed payment systems" in blob


def test_run_prep_ingest_failure_does_not_break_prep(monkeypatch) -> None:
    """A knowledge-ingest failure must NEVER turn a successful prep into 'error':
    ingestion is strictly best-effort and self-contained."""
    deps = with_test_prep_deps(build_deps())

    class _BoomKnowledge(_RecordingKnowledge):
        async def ingest(self, user_id: str, files: list[str]) -> str:
            raise RuntimeError("kb sidecar down")

    monkeypatch.setattr(deps, "knowledge", _BoomKnowledge())
    session_id = asyncio.run(run_prep(_request(), deps))
    assert deps.repo.get_status(session_id) == "ready"


# --- Milestone 5.3.1: Real Mode vs Demo Mode, Provenance & Lifecycle ---------


def test_real_mode_with_injected_adapter_and_no_company_completes_cleanly() -> None:
    from deepinterview_agent.shared_models import CandidateProfileInput

    deps = with_test_prep_deps(build_deps())
    raw_cv_marker = "UNIQUE_RAW_CV_SENTINEL_DO_NOT_DUPLICATE_IN_CONTEXT Python developer at Scale."
    req = PrepRequest(
        cv_url=raw_cv_marker,
        jd_text="Software Engineer role designing reliable distributed Python backends.",
        company="",
        language_mode=LanguageMode(primary="en", mixed=False),
        execution_mode="real",
        candidate_profile=CandidateProfileInput(
            name="Confirmed Candidate Name",
            skills=["Python", "PostgreSQL"],
            confirmed_fields=["name", "skills"],
        ),
    )

    session_id = asyncio.run(run_prep(req, deps))
    view = asyncio.run(deps.repo.get_session_view(session_id))
    assert view is not None
    assert deps.repo.get_status(session_id) == "ready"
    assert view.status == "ready"
    assert view.execution_mode == "real"
    assert view.prep_status == "complete"
    assert view.personalization_status == "complete"
    assert view.company_status == "skipped"
    assert view.prep_warnings == []
    assert view.prep_issues == []

    ctx = view.context
    assert ctx is not None
    # Candidate-confirmed corrections override AI-extracted values & track provenance.
    assert ctx.candidate.name == "Confirmed Candidate Name"
    assert ctx.candidate.skills == ["Python", "PostgreSQL"]
    assert ctx.candidate.field_provenance["name"] == "candidate_confirmed"
    assert ctx.candidate.field_provenance["skills"] == "candidate_confirmed"
    assert ctx.candidate.field_provenance["headline"] == "ai_extracted"
    assert [s.source for s in ctx.candidate.skill_items] == [
        "candidate_confirmed",
        "candidate_confirmed",
    ]
    assert ctx.candidate.projects[0].source == "ai_extracted"
    assert ctx.job.extraction_status == "complete"
    assert ctx.job.raw_text == req.jd_text
    # Full raw CV text must NOT be stored in InterviewContext.
    assert raw_cv_marker not in ctx.model_dump_json()


def test_real_mode_quota_exhaustion_fails_closed_without_synthetic_context() -> None:
    from deepinterview_agent.core.adapters.llm import QuotaExhaustedError
    from deepinterview_agent.prep.nodes import cv_analysis, jd_analysis

    failing_llm = TestDoublePrepLLM(
        fail_stages={
            "CandidateProfile": QuotaExhaustedError("429 daily limit"),
            "JobSpec": QuotaExhaustedError("429 daily limit"),
            "QuestionPlan": QuotaExhaustedError("429 daily limit"),
        }
    )
    deps = with_test_prep_deps(build_deps(), llm=failing_llm)
    req = PrepRequest(
        cv_url="Experienced developer working on open-source Python tooling and APIs.",
        jd_text="Software Engineer role designing reliable distributed Python backends.",
        company="",
        language_mode=LanguageMode(primary="en", mixed=False),
        execution_mode="real",
    )

    session_id = asyncio.run(run_prep(req, deps))
    assert deps.repo.get_status(session_id) == "error"
    assert asyncio.run(deps.repo.load_context(session_id)) is None

    view = asyncio.run(deps.repo.get_session_view(session_id))
    assert view is not None
    assert view.status == "error"
    assert view.context is None
    assert view.prep_status == "failed"
    assert view.personalization_status == "none"
    assert any(issue.kind == "provider_quota" for issue in view.prep_issues)

    # Node-level failure behavior also preserves raw JD text and never invents experience.
    cv_out = asyncio.run(
        cv_analysis(
            {"req": req, "cv_text": req.cv_url, "cv_ok": True, "minimal_profile": False},
            deps,
        )
    )
    assert cv_out["candidate"].years_experience is None
    assert cv_out["candidate"].seniority == "unknown"
    jd_out = asyncio.run(jd_analysis({"req": req}, deps))
    assert jd_out["job"].raw_text == req.jd_text
    assert jd_out["job"].extraction_status == "failed"


def test_real_mode_question_planner_failure_fails_closed_without_ready_session() -> None:
    failing_llm = TestDoublePrepLLM(
        fail_stages={"QuestionPlan": RuntimeError("planner timeout")}
    )
    deps = with_test_prep_deps(build_deps(), llm=failing_llm)
    req = PrepRequest(
        cv_url="Experienced developer working on open-source Python tooling and APIs.",
        jd_text="Software Engineer role designing reliable distributed Python backends.",
        company="",
        language_mode=LanguageMode(primary="en", mixed=False),
        execution_mode="real",
    )

    session_id = asyncio.run(run_prep(req, deps))
    assert deps.repo.get_status(session_id) == "error"
    assert asyncio.run(deps.repo.load_context(session_id)) is None

    view = asyncio.run(deps.repo.get_session_view(session_id))
    assert view is not None
    assert view.status == "error"
    assert view.context is None
    assert view.prep_status == "failed"
    assert view.personalization_status == "none"
    assert any(issue.stage == "question_planner" for issue in view.prep_issues)


def test_real_mode_company_failure_sets_partial_leaving_personalization_intact() -> None:
    from deepinterview_agent.core.adapters.llm import QuotaExhaustedError

    llm = TestDoublePrepLLM(
        fail_stages={"CompanyIntel": QuotaExhaustedError("429 company")}
    )
    deps = with_test_prep_deps(build_deps(), llm=llm)
    req = PrepRequest(
        cv_url="Experienced software developer building Python backends and SQL schemas.",
        jd_text="Software Engineer role designing reliable distributed Python backends.",
        company="Acme",
        language_mode=LanguageMode(primary="en", mixed=False),
        execution_mode="real",
    )

    session_id = asyncio.run(run_prep(req, deps))
    assert deps.repo.get_status(session_id) == "ready"
    view = asyncio.run(deps.repo.get_session_view(session_id))
    assert view is not None and view.context is not None
    assert view.status == "ready"
    assert view.prep_status == "partial"
    assert view.personalization_status == "complete"
    assert view.company_status == "failed"


def test_real_mode_blocks_configured_direct_custom_and_missing_key_mocks() -> None:
    from dataclasses import replace

    from deepinterview_agent.core.adapters.llm import get_llm
    from deepinterview_agent.core.adapters.mock import MockLLM
    from deepinterview_agent.core.config import Settings

    # 1) Configured LLM_PROVIDER=mock in Real Mode fails closed (status="error", context=None).
    deps_mock = build_deps()
    sid = asyncio.run(run_prep(_request(), deps_mock))
    assert deps_mock.repo.get_status(sid) == "error"
    view_mock = asyncio.run(deps_mock.repo.get_session_view(sid))
    assert view_mock is not None
    assert view_mock.status == "error"
    assert view_mock.context is None
    assert view_mock.prep_status == "failed"
    assert view_mock.personalization_status == "none"
    assert any(i.kind == "provider_mock_blocked" for i in view_mock.prep_issues)

    # 2) Directly instantiated MockLLM() in Real Mode fails closed as mock_direct.
    deps_direct = replace(build_deps(), llm=MockLLM())
    direct_sid = asyncio.run(run_prep(_request(), deps_direct))
    assert deps_direct.repo.get_status(direct_sid) == "error"
    view_direct = asyncio.run(deps_direct.repo.get_session_view(direct_sid))
    assert view_direct is not None
    assert view_direct.status == "error"
    assert view_direct.context is None
    assert view_direct.prep_status == "failed"
    assert view_direct.personalization_status == "none"
    assert any(i.kind == "provider_mock_blocked" for i in view_direct.prep_issues)

    # 3) Unmarked arbitrary custom adapter cannot slip into Real Mode as custom.
    class _UnmarkedCustomLLM:
        async def complete_text(self, *, system: str, user: str) -> str:
            return "mock"

        async def complete_json(self, *, system: str, user: str, schema: type) -> object:
            return await TestDoublePrepLLM().complete_json(system=system, user=user, schema=schema)

    deps_custom = replace(build_deps(), llm=_UnmarkedCustomLLM())
    custom_sid = asyncio.run(run_prep(_request(), deps_custom))
    assert deps_custom.repo.get_status(custom_sid) == "error"
    view_custom = asyncio.run(deps_custom.repo.get_session_view(custom_sid))
    assert view_custom is not None
    assert view_custom.status == "error"
    assert view_custom.context is None
    assert view_custom.prep_status == "failed"
    assert any(i.kind == "provider_unavailable" for i in view_custom.prep_issues)

    # 4) Explicit Demo Mode keeps isolated execution_mode="demo", prep_status="demo".
    demo_req = _request().model_copy(
        update={"execution_mode": "demo", "demo_preset_id": "backend"}
    )
    demo_sid = asyncio.run(run_prep(demo_req, deps_mock))
    demo_view = asyncio.run(deps_mock.repo.get_session_view(demo_sid))
    assert demo_view is not None
    assert demo_view.status == "ready"
    assert demo_view.execution_mode == "demo"
    assert demo_view.prep_status == "demo"
    assert demo_view.personalization_status == "none"

    # 5) Real provider with missing API key fails closed in Real Mode.
    missing_llm = get_llm(Settings(llm_provider="gemini", gemini_api_key=None))
    deps_missing = replace(build_deps(), llm=missing_llm)
    err_sid = asyncio.run(run_prep(_request(), deps_missing))
    err_view = asyncio.run(deps_missing.repo.get_session_view(err_sid))
    assert err_view is not None
    assert err_view.status == "error"
    assert err_view.prep_status == "failed"
    assert err_view.personalization_status == "none"
    assert err_view.context is None
    assert any(i.kind == "provider_unavailable" for i in err_view.prep_issues)


def test_profile_without_cv_distinguishes_rich_complete_from_minimal_partial() -> None:
    from deepinterview_agent.shared_models import CandidateProfileInput, Project

    deps = with_test_prep_deps(build_deps())

    # Rich candidate profile without CV -> complete personalization, no invented seniority/years.
    rich_req = PrepRequest(
        cv_url="",
        jd_text="Senior Backend Engineer designing resilient distributed Python and PostgreSQL services.",
        company="",
        language_mode=LanguageMode(primary="en", mixed=False),
        execution_mode="real",
        candidate_profile=CandidateProfileInput(
            name="Priya Nair",
            headline="Distributed Systems Engineer building Python billing workers",
            summary="Designed idempotent FastAPI and PostgreSQL ledger pipelines with Kafka retries.",
            skills=["Python", "FastAPI", "PostgreSQL", "Kafka"],
            projects=[
                Project(
                    name="Billing Service",
                    description="Implemented exactly-once payment ledger reconciliation.",
                    tech=["Python", "PostgreSQL"],
                )
            ],
            confirmed_fields=["name", "skills", "projects"],
        ),
    )
    rich_sid = asyncio.run(run_prep(rich_req, deps))
    rich_view = asyncio.run(deps.repo.get_session_view(rich_sid))
    assert rich_view is not None and rich_view.context is not None
    assert rich_view.status == "ready"
    assert rich_view.prep_status == "complete"
    assert rich_view.personalization_status == "complete"
    assert rich_view.context.minimal_profile is False
    assert rich_view.context.candidate.years_experience is None
    assert rich_view.context.candidate.seniority == "unknown"

    # Minimal candidate profile without CV -> partial personalization, no invented seniority/years.
    min_req = PrepRequest(
        cv_url="",
        jd_text="Senior Backend Engineer designing resilient distributed Python and PostgreSQL services.",
        company="",
        language_mode=LanguageMode(primary="en", mixed=False),
        execution_mode="real",
        candidate_profile=CandidateProfileInput(
            name="A. Developer",
            skills=["Python", "PostgreSQL"],
        ),
    )
    min_sid = asyncio.run(run_prep(min_req, deps))
    min_view = asyncio.run(deps.repo.get_session_view(min_sid))
    assert min_view is not None and min_view.context is not None
    assert min_view.status == "ready"
    assert min_view.prep_status == "partial"
    assert min_view.personalization_status == "partial"
    assert min_view.context.minimal_profile is True
    assert min_view.context.candidate.years_experience is None
    assert min_view.context.candidate.seniority == "unknown"


def test_real_mode_blocks_spoofed_test_double_and_allows_real_provider(monkeypatch) -> None:
    import types
    from dataclasses import replace

    import pytest

    from deepinterview_agent.core.adapters.llm import (
        GeminiLLM,
        _register_test_double_for_tests,
    )

    # Attribute spoofing on a custom adapter is rejected by Real Mode.
    class _SpoofedBypassAdapter:
        _adapter_kind = "test_double"
        __deepinterview_test_double__ = True

        async def complete_text(self, *, system: str, user: str) -> str:
            return "spoof"

        async def complete_json(self, *, system: str, user: str, schema: type) -> object:
            return await TestDoublePrepLLM().complete_json(system=system, user=user, schema=schema)

    spoof_deps = replace(build_deps(), llm=_SpoofedBypassAdapter())
    spoof_sid = asyncio.run(run_prep(_request(), spoof_deps))
    spoof_view = asyncio.run(spoof_deps.repo.get_session_view(spoof_sid))
    assert spoof_view is not None
    assert spoof_deps.repo.get_status(spoof_sid) == "error"
    assert spoof_view.status == "error"
    assert spoof_view.context is None
    assert spoof_view.prep_status == "failed"

    # Simulated production code cannot authorize a custom adapter either.
    def _prod_bypass_template():
        return reg(obj)  # noqa: F821 - globals supplied via FunctionType

    try_bypass = types.FunctionType(
        _prod_bypass_template.__code__.replace(
            co_filename="/workspace/src/deepinterview_agent/prep/spoof.py"
        ),
        {
            "__name__": "deepinterview_agent.prep.spoof",
            "reg": _register_test_double_for_tests,
            "obj": _SpoofedBypassAdapter(),
        },
    )
    with pytest.raises(PermissionError):
        try_bypass()

    # Genuine supported provider (GeminiLLM) passes the Real Mode gate cleanly.
    async def _gemini_json(_self, *, system: str, user: str, schema: type):
        return await TestDoublePrepLLM().complete_json(system=system, user=user, schema=schema)

    monkeypatch.setattr(GeminiLLM, "complete_json", _gemini_json)
    real_gem_deps = replace(
        build_deps(),
        llm=GeminiLLM("valid-test-key", "gemini-2.5-flash", 30.0),
    )
    gem_req = _request().model_copy(update={"company": ""})
    gem_sid = asyncio.run(run_prep(gem_req, real_gem_deps))
    gem_view = asyncio.run(real_gem_deps.repo.get_session_view(gem_sid))
    assert gem_view is not None and gem_view.context is not None
    assert gem_view.status == "ready"
    assert gem_view.prep_status == "complete"
    assert gem_view.personalization_status == "complete"


def test_question_grounding_rejects_generic_tech_and_accepts_project_or_achievement() -> None:
    from deepinterview_agent.core.adapters.mock import build_mock
    from deepinterview_agent.shared_models import (
        CandidateProfileInput,
        PlannedQuestion,
        Project,
        QuestionPlan,
        RubricItem,
    )

    def _plan_with_question(q_text: str, *, followup: str = "Follow up on trade-offs.") -> QuestionPlan:
        return QuestionPlan(
            sections_order=["intro", "technical", "wrap"],
            questions=[
                PlannedQuestion(
                    id="q1",
                    section="technical",
                    text={"en": q_text},
                    difficulty=3,
                    rubric=[
                        RubricItem(criterion="Depth", weight=1.0, description="Concrete details.")
                    ],
                    followups=[followup],
                    target_competency="technical_depth",
                )
            ],
            time_budget_min=15,
            language_mode=LanguageMode(primary="en", mixed=False),
        )

    rich_skill_only_req = PrepRequest(
        cv_url="",
        jd_text="Software Engineer role designing reliable distributed Python backends.",
        company="",
        language_mode=LanguageMode(primary="en", mixed=False),
        execution_mode="real",
        candidate_profile=CandidateProfileInput(
            name="Priya Nair",
            headline="Distributed Systems Engineer",
            skills=["Python"],
        ),
    )

    rich_project_achievement_req = PrepRequest(
        cv_url="",
        jd_text="Software Engineer role designing reliable distributed Python and PostgreSQL backends.",
        company="",
        language_mode=LanguageMode(primary="en", mixed=False),
        execution_mode="real",
        candidate_profile=CandidateProfileInput(
            name="Priya Nair",
            headline="Backend Systems Engineer",
            summary="Built idempotent payment reconciliation pipelines and cut retry latency.",
            skills=["Python", "PostgreSQL"],
            projects=[
                Project(
                    name="Billing Service",
                    description="Built idempotent FastAPI payment endpoints backed by PostgreSQL.",
                    tech=["Python", "PostgreSQL"],
                )
            ],
            achievements=["Reduced payment retry latency by 40%"],
        ),
    )

    # 1) "What is Python?" when Python is merely listed as a skill -> NOT personalized ("none").
    deps_what = with_test_prep_deps(
        build_deps(),
        llm=TestDoublePrepLLM(
            override_responses={"QuestionPlan": _plan_with_question("What is Python?")}
        ),
    )
    sid_what = asyncio.run(run_prep(rich_skill_only_req, deps_what))
    view_what = asyncio.run(deps_what.repo.get_session_view(sid_what))
    assert view_what is not None and view_what.context is not None
    assert view_what.prep_status == "partial"
    assert view_what.personalization_status == "none"

    # 2) Generic textbook question containing candidate's technology keyword -> NOT personalized ("none").
    for generic_tech_q in (
        "Explain how Python handles memory management and garbage collection.",
        "Tell me about yourself and Python.",
    ):
        deps_gen_tech = with_test_prep_deps(
            build_deps(),
            llm=TestDoublePrepLLM(
                override_responses={"QuestionPlan": _plan_with_question(generic_tech_q)}
            ),
        )
        sid_gt = asyncio.run(run_prep(rich_project_achievement_req, deps_gen_tech))
        view_gt = asyncio.run(deps_gen_tech.repo.get_session_view(sid_gt))
        assert view_gt is not None and view_gt.context is not None
        assert view_gt.prep_status == "partial"
        assert view_gt.personalization_status == "none"

    # 3) Experience-framed skill question with NO project/achievement match -> downgraded to "partial", never "complete".
    deps_skill_only = with_test_prep_deps(
        build_deps(),
        llm=TestDoublePrepLLM(
            override_responses={
                "QuestionPlan": _plan_with_question(
                    "Walk me through a hard Python bug you debugged in production."
                )
            }
        ),
    )
    sid_so = asyncio.run(run_prep(rich_project_achievement_req, deps_skill_only))
    view_so = asyncio.run(deps_skill_only.repo.get_session_view(sid_so))
    assert view_so is not None and view_so.context is not None
    assert view_so.prep_status == "partial"
    assert view_so.personalization_status == "partial"

    # 4) Question tying Python to the specifically supplied Billing Service project -> "complete".
    deps_project = with_test_prep_deps(
        build_deps(),
        llm=TestDoublePrepLLM(
            override_responses={
                "QuestionPlan": _plan_with_question(
                    "In your Billing Service project, how did you use Python to keep payment retries idempotent?"
                )
            }
        ),
    )
    sid_proj = asyncio.run(run_prep(rich_project_achievement_req, deps_project))
    view_proj = asyncio.run(deps_project.repo.get_session_view(sid_proj))
    assert view_proj is not None and view_proj.context is not None
    assert view_proj.prep_status == "complete"
    assert view_proj.personalization_status == "complete"
    assert view_proj.context.candidate.years_experience is None
    assert view_proj.context.candidate.seniority == "unknown"

    # 5) Question about a concrete achievement actually supplied by the candidate -> "complete".
    deps_ach = with_test_prep_deps(
        build_deps(),
        llm=TestDoublePrepLLM(
            override_responses={
                "QuestionPlan": _plan_with_question(
                    "You reduced payment retry latency by 40% — walk me through the root causes and changes you led."
                )
            }
        ),
    )
    sid_ach = asyncio.run(run_prep(rich_project_achievement_req, deps_ach))
    view_ach = asyncio.run(deps_ach.repo.get_session_view(sid_ach))
    assert view_ach is not None and view_ach.context is not None
    assert view_ach.prep_status == "complete"
    assert view_ach.personalization_status == "complete"

    # 6) Placeholder ("mock") QuestionPlan and generic boilerplate -> "none".
    deps_placeholder = with_test_prep_deps(
        build_deps(),
        llm=TestDoublePrepLLM(override_responses={"QuestionPlan": build_mock(QuestionPlan)}),
    )
    sid_placeholder = asyncio.run(run_prep(rich_project_achievement_req, deps_placeholder))
    view_placeholder = asyncio.run(deps_placeholder.repo.get_session_view(sid_placeholder))
    assert view_placeholder is not None and view_placeholder.context is not None
    assert view_placeholder.prep_status == "partial"
    assert view_placeholder.personalization_status == "none"

    deps_generic = with_test_prep_deps(build_deps(), llm=TestDoublePrepLLM(generic_plan=True))
    sid_generic = asyncio.run(run_prep(rich_project_achievement_req, deps_generic))
    view_generic = asyncio.run(deps_generic.repo.get_session_view(sid_generic))
    assert view_generic is not None and view_generic.context is not None
    assert view_generic.prep_status == "partial"
    assert view_generic.personalization_status == "none"


def _rich_candidate_req() -> PrepRequest:
    from deepinterview_agent.shared_models import CandidateProfileInput, Project

    return PrepRequest(
        cv_url="",
        jd_text="Software Engineer role designing reliable distributed Python and PostgreSQL backends.",
        company="",
        language_mode=LanguageMode(primary="en", mixed=False),
        execution_mode="real",
        candidate_profile=CandidateProfileInput(
            name="Priya Nair",
            headline="Backend Systems Engineer",
            summary="Built idempotent payment reconciliation pipelines and cut retry latency.",
            skills=["Python", "PostgreSQL"],
            projects=[
                Project(
                    name="Billing Service",
                    description="Built idempotent FastAPI payment endpoints backed by PostgreSQL.",
                    tech=["Python", "PostgreSQL"],
                )
            ],
            achievements=["Reduced payment retry latency by 40%"],
        ),
    )


def _plan_from_questions(*texts: str, competencies: list[str] | None = None):
    from deepinterview_agent.shared_models import PlannedQuestion, QuestionPlan, RubricItem

    questions = []
    for idx, q_text in enumerate(texts, start=1):
        comp = competencies[idx - 1] if competencies and idx - 1 < len(competencies) else "technical_depth"
        questions.append(
            PlannedQuestion(
                id=f"q{idx}",
                section="technical",
                text={"en": q_text},
                difficulty=3,
                rubric=[RubricItem(criterion="Depth", weight=1.0, description="Concrete details.")],
                followups=["What trade-offs did you make?"],
                target_competency=comp,
            )
        )
    return QuestionPlan(
        sections_order=["intro", "technical", "wrap"],
        questions=questions,
        time_budget_min=15,
        language_mode=LanguageMode(primary="en", mixed=False),
    )


def _run_plan_and_get_view(plan):
    deps = with_test_prep_deps(
        build_deps(),
        llm=TestDoublePrepLLM(override_responses={"QuestionPlan": plan}),
    )
    sid = asyncio.run(run_prep(_rich_candidate_req(), deps))
    view = asyncio.run(deps.repo.get_session_view(sid))
    assert view is not None and view.context is not None
    return view


def test_plan_grounding_empty_plan_is_partial_and_not_personalized() -> None:
    view = _run_plan_and_get_view(_plan_from_questions())
    assert view.prep_status == "partial"
    assert view.personalization_status == "none"


def test_plan_grounding_all_placeholder_plan_is_partial_and_not_personalized() -> None:
    view = _run_plan_and_get_view(
        _plan_from_questions("mock", "tbd", "placeholder", competencies=["mock", "technical_depth", "mock"])
    )
    assert view.prep_status == "partial"
    assert view.personalization_status == "none"


def test_plan_grounding_mixed_grounded_and_placeholder_is_partial() -> None:
    view = _run_plan_and_get_view(
        _plan_from_questions(
            "In your Billing Service project, how did you use Python to keep payment retries idempotent?",
            "mock",
            competencies=["distributed_python", "mock"],
        )
    )
    assert view.prep_status == "partial"
    assert view.personalization_status == "partial"


def test_plan_grounding_one_grounded_among_five_generic_is_partial() -> None:
    view = _run_plan_and_get_view(
        _plan_from_questions(
            "In your Billing Service project, how did you use Python to keep payment retries idempotent?",
            "What is Python?",
            "Tell me about yourself.",
            "Explain how HTTP status codes work.",
            "What is your greatest weakness?",
            "Why should we hire you?",
        )
    )
    assert view.prep_status == "partial"
    assert view.personalization_status == "partial"


def test_plan_grounding_half_grounded_and_half_generic_is_partial() -> None:
    view = _run_plan_and_get_view(
        _plan_from_questions(
            "In your Billing Service project, how did you handle PostgreSQL transactions?",
            "You reduced payment retry latency by 40% — what root causes did you fix?",
            "What is Python?",
            "Tell me about yourself.",
        )
    )
    assert view.prep_status == "partial"
    assert view.personalization_status == "partial"


def test_plan_grounding_all_three_meaningful_grounded_is_complete() -> None:
    view = _run_plan_and_get_view(
        _plan_from_questions(
            "In your Billing Service project, how did you use Python to keep payment retries idempotent?",
            "You reduced payment retry latency by 40% — walk me through the changes you implemented.",
            "How did your payment reconciliation pipelines handle failed retries in PostgreSQL?",
        )
    )
    assert view.prep_status == "complete"
    assert view.personalization_status == "complete"


def test_plan_grounding_applied_skill_only_questions_are_partial() -> None:
    view = _run_plan_and_get_view(
        _plan_from_questions(
            "Walk me through a hard Python bug you debugged in production.",
            "Describe a PostgreSQL query performance issue you optimized.",
        )
    )
    assert view.prep_status == "partial"
    assert view.personalization_status == "partial"


def test_plan_grounding_mixed_evidence_and_applied_skill_never_complete() -> None:
    view = _run_plan_and_get_view(
        _plan_from_questions(
            "In your Billing Service project, how did you use Python to keep payment retries idempotent?",
            "Describe a PostgreSQL query performance issue you optimized.",
        )
    )
    assert view.prep_status == "partial"
    assert view.personalization_status == "partial"
