"""Explicit injected test doubles for offline Real Mode prep tests.

These test doubles opt into the explicit ``mark_test_double`` protocol rather
than delegating to ``MockLLM`` or setting ``execution_mode="demo"``, so production
Real Mode fail-closed gates remain strict while hermetic offline suites stay green.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from deepinterview_agent.core.adapters.base import SearchResult
from deepinterview_agent.core.adapters.llm import _register_test_double_for_tests
from deepinterview_agent.core.adapters.mock import build_mock
from deepinterview_agent.core.deps import Deps, build_deps
from deepinterview_agent.core.tracing import TracedLLM
from deepinterview_agent.shared_models import (
    CandidateProfile,
    CompanyIntel,
    Education,
    GapAnalysis,
    JobSpec,
    LanguageMode,
    PlannedQuestion,
    Project,
    QuestionPlan,
    RubricItem,
)


class TestDoublePrepLLM:
    """Controlled deterministic test double for offline prep & pipeline tests."""

    __test__ = False
    _provider = "test_double"
    _model = "test-double-prep-v1"

    def __init__(
        self,
        *,
        fail_stages: dict[str, Exception] | None = None,
        override_responses: dict[str, Any] | None = None,
        generic_plan: bool = False,
    ) -> None:
        self.fail_stages = fail_stages or {}
        self.override_responses = override_responses or {}
        self.generic_plan = generic_plan
        _register_test_double_for_tests(self)

    async def complete_text(self, *, system: str, user: str) -> str:
        return "synthetic test double response"

    async def complete_json(self, *, system: str, user: str, schema: type) -> Any:
        name = schema.__name__
        if name in self.fail_stages:
            raise self.fail_stages[name]
        if name in self.override_responses:
            return self.override_responses[name]

        if schema is CandidateProfile:
            return CandidateProfile(
                name="AI Extracted Candidate",
                headline="Senior Python & Distributed Systems Engineer",
                summary_120w="Experienced Python and FastAPI backend engineer working on reliable payment services.",
                years_experience=4,
                seniority="mid",
                skills=["Python", "FastAPI", "PostgreSQL"],
                projects=[
                    Project(
                        name="Billing Service",
                        description="Built idempotent FastAPI payment endpoints backed by PostgreSQL.",
                        tech=["Python", "FastAPI", "PostgreSQL"],
                    )
                ],
                achievements=["Reduced payment retry latency by 40%"],
                education=[Education(institution="State University", degree="BSc", field="Computer Science")],
                spoken_languages=["en"],
            )
        if schema is JobSpec:
            return JobSpec(
                title="Senior Backend Engineer",
                company_name="",
                seniority="senior",
                must_have=["Python", "Distributed Systems"],
                nice_to_have=["PostgreSQL"],
                responsibilities=["Design resilient backend payment APIs"],
                tech_stack=["Python", "PostgreSQL"],
                raw_text="ignored",
            )
        if schema is CompanyIntel:
            return CompanyIntel(
                name="ExampleCorp",
                summary="ExampleCorp builds financial infrastructure services.",
                tech_stack=["Python", "PostgreSQL"],
                values=["Reliability", "Ownership"],
                interview_process=["Technical Screen", "System Design"],
                recent_news=[],
                citations=[],
            )
        if schema is GapAnalysis:
            return GapAnalysis(
                strengths=["Python backend delivery", "PostgreSQL payment ledger experience"],
                gaps=["Large-scale multi-region failover depth"],
                probe_targets=["Python idempotency design", "PostgreSQL transaction isolation"],
                matched_skills=["Python", "PostgreSQL"],
                missing_skills=["Kafka"],
                summary="Strong Python and PostgreSQL foundation matching core payment service needs.",
            )
        if schema is QuestionPlan:
            if self.generic_plan:
                return QuestionPlan(
                    sections_order=["intro", "wrap"],
                    questions=[
                        PlannedQuestion(
                            id="q1",
                            section="intro",
                            text={"en": "Tell me about yourself and why you want this job."},
                            difficulty=2,
                            rubric=[
                                RubricItem(
                                    criterion="Communication",
                                    weight=1.0,
                                    description="Clear overview",
                                )
                            ],
                            followups=["What is your greatest strength?"],
                            target_competency="general_communication",
                        )
                    ],
                    time_budget_min=15,
                    language_mode=LanguageMode(primary="en", mixed=False),
                )
            return QuestionPlan(
                sections_order=["intro", "technical", "wrap"],
                questions=[
                    PlannedQuestion(
                        id="q1",
                        section="intro",
                        text={
                            "en": "Walk me through your Python and PostgreSQL work on your Billing Service or backend systems."
                        },
                        difficulty=3,
                        rubric=[
                            RubricItem(
                                criterion="Python & PostgreSQL Depth",
                                weight=1.0,
                                description="Concrete architecture, idempotency, and database trade-offs.",
                            )
                        ],
                        followups=["How did you handle PostgreSQL contention under retries?"],
                        target_competency="distributed_python",
                    )
                ],
                time_budget_min=15,
                language_mode=LanguageMode(primary="en", mixed=False),
            )
        return build_mock(schema)


class TestDoubleSearch:
    """Controlled deterministic search test double for offline prep tests."""

    __test__ = False
    _provider = "test_double_search"

    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        _register_test_double_for_tests(self)

    async def search(
        self, query: str, *, lang: str = "en", max_results: int = 6
    ) -> list[SearchResult]:
        if self.fail:
            raise RuntimeError("search unavailable")
        n = max(1, min(max_results, 2))
        return [
            SearchResult(
                title=f"Engineering insight {i + 1} for {query}",
                url=f"https://example.org/eng/{i + 1}",
                snippet=f"Uses Python and PostgreSQL ({lang}).",
            )
            for i in range(n)
        ]


def with_test_prep_deps(base: Deps | None = None, *, llm: Any = None, search: Any = None) -> Deps:
    """Return a copy of ``Deps`` whose prep LLM/Search use explicit injected test doubles."""
    resolved = base if base is not None else build_deps()
    test_llm = llm if llm is not None else TestDoublePrepLLM()
    test_search = search if search is not None else TestDoubleSearch()
    return replace(
        resolved,
        llm=TracedLLM(test_llm, provider=getattr(test_llm, "_provider", "test_double")),
        search=test_search,
    )
