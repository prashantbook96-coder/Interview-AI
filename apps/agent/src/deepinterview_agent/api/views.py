"""API-only view models (not part of the wire contract in ``packages/shared``).

``SessionView`` is the read model behind ``GET /api/session/{id}``. It deliberately
lives here — NOT in ``shared_models`` — so the TS↔Pydantic parity check stays
untouched. It reports live prep progress (which agents have finished), any
input-quality warnings, and the assembled :class:`InterviewContext` once ready.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..shared_models import (
    CompanyResearchStatus,
    InterviewContext,
    PersistedExecutionMode,
    PersonalizationStatus,
    PrepIssue,
    PrepIssueKind,
    PrepStatus,
    ScoreCard,
)

__all__ = [
    "PROGRESS_STEPS",
    "CompanyResearchStatus",
    "InterviewStatus",
    "PersistedExecutionMode",
    "PersonalizationStatus",
    "PrepStatus",
    "ScoringStatus",
    "SessionStatus",
    "SessionView",
]

# "complete" is the terminal state for a fully scored interview; "degraded" is
# persisted when validated partial scores/answers survived a non-fatal failure;
# "scoring_failed" is persisted (without a blank card) when critical evaluation
# failed and can be retried; "no_answers" skips scoring honestly.
SessionStatus = Literal[
    "prep",
    "ready",
    "interview_complete",
    "scoring",
    "complete",
    "degraded",
    "scoring_failed",
    "no_answers",
    "error",
    "rejected",
]
InterviewStatus = Literal["not_started", "completed", "no_answers", "failed"]
ScoringStatus = Literal[
    "pending", "in_progress", "succeeded", "degraded", "failed", "skipped"
]

# The canonical ordered set of prep steps a session progresses through. Reported
# back as completed-step keys (a subset/permutation of these) in SessionView.
PROGRESS_STEPS: tuple[str, ...] = (
    "cv_analysis",
    "jd_analysis",
    "company_research",
    "gap_matching",
    "question_planner",
)


def _issues_from_error_warnings(warnings: list[str]) -> list[PrepIssue]:
    """Reconstruct structured PrepIssues when failed prep exits before saving context."""
    issues: list[PrepIssue] = []
    for raw in warnings:
        msg = (raw or "").strip()
        if not msg:
            continue
        lower = msg.lower()
        stage = "prep"
        if "cv analysis" in lower or "analyze the cv" in lower:
            stage = "cv_analysis"
        elif "job description analysis" in lower or "analyze the job description" in lower:
            stage = "jd_analysis"
        elif "gap matching" in lower or "compute the gap analysis" in lower:
            stage = "gap_matching"
        elif "question planner" in lower or "tailor the question plan" in lower:
            stage = "question_planner"

        if "llm_provider is set to 'mock'" in lower or "direct mockllm" in lower:
            kind: PrepIssueKind = "provider_mock_blocked"
            retryable = False
        elif "quotaexhaustederror" in lower or "quota" in lower:
            kind = "provider_quota"
            retryable = False
        elif "truncatedllmresponseerror" in lower or "generic or ungrounded" in lower:
            kind = "extraction_partial"
            retryable = True
        elif (
            "is missing for " in lower
            or "unknown llm_provider" in lower
            or "not permitted in real mode" in lower
        ):
            kind = "provider_unavailable"
            retryable = False
        else:
            kind = "provider_unavailable"
            retryable = stage != "prep"

        issues.append(PrepIssue(kind=kind, stage=stage, message=msg, retryable=retryable))
    return issues


class SessionView(BaseModel):
    """Read model for a single session's status, progress and context."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    status: SessionStatus
    progress: list[str] = Field(default_factory=list)
    prep_warnings: list[str] = Field(default_factory=list)
    context: InterviewContext | None = None
    # The assembled scorecard once post-interview scoring has run (status
    # "complete" or "degraded"). Surfaced here so the web report reads it
    # through the agent API without extra DB columns.
    scorecard: ScoreCard | None = None
    # Separated lifecycle projections derived deterministically from status,
    # context answers, and persisted scorecard (backward-compatible with legacy rows).
    interview_status: InterviewStatus = "not_started"
    scoring_status: ScoringStatus = "skipped"
    report_available: bool = False
    # Separated prep / execution-mode / personalization lifecycle fields.
    # Default to legacy_unknown so pre-5.3.1 records never masquerade as complete.
    execution_mode: PersistedExecutionMode = "legacy_unknown"
    prep_status: PrepStatus = "legacy_unknown"
    personalization_status: PersonalizationStatus = "legacy_unknown"
    company_status: CompanyResearchStatus = "legacy_unknown"
    prep_issues: list[PrepIssue] = Field(default_factory=list)

    def _derive_prep_lifecycle(self) -> None:
        ctx = self.context
        if ctx is not None:
            if self.execution_mode == "legacy_unknown":
                self.execution_mode = ctx.execution_mode
            if self.company_status == "legacy_unknown":
                self.company_status = ctx.company.status
            if not self.prep_issues and ctx.prep_issues:
                self.prep_issues = list(ctx.prep_issues)
            if self.status == "prep":
                self.prep_status = "pending"
                self.personalization_status = "none"
            elif self.status == "rejected":
                self.prep_status = "rejected"
                self.personalization_status = "none"
            else:
                if self.prep_status == "legacy_unknown":
                    self.prep_status = ctx.prep_status
                if self.personalization_status == "legacy_unknown":
                    self.personalization_status = ctx.personalization_status
            return

        if self.status == "prep":
            if self.prep_status == "legacy_unknown":
                self.prep_status = "pending"
            if self.personalization_status == "legacy_unknown":
                self.personalization_status = "none"
            if self.company_status == "legacy_unknown":
                self.company_status = "pending"
        elif self.status == "rejected":
            self.prep_status = "rejected"
            self.personalization_status = "none"
            if self.company_status == "legacy_unknown":
                self.company_status = "skipped"
        elif self.status == "error":
            if self.prep_status == "legacy_unknown":
                self.prep_status = "failed"
            if self.personalization_status == "legacy_unknown":
                self.personalization_status = "none"
            if not self.prep_issues and self.prep_warnings:
                self.prep_issues = _issues_from_error_warnings(self.prep_warnings)

    @model_validator(mode="after")
    def _derive_lifecycle(self) -> SessionView:
        self._derive_prep_lifecycle()
        answers = len(
            [
                a
                for a in (self.context.answers if self.context else [])
                if (a.transcript or "").strip()
            ]
        )
        sc = self.scorecard
        has_scores = bool(sc and sc.competency_scores)
        narrative_missing = bool(
            sc
            and not sc.strengths
            and not sc.weaknesses
            and not sc.model_answers
        )
        is_degraded_card = bool(sc and (sc.degraded or narrative_missing))

        if self.status == "no_answers" or (
            self.status == "complete" and answers == 0 and sc is not None and not has_scores
        ):
            self.interview_status = "no_answers"
            self.scoring_status = "skipped"
            self.report_available = False
            return self

        if self.status == "rejected" or (self.status == "error" and answers == 0):
            self.interview_status = "failed"
            self.scoring_status = "skipped"
            self.report_available = False
            return self

        if self.status == "prep" or (self.status == "ready" and answers == 0):
            self.interview_status = "not_started"
            self.scoring_status = "skipped"
            self.report_available = False
            return self

        self.interview_status = "completed"

        if self.status == "scoring":
            self.scoring_status = "in_progress"
            self.report_available = False
        elif self.status in {"scoring_failed", "error"}:
            self.scoring_status = "failed"
            self.report_available = False
        elif self.status == "degraded" and sc is not None and has_scores:
            self.scoring_status = "degraded"
            self.report_available = True
        elif self.status == "complete" and sc is not None and has_scores:
            self.scoring_status = "degraded" if is_degraded_card else "succeeded"
            self.report_available = True
        elif self.status == "complete":
            # Legacy partial/missing-card complete row: never misreport ready.
            self.scoring_status = "failed"
            self.report_available = False
        elif sc is not None and has_scores:
            self.scoring_status = "degraded" if is_degraded_card else "succeeded"
            self.report_available = True
        else:
            self.scoring_status = "pending"
            self.report_available = False
        return self
