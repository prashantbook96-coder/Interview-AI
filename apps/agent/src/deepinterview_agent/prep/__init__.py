"""WP-6 prep pipeline: the LangGraph that turns a ``PrepRequest`` into a
persisted, ready-to-interview ``InterviewContext``.

Public entry point is :func:`run_prep`, whose signature is the stable contract
the API layer and tests depend on::

    async def run_prep(req: PrepRequest, deps: Deps) -> str

It creates a session, runs the prep graph (CV/JD/company research fan-out → gap
analysis → question planning), assembles and persists the ``InterviewContext``,
marks the session ``ready``, and returns the ``session_id``. Any failure marks
the session ``error`` and re-raises.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ..core.adapters.llm import describe_llm_adapter
from ..core.logging import get_logger
from ..core.tracing import add_event, start_trace
from ..core.validation import assess_prep_inputs
from ..shared_models import (
    CandidateProfile,
    GapAnalysis,
    InterviewContext,
    PersonalizationStatus,
    PrepIssue,
    PrepStatus,
    QuestionPlan,
)
from .graph import build_prep_graph
from .nodes import fetch_cv

if TYPE_CHECKING:
    from ..core.deps import Deps
    from ..shared_models import PrepRequest

__all__ = ["build_prep_graph", "run_prep", "run_prep_for_session"]

log = get_logger(__name__)


async def _ingest_prep_materials(
    session_id: str,
    req: PrepRequest,
    cv_text: str,
    ctx: InterviewContext,
    deps: Deps,
) -> None:
    """Ingest the prep documents (CV, JD, company intel) into the session's
    knowledge store, keyed by ``session_id``.

    Best-effort and self-contained: any knowledge failure is logged and
    swallowed so it can never turn a successful prep into an ``error``. With no
    knowledge sidecar configured the adapter is the offline mock (a no-op that
    returns a deterministic track id), so this stays free in the default flow.
    """
    files: list[str] = []
    if cv_text and cv_text.strip():
        files.append(f"CANDIDATE CV\n\n{cv_text.strip()}")
    if req.jd_text and req.jd_text.strip():
        files.append(f"JOB DESCRIPTION — {req.company}\n\n{req.jd_text.strip()}")

    company = ctx.company
    intel_parts: list[str] = []
    if company.summary:
        intel_parts.append(company.summary)
    if company.interview_process:
        intel_parts.append(
            "Interview process:\n- " + "\n- ".join(company.interview_process)
        )
    if company.recent_news:
        intel_parts.append("Recent news:\n- " + "\n- ".join(company.recent_news))
    if intel_parts:
        files.append(f"COMPANY INTEL — {company.name}\n\n" + "\n\n".join(intel_parts))

    if not files:
        return
    try:
        track_id = await deps.knowledge.ingest(session_id, files)
        log.info(
            "prep: ingested %d doc(s) into the knowledge store for session %s (track %s)",
            len(files),
            session_id,
            track_id,
        )
    except Exception as exc:  # noqa: BLE001 - knowledge ingest is strictly best-effort
        log.warning("prep: knowledge ingest failed for session %s (%s)", session_id, exc)


async def run_prep(req: PrepRequest, deps: Deps) -> str:
    """Run the prep pipeline inline and return the new ``session_id``.

    Stable contract for tests / skilllib: creates a session then runs the
    pipeline synchronously on it. The session ends ``ready`` (or ``rejected`` for
    wholly meaningless input, or ``error`` if no plan could be produced).
    """
    session_id = await deps.repo.create_session(req)
    await run_prep_for_session(session_id, req, deps)
    return session_id


_REQUIRED_PREP_STAGES = frozenset(
    {"cv_analysis", "jd_analysis", "gap_matching", "question_planner"}
)
_GENERIC_FILLER_TOKENS = frozenset(
    {
        "about",
        "backend",
        "based",
        "building",
        "built",
        "candidate",
        "coding",
        "design",
        "designed",
        "designing",
        "developer",
        "endpoints",
        "engineer",
        "engineering",
        "experience",
        "experienced",
        "extracted",
        "focused",
        "frontend",
        "full",
        "fullstack",
        "general",
        "intern",
        "intro",
        "junior",
        "principal",
        "profile",
        "project",
        "projects",
        "reliable",
        "role",
        "senior",
        "service",
        "services",
        "skills",
        "software",
        "stack",
        "seniority",
        "summary",
        "system",
        "systems",
        "technical",
        "tooling",
        "unknown",
        "using",
        "worked",
        "working",
        "wrap",
        "years",
    }
)
_GENERIC_BOILERPLATE_PHRASES = (
    "tell me about yourself",
    "walk me through your background",
    "what is your greatest strength",
    "what is your greatest weakness",
    "where do you see yourself in five years",
    "where do you see yourself in 5 years",
    "why should we hire you",
    "why do you want this job",
    "describe a challenge you faced",
    "tell me about a time you failed",
)
_TEXTBOOK_QUESTION_RE = re.compile(
    r"(?:^\s*(?:what\s+is|what\s+are|what's|define|explain|compare|contrast|list\s+the|name\s+the|how\s+does|why\s+(?:use|is|are|do|does))\b"
    r"|\b(?:differences\s+between|advantages\s+of|disadvantages\s+of|pros\s+and\s+cons\s+of|best\s+practices\s+(?:in|for)|key\s+features\s+of)\b)",
    re.IGNORECASE,
)
_SECOND_PERSON_RE = re.compile(r"\b(?:you|your|you've|you're|you'd)\b", re.IGNORECASE)
_EXPERIENCE_VERB_RE = re.compile(
    r"\b(?:built|designed|implemented|shipped|led|owned|scaled|optimized|debugged|reduced|migrated|architected|work|worked|handled|solved|encountered|production|outage|incident|trade-?off|decision|project|experience)\b",
    re.IGNORECASE,
)
_METRIC_RE = re.compile(r"\b\d+(?:\.\d+)?%|\b\d+[kKmMbBxX]\b")


def _has_usable_candidate_info(candidate: CandidateProfile) -> bool:
    """True when CandidateProfile contains concrete, non-mock candidate facts."""
    skills = [s.strip() for s in candidate.skills if s and s.strip().lower() != "mock"]
    skill_items = [
        s.name.strip()
        for s in candidate.skill_items
        if s.name and s.name.strip().lower() != "mock"
    ]
    projects = [
        p
        for p in candidate.projects
        if (p.name or "").strip().lower() not in ("", "mock")
    ]
    education = [
        e
        for e in candidate.education
        if (e.institution or "").strip().lower() not in ("", "mock")
        or (e.degree or "").strip().lower() not in ("", "mock")
    ]
    achievements = [
        a.strip() for a in candidate.achievements if a and a.strip().lower() != "mock"
    ]
    headline = (candidate.headline or "").strip()
    summary = (candidate.summary_120w or "").strip()
    return bool(
        skills
        or skill_items
        or projects
        or education
        or achievements
        or (len(headline) >= 8 and headline.lower() != "mock")
        or (len(summary) >= 20 and summary.lower() != "mock")
    )


def _candidate_grounding_anchors(
    candidate: CandidateProfile, gap: GapAnalysis
) -> tuple[set[str], set[str]]:
    """Return ``(evidence_terms, tech_terms)`` keeping skills distinct from concrete evidence."""
    tech_terms: set[str] = set()
    evidence_terms: set[str] = set()

    def _add_tech(raw: str | None) -> None:
        cleaned = (raw or "").strip().lower()
        if cleaned and cleaned != "mock" and cleaned not in _GENERIC_FILLER_TOKENS:
            tech_terms.add(cleaned)

    def _add_evidence_phrase(raw: str | None) -> None:
        cleaned = (raw or "").strip().lower()
        if cleaned and cleaned != "mock" and cleaned not in _GENERIC_FILLER_TOKENS:
            evidence_terms.add(cleaned)

    def _add_evidence_words(raw: str | None, *, min_len: int = 5) -> None:
        text = (raw or "").lower()
        for metric in _METRIC_RE.findall(text):
            evidence_terms.add(metric)
        for tok in re.findall(r"[a-z0-9_+#.-]+", text):
            if len(tok) >= min_len and tok != "mock" and tok not in _GENERIC_FILLER_TOKENS:
                evidence_terms.add(tok)

    for s in candidate.skills:
        _add_tech(s)
    for item in candidate.skill_items:
        _add_tech(item.name)
    for matched in gap.matched_skills:
        _add_tech(matched)
    for proj in candidate.projects:
        _add_evidence_phrase(proj.name)
        for tech in proj.tech:
            _add_tech(tech)
        _add_evidence_words(proj.description, min_len=5)
        _add_evidence_words(proj.evidence, min_len=5)
    for edu in candidate.education:
        _add_evidence_phrase(edu.institution)
        _add_evidence_phrase(edu.field)
        _add_evidence_words(edu.evidence, min_len=5)
    for ach in candidate.achievements:
        _add_evidence_phrase(ach)
        _add_evidence_words(ach, min_len=5)
    _add_evidence_words(candidate.headline, min_len=5)
    _add_evidence_words(candidate.summary_120w, min_len=5)
    for ref in candidate.evidence_refs.values():
        _add_evidence_words(ref, min_len=5)

    # Pure technology/skill keywords must never masquerade as lived candidate evidence.
    evidence_terms -= tech_terms
    evidence_terms -= _GENERIC_FILLER_TOKENS
    return evidence_terms, tech_terms


def _has_term_match(haystack: str, terms: set[str]) -> bool:
    return any(
        re.search(rf"(?<!\w){re.escape(term)}(?!\w)", haystack) is not None
        for term in terms
    )


def _is_placeholder_question(q_text: str, target_competency: str) -> bool:
    norm = q_text.strip().lower()
    comp = target_competency.strip().lower()
    return norm in ("", "mock", "placeholder", "n/a", "tbd") or comp == "mock"


def _has_personal_experience_framing(en_text: str) -> bool:
    return bool(_SECOND_PERSON_RE.search(en_text) and _EXPERIENCE_VERB_RE.search(en_text))


@dataclass(frozen=True)
class PlanGroundingSummary:
    """Plan-wide grounding breakdown across every PlannedQuestion."""

    usable_candidate: bool
    total_questions: int
    placeholder_count: int
    evidence_grounded_count: int
    applied_skill_count: int
    ungrounded_count: int

    @property
    def is_fully_evidence_grounded(self) -> bool:
        return (
            self.usable_candidate
            and self.total_questions > 0
            and self.placeholder_count == 0
            and self.evidence_grounded_count == self.total_questions
            and self.applied_skill_count == 0
            and self.ungrounded_count == 0
        )

    @property
    def has_any_personalization(self) -> bool:
        return self.usable_candidate and (
            self.evidence_grounded_count > 0 or self.applied_skill_count > 0
        )


def _assess_plan_grounding(
    plan: QuestionPlan,
    candidate: CandidateProfile,
    gap: GapAnalysis,
) -> PlanGroundingSummary:
    """Assess every PlannedQuestion in ``plan.questions`` without early exit.

    Every item in ``plan.questions`` is counted once into placeholder, concrete
    evidence-grounded, applied-skill-only, or ungrounded buckets. Follow-ups are
    evaluated as part of their parent question's grounding context.
    """
    usable_candidate = _has_usable_candidate_info(candidate)
    total_questions = len(plan.questions)
    if total_questions == 0 or not usable_candidate:
        return PlanGroundingSummary(
            usable_candidate=usable_candidate,
            total_questions=total_questions,
            placeholder_count=0,
            evidence_grounded_count=0,
            applied_skill_count=0,
            ungrounded_count=total_questions,
        )

    evidence_terms, tech_terms = _candidate_grounding_anchors(candidate, gap)
    placeholder_count = 0
    evidence_grounded_count = 0
    applied_skill_count = 0
    ungrounded_count = 0

    for q in plan.questions:
        en_text = q.text.get("en", "")
        if _is_placeholder_question(en_text, q.target_competency):
            placeholder_count += 1
            continue

        lower_q = en_text.lower()
        q_and_followups = " ".join([en_text, *q.followups]).lower()
        is_boilerplate = any(phrase in lower_q for phrase in _GENERIC_BOILERPLATE_PHRASES)

        if (
            evidence_terms
            and _has_term_match(q_and_followups, evidence_terms)
            and (not is_boilerplate or _has_term_match(lower_q, evidence_terms))
        ):
            evidence_grounded_count += 1
            continue

        if (
            not is_boilerplate
            and not _TEXTBOOK_QUESTION_RE.search(en_text)
            and _has_personal_experience_framing(en_text)
            and tech_terms
            and _has_term_match(lower_q, tech_terms)
        ):
            applied_skill_count += 1
            continue

        ungrounded_count += 1

    return PlanGroundingSummary(
        usable_candidate=usable_candidate,
        total_questions=total_questions,
        placeholder_count=placeholder_count,
        evidence_grounded_count=evidence_grounded_count,
        applied_skill_count=applied_skill_count,
        ungrounded_count=ungrounded_count,
    )


def _derive_prep_lifecycle(
    *,
    req: PrepRequest,
    llm_is_mock: bool,
    llm_is_real_or_test_double: bool,
    minimal_profile: bool,
    grounding: PlanGroundingSummary,
    node_failures: set[str],
    company_status: str,
) -> tuple[PrepStatus, PersonalizationStatus]:
    if req.execution_mode == "demo":
        pers: PersonalizationStatus = (
            "none"
            if (llm_is_mock or not grounding.has_any_personalization)
            else (
                "partial"
                if (minimal_profile or not grounding.is_fully_evidence_grounded)
                else "complete"
            )
        )
        return "demo", pers

    if llm_is_mock or not llm_is_real_or_test_double:
        return "failed", "none"

    critical_failures = node_failures & _REQUIRED_PREP_STAGES
    if critical_failures:
        return "failed", "none"

    if not grounding.has_any_personalization:
        return "partial", "none"

    if not grounding.is_fully_evidence_grounded:
        # Mixed, placeholder-containing, or skill-only plans cannot claim complete personalization.
        return "partial", "partial"

    pers_status: PersonalizationStatus = "partial" if minimal_profile else "complete"
    company_degraded = company_status in ("failed", "unavailable")
    if company_degraded:
        return "partial", pers_status
    return "complete", pers_status


async def run_prep_for_session(
    session_id: str, req: PrepRequest, deps: Deps
) -> None:
    """Run the prep pipeline against an EXISTING session row.

    Validates inputs first (after fetching the CV so the resolved document text
    is judged), enforces fail-closed Real Mode adapter & stage gates, then runs
    the graph, persists ``InterviewContext``, and marks the session ``ready``.
    """
    with start_trace(
        "prep",
        session_id=session_id,
        metadata={
            "company": req.company,
            "primary": req.language_mode.primary,
            "execution_mode": req.execution_mode,
        },
    ):
        try:
            fetched = await fetch_cv({"req": req, "session_id": session_id}, deps)
            cv_text = fetched.get("cv_text", req.cv_url)

            ass = assess_prep_inputs(req, cv_text=cv_text)
            if ass.warnings:
                await deps.repo.add_warnings(session_id, ass.warnings)

            if not ass.ok:
                await deps.repo.update_status(session_id, "rejected")
                add_event("prep.rejected", {"warnings": len(ass.warnings)})
                return

            llm_info = describe_llm_adapter(deps.llm)
            if req.execution_mode == "real" and not llm_info.is_real_or_test_double:
                if llm_info.adapter_kind == "mock_configured":
                    reason = (
                        "LLM_PROVIDER is set to 'mock'; Real Mode cannot prepare an interview without a configured live provider."
                    )
                elif llm_info.adapter_kind == "mock_direct":
                    reason = "Direct MockLLM adapter cannot be used in Real Mode."
                elif llm_info.adapter_kind in ("mock_missing_key", "mock_unknown_provider"):
                    reason = (
                        llm_info.fallback_reason
                        or "Configured LLM provider is unavailable for Real Mode."
                    )
                else:
                    reason = (
                        llm_info.fallback_reason
                        or f"Unverified LLM adapter ({llm_info.adapter_kind}) is not permitted in Real Mode."
                    )
                await deps.repo.add_warnings(session_id, [reason])
                await deps.repo.update_status(session_id, "error")
                add_event(
                    "prep.provider_unavailable",
                    {"provider": llm_info.provider, "adapter_kind": llm_info.adapter_kind},
                )
                return

            graph = build_prep_graph(deps)
            result = await graph.ainvoke(
                {
                    "req": req,
                    "session_id": session_id,
                    "execution_mode": req.execution_mode,
                    "company_ok": ass.company_ok,
                    "company_status": ass.company_status,
                    "cv_ok": ass.cv_ok,
                    "minimal_profile": ass.minimal_profile,
                    "cv_text": cv_text,
                    "node_failures": [],
                    "prep_issues": list(ass.issues),
                }
            )

            issues: list[PrepIssue] = list(result.get("prep_issues") or [])
            node_failures = set(result.get("node_failures") or [])
            required_failures = node_failures & _REQUIRED_PREP_STAGES

            # Deduplicate issues preserving order (kind, stage, message).
            deduped_issues: list[PrepIssue] = []
            seen_keys: set[tuple[str, str, str]] = set()
            for issue in issues:
                key = (issue.kind, issue.stage, issue.message)
                if key not in seen_keys:
                    seen_keys.add(key)
                    deduped_issues.append(issue)

            if req.execution_mode == "real" and required_failures:
                failure_warnings = [
                    issue.message
                    for issue in deduped_issues
                    if issue.stage in required_failures
                    or issue.kind in ("provider_quota", "provider_unavailable", "provider_mock_blocked", "extraction_partial")
                ]
                if not failure_warnings:
                    failure_warnings = [
                        f"Critical preparation stage(s) failed: {', '.join(sorted(required_failures))}."
                    ]
                await deps.repo.add_warnings(session_id, failure_warnings)
                await deps.repo.update_status(session_id, "error")
                add_event(
                    "prep.failed",
                    {
                        "required_failures": sorted(required_failures),
                        "issues": len(deduped_issues),
                    },
                )
                return

            grounding = _assess_plan_grounding(
                result["plan"], result["candidate"], result["gap"]
            )
            if req.execution_mode == "real" and not grounding.is_fully_evidence_grounded:
                grounding_msg = (
                    "Question plan contained ungrounded, placeholder, or skill-only questions without full candidate evidence; personalization downgraded to partial."
                    if grounding.has_any_personalization
                    else "Generated question plan used generic, empty, or placeholder questions; personalization marked none."
                )
                grounding_issue = PrepIssue(
                    kind="extraction_partial",
                    stage="question_planner",
                    message=grounding_msg,
                    retryable=True,
                )
                if (grounding_issue.kind, grounding_issue.stage, grounding_issue.message) not in seen_keys:
                    deduped_issues.append(grounding_issue)

            prep_status, personalization_status = _derive_prep_lifecycle(
                req=req,
                llm_is_mock=llm_info.is_mock,
                llm_is_real_or_test_double=llm_info.is_real_or_test_double,
                minimal_profile=ass.minimal_profile,
                grounding=grounding,
                node_failures=node_failures,
                company_status=result["company"].status,
            )

            ctx = InterviewContext(
                session_id=session_id,
                candidate=result["candidate"],
                job=result["job"],
                company=result["company"],
                gap=result["gap"],
                plan=result["plan"],
                cursor=0,
                answers=[],
                scorecard=None,
                execution_mode=req.execution_mode,
                prep_status=prep_status,
                personalization_status=personalization_status,
                prep_issues=deduped_issues,
                minimal_profile=ass.minimal_profile,
            )

            await deps.repo.save_context(session_id, ctx)
            await deps.repo.update_status(session_id, "ready")
            add_event(
                "prep.ready",
                {
                    "questions": len(ctx.plan.questions),
                    "prep_status": prep_status,
                    "personalization_status": personalization_status,
                },
            )

            await _ingest_prep_materials(session_id, req, cv_text, ctx, deps)
        except Exception:
            log.exception("run_prep_for_session(%s) failed", session_id)
            try:
                await deps.repo.update_status(session_id, "error")
            except Exception:  # noqa: BLE001 - best-effort status write
                log.warning("could not mark session %s as error", session_id)
