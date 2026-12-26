"""Async node functions for the WP-6 prep graph.

Every node takes ``(state, deps)`` and returns a partial ``PrepState`` dict with
only the key(s) it computes; LangGraph merges those into the running state. Deps
are injected into the graph via :func:`functools.partial` (see ``graph.py``), so
each compiled node presents the ``(state)`` signature LangGraph expects.

``fetch_cv`` is deliberately best-effort and offline-tolerant: it delegates to
:func:`deepinterview_agent.prep.cv_extract.extract_cv_text`, which parses an
uploaded PDF/DOCX (``data:`` URL or fetched ``http(s)`` URL) into real text and,
on any failure, falls back to the URL string itself as the document text. This
keeps the whole pipeline — and the existing ``POST /api/prep`` test that points
at an unreachable example.com — green without network access.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..core.adapters.llm import QuotaExhaustedError, TruncatedLLMResponseError, describe_llm_adapter
from ..core.adapters.mock import build_mock
from ..core.adapters.search import describe_search_adapter
from ..core.logging import get_logger
from ..core.tracing import traced
from ..shared_models import (
    CandidateProfile,
    CandidateSkill,
    Citation,
    CompanyIntel,
    CompanyResearchStatus,
    GapAnalysis,
    JobSpec,
    PrepIssue,
    PrepIssueKind,
    PrepRequest,
    ProvenanceSource,
    QuestionPlan,
)
from .cv_extract import extract_cv_text
from .prompts import (
    company_research_prompts,
    cv_analysis_prompts,
    gap_matching_prompts,
    jd_analysis_prompts,
    language_name,
    question_planner_prompts,
)
from .state import PrepState

if TYPE_CHECKING:
    from ..core.deps import Deps

log = get_logger(__name__)


async def _mark(state: PrepState, deps: Deps, step: str) -> None:
    """Record that ``step`` finished, if running against a known session.

    Best-effort: a missing/closed session must never crash prep — the progress
    signal is for the UI only.
    """
    session_id = state.get("session_id")
    if not session_id:
        return
    try:
        await deps.repo.mark_progress(session_id, step)
    except Exception as exc:  # noqa: BLE001 - progress is advisory only
        log.warning("mark_progress(%s) failed (%s)", step, exc)


async def _warn(state: PrepState, deps: Deps, warnings: list[str]) -> None:
    """Attach input-quality/fallback warnings to the session (best-effort)."""
    session_id = state.get("session_id")
    if not session_id or not warnings:
        return
    try:
        await deps.repo.add_warnings(session_id, warnings)
    except Exception as exc:  # noqa: BLE001 - warnings are advisory only
        log.warning("add_warnings failed (%s)", exc)


@traced("prep.fetch_cv")
async def fetch_cv(state: PrepState, deps: Deps) -> PrepState:
    """Best-effort parse of the CV document into text; fall back to the URL string.

    Delegates to :func:`extract_cv_text`, which converts an uploaded PDF/DOCX
    (``data:`` URL or fetched ``http(s)`` URL) into plain text via markitdown
    (Gemini fallback for scanned/image PDFs). Any returned warnings are attached
    to the session via ``_warn``.

    Idempotent: if ``cv_text`` was already resolved (the caller pre-fetched it so
    it could validate inputs), this is a no-op — we never parse the CV twice. We
    check key *presence*, not truthiness: an unreadable document resolves to ``""``
    and must NOT trigger a re-parse (which would re-warn and re-bill Gemini).
    """
    if "cv_text" in state:
        return {}
    req = state["req"]
    try:
        cv_text, warnings = await extract_cv_text(req.cv_url, deps)
    except Exception as exc:  # noqa: BLE001 - best-effort: any failure -> raw fallback
        log.warning("fetch_cv: extraction failed, using cv_url as text (%s)", exc)
        return {"cv_text": req.cv_url}
    if warnings:
        await _warn(state, deps, warnings)
    return {"cv_text": cv_text}


def _classify_llm_error(exc: Exception) -> tuple[PrepIssueKind, bool]:
    if isinstance(exc, QuotaExhaustedError):
        return "provider_quota", False
    if isinstance(exc, TruncatedLLMResponseError):
        return "extraction_partial", True
    return "provider_unavailable", True


def _merge_candidate_provenance(
    candidate: CandidateProfile,
    req: PrepRequest,
    *,
    ai_ok: bool,
    is_minimal: bool,
) -> CandidateProfile:
    """Stamp field/item provenance and enforce candidate_confirmed > candidate_provided > ai_extracted."""
    provenance: dict[str, ProvenanceSource] = dict(candidate.field_provenance)
    skill_items = list(candidate.skill_items)
    projects = list(candidate.projects)
    education = list(candidate.education)

    if ai_ok:
        for fname in (
            "name",
            "headline",
            "summary_120w",
            "years_experience",
            "seniority",
            "skills",
            "projects",
            "achievements",
            "education",
            "spoken_languages",
            "links",
        ):
            provenance.setdefault(fname, "ai_extracted")
        if not skill_items and candidate.skills:
            skill_items = [
                CandidateSkill(name=s, source="ai_extracted")
                for s in candidate.skills
            ]
        projects = [
            p if p.source is not None else p.model_copy(update={"source": "ai_extracted"})
            for p in projects
        ]
        education = [
            ed if ed.source is not None else ed.model_copy(update={"source": "ai_extracted"})
            for ed in education
        ]

    updates: dict = {
        "skill_items": skill_items,
        "projects": projects,
        "education": education,
        "field_provenance": provenance,
        "is_minimal_profile": is_minimal or candidate.is_minimal_profile,
    }

    profile_in = getattr(req, "candidate_profile", None)
    if profile_in is not None:
        confirmed = set(profile_in.confirmed_fields or [])

        def _src(field_key: str) -> ProvenanceSource:
            return "candidate_confirmed" if field_key in confirmed else "candidate_provided"

        if profile_in.name is not None:
            updates["name"] = profile_in.name
            provenance["name"] = _src("name")
        if profile_in.headline is not None:
            updates["headline"] = profile_in.headline
            provenance["headline"] = _src("headline")
        if profile_in.summary is not None:
            updates["summary_120w"] = profile_in.summary
            provenance["summary_120w"] = _src("summary_120w")
        if profile_in.years_experience is not None:
            updates["years_experience"] = profile_in.years_experience
            provenance["years_experience"] = _src("years_experience")
        if profile_in.seniority is not None:
            updates["seniority"] = profile_in.seniority
            provenance["seniority"] = _src("seniority")
        if profile_in.skills or "skills" in confirmed:
            updates["skills"] = list(profile_in.skills)
            src = _src("skills")
            provenance["skills"] = src
            updates["skill_items"] = [
                CandidateSkill(name=s, source=src) for s in profile_in.skills
            ]
        if profile_in.projects or "projects" in confirmed:
            src = _src("projects")
            provenance["projects"] = src
            updates["projects"] = [
                p.model_copy(update={"source": p.source or src})
                for p in profile_in.projects
            ]
        if profile_in.achievements or "achievements" in confirmed:
            updates["achievements"] = list(profile_in.achievements)
            provenance["achievements"] = _src("achievements")
        if profile_in.education or "education" in confirmed:
            src = _src("education")
            provenance["education"] = src
            updates["education"] = [
                ed.model_copy(update={"source": ed.source or src})
                for ed in profile_in.education
            ]
        if profile_in.spoken_languages or "spoken_languages" in confirmed:
            updates["spoken_languages"] = list(profile_in.spoken_languages)
            provenance["spoken_languages"] = _src("spoken_languages")
        if profile_in.links or "links" in confirmed:
            updates["links"] = list(profile_in.links)
            provenance["links"] = _src("links")

    return candidate.model_copy(update=updates)


@traced("prep.cv_analysis")
async def cv_analysis(state: PrepState, deps: Deps) -> PrepState:
    """Extract a ``CandidateProfile`` from the fetched CV text."""
    req = state["req"]
    is_minimal = bool(state.get("minimal_profile", False))
    llm_info = describe_llm_adapter(deps.llm)
    failures: list[str] = []
    issues: list[PrepIssue] = []

    if state.get("cv_ok") is False or not (state.get("cv_text") or "").strip():
        # No valid CV supplied: construct neutral baseline from candidate_profile
        # only, never asking the LLM to invent experience or seniority from empty text.
        baseline = CandidateProfile(
            name="",
            headline="",
            summary_120w="",
            years_experience=None,
            seniority="unknown",
            skills=[],
            projects=[],
            achievements=[],
            education=[],
            spoken_languages=[],
            is_minimal_profile=is_minimal,
        )
        candidate = _merge_candidate_provenance(
            baseline,
            req,
            ai_ok=False,
            is_minimal=is_minimal,
        )
        await _mark(state, deps, "cv_analysis")
        return {"candidate": candidate, "node_failures": failures, "prep_issues": issues}

    system, user = cv_analysis_prompts(state["cv_text"])
    try:
        candidate = await deps.llm.complete_json(
            system=system, user=user, schema=CandidateProfile
        )
        candidate = _merge_candidate_provenance(
            candidate,
            req,
            ai_ok=not llm_info.is_mock,
            is_minimal=is_minimal,
        )
    except Exception as exc:  # noqa: BLE001 - resilient: degrade, don't crash prep
        log.warning("cv_analysis failed, using minimal profile (%s)", exc)
        failures.append("cv_analysis")
        kind, retryable = _classify_llm_error(exc)
        issues.append(
            PrepIssue(
                kind=kind,
                stage="cv_analysis",
                message=f"CV analysis failed ({type(exc).__name__}); candidate facts were not AI-extracted.",
                retryable=retryable,
            )
        )
        baseline = CandidateProfile(
            name="",
            headline="",
            summary_120w="",
            years_experience=None,
            seniority="unknown",
            skills=[],
            projects=[],
            achievements=[],
            education=[],
            spoken_languages=[],
            is_minimal_profile=True,
        )
        candidate = _merge_candidate_provenance(
            baseline,
            req,
            ai_ok=False,
            is_minimal=True,
        )
        await _warn(state, deps, ["Could not analyze the CV; used a minimal profile."])
    await _mark(state, deps, "cv_analysis")
    return {"candidate": candidate, "node_failures": failures, "prep_issues": issues}


@traced("prep.jd_analysis")
async def jd_analysis(state: PrepState, deps: Deps) -> PrepState:
    """Extract a ``JobSpec`` from the job description text."""
    req = state["req"]
    llm_info = describe_llm_adapter(deps.llm)
    system, user = jd_analysis_prompts(req.jd_text, req.company)
    failures: list[str] = []
    issues: list[PrepIssue] = []
    try:
        job = await deps.llm.complete_json(system=system, user=user, schema=JobSpec)
        job = job.model_copy(
            update={
                "raw_text": req.jd_text,
                "extraction_status": "failed" if llm_info.is_mock else "complete",
            }
        )
    except Exception as exc:  # noqa: BLE001 - resilient: degrade, don't crash prep
        log.warning("jd_analysis failed, using minimal job spec (%s)", exc)
        failures.append("jd_analysis")
        kind, retryable = _classify_llm_error(exc)
        issues.append(
            PrepIssue(
                kind=kind,
                stage="jd_analysis",
                message=f"Job description analysis failed ({type(exc).__name__}); original JD preserved.",
                retryable=retryable,
            )
        )
        job = JobSpec(
            title="",
            company_name=req.company,
            location=None,
            seniority="mid",
            must_have=[],
            nice_to_have=[],
            responsibilities=[],
            tech_stack=[],
            raw_text=req.jd_text,
            extraction_status="failed",
        )
        await _warn(
            state, deps, ["Could not analyze the job description; used a minimal spec."]
        )
    await _mark(state, deps, "jd_analysis")
    return {"job": job, "node_failures": failures, "prep_issues": issues}


def _empty_company_intel(
    name: str, *, status: CompanyResearchStatus = "skipped"
) -> CompanyIntel:
    """A valid, empty ``CompanyIntel`` (never fabricates company knowledge)."""
    return CompanyIntel(
        name=name,
        summary="",
        industry=None,
        tech_stack=[],
        values=[],
        interview_process=[],
        recent_news=[],
        citations=[],
        status=status,
    )


@traced("prep.company_research")
async def company_research(state: PrepState, deps: Deps) -> PrepState:
    """Search the web for company interview intel and synthesize ``CompanyIntel``.

    If the company name is empty or was flagged junk (``company_ok`` is False) this
    skips search + LLM calls and sets an explicit status (``skipped`` vs
    ``unavailable``) so we never fabricate company knowledge or emit misleading warnings.
    """
    req = state["req"]
    company = req.company
    preset_status = state.get("company_status")

    if not state.get("company_ok", True):
        status: CompanyResearchStatus = preset_status or (
            "skipped" if not (company or "").strip() else "unavailable"
        )
        log.info("company_research: skipping company=%r status=%s", company, status)
        await _mark(state, deps, "company_research")
        return {"company": _empty_company_intel(company, status=status)}

    primary = req.language_mode.primary
    search_info = describe_search_adapter(deps.search)
    llm_info = describe_llm_adapter(deps.llm)
    issues: list[PrepIssue] = []

    queries: list[tuple[str, str]] = [(f"{company} interview process", "en")]
    if primary != "en":
        localized = f"{company} interview process {language_name(primary)}"
        queries.append((localized, primary))

    results = []
    search_errors = 0
    for query, lang in queries:
        try:
            results.extend(await deps.search.search(query, lang=lang, max_results=4))
        except Exception as exc:  # noqa: BLE001 - search is best-effort
            search_errors += 1
            log.warning("company_research: search failed for %r (%s)", query, exc)

    snippets = "\n".join(f"- {r.title}: {r.snippet}" for r in results) or "(no results)"
    system, user = company_research_prompts(company, snippets)
    status = "ok"
    try:
        intel = await deps.llm.complete_json(
            system=system, user=user, schema=CompanyIntel
        )
    except Exception as exc:  # noqa: BLE001 - resilient: degrade, don't crash prep
        log.warning("company_research failed, using minimal intel (%s)", exc)
        status = "failed"
        kind, retryable = _classify_llm_error(exc)
        issues.append(
            PrepIssue(
                kind=kind,
                stage="company_research",
                message=f"Company research synthesis failed ({type(exc).__name__}).",
                retryable=retryable,
            )
        )
        intel = _empty_company_intel(company, status="failed")
        await _warn(
            state, deps, ["Could not research the company; proceeding without intel."]
        )

    if status == "ok":
        if state.get("execution_mode", req.execution_mode) == "real" and (
            not search_info.is_real_or_test_double or not llm_info.is_real_or_test_double
        ):
            status = "unavailable"
            issues.append(
                PrepIssue(
                    kind=(
                        "provider_mock_blocked"
                        if search_info.is_mock or llm_info.is_mock
                        else "provider_unavailable"
                    ),
                    stage="company_research",
                    message="Company research ran with a non-live adapter in Real Mode; live company intel is unavailable.",
                    retryable=False,
                )
            )
        elif search_errors == len(queries) or not results:
            status = "unavailable"

    citations = [
        Citation(title=r.title, url=r.url, snippet=r.snippet) for r in results
    ]
    intel = intel.model_copy(update={"citations": citations, "status": status})
    await _mark(state, deps, "company_research")
    return {"company": intel, "prep_issues": issues}


@traced("prep.gap_matching")
async def gap_matching(state: PrepState, deps: Deps) -> PrepState:
    """Compare candidate vs job into a ``GapAnalysis`` (join of cv + jd)."""
    system, user = gap_matching_prompts(state["candidate"], state["job"])
    failures: list[str] = []
    issues: list[PrepIssue] = []
    try:
        gap = await deps.llm.complete_json(
            system=system, user=user, schema=GapAnalysis
        )
    except Exception as exc:  # noqa: BLE001 - resilient: degrade, don't crash prep
        log.warning("gap_matching failed, using minimal analysis (%s)", exc)
        failures.append("gap_matching")
        kind, retryable = _classify_llm_error(exc)
        issues.append(
            PrepIssue(
                kind=kind,
                stage="gap_matching",
                message=f"Gap matching failed ({type(exc).__name__}).",
                retryable=retryable,
            )
        )
        gap = build_mock(GapAnalysis)
        await _warn(state, deps, ["Could not compute the gap analysis; used a minimal one."])
    await _mark(state, deps, "gap_matching")
    return {"gap": gap, "node_failures": failures, "prep_issues": issues}


# Body sections a pack contributes to the planner prompt, and the total budget.
# Bounded so a growing library can never blow up prep prompt size (golden rule:
# keep prompts compact).
_HINT_SECTIONS = frozenset({"round structure", "question bank", "signals", "pitfalls"})
_HINT_CHAR_BUDGET = 1500


def _extract_hint_sections(body_md: str) -> str:
    """Pull the planner-relevant ``##`` sections out of a pack body, in order."""
    sections: list[tuple[str, list[str]]] = []
    current: list[str] | None = None
    for line in body_md.splitlines():
        if line.startswith("## "):
            title = line[3:].strip()
            current = [] if title.lower() in _HINT_SECTIONS else None
            if current is not None:
                sections.append((title, current))
        elif current is not None:
            current.append(line)
    parts = [f"{title}:\n" + "\n".join(lines).strip() for title, lines in sections if lines]
    return "\n".join(p for p in parts if not p.endswith(":\n"))


def _skill_library_hint(
    company: str, role: str, level: str, skills_dir: str | None = None
) -> str:
    """Playbook context for the planner (WP-10 retrieval): provenance header
    plus the pack's question bank / signals / pitfalls, capped at
    ``_HINT_CHAR_BUDGET`` characters.

    Best-effort and additive: any failure (missing/un-parseable library, import
    error) returns an empty string so prep never depends on the skill store.
    """
    try:
        from ..skilllib import effective_confidence, find_relevant

        skills = find_relevant(skills_dir, company=company, role=role, level=level)
        if not skills:
            return ""
        blocks: list[str] = []
        for skill in skills:
            fm = skill.frontmatter
            header = (
                f"### {fm.company} · {fm.role} · {fm.level} "
                f"[{fm.status}; confidence {effective_confidence(fm):.2f} "
                f"from {fm.source_runs} run(s); verified {fm.last_verified}]"
            )
            extract = _extract_hint_sections(skill.body_md)
            blocks.append(f"{header}\n{extract}" if extract else header)
        hint = "\n\n".join(blocks)
        if len(hint) > _HINT_CHAR_BUDGET:
            hint = hint[:_HINT_CHAR_BUDGET].rsplit("\n", 1)[0] + "\n[truncated]"
        return hint
    except Exception:  # noqa: BLE001 - retrieval is strictly best-effort
        return ""


@traced("prep.question_planner")
async def question_planner(state: PrepState, deps: Deps) -> PrepState:
    """Keystone: synthesize the full ``QuestionPlan`` from all upstream state."""
    req = state["req"]
    system, user = question_planner_prompts(
        candidate=state["candidate"],
        job=state["job"],
        company=state["company"],
        gap=state["gap"],
        language_mode=req.language_mode,
    )
    # WP-10: inject any matching distilled playbook as extra planner context.
    hint = _skill_library_hint(
        company=state["company"].name,
        role=state["job"].title,
        level=state["job"].seniority,
    )
    if hint:
        user = (
            f"{user}\n\n"
            "PLAYBOOK REFERENCE (from the interview skill library — adapt to THIS "
            "candidate and JD; prefer reusing its strongest questions over "
            "inventing near-duplicates, and never copy questions that don't fit "
            "the gap analysis):\n"
            f"{hint}"
        )
    failures: list[str] = []
    issues: list[PrepIssue] = []
    try:
        plan = await deps.llm.complete_json(
            system=system, user=user, schema=QuestionPlan
        )
    except Exception as exc:  # noqa: BLE001 - keystone must still emit a valid plan
        log.warning("question_planner failed, using minimal generic plan (%s)", exc)
        failures.append("question_planner")
        kind, retryable = _classify_llm_error(exc)
        issues.append(
            PrepIssue(
                kind=kind,
                stage="question_planner",
                message=f"Question planner failed ({type(exc).__name__}); tailored plan unavailable.",
                retryable=retryable,
            )
        )
        plan = build_mock(QuestionPlan)
        await _warn(
            state, deps, ["Could not tailor the question plan; used a generic one."]
        )
    # Pin the language mode to the request so the live loop routes voice correctly,
    # regardless of what the model echoed back.
    plan = plan.model_copy(update={"language_mode": req.language_mode})
    await _mark(state, deps, "question_planner")
    return {"plan": plan, "node_failures": failures, "prep_issues": issues}
