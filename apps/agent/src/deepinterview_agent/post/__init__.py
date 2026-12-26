"""WP-7 post / scoring pipeline.

Turns a completed interview (a persisted ``InterviewContext`` with answers) into
a ``ScoreCard`` and persists it. The post phase is latency-tolerant, so this is a
plain sequential pipeline (no LangGraph): evaluate competencies → assess spoken
language → assemble the report.

Public entry point — the stable contract the API layer and tests depend on::

    async def run_score(req: ScoreRequest, deps: Deps) -> ScoreCard

``run_score`` loads the context, scores it, persists the scorecard, marks the
session ``complete``, and returns the card. If the context is missing it returns
a well-formed *error* ``ScoreCard`` (without persisting and without raising) so
the API can always respond with a valid body and an errored session keeps its
status.

The loop contract: each ``CompetencyScore.competency`` equals some planned
question's ``target_competency``, and ``weak_competencies`` (the weak/developing
subset) is what the Prep Coach consumes to choose what to teach next.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from ..core.adapters.llm import QuotaExhaustedError
from ..core.logging import get_logger
from ..core.tracing import add_event, start_span, start_trace
from ..shared_models import LanguageReport, ModelAnswer, ScoreCard
from .evaluator import evaluate, evaluate_with_details
from .language_coach import coach
from .report import (
    _coverage_pct,
    _overall_score,
    _weak_competencies,
    draft_model_answers_with_details,
    generate_report,
)
from .verifier import verify_scores

if TYPE_CHECKING:
    from ..core.deps import Deps
    from ..shared_models import CompetencyScore, InterviewContext, ScoreRequest

log = get_logger(__name__)

__all__ = ["coach", "evaluate", "generate_report", "run_score", "verify_scores"]


def _missing_context_scorecard(session_id: str) -> ScoreCard:
    """A valid, empty scorecard for a session whose context cannot be loaded."""
    return ScoreCard(
        overall_score=0.0,
        competency_scores=[],
        strengths=[],
        weaknesses=[],
        weak_competencies=[],
        model_answers=[],
        next_steps=[],
        language_report=LanguageReport(
            fluency_score=0.0,
            filler_word_count=0,
            clarity_score=0.0,
            code_switching_notes="",
            pronunciation_notes="",
            summary="No interview context was found for this session.",
        ),
        summary=f"No interview context was found for session {session_id}; nothing to score.",
        coverage_pct=0.0,
    )


def _no_answers_scorecard(session_id: str) -> ScoreCard:
    """A valid, empty scorecard for a session that has a context but NO answers.

    Returned (not persisted) so a direct ``/api/score`` caller always gets a
    well-formed body. The session is flagged ``no_answers`` instead of
    ``complete`` so the report can show an honest empty state rather than a
    misleading all-zeros card.
    """
    return ScoreCard(
        overall_score=0.0,
        competency_scores=[],
        strengths=[],
        weaknesses=[],
        weak_competencies=[],
        model_answers=[],
        next_steps=[],
        language_report=LanguageReport(
            fluency_score=0.0,
            filler_word_count=0,
            clarity_score=0.0,
            code_switching_notes="",
            pronunciation_notes="",
            summary="No answers were recorded for this interview.",
        ),
        summary=(
            f"No answers were recorded for session {session_id}; "
            "the interview ended before any question was answered."
        ),
        coverage_pct=0.0,
    )


def _fallback_language_report() -> LanguageReport:
    """Neutral, well-formed language report used when the coach stage fails."""
    return LanguageReport(
        fluency_score=0.0,
        filler_word_count=0,
        clarity_score=0.0,
        code_switching_notes="",
        pronunciation_notes="",
        summary="Spoken-language assessment was unavailable for this interview.",
    )


def _degraded_scorecard(
    ctx: InterviewContext,
    comp_scores: list[CompetencyScore],
    lang_report: LanguageReport,
    *,
    model_answers: list[ModelAnswer] | None = None,
    warnings: list[str] | None = None,
) -> ScoreCard:
    """A valid ScoreCard assembled when narrative or partial stages fail.

    Preserves validated competency scores and any model answers already
    generated so transient failures never discard completed work, while
    marking ``degraded=True`` with actionable warnings.
    """
    notes = list(warnings or [])
    if not notes:
        notes = ["Report narrative synthesis was temporarily unavailable."]
    return ScoreCard(
        overall_score=_overall_score(comp_scores),
        competency_scores=comp_scores,
        strengths=[],
        weaknesses=[],
        weak_competencies=_weak_competencies(comp_scores),
        model_answers=list(model_answers or []),
        next_steps=["Re-run scoring to generate the full written report."],
        language_report=lang_report,
        summary=(
            "Partial scorecard: detailed report generation was temporarily "
            "unavailable. Validated scores are preserved; re-run scoring for "
            "the complete narrative and model answers."
        ),
        coverage_pct=_coverage_pct(ctx),
        degraded=True,
        scoring_warnings=notes,
    )


def _failed_scorecard(ctx: InterviewContext, reason: str) -> ScoreCard:
    """Non-persisted response card returned when critical evaluation fails."""
    return ScoreCard(
        overall_score=0.0,
        competency_scores=[],
        strengths=[],
        weaknesses=[],
        weak_competencies=[],
        model_answers=[],
        next_steps=["Re-run scoring once the model provider is available."],
        language_report=_fallback_language_report(),
        summary=reason,
        coverage_pct=_coverage_pct(ctx),
        degraded=True,
        scoring_warnings=[reason],
    )


async def _guarded(coro, *, label: str, timeout: float):
    """Await ``coro`` with a timeout; on ANY error return ``None`` to fall back.

    The scoring pipeline is latency-tolerant but must never let one transient
    provider error or hang destroy a completed interview's scorecard.
    """
    try:
        return await asyncio.wait_for(coro, timeout=timeout)
    except Exception:
        log.exception("post: scoring stage %r failed; degrading", label)
        return None


async def _guarded_stage(coro, *, label: str, timeout: float) -> tuple[object | None, str | None]:
    """Like ``_guarded`` but also returns a concise failure reason for warnings."""
    try:
        return await asyncio.wait_for(coro, timeout=timeout), None
    except QuotaExhaustedError as exc:
        log.error("post: scoring stage %r hit daily quota (%s)", label, exc)
        return None, f"{label} hit provider daily quota."
    except TimeoutError:
        log.error("post: scoring stage %r timed out after %.1fs", label, timeout)
        return None, f"{label} timed out."
    except Exception as exc:
        log.exception("post: scoring stage %r failed (%s); degrading", label, type(exc).__name__)
        return None, f"{label} was temporarily unavailable."


async def _maybe_distill_skill(session_id: str, deps: Deps) -> None:
    """Best-effort closed-loop step (WP-10): propose a reusable playbook delta.

    Gated behind ``settings.enable_skill_distiller`` (OFF by default). Writes a
    draft into the review queue only — never the live library, never the score
    response. Any failure is logged and swallowed.
    """
    if not deps.settings.enable_skill_distiller:
        return
    try:
        from ..skilllib.distiller import (
            propose_skill,
        )

        draft = await propose_skill(session_id, deps)
        log.info("post: skill distiller proposed draft %s for session %s", draft.id, session_id)
    except Exception:
        log.exception("post: skill distiller failed for session %s", session_id)


# Per-session scoring locks. Scoring is triggered from the API process (both the
# worker's shutdown POST /api/score and a report page opening land here), so an
# in-process lock serializes the common concurrent case and prevents two runs of
# the paid LLM pipeline racing to overwrite the same scorecard. Keyed by session
# id; created lazily.
_scoring_locks: dict[str, asyncio.Lock] = {}


def _scoring_lock(session_id: str) -> asyncio.Lock:
    lock = _scoring_locks.get(session_id)
    if lock is None:
        lock = asyncio.Lock()
        _scoring_locks[session_id] = lock
    return lock


async def run_score(req: ScoreRequest, deps: Deps) -> ScoreCard:
    """Score an interview session and return (and persist) its ``ScoreCard``.

    Each stage (evaluate / coach / report) is individually guarded with a
    timeout and a structured fallback, so a transient provider failure degrades
    the scorecard rather than raising (which would 500 the API and leave the
    session stuck mid-scoring). Whenever a context exists the resulting card is
    persisted and the session is marked ``complete``.
    """
    # Serialize concurrent scorings of the same session (see _scoring_locks): the
    # loser waits and then hits the idempotency short-circuit below instead of
    # re-running the pipeline.
    async with _scoring_lock(req.session_id):
        return await _run_score_locked(req, deps)


_DEFAULT_EVALUATE = evaluate
_DEFAULT_COACH = coach
_DEFAULT_GENERATE_REPORT = generate_report


def _merge_warnings(*groups: list[str]) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    for group in groups:
        for item in group:
            text = (item or "").strip()
            if text and text not in seen:
                seen.add(text)
                merged.append(text)
    return merged


async def _run_score_locked(req: ScoreRequest, deps: Deps) -> ScoreCard:
    # Idempotency: an already-succeeded ("complete", non-degraded) scorecard is
    # returned without re-billing. Degraded or failed scorings can be retried.
    view = await deps.repo.get_session_view(req.session_id)
    if (
        view is not None
        and view.status == "complete"
        and view.scorecard is not None
        and not view.scorecard.degraded
    ):
        log.info("post: session %s already scored; returning persisted card", req.session_id)
        return view.scorecard

    ctx = await deps.repo.load_context(req.session_id)
    if ctx is None:
        return _missing_context_scorecard(req.session_id)

    if not any((a.transcript or "").strip() for a in ctx.answers):
        log.info("post: session %s has no answers; skipping scoring (no_answers)", req.session_id)
        await deps.repo.update_status(req.session_id, "no_answers")
        return _no_answers_scorecard(req.session_id)

    timeout = deps.settings.score_stage_timeout_sec
    max_conc = max(1, min(3, int(getattr(deps.settings, "score_max_concurrency", 3))))
    semaphore = asyncio.Semaphore(max_conc)

    await deps.repo.update_status(req.session_id, "scoring")

    with start_trace("score", session_id=req.session_id):
        async def _run_eval() -> tuple[object | None, str | None]:
            with start_span("post.evaluate"):
                if evaluate is _DEFAULT_EVALUATE:
                    return await _guarded_stage(
                        evaluate_with_details(ctx, deps, semaphore=semaphore),
                        label="evaluate",
                        timeout=timeout,
                    )
                res, err = await _guarded_stage(
                    evaluate(ctx, deps), label="evaluate", timeout=timeout
                )
                return ((res, []) if res is not None else None), err

        async def _run_coach() -> tuple[object | None, str | None]:
            with start_span("post.coach"):
                if coach is _DEFAULT_COACH:
                    return await _guarded_stage(
                        coach(ctx, deps, semaphore=semaphore),
                        label="coach",
                        timeout=timeout,
                    )
                return await _guarded_stage(coach(ctx, deps), label="coach", timeout=timeout)

        async def _run_model_answers() -> tuple[object | None, str | None]:
            if generate_report is not _DEFAULT_GENERATE_REPORT:
                return ([], []), None
            with start_span("post.model_answers"):
                return await _guarded_stage(
                    draft_model_answers_with_details(ctx, deps, semaphore=semaphore),
                    label="model_answers",
                    timeout=timeout,
                )

        # Wave 1: run evaluation, language coaching, and batch model-answer
        # generation concurrently under a shared concurrency semaphore (<= 3).
        (eval_res, eval_err), (coach_res, coach_err), (ans_res, ans_err) = await asyncio.gather(
            _run_eval(),
            _run_coach(),
            _run_model_answers(),
        )

        if eval_res is None:
            log.error(
                "post: evaluate stage failed for %s; marking scoring_failed (no card persisted)",
                req.session_id,
            )
            await deps.repo.update_status(req.session_id, "scoring_failed")
            return _failed_scorecard(
                ctx,
                eval_err or "Scoring failed because answer evaluation could not complete.",
            )

        comp_scores, eval_warnings = eval_res  # type: ignore[misc]
        warnings = list(eval_warnings)

        if coach_res is None:
            lang_report = _fallback_language_report()
            if coach_err:
                warnings.append(coach_err)
        else:
            lang_report = coach_res  # type: ignore[assignment]

        precomputed_answers: list[ModelAnswer] | None = None
        if generate_report is _DEFAULT_GENERATE_REPORT:
            if ans_res is None:
                precomputed_answers = []
                if ans_err:
                    warnings.append(ans_err)
            else:
                precomputed_answers, ans_warnings = ans_res  # type: ignore[misc]
                warnings.extend(ans_warnings)

        # Optional adversarial calibration pass (gated, OFF by default).
        if deps.settings.enable_score_verifier:
            with start_span("post.verify"):
                verified = await _guarded(
                    verify_scores(ctx, comp_scores, deps), label="verify", timeout=timeout
                )
            if verified is not None:
                comp_scores = verified

        # Wave 2: synthesize report narrative from validated Wave 1 outputs.
        with start_span("post.report"):
            if generate_report is _DEFAULT_GENERATE_REPORT:
                scorecard_res, report_err = await _guarded_stage(
                    generate_report(
                        ctx,
                        comp_scores,
                        lang_report,
                        deps,
                        precomputed_model_answers=precomputed_answers,
                        precomputed_answer_warnings=[],
                        semaphore=semaphore,
                    ),
                    label="generate_report",
                    timeout=timeout,
                )
            else:
                scorecard_res, report_err = await _guarded_stage(
                    generate_report(ctx, comp_scores, lang_report, deps),
                    label="generate_report",
                    timeout=timeout,
                )

        if scorecard_res is None:
            if report_err:
                warnings.append(report_err)
            scorecard = _degraded_scorecard(
                ctx,
                comp_scores,
                lang_report,
                model_answers=precomputed_answers,
                warnings=warnings,
            )
        else:
            scorecard = scorecard_res  # type: ignore[assignment]
            combined = _merge_warnings(warnings, list(scorecard.scoring_warnings))
            if combined or scorecard.degraded:
                scorecard = scorecard.model_copy(
                    update={"degraded": True, "scoring_warnings": combined}
                )

        final_status = "degraded" if scorecard.degraded else "complete"
        with start_span("post.persist"):
            await deps.repo.save_scorecard(req.session_id, scorecard)
            await deps.repo.update_status(req.session_id, final_status)
        add_event(
            "score.complete",
            {
                "overall": scorecard.overall_score,
                "competencies": len(scorecard.competency_scores),
                "degraded": scorecard.degraded,
                "status": final_status,
            },
        )

        # Closed-loop (WP-10): propose a reusable playbook delta. Off by default,
        # best-effort, and fully guarded so it can never affect the returned card.
        await _maybe_distill_skill(req.session_id, deps)

        return scorecard
