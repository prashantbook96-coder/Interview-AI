"""ScoreCard assembly for the WP-7 scoring pipeline.

:func:`generate_report` takes the per-competency scores and the language report
and assembles the final :class:`ScoreCard`:

* ``overall_score`` is the mean of the competency scores, clamped to 0-5 (0.0
  when there are no competencies).
* ``weak_competencies`` is exactly the set of competencies whose band is
  ``weak`` or ``developing`` — the list the Prep Coach loop consumes to decide
  what to teach next. It is a subset of the scorecard's competencies.
* ``model_answers`` holds one improved answer per planned question.
* strengths / weaknesses / next_steps / summary are written by the LLM.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from ..core.adapters.llm import QuotaExhaustedError
from ..core.logging import get_logger
from ..shared_models import ModelAnswer, ScoreCard
from .prompts import (
    model_answer_prompts,
    model_answers_batch_prompts,
    report_summary_prompts,
)

if TYPE_CHECKING:
    from ..core.adapters.base import LLMAdapter
    from ..core.deps import Deps
    from ..shared_models import CompetencyScore, InterviewContext, LanguageReport

log = get_logger(__name__)

_WEAK_LEVELS = frozenset({"weak", "developing"})

# Bound concurrent model-answer drafts (shared cap with scoring concurrency).
_MAX_CONCURRENT_DRAFTS = 3


class _BatchModelAnswerItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question_id: str
    answer: str


class _BatchModelAnswers(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_answers: list[_BatchModelAnswerItem]


class _ReportNarrative(BaseModel):
    """Free-text narrative the LLM fills; numeric fields are assembled separately."""

    model_config = ConfigDict(extra="forbid")
    strengths: list[str]
    weaknesses: list[str]
    next_steps: list[str]
    summary: str


def _overall_score(comp_scores: list[CompetencyScore]) -> float:
    """Mean competency score, clamped to 0-5; 0.0 for an empty list."""
    if not comp_scores:
        return 0.0
    mean = sum(cs.score for cs in comp_scores) / len(comp_scores)
    return max(0.0, min(5.0, mean))


def _weak_competencies(comp_scores: list[CompetencyScore]) -> list[str]:
    """Competencies whose band is weak/developing (de-duplicated, order-preserving)."""
    seen: set[str] = set()
    weak: list[str] = []
    for cs in comp_scores:
        if cs.level in _WEAK_LEVELS and cs.competency not in seen:
            seen.add(cs.competency)
            weak.append(cs.competency)
    return weak


def _coverage_pct(ctx: InterviewContext) -> float:
    """Fraction of planned questions that received a non-empty answer.

    1.0 when nothing was planned (vacuously complete). This is the signal that
    tells a low ``overall_score`` from a short/aborted interview apart from one
    earned by genuinely weak answers.
    """
    total = len(ctx.plan.questions)
    if total == 0:
        return 1.0
    answered_ids = {a.question_id for a in ctx.answers if a.transcript and a.transcript.strip()}
    answered = sum(1 for q in ctx.plan.questions if q.id in answered_ids)
    return answered / total


def _competency_lines(comp_scores: list[CompetencyScore]) -> str:
    if not comp_scores:
        return "- (no competencies scored)"
    return "\n".join(
        f"- {cs.competency}: {cs.score:.1f}/5 ({cs.level}) — {cs.evidence}" for cs in comp_scores
    )


def _score_llm(deps: Deps) -> LLMAdapter:
    return getattr(deps, "score_llm", None) or deps.llm


async def draft_model_answers_with_details(
    ctx: InterviewContext,
    deps: Deps,
    *,
    semaphore: asyncio.Semaphore | None = None,
) -> tuple[list[ModelAnswer], list[str]]:
    """Draft one concise model answer per ANSWERED question in batches with fallback."""
    by_question = {a.question_id: a for a in ctx.answers}
    answered = [
        (q, by_question[q.id].transcript)
        for q in ctx.plan.questions
        if q.id in by_question and (by_question[q.id].transcript or "").strip()
    ]
    if not answered:
        return [], []

    max_conc = max(1, min(3, int(getattr(deps.settings, "score_max_concurrency", _MAX_CONCURRENT_DRAFTS))))
    sem = semaphore or asyncio.Semaphore(max_conc)
    batch_size = max(1, int(getattr(deps.settings, "score_batch_size", 5)))
    llm = _score_llm(deps)

    answers_by_qid: dict[str, ModelAnswer] = {}
    warnings: list[str] = []
    quota_exhausted = False

    async def _draft_one(question, transcript) -> tuple[str, ModelAnswer | None, Exception | None]:
        async with sem:
            try:
                system, user = model_answer_prompts(question, ctx.candidate, transcript)
                text = (await llm.complete_text(system=system, user=user)).strip()
                if not text:
                    raise ValueError(f"report: empty model answer for question {question.id}")
                return question.id, ModelAnswer(question_id=question.id, answer=text), None
            except QuotaExhaustedError as exc:
                return question.id, None, exc
            except Exception as exc:
                log.exception("report: model answer failed for question %s; skipping", question.id)
                return question.id, None, exc

    for start in range(0, len(answered), batch_size):
        chunk = answered[start : start + batch_size]
        chunk_qids = {q.id for q, _t in chunk}
        if len(chunk) >= 2:
            async with sem:
                try:
                    system, user = model_answers_batch_prompts(chunk, ctx.candidate)
                    batch = await llm.complete_json(
                        system=system, user=user, schema=_BatchModelAnswers
                    )
                    counts = Counter(item.question_id for item in batch.model_answers)
                    for item in batch.model_answers:
                        if item.question_id not in chunk_qids or counts[item.question_id] != 1:
                            continue
                        text = (item.answer or "").strip()
                        if not text:
                            continue
                        answers_by_qid[item.question_id] = ModelAnswer(
                            question_id=item.question_id,
                            answer=text,
                        )
                except QuotaExhaustedError as exc:
                    quota_exhausted = True
                    log.error("report: daily quota exhausted during batch model answers (%s)", exc)
                    warnings.append("Model answer generation stopped due to provider quota limits.")
                    break
                except Exception as exc:  # noqa: BLE001 - fall back to per-question model answers
                    log.warning("report: batch model answers failed (%s); falling back per-question", exc)

        missing = [(q, t) for q, t in chunk if q.id not in answers_by_qid]
        if missing:
            results = await asyncio.gather(*(_draft_one(q, t) for q, t in missing))
            for qid, ma, err in results:
                if ma is not None:
                    answers_by_qid[qid] = ma
                    continue
                if isinstance(err, QuotaExhaustedError):
                    if not quota_exhausted:
                        quota_exhausted = True
                        warnings.append("Model answer generation stopped due to provider quota limits.")
                    continue
                warnings.append(f"Model answer unavailable for question {qid}.")

        if quota_exhausted:
            break

    ordered = [answers_by_qid[q.id] for q, _t in answered if q.id in answers_by_qid]
    return ordered, warnings


async def _model_answers(ctx: InterviewContext, deps: Deps) -> list[ModelAnswer]:
    """Draft one improved answer per ANSWERED question."""
    answers, _warnings = await draft_model_answers_with_details(ctx, deps)
    return answers


async def generate_report(
    ctx: InterviewContext,
    comp_scores: list[CompetencyScore],
    lang_report: LanguageReport,
    deps: Deps,
    *,
    precomputed_model_answers: list[ModelAnswer] | None = None,
    precomputed_answer_warnings: list[str] | None = None,
    semaphore: asyncio.Semaphore | None = None,
) -> ScoreCard:
    """Assemble the final :class:`ScoreCard` from the scored components."""
    overall = _overall_score(comp_scores)
    weak = _weak_competencies(comp_scores)

    llm = _score_llm(deps)
    system, user = report_summary_prompts(ctx, _competency_lines(comp_scores), overall)

    async def _get_narrative() -> _ReportNarrative:
        if semaphore is not None:
            async with semaphore:
                return await llm.complete_json(system=system, user=user, schema=_ReportNarrative)
        return await llm.complete_json(system=system, user=user, schema=_ReportNarrative)

    if precomputed_model_answers is not None:
        narrative = await _get_narrative()
        model_answers = list(precomputed_model_answers)
        answer_warnings = list(precomputed_answer_warnings or [])
    else:
        narrative, (model_answers, answer_warnings) = await asyncio.gather(
            _get_narrative(),
            draft_model_answers_with_details(ctx, deps, semaphore=semaphore),
        )

    return ScoreCard(
        overall_score=overall,
        competency_scores=comp_scores,
        strengths=narrative.strengths,
        weaknesses=narrative.weaknesses,
        weak_competencies=weak,
        model_answers=model_answers,
        next_steps=narrative.next_steps,
        language_report=lang_report,
        summary=narrative.summary,
        coverage_pct=_coverage_pct(ctx),
        degraded=bool(answer_warnings),
        scoring_warnings=answer_warnings,
    )
