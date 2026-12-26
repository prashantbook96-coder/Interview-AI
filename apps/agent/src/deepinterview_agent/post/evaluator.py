"""Competency evaluation for the WP-7 scoring pipeline.

For every planned question we score the candidate's matching answer against the
question's rubric, producing one :class:`CompetencyScore`. Two things are pinned
deterministically rather than trusted to the model, because they carry the
loop contract:

* ``competency`` is forced to the question's ``target_competency`` (so the
  scorecard's competencies map back onto the plan and, downstream, onto the
  Prep Coach's shared entity space).
* ``level`` is derived from the numeric ``score`` via :func:`level_for_score`,
  so the band always agrees with the number.

When several questions share one ``target_competency`` their scores are merged
by averaging, and the merged band is re-derived from the averaged score.
"""

from __future__ import annotations

import asyncio
import math
from collections import Counter
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from ..core.adapters.llm import QuotaExhaustedError
from ..core.logging import get_logger
from ..shared_models import CompetencyScore, MasteryLevel
from .prompts import evaluate_answer_prompts, evaluate_batch_prompts

if TYPE_CHECKING:
    from ..core.adapters.base import LLMAdapter
    from ..core.deps import Deps
    from ..shared_models import AnswerRecord, InterviewContext, PlannedQuestion

log = get_logger(__name__)

# Bound concurrent per-question LLM calls: parallel enough to fit the stage
# timeout on long interviews, small enough to stay under provider rate limits.
_MAX_CONCURRENT_SCORING = 3


class _BatchEvalItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question_id: str
    score: float
    evidence: str


class _BatchEvalResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")
    evaluations: list[_BatchEvalItem]


def _validate_score(value: float) -> float:
    """Validate finite score within the documented 0-5 range."""
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0 or numeric > 5.0:
        raise ValueError(f"evaluator: score {value!r} outside valid finite range 0..5")
    return numeric


def _clamp_score(value: float) -> float:
    """Clamp a raw score into the documented 0-5 range (used when averaging)."""
    return max(0.0, min(5.0, float(value)))


def level_for_score(score: float) -> MasteryLevel:
    """Map a 0-5 score onto a mastery band (>=4 strong, >=3 solid, >=2 developing)."""
    if score >= 4.0:
        return "strong"
    if score >= 3.0:
        return "solid"
    if score >= 2.0:
        return "developing"
    return "weak"


def _answers_by_question(ctx: InterviewContext) -> dict[str, AnswerRecord]:
    """Index answers by ``question_id`` (last answer wins on duplicates)."""
    return {a.question_id: a for a in ctx.answers}


def _score_llm(deps: Deps) -> LLMAdapter:
    return getattr(deps, "score_llm", None) or deps.llm


async def _score_question(
    question: PlannedQuestion,
    answer: AnswerRecord,
    deps: Deps,
    *,
    llm: LLMAdapter | None = None,
) -> CompetencyScore:
    """Score a single answered question, forcing competency + deriving level.

    Unanswered questions never reach here — ``evaluate`` skips them (a
    competency we never probed must not read as weak; see its docstring).
    """
    active_llm = llm or _score_llm(deps)
    system, user = evaluate_answer_prompts(question, answer.transcript)
    raw = await active_llm.complete_json(system=system, user=user, schema=CompetencyScore)

    score = _validate_score(raw.score)
    evidence = (raw.evidence or "").strip()
    if not evidence:
        raise ValueError(f"evaluator: blank evidence returned for question {question.id}")

    return CompetencyScore(
        competency=question.target_competency,
        score=score,
        evidence=evidence,
        level=level_for_score(score),
    )


def _merge_by_competency(scores: list[CompetencyScore]) -> list[CompetencyScore]:
    """De-dup competencies by averaging their scores; preserve first-seen order."""
    order: list[str] = []
    buckets: dict[str, list[CompetencyScore]] = {}
    for cs in scores:
        if cs.competency not in buckets:
            buckets[cs.competency] = []
            order.append(cs.competency)
        buckets[cs.competency].append(cs)

    merged: list[CompetencyScore] = []
    for competency in order:
        group = buckets[competency]
        if len(group) == 1:
            merged.append(group[0])
            continue
        avg = _clamp_score(sum(cs.score for cs in group) / len(group))
        evidence = " ".join(cs.evidence for cs in group if cs.evidence).strip()
        merged.append(
            CompetencyScore(
                competency=competency,
                score=avg,
                evidence=evidence or "Averaged across multiple questions.",
                level=level_for_score(avg),
            )
        )
    return merged


async def evaluate_with_details(
    ctx: InterviewContext,
    deps: Deps,
    *,
    semaphore: asyncio.Semaphore | None = None,
) -> tuple[list[CompetencyScore], list[str]]:
    """Score answered questions in batches with strict validation and targeted fallback.

    Returns ``(competency_scores, warnings)``. Missing, duplicate, unknown,
    non-finite, out-of-range, or blank-evidence batch entries are rejected and
    retried individually ONLY for those affected question IDs under a shared
    concurrency cap of <= 3. Never invents scores or evidence.
    """
    by_question = _answers_by_question(ctx)
    answered = [
        (question, by_question[question.id])
        for question in ctx.plan.questions
        if question.id in by_question
        and (by_question[question.id].transcript or "").strip()
    ]
    if not answered:
        return [], []

    max_conc = max(1, min(3, int(getattr(deps.settings, "score_max_concurrency", _MAX_CONCURRENT_SCORING))))
    sem = semaphore or asyncio.Semaphore(max_conc)
    batch_size = max(1, int(getattr(deps.settings, "score_batch_size", 5)))
    llm = _score_llm(deps)

    raw_scores_by_qid: dict[str, CompetencyScore] = {}
    warnings: list[str] = []
    quota_error: QuotaExhaustedError | None = None

    async def _score_one(
        question: PlannedQuestion, answer: AnswerRecord
    ) -> tuple[str, CompetencyScore | None, Exception | None]:
        async with sem:
            try:
                cs = await _score_question(question, answer, deps, llm=llm)
                return question.id, cs, None
            except QuotaExhaustedError as exc:
                return question.id, None, exc
            except Exception as exc:
                log.exception("evaluator: scoring failed for question %s; skipping", question.id)
                return question.id, None, exc

    for start in range(0, len(answered), batch_size):
        chunk = answered[start : start + batch_size]
        chunk_by_qid = {q.id: q for q, _a in chunk}
        if len(chunk) >= 2:
            async with sem:
                try:
                    system, user = evaluate_batch_prompts([(q, a.transcript) for q, a in chunk])
                    batch = await llm.complete_json(
                        system=system, user=user, schema=_BatchEvalResponse
                    )
                    counts = Counter(item.question_id for item in batch.evaluations)
                    for item in batch.evaluations:
                        q = chunk_by_qid.get(item.question_id)
                        if q is None or counts[item.question_id] != 1:
                            continue
                        try:
                            score = _validate_score(item.score)
                            evidence = (item.evidence or "").strip()
                            if not evidence:
                                continue
                            raw_scores_by_qid[q.id] = CompetencyScore(
                                competency=q.target_competency,
                                score=score,
                                evidence=evidence,
                                level=level_for_score(score),
                            )
                        except ValueError:
                            continue
                except QuotaExhaustedError as exc:
                    quota_error = exc
                    log.error("evaluator: daily quota exhausted during batch scoring (%s)", exc)
                    break
                except Exception as exc:  # noqa: BLE001 - fall back to per-question scoring
                    log.warning("evaluator: batch scoring failed (%s); falling back per-question", exc)

        missing = [(q, a) for q, a in chunk if q.id not in raw_scores_by_qid]
        if missing:
            fallback_results = await asyncio.gather(*(_score_one(q, a) for q, a in missing))
            for qid, cs, err in fallback_results:
                if cs is not None:
                    raw_scores_by_qid[qid] = cs
                    continue
                if isinstance(err, QuotaExhaustedError) and quota_error is None:
                    quota_error = err
                warnings.append(f"Evaluation failed for question {qid}.")

        if quota_error is not None:
            break

    ordered_scores = [raw_scores_by_qid[q.id] for q, _a in answered if q.id in raw_scores_by_qid]
    if answered and not ordered_scores:
        if quota_error is not None:
            raise quota_error
        raise RuntimeError("evaluator: all scoring calls failed")

    return _merge_by_competency(ordered_scores), warnings


async def evaluate(ctx: InterviewContext, deps: Deps) -> list[CompetencyScore]:
    """Score every planned question and return de-duplicated competency scores."""
    scores, _warnings = await evaluate_with_details(ctx, deps)
    return scores
