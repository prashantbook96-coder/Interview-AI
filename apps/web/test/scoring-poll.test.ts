import { describe, expect, it } from "vitest";
import { SAMPLE_INTERVIEW_CONTEXT, type ScoreCard } from "@deepinterview/shared";
import { SAMPLE_SCORECARD } from "../lib/sample-scorecard";
import {
  SessionViewSchema,
  resolveSessionLifecycle,
  type SessionView,
} from "../lib/session";
import { shouldStopScoringPoll } from "../components/report/scoring-poll";

function answeredContext() {
  return {
    ...SAMPLE_INTERVIEW_CONTEXT,
    answers: [
      {
        question_id: SAMPLE_INTERVIEW_CONTEXT.plan.questions[0]!.id,
        transcript: "Candidate answered in full detail.",
        started_at: "2026-06-08T09:00:00Z",
        ended_at: "2026-06-08T09:01:00Z",
      },
    ],
  };
}

function emptyContext() {
  return { ...SAMPLE_INTERVIEW_CONTEXT, answers: [] };
}

function viewWith(
  status: SessionView["status"],
  options?: {
    answered?: boolean;
    scorecard?: ScoreCard | null;
    interview_status?: SessionView["interview_status"];
    scoring_status?: SessionView["scoring_status"];
    report_available?: boolean;
  },
): SessionView {
  return SessionViewSchema.parse({
    session_id: "sess_test",
    status,
    progress: ["cv_analysis"],
    prep_warnings: [],
    context: options?.answered === false ? emptyContext() : answeredContext(),
    scorecard: options?.scorecard ?? null,
    interview_status: options?.interview_status,
    scoring_status: options?.scoring_status,
    report_available: options?.report_available,
  });
}

describe("SessionView lifecycle & backward compatibility", () => {
  it("parses new and legacy statuses and resolves separated lifecycles", () => {
    const vPrep = viewWith("prep", { answered: false });
    expect(resolveSessionLifecycle(vPrep)).toEqual({
      interview_status: "not_started",
      scoring_status: "skipped",
      report_available: false,
    });
    expect(shouldStopScoringPoll(vPrep)).toBe(false);

    const vPending = viewWith("interview_complete");
    expect(resolveSessionLifecycle(vPending)).toEqual({
      interview_status: "completed",
      scoring_status: "pending",
      report_available: false,
    });
    expect(shouldStopScoringPoll(vPending)).toBe(false);

    const vScoring = viewWith("scoring");
    expect(resolveSessionLifecycle(vScoring)).toEqual({
      interview_status: "completed",
      scoring_status: "in_progress",
      report_available: false,
    });
    expect(shouldStopScoringPoll(vScoring)).toBe(false);

    const vDone = viewWith("complete", { scorecard: SAMPLE_SCORECARD });
    expect(resolveSessionLifecycle(vDone)).toEqual({
      interview_status: "completed",
      scoring_status: "succeeded",
      report_available: true,
    });
    expect(shouldStopScoringPoll(vDone)).toBe(true);

    const vDegraded = viewWith("degraded", {
      scorecard: {
        ...SAMPLE_SCORECARD,
        degraded: true,
        scoring_warnings: ["Model answer unavailable for q2."],
      },
    });
    expect(resolveSessionLifecycle(vDegraded)).toEqual({
      interview_status: "completed",
      scoring_status: "degraded",
      report_available: true,
    });
    expect(shouldStopScoringPoll(vDegraded)).toBe(true);

    const vFailed = viewWith("scoring_failed");
    expect(resolveSessionLifecycle(vFailed)).toEqual({
      interview_status: "completed",
      scoring_status: "failed",
      report_available: false,
    });
    expect(shouldStopScoringPoll(vFailed)).toBe(true);
  });

  it("maps legacy complete/error rows safely", () => {
    const legacyDegraded = viewWith("complete", {
      scorecard: {
        ...SAMPLE_SCORECARD,
        strengths: [],
        weaknesses: [],
        model_answers: [],
      },
    });
    expect(resolveSessionLifecycle(legacyDegraded)).toEqual({
      interview_status: "completed",
      scoring_status: "degraded",
      report_available: true,
    });

    const legacyErrorAnswered = viewWith("error");
    expect(resolveSessionLifecycle(legacyErrorAnswered)).toEqual({
      interview_status: "completed",
      scoring_status: "failed",
      report_available: false,
    });

    const legacyErrorUnanswered = viewWith("error", { answered: false });
    expect(resolveSessionLifecycle(legacyErrorUnanswered)).toEqual({
      interview_status: "failed",
      scoring_status: "skipped",
      report_available: false,
    });
  });
});
