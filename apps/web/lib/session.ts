import { z } from "zod";
import {
  CompanyResearchStatusSchema,
  InterviewContextSchema,
  PersistedExecutionModeSchema,
  PersonalizationStatusSchema,
  PrepIssuesSchema,
  PrepStatusSchema,
  ScoreCardSchema,
  type CompanyResearchStatus,
  type PersistedExecutionMode,
  type PersonalizationStatus,
  type PrepIssue,
  type PrepStatus,
} from "@deepinterview/shared";

/**
 * Client/server-shared view of a prep session as exposed by the agent
 * (`GET /api/session/{id}`) and proxied through our own
 * `GET /api/session/{id}` route.
 *
 * `progress` lists the COMPLETED step keys (order is non-deterministic and is a
 * subset of `PREP_STEPS`). `context` is only present once `status === "ready"`.
 */
export const SessionStatusSchema = z.enum([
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
]);
export type SessionStatus = z.infer<typeof SessionStatusSchema>;

export const InterviewStatusSchema = z.enum([
  "not_started",
  "completed",
  "no_answers",
  "failed",
]);
export type InterviewStatus = z.infer<typeof InterviewStatusSchema>;

export const ScoringStatusSchema = z.enum([
  "pending",
  "in_progress",
  "succeeded",
  "degraded",
  "failed",
  "skipped",
]);
export type ScoringStatus = z.infer<typeof ScoringStatusSchema>;

export const SessionViewSchema = z.object({
  session_id: z.string(),
  // "no_answers": interview produced no answers; scoring was skipped and no
  // scorecard written, so the report shows an honest empty state (not zeros).
  status: SessionStatusSchema,
  progress: z.array(z.string()),
  prep_warnings: z.array(z.string()),
  context: InterviewContextSchema.nullable(),
  // Present once post-interview scoring has run; the report reads it from here
  // (via the agent API) so no Supabase/auth is needed on the read path.
  scorecard: ScoreCardSchema.nullish(),
  interview_status: InterviewStatusSchema.optional(),
  scoring_status: ScoringStatusSchema.optional(),
  report_available: z.boolean().optional(),
  execution_mode: PersistedExecutionModeSchema.optional(),
  prep_status: PrepStatusSchema.optional(),
  personalization_status: PersonalizationStatusSchema.optional(),
  company_status: CompanyResearchStatusSchema.optional(),
  prep_issues: PrepIssuesSchema.optional(),
});
export type SessionView = z.infer<typeof SessionViewSchema>;

export interface PrepLifecycle {
  execution_mode: PersistedExecutionMode;
  prep_status: PrepStatus;
  personalization_status: PersonalizationStatus;
  company_status: CompanyResearchStatus;
  prep_issues: PrepIssue[];
}

export function resolvePrepLifecycle(view: SessionView): PrepLifecycle {
  const ctx = view.context;
  if (ctx) {
    const execution_mode =
      view.execution_mode && view.execution_mode !== "legacy_unknown"
        ? view.execution_mode
        : (ctx.execution_mode ?? "legacy_unknown");
    const company_status =
      view.company_status && view.company_status !== "legacy_unknown"
        ? view.company_status
        : (ctx.company.status ?? "legacy_unknown");
    const prep_issues =
      view.prep_issues && view.prep_issues.length > 0
        ? view.prep_issues
        : (ctx.prep_issues ?? []);
    if (view.status === "prep") {
      return {
        execution_mode,
        prep_status: "pending",
        personalization_status: "none",
        company_status,
        prep_issues,
      };
    }
    if (view.status === "rejected") {
      return {
        execution_mode,
        prep_status: "rejected",
        personalization_status: "none",
        company_status,
        prep_issues,
      };
    }
    return {
      execution_mode,
      prep_status:
        view.prep_status && view.prep_status !== "legacy_unknown"
          ? view.prep_status
          : (ctx.prep_status ?? "legacy_unknown"),
      personalization_status:
        view.personalization_status &&
        view.personalization_status !== "legacy_unknown"
          ? view.personalization_status
          : (ctx.personalization_status ?? "legacy_unknown"),
      company_status,
      prep_issues,
    };
  }

  const execution_mode = view.execution_mode ?? "legacy_unknown";
  const prep_issues = view.prep_issues ?? [];
  if (view.status === "prep") {
    return {
      execution_mode,
      prep_status:
        view.prep_status && view.prep_status !== "legacy_unknown"
          ? view.prep_status
          : "pending",
      personalization_status:
        view.personalization_status &&
        view.personalization_status !== "legacy_unknown"
          ? view.personalization_status
          : "none",
      company_status:
        view.company_status && view.company_status !== "legacy_unknown"
          ? view.company_status
          : "pending",
      prep_issues,
    };
  }
  if (view.status === "rejected") {
    return {
      execution_mode,
      prep_status: "rejected",
      personalization_status: "none",
      company_status:
        view.company_status && view.company_status !== "legacy_unknown"
          ? view.company_status
          : "skipped",
      prep_issues,
    };
  }
  if (view.status === "error") {
    return {
      execution_mode,
      prep_status:
        view.prep_status && view.prep_status !== "legacy_unknown"
          ? view.prep_status
          : "failed",
      personalization_status:
        view.personalization_status &&
        view.personalization_status !== "legacy_unknown"
          ? view.personalization_status
          : "none",
      company_status: view.company_status ?? "legacy_unknown",
      prep_issues,
    };
  }
  return {
    execution_mode,
    prep_status: view.prep_status ?? "legacy_unknown",
    personalization_status: view.personalization_status ?? "legacy_unknown",
    company_status: view.company_status ?? "legacy_unknown",
    prep_issues,
  };
}

export interface SessionLifecycle {
  interview_status: InterviewStatus;
  scoring_status: ScoringStatus;
  report_available: boolean;
}

/**
 * Resolve separated interview/scoring lifecycle fields, preserving backward
 * compatibility when talking to older API payloads or legacy stored rows.
 */
export function resolveSessionLifecycle(view: SessionView): SessionLifecycle {
  if (
    view.interview_status !== undefined &&
    view.scoring_status !== undefined &&
    view.report_available !== undefined
  ) {
    return {
      interview_status: view.interview_status,
      scoring_status: view.scoring_status,
      report_available: view.report_available,
    };
  }

  const answers = (view.context?.answers ?? []).filter(
    (a) => a.transcript.trim().length > 0,
  ).length;
  const sc = view.scorecard ?? null;
  const hasScores = (sc?.competency_scores.length ?? 0) > 0;
  const narrativeMissing =
    sc !== null &&
    sc.strengths.length === 0 &&
    sc.weaknesses.length === 0 &&
    sc.model_answers.length === 0;
  const isDegradedCard = Boolean(sc && (sc.degraded || narrativeMissing));

  if (
    view.status === "no_answers" ||
    (view.status === "complete" && answers === 0 && sc !== null && !hasScores)
  ) {
    return {
      interview_status: "no_answers",
      scoring_status: "skipped",
      report_available: false,
    };
  }
  if (
    view.status === "rejected" ||
    (view.status === "error" && answers === 0)
  ) {
    return {
      interview_status: "failed",
      scoring_status: "skipped",
      report_available: false,
    };
  }
  if (view.status === "prep" || (view.status === "ready" && answers === 0)) {
    return {
      interview_status: "not_started",
      scoring_status: "skipped",
      report_available: false,
    };
  }

  if (view.status === "scoring") {
    return {
      interview_status: "completed",
      scoring_status: "in_progress",
      report_available: false,
    };
  }
  if (view.status === "scoring_failed" || view.status === "error") {
    return {
      interview_status: "completed",
      scoring_status: "failed",
      report_available: false,
    };
  }
  if (view.status === "degraded" && sc !== null && hasScores) {
    return {
      interview_status: "completed",
      scoring_status: "degraded",
      report_available: true,
    };
  }
  if (view.status === "complete" && sc !== null && hasScores) {
    return {
      interview_status: "completed",
      scoring_status: isDegradedCard ? "degraded" : "succeeded",
      report_available: true,
    };
  }
  if (view.status === "complete") {
    return {
      interview_status: "completed",
      scoring_status: "failed",
      report_available: false,
    };
  }
  if (sc !== null && hasScores) {
    return {
      interview_status: "completed",
      scoring_status: isDegradedCard ? "degraded" : "succeeded",
      report_available: true,
    };
  }
  return {
    interview_status: "completed",
    scoring_status: "pending",
    report_available: false,
  };
}

/**
 * Client-side statuses layered on top of the wire contract by the poller:
 * - `not_found` — the agent 404'd this session repeatedly; it doesn't exist.
 * - `stalled`   — polling passed the overall deadline without reaching a
 *                 terminal status; show an error/retry state, don't spin forever.
 * Both are terminal (`!== "prep"`), so pollers stop on them.
 */
export type ClientSessionStatus =
  SessionView["status"] | "not_found" | "stalled";
export type ClientSessionView = Omit<SessionView, "status"> & {
  status: ClientSessionStatus;
};

/** A prep step the agents run, with the user-facing label to render. */
export interface PrepStep {
  /** The key the agent emits into `progress` when this step completes. */
  key: string;
  /** Human label. `company_research` contains a `{company}` placeholder. */
  label: string;
}

/**
 * The five prep steps, in the order we display them. The agent reports
 * completion via `progress` (which may arrive in any order); we render in this
 * fixed order so the checklist reads top-to-bottom regardless.
 */
export const PREP_STEPS: readonly PrepStep[] = [
  { key: "cv_analysis", label: "Reading your CV" },
  { key: "jd_analysis", label: "Analyzing the job description" },
  { key: "company_research", label: "Researching {company}" },
  { key: "gap_matching", label: "Matching your fit" },
  { key: "question_planner", label: "Planning your interview" },
] as const;

/** Consecutive 404s before an unknown session is declared `not_found`. */
const NOT_FOUND_AFTER = 3;

/** Overall polling deadline; past it a still-pending session is `stalled`. */
const POLL_DEADLINE_MS = 15 * 60 * 1000;

/** Per-session poll bookkeeping (404 streak + when polling started). */
const pollStates = new Map<
  string,
  { startedAt: number; consecutive404: number }
>();

/** Restart the 404/deadline bookkeeping for a session (call from Retry UIs). */
export function resetSessionPolling(id: string): void {
  pollStates.delete(id);
}

/** A tolerant fallback view used on any error; status defaults to `prep`. */
function fallbackView(
  id: string,
  status: ClientSessionStatus = "prep",
): ClientSessionView {
  return {
    session_id: id,
    status,
    progress: [],
    prep_warnings: [],
    context: null,
    scorecard: null,
  };
}

/**
 * Fetch the session view from our proxy route. NEVER throws: any non-ok
 * response, parse drift, or network error resolves to a tolerant "still
 * preparing" view so the poller keeps showing the calm prep screen instead of
 * crashing (the agent may simply be down or mid-startup).
 *
 * Two honesty guards keep the poller from spinning forever:
 * - `NOT_FOUND_AFTER` consecutive 404s resolve to a terminal `not_found`
 *   (one 404 can be a race with session creation; a streak means it's real).
 * - past `POLL_DEADLINE_MS` of polling, a still-`prep` (or unreadable) view
 *   resolves to `stalled` so the UI can offer a retry instead of a spinner.
 */
export async function fetchSessionView(id: string): Promise<ClientSessionView> {
  let state = pollStates.get(id);
  if (!state) {
    state = { startedAt: Date.now(), consecutive404: 0 };
    pollStates.set(id, state);
  }
  const pastDeadline = Date.now() - state.startedAt > POLL_DEADLINE_MS;

  try {
    const res = await fetch(`/api/session/${encodeURIComponent(id)}`, {
      cache: "no-store",
    });

    // The proxy passes the agent's 404 through for unknown sessions.
    if (res.status === 404) {
      state.consecutive404 += 1;
      if (state.consecutive404 >= NOT_FOUND_AFTER) {
        return fallbackView(id, "not_found");
      }
      return fallbackView(id, pastDeadline ? "stalled" : "prep");
    }
    state.consecutive404 = 0;

    const json: unknown = await res.json();
    const parsed = SessionViewSchema.safeParse(json);
    if (parsed.success) {
      if (parsed.data.status === "prep" && pastDeadline) {
        return { ...parsed.data, status: "stalled" };
      }
      return parsed.data;
    }
    return fallbackView(id, pastDeadline ? "stalled" : "prep");
  } catch {
    return fallbackView(id, pastDeadline ? "stalled" : "prep");
  }
}
