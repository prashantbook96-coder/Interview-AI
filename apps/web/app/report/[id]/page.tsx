import Link from "next/link";
import { AlertTriangle } from "lucide-react";
import { type ScoreCard, type InterviewContext } from "@deepinterview/shared";
import { serverEnv } from "@/lib/env";
import { SessionViewSchema, resolveSessionLifecycle } from "@/lib/session";
import { SAMPLE_SCORECARD, SAMPLE_INTERVIEW } from "@/lib/sample-scorecard";
import { Eyebrow } from "@/components/ui/eyebrow";
import { Badge } from "@/components/ui/badge";
import { buttonClasses } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { ScoreBento } from "@/components/report/score-bento";
import { CompetencyChart } from "@/components/report/competency-chart";
import { LanguageReportCard } from "@/components/report/language-report-card";
import { StrengthsGaps } from "@/components/report/strengths-gaps";
import { ModelAnswers } from "@/components/report/model-answers";
import { ScoringPoll } from "@/components/report/scoring-poll";
import {
  TranscriptSection,
  type TranscriptTurn,
} from "@/components/report/transcript-section";

// Reads server-only config and calls the agent API per request; never prerender.
export const dynamic = "force-dynamic";

/**
 * - `ready`   real scorecard persisted → full report (possibly `degraded`).
 * - `sample`  agent unreachable / unknown session → sample preview.
 * - `empty`   interview produced no answers (status `no_answers`, or a legacy
 *             `complete` row with a blank card) → honest empty state, NOT zeros.
 * - `scoring` interview done but scoring hasn't produced a card yet → poll.
 * - `preparing` the prep pipeline is still building the plan — the interview
 *             hasn't happened yet, so "scoring" would be a lie → poll.
 * - `waiting` prep finished but no interview ever ran (status `ready`, zero
 *             answers). NOT scoring, and polling can never change it: only the
 *             voice worker writes a terminal status, so a session whose worker
 *             never joined would spin forever. See issue #67.
 * - `error`   session errored (scoring failed — retriable) → honest notice.
 */
type ReportState =
  "ready" | "sample" | "empty" | "scoring" | "preparing" | "waiting" | "error";

interface Loaded {
  state: ReportState;
  scorecard: ScoreCard;
  /**
   * The agent deliberately persists degraded cards (e.g. when the narrative or
   * subset of questions/model answers failed). Flagged explicitly so the UI
   * shows an honest partial-report notice instead of silent success.
   */
  degraded: boolean;
  scoringWarnings: string[];
  scoringInProgress: boolean;
  scoringFailed: boolean;
  context: InterviewContext | null;
  company: string | null;
  role: string | null;
}

/**
 * Resolve the report state by reading the agent API
 * (`GET /api/session/{id}` → SessionView, which carries `scorecard` + `context`).
 * The sample preview is used ONLY on a true miss (agent down / unknown session /
 * shape drift). A real session with no answers resolves to `empty` (never a
 * misleading all-zeros card), and an in-flight session resolves to `scoring`.
 */
async function load(id: string): Promise<Loaded> {
  const sample: Loaded = {
    state: "sample",
    scorecard: SAMPLE_SCORECARD,
    degraded: false,
    scoringWarnings: [],
    scoringInProgress: false,
    scoringFailed: false,
    context: null,
    company: SAMPLE_INTERVIEW.company,
    role: SAMPLE_INTERVIEW.role,
  };

  try {
    const res = await fetch(
      `${serverEnv.agentApiUrl}/api/session/${encodeURIComponent(id)}`,
      { cache: "no-store", signal: AbortSignal.timeout(15_000) },
    );
    if (!res.ok) return sample;

    const parsed = SessionViewSchema.safeParse(await res.json());
    if (!parsed.success) return sample;

    const view = parsed.data;
    const lifecycle = resolveSessionLifecycle(view);
    const base = {
      degraded: false,
      scoringWarnings: [] as string[],
      scoringInProgress: false,
      scoringFailed: false,
      context: view.context,
      company: view.context?.job.company_name ?? null,
      role: view.context?.job.title ?? null,
    };

    if (lifecycle.interview_status === "no_answers") {
      return { ...base, state: "empty", scorecard: SAMPLE_SCORECARD };
    }
    if (
      lifecycle.interview_status === "failed" ||
      lifecycle.scoring_status === "failed"
    ) {
      return {
        ...base,
        state: "error",
        scoringFailed: lifecycle.scoring_status === "failed",
        scorecard: SAMPLE_SCORECARD,
      };
    }
    if (lifecycle.report_available && view.scorecard) {
      return {
        ...base,
        state: "ready",
        scorecard: view.scorecard,
        degraded: lifecycle.scoring_status === "degraded",
        scoringWarnings: view.scorecard.scoring_warnings ?? [],
      };
    }
    if (view.status === "prep") {
      return { ...base, state: "preparing", scorecard: SAMPLE_SCORECARD };
    }
    if (lifecycle.interview_status === "not_started") {
      return { ...base, state: "waiting", scorecard: SAMPLE_SCORECARD };
    }
    return {
      ...base,
      state: "scoring",
      scoringInProgress: lifecycle.scoring_status === "in_progress",
      scorecard: SAMPLE_SCORECARD,
    };
  } catch {
    return sample;
  }
}

/** Build the question-text lookup + ordered transcript turns. */
function buildTranscript(loaded: Loaded): {
  questionText: Record<string, string>;
  turns: TranscriptTurn[];
} {
  const questionText: Record<string, string> = {};
  const turns: TranscriptTurn[] = [];

  if (loaded.context) {
    const answerByQ = new Map(
      loaded.context.answers.map((a) => [a.question_id, a.transcript]),
    );
    for (const q of loaded.context.plan.questions) {
      // Schema guarantees a non-empty `en`; coalesce for noUncheckedIndexedAccess.
      const text = q.text.en ?? "";
      questionText[q.id] = text;
      turns.push({
        question_id: q.id,
        question: text,
        transcript: answerByQ.get(q.id) ?? null,
      });
    }
  } else {
    const answerByQ = new Map(
      SAMPLE_INTERVIEW.answers.map((a) => [a.question_id, a.transcript]),
    );
    for (const q of SAMPLE_INTERVIEW.questions) {
      questionText[q.id] = q.text;
      turns.push({
        question_id: q.id,
        question: q.text,
        transcript: answerByQ.get(q.id) ?? null,
      });
    }
  }

  return { questionText, turns };
}

/** Shared page chrome for the non-report (status) states. */
function StatusShell({ children }: { children: React.ReactNode }) {
  return (
    <main className="mx-auto max-w-[920px] px-6 py-12">
      <header className="flex items-center justify-between">
        <Link href="/" className="no-underline">
          <Eyebrow>Interview AI</Eyebrow>
        </Link>
      </header>
      <div className="mt-16 flex justify-center">{children}</div>
    </main>
  );
}

export default async function ReportPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;

  // No auth gate: OSS reads the report through the agent API, which needs no
  // sign-in. (Hosted/multi-tenant deployments add auth as a separate layer.)
  const loaded = await load(id);

  // Still scoring, or still prepping: auto-refresh until terminal. The poller
  // stops after a bounded wait and says so — an indefinite spinner tells the
  // user nothing and hides a stuck pipeline (#67).
  if (loaded.state === "scoring" || loaded.state === "preparing") {
    const preparing = loaded.state === "preparing";
    return (
      <StatusShell>
        <Card className="max-w-md text-center">
          <CardContent className="flex flex-col items-center gap-3 py-10">
            <span
              className="h-7 w-7 animate-spin rounded-full border-2 border-accent border-t-transparent"
              aria-hidden
            />
            <h1 className="font-serif text-2xl text-ink">
              {preparing
                ? "Preparing your interview…"
                : "Scoring your interview…"}
            </h1>
            <p className="max-w-sm text-sm leading-relaxed text-muted">
              {preparing
                ? "Reading your CV and the job description to build your question plan. This page updates automatically."
                : loaded.scoringInProgress
                  ? "Analyzing your answers and generating your report now. This page updates automatically the moment it is ready."
                  : "Your interview finished — queued for scoring now. This page updates automatically the moment your report is ready."}
            </p>
            <ScoringPoll
              sessionId={id}
              stalledMessage={
                preparing
                  ? "Prep is taking longer than expected. It runs on your configured LLM provider — check the agent logs for a failing prep stage, then reload."
                  : "Scoring is taking longer than expected. Check the agent API logs for a failing scoring stage, then reload this page."
              }
            />
          </CardContent>
        </Card>
      </StatusShell>
    );
  }

  // Prepped, but no interview ever ran. This is the state a session sits in
  // when the voice worker never joined the room — the worker is a separate
  // process (`docker compose --profile live up`), and nothing else writes a
  // terminal status. Say that, instead of pretending to score nothing (#67).
  if (loaded.state === "waiting") {
    return (
      <StatusShell>
        <Card className="max-w-md text-center">
          <CardContent className="flex flex-col items-center gap-4 py-10">
            <h1 className="font-serif text-2xl text-ink">
              This interview hasn’t run yet
            </h1>
            <p className="max-w-sm text-sm leading-relaxed text-muted">
              {loaded.role && loaded.company ? (
                <>
                  Your {loaded.role} interview at {loaded.company} is prepped
                  and ready, but no answers were recorded — so there’s nothing
                  to score.{" "}
                </>
              ) : (
                <>
                  This interview is prepped and ready, but no answers were
                  recorded — so there’s nothing to score.{" "}
                </>
              )}
              Join the interview to start it. If you just finished one and are
              seeing this, the voice worker didn’t save a result — it runs as a
              separate process, so check that it’s running and that your LiveKit
              keys are set.
            </p>
            <div className="flex flex-wrap justify-center gap-3">
              <Link
                href={`/interview/${encodeURIComponent(id)}`}
                className={buttonClasses()}
              >
                Join interview
              </Link>
              <Link href="/setup" className={buttonClasses({ variant: "out" })}>
                Start over
              </Link>
            </div>
          </CardContent>
        </Card>
      </StatusShell>
    );
  }

  // No answers captured: honest empty state instead of an all-zeros report.
  if (loaded.state === "empty") {
    return (
      <StatusShell>
        <Card className="max-w-md text-center">
          <CardContent className="flex flex-col items-center gap-4 py-10">
            <h1 className="font-serif text-2xl text-ink">
              No answers recorded
            </h1>
            <p className="max-w-sm text-sm leading-relaxed text-muted">
              {loaded.role && loaded.company ? (
                <>
                  This {loaded.role} interview at {loaded.company} ended before
                  any question was answered, so there’s nothing to score
                  yet.{" "}
                </>
              ) : (
                <>
                  This interview ended before any question was answered, so
                  there’s nothing to score yet.{" "}
                </>
              )}
              Give it another go — answer out loud and we’ll build your report.
            </p>
            <div className="flex flex-wrap justify-center gap-3">
              <Link href="/setup" className={buttonClasses()}>
                Practice again
              </Link>
              <Link href="/" className={buttonClasses({ variant: "out" })}>
                Back home
              </Link>
            </div>
          </CardContent>
        </Card>
      </StatusShell>
    );
  }

  // Session errored — scoring failed before a card was saved. The agent keeps
  // the session's answers, so scoring is retriable; be honest, don't fake zeros.
  if (loaded.state === "error") {
    return (
      <StatusShell>
        <Card className="max-w-md text-center">
          <CardContent className="flex flex-col items-center gap-4 py-10">
            <h1 className="font-serif text-2xl text-ink">
              We couldn’t score this interview
            </h1>
            <p className="max-w-sm text-sm leading-relaxed text-muted">
              Scoring hit a temporary error, so we’re not showing a report
              rather than show inaccurate results. Your answers are saved and
              scoring can be retried — check back here in a few minutes, or
              start another run.
            </p>
            <div className="flex flex-wrap justify-center gap-3">
              <Link
                href={`/report/${encodeURIComponent(id)}`}
                className={buttonClasses()}
              >
                Check again
              </Link>
              <Link href="/setup" className={buttonClasses({ variant: "out" })}>
                Practice again
              </Link>
            </div>
          </CardContent>
        </Card>
      </StatusShell>
    );
  }

  // ready | sample → the full report.
  const { scorecard } = loaded;
  const { questionText, turns } = buildTranscript(loaded);

  return (
    <main className="mx-auto max-w-[920px] px-6 py-12">
      {/* Header */}
      <header className="flex items-center justify-between">
        <Link href="/" className="no-underline">
          <Eyebrow>Interview AI</Eyebrow>
        </Link>
        {loaded.state === "sample" && (
          <Badge variant="outline">Preview (sample data)</Badge>
        )}
      </header>

      <div className="mt-6">
        <h1 className="font-serif text-4xl text-ink">Your interview report</h1>
        <p className="mt-2 max-w-2xl text-[15px] leading-relaxed text-muted">
          {loaded.role && loaded.company ? (
            <>
              {loaded.role} · {loaded.company}.{" "}
            </>
          ) : null}
          {scorecard.summary}
        </p>
      </div>

      {/* Partial (degraded) card: the agent persisted partial results — show
          what succeeded with an honest warning and never mask as full success. */}
      {loaded.degraded && (
        <div className="mt-6 flex items-start gap-2 rounded-[10px] border border-line bg-accent-soft px-3.5 py-2.5 text-[13px] leading-relaxed text-ink-soft">
          <AlertTriangle
            className="mt-0.5 h-4 w-4 shrink-0 text-accent"
            aria-hidden
          />
          <div>
            <span>
              Partial report: part of the detailed scoring or narrative was
              unavailable when this interview was scored. Validated scores are
              preserved — re-run scoring for the complete report.
            </span>
            {loaded.scoringWarnings.length > 0 && (
              <ul className="mt-1.5 list-disc pl-4 text-xs text-muted">
                {loaded.scoringWarnings.map((warning, i) => (
                  <li key={i}>{warning}</li>
                ))}
              </ul>
            )}
          </div>
        </div>
      )}

      {/* Bento: hero + top metrics */}
      <section className="mt-8">
        <ScoreBento scorecard={scorecard} />
      </section>

      {/* Competency radar + strengths/gaps */}
      <section className="mt-4 grid gap-4 lg:grid-cols-5">
        <Card className="lg:col-span-2">
          <CardHeader>
            <CardTitle>Competencies</CardTitle>
            <CardDescription>Scored 0–5 across the rubric.</CardDescription>
          </CardHeader>
          <CardContent className="pb-6">
            <CompetencyChart competencies={scorecard.competency_scores} />
          </CardContent>
        </Card>

        <div className="lg:col-span-3">
          <StrengthsGaps scorecard={scorecard} />
        </div>
      </section>

      {/* Language report + next steps */}
      <section className="mt-4 grid gap-4 md:grid-cols-2">
        <LanguageReportCard report={scorecard.language_report} />
        <Card>
          <CardHeader>
            <CardTitle>Next steps</CardTitle>
            <CardDescription>
              What to drill before your next run.
            </CardDescription>
          </CardHeader>
          <CardContent className="pb-6">
            <ol className="space-y-3">
              {scorecard.next_steps.map((step, i) => (
                <li
                  key={i}
                  className="flex gap-3 text-sm leading-relaxed text-ink-soft"
                >
                  <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-accent-soft font-mono text-[11px] text-accent">
                    {i + 1}
                  </span>
                  <span>{step}</span>
                </li>
              ))}
            </ol>
          </CardContent>
        </Card>
      </section>

      {/* Stronger answers */}
      <section className="mt-4">
        <ModelAnswers
          answers={scorecard.model_answers}
          questionText={questionText}
        />
      </section>

      {/* Transcript */}
      <section className="mt-4">
        <TranscriptSection turns={turns} />
      </section>

      {/* CTA */}
      <section className="mt-4">
        <Card className="bg-accent-soft">
          <CardContent className="flex flex-col items-start gap-4 py-6 sm:flex-row sm:items-center sm:justify-between">
            <div>
              <h2 className="font-serif text-xl text-ink">
                Turn these gaps into a study plan
              </h2>
              <p className="mt-1 text-sm text-muted">
                Your Prep Coach builds focused drills around your weak areas —
                then you run it back.
              </p>
            </div>
            <div className="flex shrink-0 flex-wrap gap-3">
              <Link
                // Pass the session so the Prep Coach builds from THIS report's
                // real scorecard (the sample preview links plain /prep).
                href={
                  loaded.state === "ready"
                    ? `/prep?session=${encodeURIComponent(id)}`
                    : "/prep"
                }
                className={buttonClasses()}
              >
                Coach me on my weak areas
              </Link>
              <Link href="/setup" className={buttonClasses({ variant: "out" })}>
                Practice again
              </Link>
            </div>
          </CardContent>
        </Card>
      </section>
    </main>
  );
}
