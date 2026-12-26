import { describe, expect, it } from "vitest";
import { SAMPLE_INTERVIEW_CONTEXT } from "@deepinterview/shared";
import { resolvePrepLifecycle, SessionViewSchema } from "@/lib/session";

describe("resolvePrepLifecycle", () => {
  it("preserves legacy_unknown when legacy SessionView omits 5.3.1 fields", () => {
    const view = SessionViewSchema.parse({
      session_id: "sess_legacy",
      status: "ready",
      progress: ["cv_analysis", "jd_analysis"],
      prep_warnings: [],
      context: SAMPLE_INTERVIEW_CONTEXT,
      scorecard: null,
    });

    expect(resolvePrepLifecycle(view)).toEqual({
      execution_mode: "legacy_unknown",
      prep_status: "legacy_unknown",
      personalization_status: "legacy_unknown",
      company_status: "legacy_unknown",
      prep_issues: [],
    });
  });

  it("reads explicit real/demo lifecycle and prep_issues accurately", () => {
    const view = SessionViewSchema.parse({
      session_id: "sess_real",
      status: "ready",
      progress: ["cv_analysis", "jd_analysis"],
      prep_warnings: [],
      context: {
        ...SAMPLE_INTERVIEW_CONTEXT,
        execution_mode: "real",
        prep_status: "partial",
        personalization_status: "complete",
        company: {
          ...SAMPLE_INTERVIEW_CONTEXT.company,
          status: "skipped",
        },
        prep_issues: [
          {
            kind: "provider_quota",
            stage: "company_research",
            message: "quota limit",
            retryable: false,
          },
        ],
      },
      scorecard: null,
    });

    expect(resolvePrepLifecycle(view)).toEqual({
      execution_mode: "real",
      prep_status: "partial",
      personalization_status: "complete",
      company_status: "skipped",
      prep_issues: [
        {
          kind: "provider_quota",
          stage: "company_research",
          message: "quota limit",
          retryable: false,
        },
      ],
    });
  });
});
