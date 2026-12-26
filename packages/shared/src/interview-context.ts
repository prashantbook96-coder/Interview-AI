import { z } from "zod";
import { AnswerRecordSchema } from "./answer";
import { CandidateProfileSchema } from "./candidate";
import { CompanyIntelSchema } from "./company";
import { GapAnalysisSchema } from "./gap";
import { JobSpecSchema } from "./job";
import {
  PersistedExecutionModeSchema,
  PersonalizationStatusSchema,
  PrepIssueSchema,
  PrepStatusSchema,
} from "./primitives";
import { QuestionPlanSchema } from "./question";
import { ScoreCardSchema } from "./score";

export const InterviewContextSchema = z.object({
  session_id: z.string(),
  candidate: CandidateProfileSchema,
  job: JobSpecSchema,
  company: CompanyIntelSchema,
  gap: GapAnalysisSchema,
  plan: QuestionPlanSchema,
  cursor: z.number().int().default(0),
  answers: z.array(AnswerRecordSchema).default([]),
  scorecard: ScoreCardSchema.nullable().default(null),
  execution_mode: PersistedExecutionModeSchema.optional(),
  prep_status: PrepStatusSchema.optional(),
  personalization_status: PersonalizationStatusSchema.optional(),
  prep_issues: z.array(PrepIssueSchema).optional(),
  minimal_profile: z.boolean().optional(),
});
export type InterviewContext = z.infer<typeof InterviewContextSchema>;
