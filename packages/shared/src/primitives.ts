import { z } from "zod";

export const LANGUAGES = [
  "en",
  "vi",
  "es",
  "zh",
  "hi",
  "id",
  "pt",
  "fr",
  "de",
  "ja",
] as const;
export const LanguageSchema = z.enum(LANGUAGES);
export type Language = z.infer<typeof LanguageSchema>;

export const LocalizedTextSchema = z
  .record(z.string(), z.string())
  .refine((v) => typeof v.en === "string" && v.en.length > 0, {
    message: "LocalizedText must include a non-empty 'en' entry",
  })
  .refine(
    (v) =>
      Object.keys(v).every((k) => (LANGUAGES as readonly string[]).includes(k)),
    {
      message: "LocalizedText contains an unsupported language key",
    },
  );
export type LocalizedText = z.infer<typeof LocalizedTextSchema>;

export const SectionSchema = z.enum([
  "intro",
  "behavioral",
  "technical",
  "coding",
  "wrap",
]);
export type Section = z.infer<typeof SectionSchema>;

export const SenioritySchema = z.enum([
  "intern",
  "junior",
  "mid",
  "senior",
  "staff",
  "principal",
]);
export type Seniority = z.infer<typeof SenioritySchema>;

export const MasteryLevelSchema = z.enum([
  "weak",
  "developing",
  "solid",
  "strong",
]);
export type MasteryLevel = z.infer<typeof MasteryLevelSchema>;

export const LanguageModeSchema = z.object({
  primary: LanguageSchema,
  mixed: z.boolean(),
});
export type LanguageMode = z.infer<typeof LanguageModeSchema>;

export const ExecutionModeSchema = z.enum(["real", "demo"]);
export type ExecutionMode = z.infer<typeof ExecutionModeSchema>;

export const PersistedExecutionModeSchema = z.enum([
  "real",
  "demo",
  "legacy_unknown",
]);
export type PersistedExecutionMode = z.infer<
  typeof PersistedExecutionModeSchema
>;

export const ProvenanceSourceSchema = z.enum([
  "candidate_provided",
  "ai_extracted",
  "candidate_confirmed",
]);
export type ProvenanceSource = z.infer<typeof ProvenanceSourceSchema>;

export const CandidateSenioritySchema = z.enum([
  "intern",
  "junior",
  "mid",
  "senior",
  "staff",
  "principal",
  "unknown",
]);
export type CandidateSeniority = z.infer<typeof CandidateSenioritySchema>;

export const PrepStatusSchema = z.enum([
  "pending",
  "complete",
  "partial",
  "failed",
  "rejected",
  "demo",
  "legacy_unknown",
]);
export type PrepStatus = z.infer<typeof PrepStatusSchema>;

export const PersonalizationStatusSchema = z.enum([
  "complete",
  "partial",
  "none",
  "legacy_unknown",
]);
export type PersonalizationStatus = z.infer<typeof PersonalizationStatusSchema>;

export const CompanyResearchStatusSchema = z.enum([
  "pending",
  "ok",
  "skipped",
  "unavailable",
  "failed",
  "legacy_unknown",
]);
export type CompanyResearchStatus = z.infer<typeof CompanyResearchStatusSchema>;

export const JdExtractionStatusSchema = z.enum([
  "complete",
  "partial",
  "failed",
  "legacy_unknown",
]);
export type JdExtractionStatus = z.infer<typeof JdExtractionStatusSchema>;

export const PrepIssueKindSchema = z.enum([
  "input_warning",
  "input_missing",
  "provider_quota",
  "provider_unavailable",
  "provider_mock_blocked",
  "extraction_partial",
]);
export type PrepIssueKind = z.infer<typeof PrepIssueKindSchema>;

export const PrepIssueSchema = z.object({
  kind: PrepIssueKindSchema,
  stage: z.string(),
  message: z.string(),
  retryable: z.boolean().optional(),
});
export type PrepIssue = z.infer<typeof PrepIssueSchema>;
export const PrepIssuesSchema = z.array(PrepIssueSchema);
