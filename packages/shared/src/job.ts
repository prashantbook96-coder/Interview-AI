import { z } from "zod";
import { JdExtractionStatusSchema, SenioritySchema } from "./primitives";

export const JobEvidenceSchema = z.object({
  section: z.string().nullable().optional(),
  quote: z.string(),
  confidence: z.enum(["explicit", "uncertain"]).optional(),
});
export type JobEvidence = z.infer<typeof JobEvidenceSchema>;

export const JobSpecSchema = z.object({
  title: z.string(),
  company_name: z.string(),
  location: z.string().nullable().default(null),
  seniority: SenioritySchema,
  must_have: z.array(z.string()),
  nice_to_have: z.array(z.string()),
  responsibilities: z.array(z.string()),
  tech_stack: z.array(z.string()),
  raw_text: z.string(),
  qualifications: z.array(z.string()).optional(),
  evidence: z.array(JobEvidenceSchema).optional(),
  extraction_status: JdExtractionStatusSchema.optional(),
});
export type JobSpec = z.infer<typeof JobSpecSchema>;
