import { z } from "zod";
import { CandidateSenioritySchema, ProvenanceSourceSchema } from "./primitives";

export const ProjectSchema = z.object({
  name: z.string(),
  description: z.string(),
  tech: z.array(z.string()),
  source: ProvenanceSourceSchema.nullable().optional(),
  evidence: z.string().nullable().optional(),
});
export type Project = z.infer<typeof ProjectSchema>;

export const EducationSchema = z.object({
  institution: z.string(),
  degree: z.string(),
  field: z.string().nullable().default(null),
  year: z.number().int().nullable().default(null),
  source: ProvenanceSourceSchema.nullable().optional(),
  evidence: z.string().nullable().optional(),
});
export type Education = z.infer<typeof EducationSchema>;

export const CandidateSkillSchema = z.object({
  name: z.string(),
  source: ProvenanceSourceSchema.nullable().optional(),
  evidence: z.string().nullable().optional(),
});
export type CandidateSkill = z.infer<typeof CandidateSkillSchema>;

export const CandidateProfileInputSchema = z.object({
  name: z.string().nullable().optional(),
  headline: z.string().nullable().optional(),
  summary: z.string().nullable().optional(),
  years_experience: z.number().int().nullable().optional(),
  seniority: CandidateSenioritySchema.nullable().optional(),
  skills: z.array(z.string()).optional(),
  projects: z.array(ProjectSchema).optional(),
  achievements: z.array(z.string()).optional(),
  education: z.array(EducationSchema).optional(),
  spoken_languages: z.array(z.string()).optional(),
  links: z.array(z.string()).optional(),
  confirmed_fields: z.array(z.string()).optional(),
});
export type CandidateProfileInput = z.infer<typeof CandidateProfileInputSchema>;

export const CandidateProfileSchema = z.object({
  name: z.string(),
  headline: z.string(),
  summary_120w: z.string(),
  years_experience: z.number().int().nullable(),
  seniority: CandidateSenioritySchema,
  skills: z.array(z.string()),
  projects: z.array(ProjectSchema),
  achievements: z.array(z.string()),
  education: z.array(EducationSchema),
  spoken_languages: z.array(z.string()),
  links: z.array(z.string()).default([]),
  skill_items: z.array(CandidateSkillSchema).optional(),
  is_minimal_profile: z.boolean().optional(),
  field_provenance: z
    .record(z.string(), ProvenanceSourceSchema)
    .optional(),
  evidence_refs: z.record(z.string(), z.string()).optional(),
});
export type CandidateProfile = z.infer<typeof CandidateProfileSchema>;
