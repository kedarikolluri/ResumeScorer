export interface HealthResponse {
  status: string;
  database_configured: boolean;
  llm_configured: boolean;
  llm_provider: string | null;
  llm_primary_provider?: string | null;
  llm_fallback_provider?: string | null;
  llm_fallback_configured?: boolean;
  max_jobs_per_session: number;
  max_pdf_bytes: number;
  max_resume_chars: number;
  max_jd_chars: number;
}

export interface SuggestionItem {
  suggestion: string;
  cited_line: string;
}

export interface MissingSkillGuidanceItem {
  skill: string;
  message: string;
}

export interface MatchResponse {
  match_score: number;
  skill_score: number | null;
  embedding_score: number | null;
  matched_skills: string[];
  missing_skills: string[];
  supporting_lines: Record<string, string[]>;
  suggestions: SuggestionItem[] | null;
  missing_skill_guidance: MissingSkillGuidanceItem[] | null;
  suggestions_provider: string | null;
  suggestions_notice?: string | null;
  discarded_suggestions_count: number;
}

export interface JobResponse {
  id: string;
  title: string;
  description: string;
  chunk_count: number;
  created_at: string;
}

export interface JobListResponse {
  jobs: JobResponse[];
  count: number;
  max_jobs_per_session: number;
}

export interface DeleteJobResponse {
  deleted: boolean;
  id: string;
}

export interface RankedJobResult {
  job: JobResponse;
  match: MatchResponse;
}

export interface RankJobsResponse {
  results: RankedJobResult[];
  total_jobs_ranked: number;
}

export interface MatchRequestOptions {
  resume: File;
  jobDescription: string;
  skillWeight: number;
  includeSuggestions: boolean;
  llmConsent: boolean;
}

export interface RankRequestOptions {
  resume: File;
  skillWeight: number;
  includeSuggestions: boolean;
  llmConsent: boolean;
}
