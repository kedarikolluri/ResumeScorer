import { useCallback, useEffect, useId, useMemo, useState } from "react";
import type { ChangeEvent, FormEvent } from "react";
import {
  ApiError,
  createJob,
  deleteJob,
  fetchHealth,
  listJobs,
  matchResume,
  rankSavedJobs,
} from "./api";
import { MatchResultsCard } from "./components/MatchResultsCard";
import { getOrCreateSessionId } from "./session";
import type { HealthResponse, JobResponse, MatchResponse, RankedJobResult } from "./types";

type ActiveTab = "single" | "saved";

const DEFAULT_MAX_PDF_BYTES = 5 * 1024 * 1024;
const DEFAULT_MAX_JD_CHARS = 30000;
const DEFAULT_MAX_JOBS_PER_SESSION = 20;
const MAX_JOB_TITLE_CHARS = 200;
const DEFAULT_SKILL_WEIGHT = 0.6;

const LLM_PRIVACY_NOTICE =
  "Optional: Enabling suggestions sends your resume text (with emails, phone numbers, and links removed) and the job description to NVIDIA (primary LLM provider) and, if NVIDIA is unavailable, to Groq (fallback LLM provider). Your resume is never stored. Leave unchecked to keep matching local.";

function validatePdfFile(file: File | null, maxBytes: number): string | null {
  if (!file) {
    return "Please upload a PDF file (.pdf only).";
  }
  const hasPdfExtension = file.name.toLowerCase().endsWith(".pdf");
  const hasValidMime = file.type === "" || file.type === "application/pdf";
  if (!hasPdfExtension || !hasValidMime) {
    return "Please upload a PDF file (.pdf only).";
  }
  if (file.size > maxBytes) {
    const maxMb = Math.round(maxBytes / (1024 * 1024));
    return `PDF file exceeds the ${maxMb} MB limit.`;
  }
  return null;
}

function validateJobDescription(text: string, maxChars: number): string | null {
  if (!text.trim()) {
    return "Please enter a job description.";
  }
  if (text.length > maxChars) {
    return `Job description exceeds the ${maxChars.toLocaleString()} character limit.`;
  }
  return null;
}

function extractErrorMessage(err: unknown): string {
  if (err instanceof ApiError) {
    return err.message;
  }
  if (err instanceof Error && err.message) {
    return err.message;
  }
  return "An unexpected error occurred. Please try again.";
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function previewDescription(text: string, limit = 160): string {
  const normalized = text.replace(/\s+/g, " ").trim();
  if (normalized.length <= limit) return normalized;
  return `${normalized.slice(0, limit)}…`;
}

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("single");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [sessionId] = useState<string>(() => getOrCreateSessionId());

  // Single match state
  const [singleFile, setSingleFile] = useState<File | null>(null);
  const [singleFileError, setSingleFileError] = useState<string | null>(null);
  const [jobDescription, setJobDescription] = useState("");
  const [singleSkillWeight, setSingleSkillWeight] = useState<number>(DEFAULT_SKILL_WEIGHT);
  const [singleIncludeSuggestions, setSingleIncludeSuggestions] = useState(false);
  const [singleError, setSingleError] = useState<string | null>(null);
  const [singleLoading, setSingleLoading] = useState(false);
  const [singleResult, setSingleResult] = useState<MatchResponse | null>(null);

  // Saved jobs state
  const [jobs, setJobs] = useState<JobResponse[]>([]);
  const [jobsCount, setJobsCount] = useState(0);
  const [jobsLoading, setJobsLoading] = useState(false);
  const [jobsError, setJobsError] = useState<string | null>(null);
  const [newJobTitle, setNewJobTitle] = useState("");
  const [newJobDescription, setNewJobDescription] = useState("");
  const [savingJob, setSavingJob] = useState(false);
  const [deletingJobId, setDeletingJobId] = useState<string | null>(null);

  // Rank saved jobs state
  const [rankFile, setRankFile] = useState<File | null>(null);
  const [rankFileError, setRankFileError] = useState<string | null>(null);
  const [rankSkillWeight, setRankSkillWeight] = useState<number>(DEFAULT_SKILL_WEIGHT);
  const [rankIncludeSuggestions, setRankIncludeSuggestions] = useState(false);
  const [rankLoading, setRankLoading] = useState(false);
  const [rankError, setRankError] = useState<string | null>(null);
  const [rankedResults, setRankedResults] = useState<RankedJobResult[] | null>(null);

  const singleFileId = useId();
  const singleJdId = useId();
  const singleWeightId = useId();
  const singleSuggestId = useId();
  const jobTitleId = useId();
  const jobDescId = useId();
  const rankFileId = useId();
  const rankWeightId = useId();
  const rankSuggestId = useId();

  const maxPdfBytes = health?.max_pdf_bytes ?? DEFAULT_MAX_PDF_BYTES;
  const maxJdChars = health?.max_jd_chars ?? DEFAULT_MAX_JD_CHARS;
  const maxJobsPerSession = health?.max_jobs_per_session ?? DEFAULT_MAX_JOBS_PER_SESSION;
  const databaseConfigured = health ? health.database_configured : true;

  useEffect(() => {
    let active = true;
    fetchHealth()
      .then((data) => {
        if (active) setHealth(data);
      })
      .catch(() => {
        // Keep safe client defaults if /api/health is unreachable.
      });
    return () => {
      active = false;
    };
  }, []);

  const loadSavedJobs = useCallback(async () => {
    setJobsLoading(true);
    setJobsError(null);
    try {
      const data = await listJobs();
      setJobs(data.jobs);
      setJobsCount(data.count);
      if (data.max_jobs_per_session) {
        setHealth((prev) =>
          prev ? { ...prev, max_jobs_per_session: data.max_jobs_per_session } : prev,
        );
      }
    } catch (err) {
      setJobsError(extractErrorMessage(err));
    } finally {
      setJobsLoading(false);
    }
  }, []);

  useEffect(() => {
    if (activeTab === "saved" && databaseConfigured) {
      void loadSavedJobs();
    }
  }, [activeTab, databaseConfigured, loadSavedJobs]);

  const sortedRankedResults = useMemo(() => {
    if (!rankedResults) return null;
    return [...rankedResults].sort((a, b) => b.match.match_score - a.match.match_score);
  }, [rankedResults]);

  function handleSingleFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0] ?? null;
    if (!file) {
      setSingleFile(null);
      setSingleFileError(null);
      return;
    }
    const validationError = validatePdfFile(file, maxPdfBytes);
    if (validationError) {
      setSingleFile(null);
      setSingleFileError(validationError);
      setSingleError(null);
      event.target.value = "";
      return;
    }
    setSingleFile(file);
    setSingleFileError(null);
    setSingleError(null);
  }

  async function handleSingleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setSingleError(null);

    const fileError = validatePdfFile(singleFile, maxPdfBytes);
    if (fileError) {
      setSingleFileError(fileError);
      return;
    }

    const jdError = validateJobDescription(jobDescription, maxJdChars);
    if (jdError) {
      setSingleError(jdError);
      return;
    }

    setSingleLoading(true);
    setSingleResult(null);
    try {
      const response = await matchResume({
        resume: singleFile!,
        jobDescription,
        skillWeight: singleSkillWeight,
        includeSuggestions: singleIncludeSuggestions,
        llmConsent: singleIncludeSuggestions,
      });
      setSingleResult(response);
    } catch (err) {
      setSingleError(extractErrorMessage(err));
    } finally {
      setSingleLoading(false);
    }
  }

  async function handleSaveJob(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setJobsError(null);

    const trimmedTitle = newJobTitle.trim();
    if (!trimmedTitle) {
      setJobsError("Please enter a job title.");
      return;
    }
    if (trimmedTitle.length > MAX_JOB_TITLE_CHARS) {
      setJobsError(`Job title exceeds the ${MAX_JOB_TITLE_CHARS} character limit.`);
      return;
    }

    const descError = validateJobDescription(newJobDescription, maxJdChars);
    if (descError) {
      setJobsError(descError);
      return;
    }

    setSavingJob(true);
    try {
      const created = await createJob(trimmedTitle, newJobDescription);
      setJobs((prev) => [created, ...prev]);
      setJobsCount((prev) => prev + 1);
      setNewJobTitle("");
      setNewJobDescription("");
    } catch (err) {
      setJobsError(extractErrorMessage(err));
    } finally {
      setSavingJob(false);
    }
  }

  async function handleDeleteJob(jobId: string) {
    setJobsError(null);
    setDeletingJobId(jobId);
    try {
      await deleteJob(jobId);
      setJobs((prev) => prev.filter((job) => job.id !== jobId));
      setJobsCount((prev) => Math.max(0, prev - 1));
      setRankedResults((prev) =>
        prev ? prev.filter((item) => item.job.id !== jobId) : prev,
      );
    } catch (err) {
      setJobsError(extractErrorMessage(err));
    } finally {
      setDeletingJobId(null);
    }
  }

  function handleRankFileChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0] ?? null;
    if (!file) {
      setRankFile(null);
      setRankFileError(null);
      return;
    }
    const validationError = validatePdfFile(file, maxPdfBytes);
    if (validationError) {
      setRankFile(null);
      setRankFileError(validationError);
      setRankError(null);
      event.target.value = "";
      return;
    }
    setRankFile(file);
    setRankFileError(null);
    setRankError(null);
  }

  async function handleRankSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setRankError(null);

    const fileError = validatePdfFile(rankFile, maxPdfBytes);
    if (fileError) {
      setRankFileError(fileError);
      return;
    }

    setRankLoading(true);
    setRankedResults(null);
    try {
      const response = await rankSavedJobs({
        resume: rankFile!,
        skillWeight: rankSkillWeight,
        includeSuggestions: rankIncludeSuggestions,
        llmConsent: rankIncludeSuggestions,
      });
      setRankedResults(response.results);
    } catch (err) {
      setRankError(extractErrorMessage(err));
    } finally {
      setRankLoading(false);
    }
  }

  const singleSkillPct = Math.round(singleSkillWeight * 100);
  const rankSkillPct = Math.round(rankSkillWeight * 100);

  return (
    <div className="app-shell">
      <header className="app-header">
        <div className="header-inner">
          <div className="header-top">
            <div>
              <h1 className="app-title">Resume &amp; Job Matcher</h1>
              <p className="app-subtitle">
                Grounded skill matching backed by verbatim resume lines.
              </p>
            </div>
            <div className="privacy-pill" aria-label="Privacy summary">
              No accounts needed · Private session ID · Resumes are never stored
            </div>
          </div>

          <nav className="tab-nav" aria-label="Primary">
            <button
              type="button"
              className={`tab-button ${activeTab === "single" ? "active" : ""}`}
              aria-current={activeTab === "single" ? "page" : undefined}
              onClick={() => setActiveTab("single")}
            >
              Match Single Job
            </button>
            <button
              type="button"
              className={`tab-button ${activeTab === "saved" ? "active" : ""}`}
              aria-current={activeTab === "saved" ? "page" : undefined}
              onClick={() => setActiveTab("saved")}
            >
              Saved Jobs &amp; Rank
            </button>
          </nav>
        </div>
      </header>

      <main className="app-main">
        {activeTab === "single" ? (
          <>
            <section className="card" aria-labelledby="single-match-heading">
              <h2 id="single-match-heading" className="card-title">
                Match a Resume to a Job Description
              </h2>
              <p className="card-description">
                Upload a PDF resume and paste a job description to see your score, matched skills
                with supporting lines, and missing skills.
              </p>

              <form className="form-grid" onSubmit={handleSingleSubmit} noValidate>
                <div className="field-group">
                  <div className="field-header">
                    <label htmlFor={singleFileId} className="field-label">
                      Resume (PDF only)
                    </label>
                    <span className="field-hint">
                      Max {Math.round(maxPdfBytes / (1024 * 1024))} MB
                    </span>
                  </div>
                  <input
                    id={singleFileId}
                    type="file"
                    accept=".pdf,application/pdf"
                    className="file-input"
                    onChange={handleSingleFileChange}
                    aria-invalid={Boolean(singleFileError)}
                  />
                  {singleFile && !singleFileError && (
                    <span className="file-meta">
                      Selected: {singleFile.name} ({formatBytes(singleFile.size)})
                    </span>
                  )}
                  {singleFileError && (
                    <div className="alert alert-error" role="alert">
                      {singleFileError}
                    </div>
                  )}
                </div>

                <div className="field-group">
                  <div className="field-header">
                    <label htmlFor={singleJdId} className="field-label">
                      Job Description
                    </label>
                    <span
                      className={`char-counter ${
                        jobDescription.length > maxJdChars ? "over-limit" : ""
                      }`}
                      aria-live="polite"
                    >
                      {jobDescription.length.toLocaleString()} / {maxJdChars.toLocaleString()}
                    </span>
                  </div>
                  <textarea
                    id={singleJdId}
                    className="text-area"
                    value={jobDescription}
                    onChange={(e) => {
                      setJobDescription(e.target.value);
                      if (singleError) setSingleError(null);
                    }}
                    placeholder="Paste the full job description here..."
                  />
                </div>

                <div className="field-group">
                  <div className="field-header">
                    <label htmlFor={singleWeightId} className="field-label">
                      Skill Weight
                    </label>
                    <span className="weight-badge">
                      {singleSkillWeight.toFixed(2)} ({singleSkillPct}% skill overlap /{" "}
                      {100 - singleSkillPct}% embedding similarity)
                    </span>
                  </div>
                  <div className="range-row">
                    <input
                      id={singleWeightId}
                      type="range"
                      min="0"
                      max="1"
                      step="0.05"
                      value={singleSkillWeight}
                      onChange={(e) => setSingleSkillWeight(parseFloat(e.target.value))}
                      className="range-input"
                    />
                  </div>
                </div>

                <fieldset className="privacy-fieldset">
                  <legend>Optional LLM Suggestions</legend>
                  <label htmlFor={singleSuggestId} className="checkbox-label">
                    <input
                      id={singleSuggestId}
                      type="checkbox"
                      checked={singleIncludeSuggestions}
                      onChange={(e) => setSingleIncludeSuggestions(e.target.checked)}
                    />
                    <span>Include grounded suggestions from external LLM</span>
                  </label>
                  <p className="privacy-notice">{LLM_PRIVACY_NOTICE}</p>
                </fieldset>

                {singleError && (
                  <div className="alert alert-error" role="alert">
                    {singleError}
                  </div>
                )}

                <div className="button-row">
                  <button type="submit" className="btn btn-primary" disabled={singleLoading}>
                    {singleLoading ? "Matching..." : "Match Resume"}
                  </button>
                </div>
              </form>
            </section>

            {singleResult && <MatchResultsCard result={singleResult} title="Match Results" />}
          </>
        ) : (
          <div className="saved-layout">
            {!databaseConfigured && (
              <div className="alert alert-warning" role="alert">
                Saved jobs are unavailable because the backend database is not configured
                (<code>database_configured: false</code>). You can still use the Match Single Job
                tab without a database.
              </div>
            )}

            <section className="card" aria-labelledby="save-job-heading">
              <div className="saved-jobs-header">
                <h2 id="save-job-heading" className="card-title">
                  Save a Job Description
                </h2>
                <span className="cap-badge" aria-label="Saved jobs count">
                  {jobsCount} / {maxJobsPerSession} saved
                </span>
              </div>
              <p className="card-description">
                Save job descriptions to your private browser session so you can rank them against
                any PDF resume.
              </p>

              <form className="form-grid" onSubmit={handleSaveJob} noValidate>
                <div className="field-group">
                  <div className="field-header">
                    <label htmlFor={jobTitleId} className="field-label">
                      Job Title
                    </label>
                    <span className="char-counter">
                      {newJobTitle.length} / {MAX_JOB_TITLE_CHARS}
                    </span>
                  </div>
                  <input
                    id={jobTitleId}
                    type="text"
                    className="text-input"
                    maxLength={MAX_JOB_TITLE_CHARS}
                    value={newJobTitle}
                    onChange={(e) => setNewJobTitle(e.target.value)}
                    placeholder="e.g., Senior Backend Engineer"
                    disabled={!databaseConfigured}
                  />
                </div>

                <div className="field-group">
                  <div className="field-header">
                    <label htmlFor={jobDescId} className="field-label">
                      Job Description
                    </label>
                    <span
                      className={`char-counter ${
                        newJobDescription.length > maxJdChars ? "over-limit" : ""
                      }`}
                    >
                      {newJobDescription.length.toLocaleString()} / {maxJdChars.toLocaleString()}
                    </span>
                  </div>
                  <textarea
                    id={jobDescId}
                    className="text-area"
                    value={newJobDescription}
                    onChange={(e) => setNewJobDescription(e.target.value)}
                    placeholder="Paste the job description to save..."
                    disabled={!databaseConfigured}
                  />
                </div>

                {jobsError && (
                  <div className="alert alert-error" role="alert">
                    {jobsError}
                  </div>
                )}

                <div className="button-row">
                  <button
                    type="submit"
                    className="btn btn-primary"
                    disabled={!databaseConfigured || savingJob}
                  >
                    {savingJob ? "Saving..." : "Save Job"}
                  </button>
                </div>
              </form>
            </section>

            <section className="card" aria-labelledby="saved-jobs-list-heading">
              <div className="saved-jobs-header">
                <h2 id="saved-jobs-list-heading" className="card-title">
                  Saved Jobs
                </h2>
                <span className="cap-badge">
                  {jobsCount} / {maxJobsPerSession}
                </span>
              </div>

              {!databaseConfigured ? (
                <p className="empty-state">Database storage is disabled.</p>
              ) : jobsLoading ? (
                <p className="empty-state">Loading saved jobs...</p>
              ) : jobs.length === 0 ? (
                <p className="empty-state">
                  No jobs saved yet. Add a job description above to start ranking.
                </p>
              ) : (
                <ul className="jobs-list">
                  {jobs.map((job) => (
                    <li key={job.id} className="job-row">
                      <div className="job-row-main">
                        <h3 className="job-row-title">{job.title}</h3>
                        <p className="job-row-meta">
                          {job.chunk_count} {job.chunk_count === 1 ? "chunk" : "chunks"}
                        </p>
                        <p className="job-row-preview">{previewDescription(job.description)}</p>
                      </div>
                      <button
                        type="button"
                        className="btn btn-danger"
                        onClick={() => void handleDeleteJob(job.id)}
                        disabled={deletingJobId === job.id}
                        aria-label={`Delete ${job.title}`}
                      >
                        {deletingJobId === job.id ? "Deleting..." : "Delete"}
                      </button>
                    </li>
                  ))}
                </ul>
              )}
            </section>

            <section className="card" aria-labelledby="rank-jobs-heading">
              <h2 id="rank-jobs-heading" className="card-title">
                Rank Saved Jobs
              </h2>
              <p className="card-description">
                Upload a PDF resume to score and rank all saved jobs from highest to lowest match.
              </p>

              <form className="form-grid" onSubmit={handleRankSubmit} noValidate>
                <div className="field-group">
                  <div className="field-header">
                    <label htmlFor={rankFileId} className="field-label">
                      Resume for Ranking (PDF only)
                    </label>
                    <span className="field-hint">
                      Max {Math.round(maxPdfBytes / (1024 * 1024))} MB
                    </span>
                  </div>
                  <input
                    id={rankFileId}
                    type="file"
                    accept=".pdf,application/pdf"
                    className="file-input"
                    onChange={handleRankFileChange}
                    aria-invalid={Boolean(rankFileError)}
                    disabled={!databaseConfigured}
                  />
                  {rankFile && !rankFileError && (
                    <span className="file-meta">
                      Selected: {rankFile.name} ({formatBytes(rankFile.size)})
                    </span>
                  )}
                  {rankFileError && (
                    <div className="alert alert-error" role="alert">
                      {rankFileError}
                    </div>
                  )}
                </div>

                <div className="field-group">
                  <div className="field-header">
                    <label htmlFor={rankWeightId} className="field-label">
                      Skill Weight
                    </label>
                    <span className="weight-badge">
                      {rankSkillWeight.toFixed(2)} ({rankSkillPct}% skill overlap /{" "}
                      {100 - rankSkillPct}% embedding similarity)
                    </span>
                  </div>
                  <div className="range-row">
                    <input
                      id={rankWeightId}
                      type="range"
                      min="0"
                      max="1"
                      step="0.05"
                      value={rankSkillWeight}
                      onChange={(e) => setRankSkillWeight(parseFloat(e.target.value))}
                      className="range-input"
                      disabled={!databaseConfigured}
                    />
                  </div>
                </div>

                <fieldset className="privacy-fieldset">
                  <legend>Optional LLM Suggestions</legend>
                  <label htmlFor={rankSuggestId} className="checkbox-label">
                    <input
                      id={rankSuggestId}
                      type="checkbox"
                      checked={rankIncludeSuggestions}
                      onChange={(e) => setRankIncludeSuggestions(e.target.checked)}
                      disabled={!databaseConfigured}
                    />
                    <span>Include grounded suggestions from external LLM</span>
                  </label>
                  <p className="privacy-notice">{LLM_PRIVACY_NOTICE}</p>
                </fieldset>

                {rankError && (
                  <div className="alert alert-error" role="alert">
                    {rankError}
                  </div>
                )}

                <div className="button-row">
                  <button
                    type="submit"
                    className="btn btn-primary"
                    disabled={!databaseConfigured || rankLoading}
                  >
                    {rankLoading ? "Ranking..." : "Rank Saved Jobs"}
                  </button>
                </div>
              </form>
            </section>

            {sortedRankedResults && (
              <section className="ranked-results" aria-label="Ranked Job Results">
                {sortedRankedResults.length === 0 ? (
                  <div className="alert alert-info">
                    No saved jobs were available to rank.
                  </div>
                ) : (
                  sortedRankedResults.map((entry, idx) => (
                    <MatchResultsCard
                      key={entry.job.id}
                      rank={idx + 1}
                      title={entry.job.title}
                      result={entry.match}
                    />
                  ))
                )}
              </section>
            )}
          </div>
        )}
      </main>

      <footer className="app-footer">
        No accounts needed · Each browser uses a private session ID ({sessionId.slice(0, 8)}…) ·
        Resumes are never stored.
      </footer>
    </div>
  );
}
