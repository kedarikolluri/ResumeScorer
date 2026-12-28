import { useEffect, useId, useState, type ChangeEvent, type FormEvent } from "react";
import type { JobResponse, RankedJobResult } from "../types";
import { TrashIcon, UploadIcon } from "./Icons";
import { MatchBreakdown, ScoreBars } from "./MatchBreakdown";
import { PRIVACY_COPY } from "./MatchView";
import { formatScore } from "./ScoreRing";

export function getRankScoreBand(score: number): "high" | "mid" | "low" {
  if (score >= 65) return "high";
  if (score >= 45) return "mid";
  return "low";
}

function previewDescription(text: string, limit = 160): string {
  const normalized = text.replace(/\s+/g, " ").trim();
  if (normalized.length <= limit) return normalized;
  return `${normalized.slice(0, limit)}…`;
}

export interface SavedJobsViewProps {
  databaseConfigured: boolean;
  jobs: JobResponse[];
  jobsCount: number;
  maxJobsPerSession: number;
  jobsLoading: boolean;
  jobsError: string | null;
  newJobTitle: string;
  maxJobTitleChars: number;
  newJobDescription: string;
  maxJdChars: number;
  savingJob: boolean;
  deletingJobId: string | null;
  rankFile: File | null;
  rankFileError: string | null;
  rankSkillWeight: number;
  rankIncludeSuggestions: boolean;
  rankLoading: boolean;
  rankError: string | null;
  sortedRankedResults: RankedJobResult[] | null;
  onNewJobTitleChange: (value: string) => void;
  onNewJobDescriptionChange: (value: string) => void;
  onSaveJob: (event: FormEvent<HTMLFormElement>) => void;
  onDeleteJob: (jobId: string) => void;
  onRankFileChange: (event: ChangeEvent<HTMLInputElement>) => void;
  onRankSkillWeightChange: (value: number) => void;
  onRankIncludeSuggestionsChange: (checked: boolean) => void;
  onRankSubmit: (event: FormEvent<HTMLFormElement>) => void;
}

export function SavedJobsView({
  databaseConfigured,
  jobs,
  jobsCount,
  maxJobsPerSession,
  jobsLoading,
  jobsError,
  newJobTitle,
  maxJobTitleChars,
  newJobDescription,
  maxJdChars,
  savingJob,
  deletingJobId,
  rankFile,
  rankFileError,
  rankSkillWeight,
  rankIncludeSuggestions,
  rankLoading,
  rankError,
  sortedRankedResults,
  onNewJobTitleChange,
  onNewJobDescriptionChange,
  onSaveJob,
  onDeleteJob,
  onRankFileChange,
  onRankSkillWeightChange,
  onRankIncludeSuggestionsChange,
  onRankSubmit,
}: SavedJobsViewProps) {
  const jobTitleId = useId();
  const jobDescId = useId();
  const rankFileId = useId();
  const rankWeightId = useId();
  const rankSuggestId = useId();

  const [expandedIds, setExpandedIds] = useState<Set<string>>(() => new Set());

  useEffect(() => {
    if (!sortedRankedResults) {
      setExpandedIds(new Set());
      return;
    }
    const autoExpanded = new Set<string>();
    for (const entry of sortedRankedResults) {
      const hasSuggestions =
        Array.isArray(entry.match.suggestions) && entry.match.suggestions.length > 0;
      const hasNotice =
        typeof entry.match.suggestions_notice === "string" &&
        entry.match.suggestions_notice.trim().length > 0;
      if (hasSuggestions || hasNotice) {
        autoExpanded.add(entry.job.id);
      }
    }
    setExpandedIds(autoExpanded);
  }, [sortedRankedResults]);

  function toggleExpanded(jobId: string) {
    setExpandedIds((prev) => {
      const next = new Set(prev);
      if (next.has(jobId)) {
        next.delete(jobId);
      } else {
        next.add(jobId);
      }
      return next;
    });
  }

  const rankSkillPct = Math.round(rankSkillWeight * 100);

  return (
    <>
      <h1 className="saved-title">Your job wishlist</h1>

      {!databaseConfigured && (
        <div className="alert alert-warning" role="alert">
          Saved jobs are unavailable because the backend database is not configured (
          <code>database_configured: false</code>). You can still use the Match one job tab without
          a database.
        </div>
      )}

      <div className="saved-grid">
        <section className="add-job-card" aria-labelledby="save-job-heading">
          <form
            onSubmit={onSaveJob}
            noValidate
            style={{ display: "flex", flexDirection: "column", gap: "14px" }}
          >
            <div className="section-label-row">
              <h2 id="save-job-heading" className="card-heading">
                Add a job
              </h2>
              <span className="cap-badge" aria-label="Saved jobs count">
                {jobsCount} / {maxJobsPerSession} saved
              </span>
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
              <div className="section-label-row">
                <label htmlFor={jobTitleId} className="char-counter">
                  Job title
                </label>
                <span className="char-counter">
                  {newJobTitle.length} / {maxJobTitleChars}
                </span>
              </div>
              <input
                id={jobTitleId}
                type="text"
                className="saved-input"
                aria-label="Job title"
                placeholder="Job title"
                maxLength={maxJobTitleChars}
                value={newJobTitle}
                onChange={(e) => onNewJobTitleChange(e.target.value)}
                disabled={!databaseConfigured}
              />
            </div>

            <div style={{ display: "flex", flexDirection: "column", gap: "6px" }}>
              <div className="section-label-row">
                <label htmlFor={jobDescId} className="char-counter">
                  Job description
                </label>
                <span
                  className={`char-counter${
                    newJobDescription.length > maxJdChars ? " over-limit" : ""
                  }`}
                >
                  {newJobDescription.length.toLocaleString()} / {maxJdChars.toLocaleString()}
                </span>
              </div>
              <textarea
                id={jobDescId}
                className="saved-textarea"
                aria-label="Job description"
                placeholder="Paste the job post"
                value={newJobDescription}
                onChange={(e) => onNewJobDescriptionChange(e.target.value)}
                disabled={!databaseConfigured}
              />
            </div>

            {jobsError && (
              <div className="alert alert-error" role="alert">
                {jobsError}
              </div>
            )}

            <button
              type="submit"
              className="btn-save"
              disabled={!databaseConfigured || savingJob}
            >
              {savingJob ? "Saving..." : "Save job"}
            </button>
          </form>
        </section>

        <section className="saved-right" aria-label="Saved jobs and ranking">
          <form className="rank-bar" onSubmit={onRankSubmit} noValidate>
            <div className="rank-file-row">
              <span className="rank-file-label">Resume PDF</span>
              <label className="file-pill-btn" htmlFor={rankFileId}>
                <UploadIcon size={20} strokeColor="currentColor" strokeWidth={2.2} />
                <span>Choose PDF</span>
                <input
                  id={rankFileId}
                  type="file"
                  accept=".pdf,application/pdf"
                  aria-label="Resume PDF for ranking"
                  className="file-pill-input"
                  onChange={onRankFileChange}
                  aria-invalid={Boolean(rankFileError)}
                  disabled={!databaseConfigured}
                />
              </label>
              <span className="rank-filename">
                {rankFile ? rankFile.name : "No file chosen"}
              </span>
            </div>

            <button
              type="submit"
              className="btn-rank"
              disabled={!databaseConfigured || rankLoading}
            >
              {rankLoading ? "Ranking..." : "Rank my jobs"}
            </button>

            <label htmlFor={rankWeightId} className="rank-slider-label">
              <span>
                Skills {rankSkillPct}%, meaning {100 - rankSkillPct}%
              </span>
              <input
                id={rankWeightId}
                type="range"
                min="0"
                max="100"
                step="5"
                value={rankSkillPct}
                aria-label="Skill weight for ranking"
                className="rank-slider-input"
                onChange={(e) =>
                  onRankSkillWeightChange(Number((parseFloat(e.target.value) / 100).toFixed(2)))
                }
                disabled={!databaseConfigured}
              />
            </label>

            <div className="rank-ai-block">
              <label htmlFor={rankSuggestId} className="rank-ai-label">
                <input
                  id={rankSuggestId}
                  type="checkbox"
                  className="rank-ai-checkbox"
                  checked={rankIncludeSuggestions}
                  onChange={(e) => onRankIncludeSuggestionsChange(e.target.checked)}
                  disabled={!databaseConfigured}
                />
                <span>AI tips for the top job</span>
              </label>
              <p className="rank-privacy-copy">{PRIVACY_COPY}</p>
            </div>

            {rankFileError && (
              <div className="alert alert-error" role="alert" style={{ width: "100%" }}>
                {rankFileError}
              </div>
            )}

            {rankError && (
              <div className="alert alert-error" role="alert" style={{ width: "100%" }}>
                {rankError}
              </div>
            )}
          </form>

          {!databaseConfigured ? (
            <div className="empty-card">Database storage is disabled.</div>
          ) : jobsLoading ? (
            <div className="empty-card">Loading saved jobs...</div>
          ) : sortedRankedResults !== null ? (
            <section
              aria-label="Ranked Job Results"
              style={{ display: "flex", flexDirection: "column", gap: "14px" }}
            >
              {sortedRankedResults.length === 0 ? (
                <div className="empty-card">No saved jobs were available to rank.</div>
              ) : (
                sortedRankedResults.map((entry, idx) => {
                  const band = getRankScoreBand(entry.match.match_score);
                  const isExpanded = expandedIds.has(entry.job.id);
                  const hasNotice =
                    typeof entry.match.suggestions_notice === "string" &&
                    entry.match.suggestions_notice.trim().length > 0;
                  return (
                    <article
                      key={entry.job.id}
                      className="job-card"
                      aria-label={`Rank #${idx + 1}: ${entry.job.title}`}
                    >
                      <div className="job-card-row">
                        <span
                          className={`rank-score-tile rank-tile-${band}`}
                          data-score-band={band}
                        >
                          {formatScore(entry.match.match_score)}
                        </span>
                        <div className="job-card-info">
                          <div className="job-card-title-row">
                            <span className="job-card-title">{entry.job.title}</span>
                            <span className="job-rank-pill">#{idx + 1}</span>
                          </div>
                          <span className="job-card-meta">
                            {entry.match.missing_skills.length > 0
                              ? `Missing: ${entry.match.missing_skills.join(", ")}`
                              : "No missing skills found"}
                          </span>
                        </div>
                        <div className="job-card-actions">
                          <button
                            type="button"
                            className="btn-details"
                            aria-expanded={isExpanded}
                            onClick={() => toggleExpanded(entry.job.id)}
                          >
                            {isExpanded ? "Hide details" : "Details"}
                          </button>
                          <button
                            type="button"
                            className="btn-delete"
                            onClick={() => onDeleteJob(entry.job.id)}
                            disabled={deletingJobId === entry.job.id}
                            aria-label={`Delete ${entry.job.title}`}
                          >
                            <TrashIcon />
                          </button>
                        </div>
                      </div>
                      {!isExpanded && hasNotice && (
                        <div className="alert alert-info" role="status">
                          {entry.match.suggestions_notice}
                        </div>
                      )}
                      {isExpanded && (
                        <div className="job-card-details">
                          <ScoreBars
                            skillScore={entry.match.skill_score}
                            embeddingScore={entry.match.embedding_score}
                          />
                          <MatchBreakdown result={entry.match} />
                        </div>
                      )}
                    </article>
                  );
                })
              )}
            </section>
          ) : jobs.length === 0 ? (
            <div className="empty-card">
              No jobs saved yet. Add a job description on the left to start ranking.
            </div>
          ) : (
            <ul className="saved-jobs-list">
              {jobs.map((job) => (
                <li key={job.id} className="job-card">
                  <div className="job-card-row">
                    <div className="job-card-info">
                      <span className="job-card-title">{job.title}</span>
                      <span className="job-card-meta">
                        {job.chunk_count} {job.chunk_count === 1 ? "chunk" : "chunks"}
                      </span>
                      <span className="job-card-meta">
                        {previewDescription(job.description)}
                      </span>
                    </div>
                    <div className="job-card-actions">
                      <button
                        type="button"
                        className="btn-delete"
                        onClick={() => onDeleteJob(job.id)}
                        disabled={deletingJobId === job.id}
                        aria-label={`Delete ${job.title}`}
                      >
                        <TrashIcon />
                      </button>
                    </div>
                  </div>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>
    </>
  );
}
