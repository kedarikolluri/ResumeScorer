import { useId, type ChangeEvent, type FormEvent } from "react";
import { HeroMascot, UploadIcon } from "./Icons";

export const PRIVACY_COPY =
  "If ticked, your resume text (emails, phones and links removed) and the job post go to NVIDIA, or Groq as backup. Leave it unticked to send them nothing. Your PDF is uploaded to our server for matching and is never stored.";

export interface MatchViewProps {
  file: File | null;
  fileError: string | null;
  maxPdfBytes: number;
  jobDescription: string;
  maxJdChars: number;
  skillWeight: number;
  includeSuggestions: boolean;
  error: string | null;
  loading: boolean;
  onFileChange: (event: ChangeEvent<HTMLInputElement>) => void;
  onJobDescriptionChange: (value: string) => void;
  onSkillWeightChange: (value: number) => void;
  onIncludeSuggestionsChange: (checked: boolean) => void;
  onSubmit: (event: FormEvent<HTMLFormElement>) => void;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function MatchView({
  file,
  fileError,
  maxPdfBytes,
  jobDescription,
  maxJdChars,
  skillWeight,
  includeSuggestions,
  error,
  loading,
  onFileChange,
  onJobDescriptionChange,
  onSkillWeightChange,
  onIncludeSuggestionsChange,
  onSubmit,
}: MatchViewProps) {
  const fileId = useId();
  const jdId = useId();
  const weightId = useId();
  const suggestId = useId();

  const skillPct = Math.round(skillWeight * 100);
  const maxPdfMb = Number((maxPdfBytes / (1024 * 1024)).toFixed(1));

  return (
    <>
      <section className="hero">
        <div className="hero-copy">
          <h1 className="hero-title">Is this job your match?</h1>
          <p className="hero-subtitle">
            Drop in your resume, paste a job post, and see which skills you already have and which
            are missing.
          </p>
        </div>
        <HeroMascot />
      </section>

      <form className="match-grid" onSubmit={onSubmit} noValidate>
        <section className="match-card">
          <h2 className="card-heading">1. Your resume</h2>
          <label className="upload-dropzone" htmlFor={fileId}>
            <UploadIcon />
            <span className="upload-primary">{file ? file.name : "Choose your PDF"}</span>
            <span className="upload-secondary">
              {file
                ? `${formatBytes(file.size)} · Click to replace PDF`
                : `PDF only, up to ${maxPdfMb} MB`}
            </span>
            <input
              id={fileId}
              type="file"
              accept=".pdf,application/pdf"
              aria-label="Resume PDF"
              className="visually-hidden-file"
              onChange={onFileChange}
              aria-invalid={Boolean(fileError)}
            />
          </label>
          {fileError && (
            <div className="alert alert-error" role="alert">
              {fileError}
            </div>
          )}

          <div className="section-label-row">
            <label htmlFor={jdId} className="card-heading card-heading-spaced">
              2. The job post
            </label>
            <span
              className={`char-counter${jobDescription.length > maxJdChars ? " over-limit" : ""}`}
              aria-live="polite"
            >
              {jobDescription.length.toLocaleString()} / {maxJdChars.toLocaleString()}
            </span>
          </div>
          <textarea
            id={jdId}
            className="match-textarea"
            aria-label="Job description"
            placeholder="Paste the full job description here"
            value={jobDescription}
            onChange={(e) => onJobDescriptionChange(e.target.value)}
          />
        </section>

        <aside className="match-aside">
          <div className="slider-card">
            <h2 className="slider-title">What counts more?</h2>
            <input
              id={weightId}
              type="range"
              min="0"
              max="100"
              step="5"
              value={skillPct}
              aria-label="Skill weight"
              className="range-input"
              onChange={(e) =>
                onSkillWeightChange(Number((parseFloat(e.target.value) / 100).toFixed(2)))
              }
            />
            <div className="slider-labels">
              <span>Meaning {100 - skillPct}%</span>
              <span>Skills {skillPct}%</span>
            </div>
          </div>

          <div className="ai-card">
            <label htmlFor={suggestId} className="ai-checkbox-label">
              <input
                id={suggestId}
                type="checkbox"
                className="ai-checkbox"
                checked={includeSuggestions}
                onChange={(e) => onIncludeSuggestionsChange(e.target.checked)}
              />
              <span>Give me AI tips</span>
            </label>
            <p className="privacy-copy">{PRIVACY_COPY}</p>
          </div>

          {error && (
            <div className="alert alert-error" role="alert">
              {error}
            </div>
          )}

          <button type="submit" className="btn-cta" disabled={loading}>
            {loading ? "Matching..." : "Check my match"}
          </button>
        </aside>
      </form>
    </>
  );
}
