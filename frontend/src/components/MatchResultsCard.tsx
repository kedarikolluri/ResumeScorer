import type { MatchResponse } from "../types";

interface MatchResultsCardProps {
  result: MatchResponse;
  title?: string;
  rank?: number;
}

function formatScore(value: number | null): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "N/A";
  }
  return `${Number(value.toFixed(1))}`;
}

function scoreToneClass(score: number): string {
  if (score >= 70) return "score-high";
  if (score >= 40) return "score-medium";
  return "score-low";
}

function formatGuidanceMessage(skill: string, message: string): string {
  const trimmed = message.trim();
  const prefix = `${skill.toLowerCase()}:`;
  if (trimmed.toLowerCase().startsWith(prefix)) {
    return trimmed;
  }
  return `${skill}: ${trimmed}`;
}

export function MatchResultsCard({ result, title = "Match Results", rank }: MatchResultsCardProps) {
  const clampedScore = Math.max(0, Math.min(100, result.match_score));
  const hasSuggestions = Array.isArray(result.suggestions);
  const suggestionsNotice =
    typeof result.suggestions_notice === "string" && result.suggestions_notice.trim().length > 0
      ? result.suggestions_notice
      : null;
  const hasGuidance =
    Array.isArray(result.missing_skill_guidance) && result.missing_skill_guidance.length > 0;

  return (
    <article className="results-card" aria-label={rank ? `Rank #${rank}: ${title}` : title}>
      <div className="results-header">
        <div className="results-title-group">
          {typeof rank === "number" && (
            <span className="rank-badge" aria-label={`Rank ${rank}`}>
              #{rank}
            </span>
          )}
          <h3 className="results-heading">{title}</h3>
        </div>
        <div className="score-summary">
          <span className="score-value">{formatScore(result.match_score)}</span>
          <span className="score-max">/ 100</span>
        </div>
      </div>

      <div>
        <div
          className="meter-track"
          role="progressbar"
          aria-label="Match Score"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(clampedScore)}
        >
          <div
            className={`meter-fill ${scoreToneClass(clampedScore)}`}
            style={{ width: `${clampedScore}%` }}
          />
        </div>
      </div>

      <div className="score-breakdown">
        <div className="metric-box">
          <div className="metric-label">Match Score</div>
          <div className="metric-number">{formatScore(result.match_score)}</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Skill Overlap</div>
          <div className="metric-number">{formatScore(result.skill_score)}</div>
        </div>
        <div className="metric-box">
          <div className="metric-label">Embedding Similarity</div>
          <div className="metric-number">{formatScore(result.embedding_score)}</div>
        </div>
      </div>

      <section className="results-section" aria-label="Matched Skills">
        <h4 className="section-heading">Matched Skills ({result.matched_skills.length})</h4>
        {result.matched_skills.length === 0 ? (
          <p className="empty-state">No direct skill overlap detected.</p>
        ) : (
          <ul className="matched-list">
            {result.matched_skills.map((skill) => {
              const lines = result.supporting_lines[skill] ?? [];
              return (
                <li key={skill} className="matched-item">
                  <span className="skill-badge skill-badge-matched">{skill}</span>
                  {lines.length > 0 && (
                    <div className="supporting-quotes">
                      {lines.map((line, idx) => (
                        <blockquote key={`${skill}-${idx}`} className="verbatim-quote">
                          {line}
                        </blockquote>
                      ))}
                    </div>
                  )}
                </li>
              );
            })}
          </ul>
        )}
      </section>

      <section className="results-section" aria-label="Missing Skills">
        <h4 className="section-heading">Missing Skills ({result.missing_skills.length})</h4>
        {result.missing_skills.length === 0 ? (
          <p className="empty-state">No missing skills detected from the job description.</p>
        ) : (
          <ul className="pill-list">
            {result.missing_skills.map((skill) => (
              <li key={skill}>
                <span className="skill-badge skill-badge-missing">{skill}</span>
              </li>
            ))}
          </ul>
        )}
      </section>

      {suggestionsNotice && (
        <div className="alert alert-info" role="status">
          {suggestionsNotice}
        </div>
      )}

      {(hasSuggestions || result.discarded_suggestions_count > 0) && (
        <section className="results-section" aria-label="Suggestions (Grounded in Resume)">
          <h4 className="section-heading">
            Suggestions (Grounded in Resume)
            {result.suggestions_provider && (
              <span className="provider-tag">Provider: {result.suggestions_provider}</span>
            )}
          </h4>
          {hasSuggestions && result.suggestions!.length > 0 ? (
            <ul className="suggestions-list">
              {result.suggestions!.map((item, idx) => (
                <li key={idx} className="suggestion-item">
                  <p className="suggestion-text">{item.suggestion}</p>
                  <blockquote className="verbatim-quote verbatim-quote-cited">
                    <span className="cite-label">Cited resume line</span>
                    {item.cited_line}
                  </blockquote>
                </li>
              ))}
            </ul>
          ) : (
            <p className="empty-state">No verified suggestions were returned for this match.</p>
          )}
          {result.discarded_suggestions_count > 0 && (
            <p className="discarded-note">
              {result.discarded_suggestions_count}{" "}
              {result.discarded_suggestions_count === 1 ? "suggestion was" : "suggestions were"}{" "}
              discarded because the citation did not match your resume verbatim.
            </p>
          )}
        </section>
      )}

      {hasGuidance && (
        <section className="results-section" aria-label="Missing Skill Guidance">
          <h4 className="section-heading">Missing Skill Guidance</h4>
          <ul className="guidance-list">
            {result.missing_skill_guidance!.map((item) => (
              <li key={item.skill} className="guidance-item">
                {formatGuidanceMessage(item.skill, item.message)}
              </li>
            ))}
          </ul>
        </section>
      )}
    </article>
  );
}
