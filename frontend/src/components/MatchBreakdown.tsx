import type { MatchResponse } from "../types";
import { formatScore } from "./ScoreRing";

function clampPercent(value: number | null): number {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return 0;
  }
  return Math.max(0, Math.min(100, value));
}

export function ScoreBars({
  skillScore,
  embeddingScore,
}: {
  skillScore: number | null;
  embeddingScore: number | null;
}) {
  const skillWidth = clampPercent(skillScore);
  const meaningWidth = clampPercent(embeddingScore);

  return (
    <div className="score-bars">
      <div className="score-bar-group">
        <div className="score-bar-label">
          <span>Skill overlap</span>
          <span>{formatScore(skillScore)}</span>
        </div>
        <div className="score-bar-track score-bar-track-skill">
          <div
            className="score-bar-fill score-bar-fill-skill"
            style={{ width: `${skillWidth}%` }}
          />
        </div>
      </div>
      <div className="score-bar-group">
        <div className="score-bar-label">
          <span>Meaning similarity</span>
          <span>{formatScore(embeddingScore)}</span>
        </div>
        <div className="score-bar-track score-bar-track-meaning">
          <div
            className="score-bar-fill score-bar-fill-meaning"
            style={{ width: `${meaningWidth}%` }}
          />
        </div>
      </div>
    </div>
  );
}

export function MatchBreakdown({ result }: { result: MatchResponse }) {
  const hasSuggestions = Array.isArray(result.suggestions);
  const suggestionsNotice =
    typeof result.suggestions_notice === "string" && result.suggestions_notice.trim().length > 0
      ? result.suggestions_notice
      : null;
  const showTipsPanel =
    hasSuggestions || suggestionsNotice !== null || result.discarded_suggestions_count > 0;

  return (
    <>
      <div className="breakdown-grid">
        <section className="panel-matched" aria-label="Matched Skills">
          <h2 className="panel-heading panel-heading-matched">
            You have these ({result.matched_skills.length})
          </h2>
          {result.matched_skills.length === 0 ? (
            <p className="panel-empty">No direct skill overlap detected.</p>
          ) : (
            result.matched_skills.map((skill) => {
              const lines = result.supporting_lines[skill] ?? [];
              return (
                <div key={skill} className="skill-item-card">
                  <span className="skill-item-name">{skill}</span>
                  {lines.map((line, idx) => (
                    <span key={`${skill}-${idx}`} className="skill-item-line">
                      {line}
                    </span>
                  ))}
                </div>
              );
            })
          )}
        </section>

        <section className="panel-missing" aria-label="Missing Skills">
          <h2 className="panel-heading panel-heading-missing">
            Missing ({result.missing_skills.length})
          </h2>
          {result.missing_skills.length === 0 ? (
            <p className="panel-empty">No missing skills found</p>
          ) : (
            <>
              {result.missing_skills.map((skill) => (
                <div key={skill} className="missing-item-card">
                  {skill}
                </div>
              ))}
              <p className="missing-note">Add these only if you have used them.</p>
            </>
          )}
        </section>
      </div>

      {showTipsPanel && (
        <section className="panel-tips" aria-label="Friendly tips">
          <div className="panel-heading-row">
            <h2 className="panel-heading">Friendly tips</h2>
            {result.suggestions_provider && (
              <span className="provider-tag">Provider: {result.suggestions_provider}</span>
            )}
          </div>
          {suggestionsNotice && (
            <div className="alert alert-info" role="status">
              {suggestionsNotice}
            </div>
          )}
          {hasSuggestions && result.suggestions!.length > 0 ? (
            result.suggestions!.map((item, idx) => (
              <div key={idx} className="tip-card">
                <p className="tip-text">{item.suggestion}</p>
                <span className="tip-cite">From your line: {item.cited_line}</span>
              </div>
            ))
          ) : (
            !suggestionsNotice && (
              <p className="panel-empty">No verified suggestions were returned for this match.</p>
            )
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
    </>
  );
}
