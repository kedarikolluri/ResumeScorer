import type { MatchResponse } from "../types";
import { MatchBreakdown, ScoreBars } from "./MatchBreakdown";
import { ScoreRing, getMatchHeadline } from "./ScoreRing";

export interface ResultViewProps {
  result: MatchResponse;
  onBack: () => void;
}

export function ResultView({ result, onBack }: ResultViewProps) {
  return (
    <>
      <header className="result-header">
        <button type="button" className="btn-back" onClick={onBack}>
          Back to matching
        </button>
      </header>

      <section className="score-card" aria-label="Match Summary">
        <ScoreRing score={result.match_score} />
        <div className="score-summary-col">
          <h1 className="result-headline">{getMatchHeadline(result.match_score)}</h1>
          <ScoreBars skillScore={result.skill_score} embeddingScore={result.embedding_score} />
        </div>
      </section>

      <MatchBreakdown result={result} />
    </>
  );
}
