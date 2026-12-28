export const SCORE_RING_CIRCUMFERENCE = 465;

export function formatScore(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return "N/A";
  }
  return String(Number(value.toFixed(1)));
}

export function getMatchHeadline(score: number): string {
  if (score >= 75) return "Great match!";
  if (score >= 50) return "A pretty good match!";
  return "Room to grow";
}

export function ScoreRing({ score }: { score: number }) {
  const clamped = Math.max(0, Math.min(100, score));
  const filled = Number(((clamped / 100) * SCORE_RING_CIRCUMFERENCE).toFixed(2));

  return (
    <div
      className="score-ring-wrap"
      role="progressbar"
      aria-label="Match Score"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(clamped)}
    >
      <svg width="180" height="180" viewBox="0 0 180 180" aria-hidden="true">
        <circle
          cx="90"
          cy="90"
          r="74"
          fill="none"
          stroke="var(--color-ring-track)"
          strokeWidth="18"
        />
        <circle
          cx="90"
          cy="90"
          r="74"
          fill="none"
          stroke="var(--color-pink-accent)"
          strokeWidth="18"
          strokeLinecap="round"
          strokeDasharray={`${filled} ${SCORE_RING_CIRCUMFERENCE}`}
          transform="rotate(-90 90 90)"
        />
        <text
          x="90"
          y="100"
          textAnchor="middle"
          fontFamily="Fredoka, sans-serif"
          fontSize="52"
          fontWeight="600"
          fill="var(--color-ink)"
        >
          {formatScore(score)}
        </text>
        <text
          x="90"
          y="124"
          textAnchor="middle"
          fontFamily="Nunito, sans-serif"
          fontSize="14"
          fontWeight="700"
          fill="var(--color-text-muted)"
        >
          out of 100
        </text>
      </svg>
    </div>
  );
}
