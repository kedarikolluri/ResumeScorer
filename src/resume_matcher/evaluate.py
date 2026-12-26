"""Read-only evaluation harness for labeled resume/job ``pairs.csv`` datasets."""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from resume_matcher.embeddings import (
    Embedder,
    SentenceTransformerEmbedder,
    compute_embedding_similarity,
)
from resume_matcher.matcher import DEFAULT_SKILL_WEIGHT, compute_match_score
from resume_matcher.pdf_reader import PDFExtractionError, extract_resume_lines
from resume_matcher.skills import (
    extract_skills_from_lines,
    extract_skills_from_text,
    load_skills,
)

VALID_LABELS = ("good", "average", "poor")
LABEL_TO_ORDINAL = {"poor": 0, "average": 1, "good": 2}
DEFAULT_TEST_RATIO = 0.25
DEFAULT_SEED = 42
DEFAULT_WEIGHT_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

_LABEL_COLUMN_CANDIDATES = ("label", "my_label", "my label")
_MAX_PATH_CELL_LEN = 512


@dataclass(frozen=True)
class LabeledPair:
    """A single read-only labeled resume/job pair loaded from ``pairs.csv``."""

    row_index: int
    resume_source: str
    job_source: str
    label: str
    resume_lines: list[str]
    job_text: str


@dataclass(frozen=True)
class PairScores:
    """Component and method scores computed once for a single labeled pair."""

    row_index: int
    label: str
    skill_score: float | None
    embedding_score: float
    skills_only_score: float
    embedding_only_score: float
    combined_score: float


@dataclass(frozen=True)
class MethodMetrics:
    """Aggregate ranking and calibration metrics for one scoring method."""

    method_name: str
    total_pairs: int
    label_means: dict[str, float | None]
    label_counts: dict[str, int]
    good_poor_gap: float | None
    spearman_rho: float | None
    spearman_n: int
    pairwise_accuracy: float | None
    pairwise_correct: int
    pairwise_total: int


@dataclass(frozen=True)
class TuningCandidate:
    """Dev-split evaluation metrics for a single candidate ``skill_weight``."""

    skill_weight: float
    metrics: MethodMetrics


@dataclass(frozen=True)
class TuningResult:
    """Result of tuning ``skill_weight`` strictly on the dev split."""

    best_skill_weight: float
    dev_pairs: int
    candidates: list[TuningCandidate]


def _validate_skill_weight(skill_weight: float) -> None:
    """Ensure ``skill_weight`` lies within ``[0.0, 1.0]``."""
    if not (0.0 <= skill_weight <= 1.0):
        raise ValueError(
            f"skill_weight must be between 0.0 and 1.0, got {skill_weight}."
        )


def _split_non_empty_lines(text: str) -> list[str]:
    """Return stripped non-empty lines while preserving original line text."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def _resolve_existing_file(cell: str, csv_dir: Path) -> Path | None:
    """Resolve a CSV cell to an existing file path without risking ``OSError``."""
    if "\n" in cell or "\r" in cell or len(cell) >= _MAX_PATH_CELL_LEN:
        return None

    stripped = cell.strip()
    if not stripped:
        return None

    direct_path = Path(stripped)
    if direct_path.exists() and direct_path.is_file():
        return direct_path

    if not direct_path.is_absolute():
        relative_path = csv_dir / stripped
        if relative_path.exists() and relative_path.is_file():
            return relative_path

    return None


def load_pairs_csv(csv_path: str | Path) -> list[LabeledPair]:
    """Load labeled resume/job pairs from ``csv_path`` in strictly read-only mode.

    Requires columns ``resume``, ``job``, and one of ``label``, ``my_label``,
    or ``my label`` (case-insensitive, surrounding whitespace ignored). Labels
    must be one of ``good``, ``average``, or ``poor``.

    Raises:
        FileNotFoundError: If ``csv_path`` does not exist.
        ValueError: If required columns are missing, the CSV has no data rows,
            or any row has a missing/invalid label.
    """
    csv_file = Path(csv_path)
    if not csv_file.exists():
        raise FileNotFoundError(f"Pairs CSV file not found: {csv_file}")
    if not csv_file.is_file():
        raise ValueError(f"Pairs CSV path is not a file: {csv_file}")

    pairs: list[LabeledPair] = []
    with csv_file.open(mode="r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames:
            raise ValueError(
                f"Pairs CSV '{csv_file}' is empty or missing a header row."
            )

        normalized_to_raw: dict[str, str] = {}
        for raw_col in reader.fieldnames:
            if raw_col is None:
                continue
            normalized = raw_col.strip().lower()
            if normalized and normalized not in normalized_to_raw:
                normalized_to_raw[normalized] = raw_col

        missing_columns: list[str] = []
        if "resume" not in normalized_to_raw:
            missing_columns.append("resume")
        if "job" not in normalized_to_raw:
            missing_columns.append("job")

        label_key = next(
            (col for col in _LABEL_COLUMN_CANDIDATES if col in normalized_to_raw),
            None,
        )
        if label_key is None:
            missing_columns.append("label (or my_label / my label)")

        if missing_columns:
            raise ValueError(
                f"Pairs CSV '{csv_file}' is missing required column(s): "
                f"{', '.join(missing_columns)}."
            )

        resume_col = normalized_to_raw["resume"]
        job_col = normalized_to_raw["job"]
        label_col = normalized_to_raw[label_key]

        for row_index, row in enumerate(reader, start=1):
            raw_label = (row.get(label_col) or "").strip().lower()
            if raw_label not in VALID_LABELS:
                raise ValueError(
                    f"Row {row_index}: invalid or missing label {raw_label!r}. "
                    f"Expected one of {', '.join(VALID_LABELS)}."
                )

            resume_cell = row.get(resume_col) or ""
            job_cell = row.get(job_col) or ""

            resolved_resume = _resolve_existing_file(resume_cell, csv_file.parent)
            if resolved_resume is not None:
                resume_source = str(resolved_resume)
                if resolved_resume.suffix.lower() == ".pdf":
                    resume_lines = extract_resume_lines(resolved_resume)
                else:
                    resume_lines = _split_non_empty_lines(
                        resolved_resume.read_text(encoding="utf-8")
                    )
            else:
                resume_source = resume_cell
                resume_lines = _split_non_empty_lines(resume_cell)

            resolved_job = _resolve_existing_file(job_cell, csv_file.parent)
            if resolved_job is not None:
                job_source = str(resolved_job)
                job_text = resolved_job.read_text(encoding="utf-8")
            else:
                job_source = job_cell
                job_text = job_cell

            pairs.append(
                LabeledPair(
                    row_index=row_index,
                    resume_source=resume_source,
                    job_source=job_source,
                    label=raw_label,
                    resume_lines=resume_lines,
                    job_text=job_text,
                )
            )

    if not pairs:
        raise ValueError(f"Pairs CSV '{csv_file}' contains no data rows.")

    return pairs


def stratified_split(
    pairs: Sequence[LabeledPair],
    test_ratio: float = DEFAULT_TEST_RATIO,
    seed: int = DEFAULT_SEED,
) -> tuple[list[LabeledPair], list[LabeledPair]]:
    """Split pairs deterministically into ``(dev_pairs, test_pairs)`` by label.

    Raises:
        ValueError: If ``test_ratio`` is not strictly between ``0.0`` and ``1.0``.
    """
    if not (0.0 < test_ratio < 1.0):
        raise ValueError(
            f"test_ratio must be strictly between 0.0 and 1.0, got {test_ratio}."
        )

    rng = random.Random(seed)
    groups: dict[str, list[LabeledPair]] = {label: [] for label in VALID_LABELS}
    for pair in pairs:
        if pair.label not in groups:
            raise ValueError(
                f"Invalid label {pair.label!r} on row {pair.row_index}."
            )
        groups[pair.label].append(pair)

    dev_pairs: list[LabeledPair] = []
    test_pairs: list[LabeledPair] = []

    for label in VALID_LABELS:
        group = list(groups[label])
        rng.shuffle(group)
        if len(group) >= 2:
            test_count = min(
                len(group) - 1, max(1, round(len(group) * test_ratio))
            )
            test_pairs.extend(group[:test_count])
            dev_pairs.extend(group[test_count:])
        else:
            dev_pairs.extend(group)

    if len(pairs) >= 2 and not test_pairs:
        chosen_idx = rng.randrange(len(dev_pairs))
        test_pairs.append(dev_pairs.pop(chosen_idx))

    dev_pairs.sort(key=lambda p: p.row_index)
    test_pairs.sort(key=lambda p: p.row_index)
    return dev_pairs, test_pairs


def score_pairs(
    pairs: Sequence[LabeledPair],
    skills_map: dict[str, list[str]],
    embedder: Embedder,
    skill_weight: float = DEFAULT_SKILL_WEIGHT,
) -> list[PairScores]:
    """Compute skill, embedding, and combined scores once per labeled pair."""
    _validate_skill_weight(skill_weight)

    scored: list[PairScores] = []
    for pair in pairs:
        jd_skills = extract_skills_from_text(pair.job_text, skills_map)
        resume_skills = extract_skills_from_lines(pair.resume_lines, skills_map)
        matched_count = len(jd_skills & set(resume_skills.keys()))
        skill_score = (
            round(100.0 * matched_count / len(jd_skills), 1)
            if jd_skills
            else None
        )

        embedding_sim = compute_embedding_similarity(
            "\n".join(pair.resume_lines),
            pair.job_text,
            embedder,
        )
        embedding_score = round(100.0 * embedding_sim, 1)

        skills_only_score = compute_match_score(
            skill_score, None, skill_weight=1.0
        )
        embedding_only_score = compute_match_score(
            skill_score, embedding_score, skill_weight=0.0
        )
        combined_score = compute_match_score(
            skill_score, embedding_score, skill_weight=skill_weight
        )

        scored.append(
            PairScores(
                row_index=pair.row_index,
                label=pair.label,
                skill_score=skill_score,
                embedding_score=embedding_score,
                skills_only_score=skills_only_score,
                embedding_only_score=embedding_only_score,
                combined_score=combined_score,
            )
        )

    return scored


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Return 1-based ranks using average ranks for tied values."""
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i + 1
        while j < len(indexed) and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + 1 + j) / 2.0
        for k in range(i, j):
            ranks[indexed[k][0]] = avg_rank
        i = j
    return ranks


def spearman_rank_correlation(
    xs: Sequence[float],
    ys: Sequence[float],
) -> float | None:
    """Compute exact Spearman rank correlation with average ranks for ties.

    Raises:
        ValueError: If ``xs`` and ``ys`` have different lengths.
    """
    if len(xs) != len(ys):
        raise ValueError(
            f"Input sequences must have equal length, got {len(xs)} and {len(ys)}."
        )
    if len(xs) < 2:
        return None

    rx = _average_ranks(xs)
    ry = _average_ranks(ys)
    n = len(xs)
    mean_x = sum(rx) / n
    mean_y = sum(ry) / n

    var_x = sum((a - mean_x) ** 2 for a in rx)
    var_y = sum((b - mean_y) ** 2 for b in ry)
    if var_x == 0.0 or var_y == 0.0:
        return None

    cov = sum((a - mean_x) * (b - mean_y) for a, b in zip(rx, ry))
    rho = cov / math.sqrt(var_x * var_y)
    return max(-1.0, min(1.0, rho))


def compute_method_metrics(
    method_name: str,
    labels: Sequence[str],
    scores: Sequence[float],
) -> MethodMetrics:
    """Compute per-label means, good-poor gap, Spearman rho, and pairwise accuracy."""
    if len(labels) != len(scores):
        raise ValueError(
            f"labels and scores must have equal length, got {len(labels)} and {len(scores)}."
        )

    label_counts = {label: 0 for label in VALID_LABELS}
    label_sums = {label: 0.0 for label in VALID_LABELS}
    ordinals: list[int] = []

    for label, score in zip(labels, scores):
        if label not in LABEL_TO_ORDINAL:
            raise ValueError(f"Unknown label {label!r}.")
        label_counts[label] += 1
        label_sums[label] += score
        ordinals.append(LABEL_TO_ORDINAL[label])

    label_means: dict[str, float | None] = {
        label: (
            label_sums[label] / label_counts[label]
            if label_counts[label] > 0
            else None
        )
        for label in VALID_LABELS
    }

    good_mean = label_means["good"]
    poor_mean = label_means["poor"]
    good_poor_gap = (
        good_mean - poor_mean
        if good_mean is not None and poor_mean is not None
        else None
    )

    spearman_rho = spearman_rank_correlation(scores, ordinals)

    pairwise_correct = 0
    pairwise_total = 0
    for i in range(len(ordinals)):
        for j in range(len(ordinals)):
            if ordinals[i] > ordinals[j]:
                pairwise_total += 1
                if scores[i] > scores[j]:
                    pairwise_correct += 1

    pairwise_accuracy = (
        pairwise_correct / pairwise_total if pairwise_total > 0 else None
    )

    return MethodMetrics(
        method_name=method_name,
        total_pairs=len(labels),
        label_means=label_means,
        label_counts=label_counts,
        good_poor_gap=good_poor_gap,
        spearman_rho=spearman_rho,
        spearman_n=len(labels),
        pairwise_accuracy=pairwise_accuracy,
        pairwise_correct=pairwise_correct,
        pairwise_total=pairwise_total,
    )


def tune_skill_weight(
    dev_scored_pairs: Sequence[PairScores],
    candidate_weights: Sequence[float] = DEFAULT_WEIGHT_GRID,
) -> TuningResult:
    """Select the best ``skill_weight`` strictly from already-scored dev pairs."""
    if not candidate_weights:
        raise ValueError("candidate_weights must not be empty.")

    labels = [pair.label for pair in dev_scored_pairs]
    candidates: list[TuningCandidate] = []
    for weight in candidate_weights:
        _validate_skill_weight(weight)
        combined_scores = [
            compute_match_score(
                pair.skill_score, pair.embedding_score, skill_weight=weight
            )
            for pair in dev_scored_pairs
        ]
        metrics = compute_method_metrics(
            f"Combined (skill_weight={weight:.2f})",
            labels,
            combined_scores,
        )
        candidates.append(TuningCandidate(skill_weight=weight, metrics=metrics))

    best = max(
        candidates,
        key=lambda c: (
            c.metrics.spearman_rho if c.metrics.spearman_rho is not None else -2.0,
            c.metrics.pairwise_accuracy
            if c.metrics.pairwise_accuracy is not None
            else -1.0,
            c.metrics.good_poor_gap
            if c.metrics.good_poor_gap is not None
            else -1000.0,
            -abs(c.skill_weight - DEFAULT_SKILL_WEIGHT),
        ),
    )

    return TuningResult(
        best_skill_weight=best.skill_weight,
        dev_pairs=len(dev_scored_pairs),
        candidates=candidates,
    )


def _with_combined_weight(
    scored_pairs: Sequence[PairScores],
    skill_weight: float,
) -> list[PairScores]:
    """Return new ``PairScores`` with ``combined_score`` recomputed for ``skill_weight``."""
    return [
        PairScores(
            row_index=pair.row_index,
            label=pair.label,
            skill_score=pair.skill_score,
            embedding_score=pair.embedding_score,
            skills_only_score=pair.skills_only_score,
            embedding_only_score=pair.embedding_only_score,
            combined_score=compute_match_score(
                pair.skill_score, pair.embedding_score, skill_weight=skill_weight
            ),
        )
        for pair in scored_pairs
    ]


def _fmt_float(value: float | None, decimals: int = 1) -> str:
    return "N/A" if value is None else f"{value:.{decimals}f}"


def _fmt_pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value * 100.0:.1f}%"


def format_evaluation_report(
    *,
    total_pairs: int,
    dev_pairs: int,
    test_pairs: int,
    evaluated_split: str,
    scored_pairs: Sequence[PairScores],
    skill_weight: float,
    tuning_result: TuningResult | None = None,
) -> str:
    """Format a read-only evaluation report comparing all three scoring methods."""
    lines: list[str] = [
        "Evaluation Split Summary:",
        f"  Total pairs: n={total_pairs}",
        f"  Dev pairs: n={dev_pairs}",
        f"  Held-out test pairs: n={test_pairs}",
        f"  Evaluated split: {evaluated_split} (n={len(scored_pairs)})",
    ]

    if tuning_result is not None:
        lines.append("")
        lines.append(
            f"Weight Tuning (dev only, n={tuning_result.dev_pairs}):"
        )
        lines.append(
            f"  Selected skill_weight: {tuning_result.best_skill_weight:.2f} "
            f"(n={tuning_result.dev_pairs})"
        )
        for candidate in tuning_result.candidates:
            m = candidate.metrics
            lines.append(
                f"  weight={candidate.skill_weight:.2f}: "
                f"rho={_fmt_float(m.spearman_rho, 3)}, "
                f"pairwise={_fmt_pct(m.pairwise_accuracy)}, "
                f"gap={_fmt_float(m.good_poor_gap, 1)} "
                f"(n={m.total_pairs})"
            )

    labels = [pair.label for pair in scored_pairs]
    method_metrics = [
        compute_method_metrics(
            "Skills-only",
            labels,
            [pair.skills_only_score for pair in scored_pairs],
        ),
        compute_method_metrics(
            "Embedding-only",
            labels,
            [pair.embedding_only_score for pair in scored_pairs],
        ),
        compute_method_metrics(
            f"Combined (skill_weight={skill_weight:.2f})",
            labels,
            [pair.combined_score for pair in scored_pairs],
        ),
    ]

    lines.append("")
    lines.append("Method Comparison:")
    for m in method_metrics:
        lines.append(f"  {m.method_name}")
        lines.append(f"    Pairs evaluated: n={m.total_pairs}")
        lines.append(
            f"    Spearman rho: {_fmt_float(m.spearman_rho, 3)} (n={m.spearman_n})"
        )
        lines.append(
            f"    Pairwise accuracy: {_fmt_pct(m.pairwise_accuracy)} "
            f"({m.pairwise_correct}/{m.pairwise_total} ordered label pairs, "
            f"n={m.total_pairs} pairs)"
        )
        lines.append(
            f"    good mean: {_fmt_float(m.label_means['good'], 1)} "
            f"(n={m.label_counts['good']})"
        )
        lines.append(
            f"    average mean: {_fmt_float(m.label_means['average'], 1)} "
            f"(n={m.label_counts['average']})"
        )
        lines.append(
            f"    poor mean: {_fmt_float(m.label_means['poor'], 1)} "
            f"(n={m.label_counts['poor']})"
        )
        lines.append(
            f"    good - poor gap: {_fmt_float(m.good_poor_gap, 1)} "
            f"(n_good={m.label_counts['good']}, n_poor={m.label_counts['poor']})"
        )

    lines.append("")
    lines.append(f"Per-Pair Scores (n={len(scored_pairs)}):")
    lines.append("  row | label   | skills_only | embedding_only | combined")
    for pair in scored_pairs:
        lines.append(
            f"  {pair.row_index:>3} | {pair.label:<7} | "
            f"{pair.skills_only_score:>11.1f} | "
            f"{pair.embedding_only_score:>14.1f} | "
            f"{pair.combined_score:>8.1f}"
        )

    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the ``pairs.csv`` evaluation CLI."""
    parser = argparse.ArgumentParser(
        prog="resume-matcher-eval",
        description=(
            "Evaluate skills-only, embedding-only, and combined scoring "
            "against a read-only labeled pairs.csv dataset."
        ),
    )
    parser.add_argument(
        "pairs_csv",
        help="Path to the read-only labeled pairs.csv file.",
    )
    parser.add_argument(
        "--split",
        choices=("dev", "test"),
        default="dev",
        help="Which stratified split to evaluate (default: dev).",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=DEFAULT_TEST_RATIO,
        help=(
            "Fraction of pairs held out for the final test split "
            f"(default: {DEFAULT_TEST_RATIO})."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=f"Deterministic random seed for stratified splitting (default: {DEFAULT_SEED}).",
    )
    parser.add_argument(
        "--skill-weight",
        type=float,
        default=DEFAULT_SKILL_WEIGHT,
        help=(
            "Weight on skill overlap between 0.0 and 1.0 "
            f"(default: {DEFAULT_SKILL_WEIGHT})."
        ),
    )
    parser.add_argument(
        "--tune-weight",
        action="store_true",
        help="Tune skill_weight strictly on the dev split before reporting.",
    )
    parser.add_argument(
        "--skills",
        default=None,
        help="Optional path to a custom skills JSON taxonomy file.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional sentence-transformers model name for embedding similarity.",
    )
    return parser


def main(
    argv: list[str] | None = None,
    *,
    embedder: Embedder | None = None,
) -> int:
    """Run the read-only evaluation CLI and return a process exit code."""
    args = build_parser().parse_args(argv)
    try:
        _validate_skill_weight(args.skill_weight)
        pairs = load_pairs_csv(args.pairs_csv)
        dev_pairs, test_pairs = stratified_split(
            pairs,
            test_ratio=args.test_ratio,
            seed=args.seed,
        )
        skills_map = load_skills(args.skills)
        active_embedder = (
            embedder
            if embedder is not None
            else SentenceTransformerEmbedder(model_name=args.model)
        )

        if args.tune_weight:
            dev_scored = score_pairs(
                dev_pairs,
                skills_map,
                active_embedder,
                skill_weight=args.skill_weight,
            )
            tuning_result: TuningResult | None = tune_skill_weight(dev_scored)
            active_weight = tuning_result.best_skill_weight
            if args.split == "dev":
                evaluated_scored = _with_combined_weight(
                    dev_scored, active_weight
                )
            else:
                evaluated_scored = score_pairs(
                    test_pairs,
                    skills_map,
                    active_embedder,
                    skill_weight=active_weight,
                )
        else:
            tuning_result = None
            active_weight = args.skill_weight
            target_pairs = dev_pairs if args.split == "dev" else test_pairs
            evaluated_scored = score_pairs(
                target_pairs,
                skills_map,
                active_embedder,
                skill_weight=active_weight,
            )

        report = format_evaluation_report(
            total_pairs=len(pairs),
            dev_pairs=len(dev_pairs),
            test_pairs=len(test_pairs),
            evaluated_split=args.split,
            scored_pairs=evaluated_scored,
            skill_weight=active_weight,
            tuning_result=tuning_result,
        )
    except (FileNotFoundError, PDFExtractionError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(report)
    return 0
