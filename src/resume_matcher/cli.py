"""Command-line interface for resume-to-job-description skill matching."""

from __future__ import annotations

import argparse
import sys

from resume_matcher.embeddings import Embedder
from resume_matcher.matcher import DEFAULT_SKILL_WEIGHT, MatchResult, match_files
from resume_matcher.pdf_reader import PDFExtractionError


def _format_score(score: float | None) -> str:
    """Format a 0–100 score to one decimal place, or ``N/A`` when unavailable."""
    return "N/A" if score is None else f"{score:.1f} / 100"


def format_match_result(result: MatchResult) -> str:
    """Format a ``MatchResult`` as grounded plain-text output."""
    lines: list[str] = [
        f"Match Score: {_format_score(result.match_score)}",
        f"  Skill Overlap: {_format_score(result.skill_score)}",
        f"  Embedding Similarity: {_format_score(result.embedding_score)}",
        "",
    ]

    if not result.matched_skills and not result.missing_skills:
        lines.append("No recognized skills were found in the job description.")
        lines.append("")

    lines.append(f"Matched Skills ({len(result.matched_skills)}):")
    if result.matched_skills:
        for skill in result.matched_skills:
            lines.append(f"- {skill}")
            for evidence in result.supporting_lines.get(skill, []):
                lines.append(f"  > {evidence}")
    else:
        lines.append("  (none)")

    lines.append("")
    lines.append(f"Missing Skills ({len(result.missing_skills)}):")
    if result.missing_skills:
        for skill in result.missing_skills:
            lines.append(f"- {skill}")
    else:
        lines.append("  (none)")

    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for the resume matcher CLI."""
    parser = argparse.ArgumentParser(
        prog="resume-matcher",
        description=(
            "Match a resume PDF against a job description text file using "
            "canonical skill names and verbatim supporting resume lines."
        ),
    )
    parser.add_argument(
        "resume_pdf",
        help="Path to the resume PDF file.",
    )
    parser.add_argument(
        "job_description",
        help="Path to the job description text file.",
    )
    parser.add_argument(
        "--skills",
        default=None,
        help="Optional path to a custom skills JSON taxonomy file.",
    )
    parser.add_argument(
        "--skill-weight",
        type=float,
        default=DEFAULT_SKILL_WEIGHT,
        help=(
            "Weight on skill overlap between 0.0 and 1.0 "
            f"(default: {DEFAULT_SKILL_WEIGHT}; 1.0 = skills-only, 0.0 = embedding-only)."
        ),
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
    """Run the CLI and return a process exit code."""
    args = build_parser().parse_args(argv)
    try:
        result = match_files(
            args.resume_pdf,
            args.job_description,
            skills_path=args.skills,
            embedder=embedder,
            skill_weight=args.skill_weight,
            model_name=args.model,
        )
    except (FileNotFoundError, PDFExtractionError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print(format_match_result(result))
    return 0
