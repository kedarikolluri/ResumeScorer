"""Resume-to-job-description skill matching grounded in verbatim resume lines."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from resume_matcher.embeddings import (
    Embedder,
    SentenceTransformerEmbedder,
    compute_embedding_similarity,
)
from resume_matcher.pdf_reader import extract_resume_lines
from resume_matcher.skills import (
    extract_skills_from_lines,
    extract_skills_from_text,
    load_skills,
)

DEFAULT_SKILL_WEIGHT = 0.6


@dataclass(frozen=True)
class MatchResult:
    """Grounded comparison of skills requested by a job description vs. a resume."""

    matched_skills: list[str]
    missing_skills: list[str]
    supporting_lines: dict[str, list[str]]
    match_score: float = 0.0
    skill_score: float | None = None
    embedding_score: float | None = None


def _validate_skill_weight(skill_weight: float) -> None:
    """Ensure ``skill_weight`` is a number in ``[0.0, 1.0]``."""
    if not (0.0 <= skill_weight <= 1.0):
        raise ValueError(
            f"skill_weight must be between 0.0 and 1.0, got {skill_weight}."
        )


def compute_match_score(
    skill_score: float | None,
    embedding_score: float | None,
    skill_weight: float = DEFAULT_SKILL_WEIGHT,
) -> float:
    """Combine skill overlap and embedding similarity into a 0.0–100.0 score."""
    _validate_skill_weight(skill_weight)

    if skill_weight == 1.0:
        raw_score = skill_score if skill_score is not None else 0.0
    elif skill_weight == 0.0:
        raw_score = embedding_score if embedding_score is not None else 0.0
    elif skill_score is None:
        raw_score = embedding_score or 0.0
    else:
        raw_score = skill_weight * skill_score + (1.0 - skill_weight) * (
            embedding_score or 0.0
        )

    return max(0.0, min(100.0, round(raw_score, 1)))


def match_resume_with_embedding_similarity(
    resume_lines: list[str],
    job_description: str,
    embedding_similarity: float | None,
    skills_map: dict[str, list[str]] | None = None,
    *,
    skill_weight: float = DEFAULT_SKILL_WEIGHT,
) -> MatchResult:
    """Score a resume against a job description using a precomputed embedding similarity.

    Only canonical skills present in ``job_description`` appear in
    ``matched_skills`` or ``missing_skills``. Each entry in ``supporting_lines``
    contains only deduplicated verbatim lines from ``resume_lines`` in their
    original order, with keys sorted to match ``matched_skills``.
    """
    _validate_skill_weight(skill_weight)

    resolved_skills = load_skills() if skills_map is None else skills_map
    jd_skills = extract_skills_from_text(job_description, resolved_skills)
    resume_skills = extract_skills_from_lines(resume_lines, resolved_skills)

    resume_skill_names = set(resume_skills.keys())
    matched_skills = sorted(jd_skills & resume_skill_names)
    missing_skills = sorted(jd_skills - resume_skill_names)
    supporting_lines = {
        skill: list(resume_skills[skill]) for skill in matched_skills
    }

    total_jd_skills = len(matched_skills) + len(missing_skills)
    skill_score = (
        round(100.0 * len(matched_skills) / total_jd_skills, 1)
        if total_jd_skills > 0
        else None
    )

    if skill_weight < 1.0 and embedding_similarity is not None:
        clamped_sim = max(0.0, min(1.0, embedding_similarity))
        embedding_score: float | None = round(100.0 * clamped_sim, 1)
    else:
        embedding_score = None

    match_score = compute_match_score(
        skill_score,
        embedding_score,
        skill_weight=skill_weight,
    )

    return MatchResult(
        matched_skills=matched_skills,
        missing_skills=missing_skills,
        supporting_lines=supporting_lines,
        match_score=match_score,
        skill_score=skill_score,
        embedding_score=embedding_score,
    )


def match_resume_to_jd(
    resume_lines: list[str],
    job_description: str,
    skills_map: dict[str, list[str]] | None = None,
    *,
    embedder: Embedder | None = None,
    skill_weight: float = DEFAULT_SKILL_WEIGHT,
    model_name: str | None = None,
) -> MatchResult:
    """Match extracted resume lines against a job description strictly by JD skills.

    Only canonical skills present in ``job_description`` appear in
    ``matched_skills`` or ``missing_skills``. Each entry in ``supporting_lines``
    contains only deduplicated verbatim lines from ``resume_lines`` in their
    original order, with keys sorted to match ``matched_skills``.
    """
    _validate_skill_weight(skill_weight)

    if skill_weight < 1.0:
        active_embedder = (
            embedder
            if embedder is not None
            else SentenceTransformerEmbedder(model_name=model_name)
        )
        resume_text = "\n".join(resume_lines)
        embedding_sim: float | None = compute_embedding_similarity(
            resume_text,
            job_description,
            active_embedder,
        )
    else:
        embedding_sim = None

    return match_resume_with_embedding_similarity(
        resume_lines,
        job_description,
        embedding_sim,
        skills_map=skills_map,
        skill_weight=skill_weight,
    )


def match_files(
    resume_pdf: str | Path,
    jd_path: str | Path,
    skills_path: str | Path | None = None,
    *,
    embedder: Embedder | None = None,
    skill_weight: float = DEFAULT_SKILL_WEIGHT,
    model_name: str | None = None,
) -> MatchResult:
    """Read a resume PDF and job description file and return their ``MatchResult``.

    Raises:
        FileNotFoundError: If ``jd_path``, ``resume_pdf``, or ``skills_path``
            does not exist.
        ValueError: If ``skill_weight`` is outside ``[0.0, 1.0]``.
    """
    _validate_skill_weight(skill_weight)

    jd_file = Path(jd_path)
    if not jd_file.exists():
        raise FileNotFoundError(f"Job description file not found: {jd_file}")

    jd_text = jd_file.read_text(encoding="utf-8")
    resume_lines = extract_resume_lines(resume_pdf)
    skills_map = load_skills(skills_path)

    return match_resume_to_jd(
        resume_lines,
        jd_text,
        skills_map,
        embedder=embedder,
        skill_weight=skill_weight,
        model_name=model_name,
    )
