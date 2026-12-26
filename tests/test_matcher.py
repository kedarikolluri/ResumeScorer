"""Unit tests for resume_matcher.matcher."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from conftest import SAMPLE_RESUME_LINES, TokenBagEmbedder

from resume_matcher.embeddings import compute_embedding_similarity
from resume_matcher.matcher import (
    DEFAULT_SKILL_WEIGHT,
    MatchResult,
    compute_match_score,
    match_files,
    match_resume_to_jd,
    match_resume_with_embedding_similarity,
)


def test_cross_alias_matching_and_missing_skills(
    fake_embedder: TokenBagEmbedder,
) -> None:
    resume_lines = [
        "Built frontend apps with JS.",
        "Optimized schemas in Postgres.",
    ]
    jd_text = "Looking for JavaScript, PostgreSQL, Docker, and AWS experience."

    result = match_resume_to_jd(resume_lines, jd_text, embedder=fake_embedder)

    assert isinstance(result, MatchResult)
    assert result.matched_skills == ["JavaScript", "PostgreSQL"]
    assert result.missing_skills == ["AWS", "Docker"]
    assert list(result.supporting_lines.keys()) == result.matched_skills
    assert result.supporting_lines == {
        "JavaScript": ["Built frontend apps with JS."],
        "PostgreSQL": ["Optimized schemas in Postgres."],
    }
    assert result.skill_score == 50.0
    assert result.embedding_score is not None
    assert 0.0 <= result.embedding_score <= 100.0
    assert result.match_score == compute_match_score(
        result.skill_score, result.embedding_score, DEFAULT_SKILL_WEIGHT
    )


def test_supporting_lines_are_verbatim_deduplicated_and_ordered(
    fake_embedder: TokenBagEmbedder,
) -> None:
    duplicate_line = "Built interactive web dashboards using JS and ReactJS."
    resume_lines = [
        duplicate_line,
        "Refactored legacy JS modules.",
        duplicate_line,
        "Managed relational data in Postgres with optimized queries.",
    ]
    jd_text = "Requirements: JavaScript, PostgreSQL, React"

    result = match_resume_to_jd(resume_lines, jd_text, embedder=fake_embedder)

    assert result.matched_skills == ["JavaScript", "PostgreSQL", "React"]
    assert result.missing_skills == []
    assert list(result.supporting_lines.keys()) == result.matched_skills
    assert result.supporting_lines["JavaScript"] == [
        duplicate_line,
        "Refactored legacy JS modules.",
    ]
    for skill, lines in result.supporting_lines.items():
        assert skill in result.matched_skills
        assert len(lines) == len(set(lines))
        for line in lines:
            assert line in resume_lines


def test_resume_only_skills_excluded_from_result(
    fake_embedder: TokenBagEmbedder,
) -> None:
    jd_text = "Requirements: JavaScript, PostgreSQL, Docker"

    result = match_resume_to_jd(SAMPLE_RESUME_LINES, jd_text, embedder=fake_embedder)

    assert result.matched_skills == ["JavaScript", "PostgreSQL"]
    assert result.missing_skills == ["Docker"]
    assert list(result.supporting_lines.keys()) == ["JavaScript", "PostgreSQL"]

    all_reported_skills = (
        set(result.matched_skills)
        | set(result.missing_skills)
        | set(result.supporting_lines.keys())
    )
    for resume_only_skill in ("Kubernetes", "Linux", "Git", "CI/CD"):
        assert resume_only_skill not in all_reported_skills


def test_edge_case_full_match(fake_embedder: TokenBagEmbedder) -> None:
    jd_text = "Need Python, FastAPI, and Kubernetes (K8s)."

    result = match_resume_to_jd(SAMPLE_RESUME_LINES, jd_text, embedder=fake_embedder)

    assert result.matched_skills == ["FastAPI", "Kubernetes", "Python"]
    assert result.missing_skills == []
    assert list(result.supporting_lines.keys()) == result.matched_skills
    assert result.skill_score == 100.0
    for lines in result.supporting_lines.values():
        for line in lines:
            assert line in SAMPLE_RESUME_LINES


def test_edge_case_zero_match(fake_embedder: TokenBagEmbedder) -> None:
    jd_text = "Seeking Rust, Terraform, and AWS expertise."

    result = match_resume_to_jd(SAMPLE_RESUME_LINES, jd_text, embedder=fake_embedder)

    assert result.matched_skills == []
    assert result.missing_skills == ["AWS", "Rust", "Terraform"]
    assert result.supporting_lines == {}
    assert result.skill_score == 0.0


def test_edge_case_jd_with_no_recognized_skills(
    fake_embedder: TokenBagEmbedder,
) -> None:
    jd_text = "Looking for a collaborative teammate with strong communication skills."

    combined = match_resume_to_jd(SAMPLE_RESUME_LINES, jd_text, embedder=fake_embedder)
    assert combined.matched_skills == []
    assert combined.missing_skills == []
    assert combined.supporting_lines == {}
    assert combined.skill_score is None
    assert combined.embedding_score is not None
    assert combined.match_score == combined.embedding_score

    skills_only = match_resume_to_jd(
        SAMPLE_RESUME_LINES,
        jd_text,
        skill_weight=1.0,
    )
    assert skills_only.skill_score is None
    assert skills_only.embedding_score is None
    assert skills_only.match_score == 0.0


def test_match_files_integration(
    sample_resume_pdf: Path,
    sample_jd_file: Path,
    fake_embedder: TokenBagEmbedder,
) -> None:
    result = match_files(sample_resume_pdf, sample_jd_file, embedder=fake_embedder)

    assert result.matched_skills == [
        "FastAPI",
        "JavaScript",
        "PostgreSQL",
        "Python",
        "React",
    ]
    assert result.missing_skills == ["AWS", "Docker"]
    assert list(result.supporting_lines.keys()) == result.matched_skills
    assert result.supporting_lines == {
        "FastAPI": ["Developed REST APIs with Python 3 and FastAPI."],
        "JavaScript": ["Built interactive web dashboards using JS and ReactJS."],
        "PostgreSQL": ["Managed relational data in Postgres with optimized queries."],
        "Python": ["Developed REST APIs with Python 3 and FastAPI."],
        "React": ["Built interactive web dashboards using JS and ReactJS."],
    }
    assert result.skill_score == round(100.0 * 5 / 7, 1)
    assert result.embedding_score is not None
    assert result.match_score == compute_match_score(
        result.skill_score, result.embedding_score, DEFAULT_SKILL_WEIGHT
    )
    for lines in result.supporting_lines.values():
        for line in lines:
            assert line in SAMPLE_RESUME_LINES


def test_match_files_missing_jd_raises_file_not_found(
    sample_resume_pdf: Path,
    tmp_path: Path,
    fake_embedder: TokenBagEmbedder,
) -> None:
    missing_jd = tmp_path / "does_not_exist_jd.txt"

    with pytest.raises(FileNotFoundError, match=r"Job description file not found"):
        match_files(sample_resume_pdf, missing_jd, embedder=fake_embedder)


def test_match_files_with_custom_skills_path(
    sample_resume_pdf: Path,
    sample_jd_file: Path,
    tmp_path: Path,
    fake_embedder: TokenBagEmbedder,
) -> None:
    custom_skills_path = tmp_path / "custom_skills.json"
    custom_skills = {
        "Python": ["Python 3"],
        "Container Orchestration": ["K8s"],
        "AWS": ["Amazon Web Services"],
    }
    custom_skills_path.write_text(json.dumps(custom_skills), encoding="utf-8")

    result = match_files(
        sample_resume_pdf,
        sample_jd_file,
        skills_path=custom_skills_path,
        embedder=fake_embedder,
    )

    assert result.matched_skills == ["Python"]
    assert result.missing_skills == ["AWS"]
    assert result.supporting_lines == {
        "Python": ["Developed REST APIs with Python 3 and FastAPI."]
    }


def test_compute_match_score_modes_and_bounds() -> None:
    assert compute_match_score(71.4, 88.9) == 78.4
    assert compute_match_score(71.4, 88.9, skill_weight=DEFAULT_SKILL_WEIGHT) == 78.4
    assert compute_match_score(71.4, 88.9, skill_weight=1.0) == 71.4
    assert compute_match_score(None, 88.9, skill_weight=1.0) == 0.0
    assert compute_match_score(71.4, 88.9, skill_weight=0.0) == 88.9
    assert compute_match_score(71.4, None, skill_weight=0.0) == 0.0
    assert compute_match_score(None, 63.2, skill_weight=0.6) == 63.2
    assert compute_match_score(None, None, skill_weight=0.6) == 0.0

    # Clamping to [0.0, 100.0]
    assert compute_match_score(120.0, 150.0, skill_weight=0.6) == 100.0
    assert compute_match_score(-15.0, -5.0, skill_weight=0.6) == 0.0
    assert compute_match_score(105.0, None, skill_weight=1.0) == 100.0
    assert compute_match_score(None, -2.0, skill_weight=0.0) == 0.0


@pytest.mark.parametrize("bad_weight", [-0.1, 1.5])
def test_invalid_skill_weight_raises_value_error(
    bad_weight: float,
    sample_resume_pdf: Path,
    sample_jd_file: Path,
    fake_embedder: TokenBagEmbedder,
) -> None:
    with pytest.raises(ValueError, match="skill_weight"):
        compute_match_score(50.0, 50.0, skill_weight=bad_weight)

    with pytest.raises(ValueError, match="skill_weight"):
        match_resume_to_jd(
            SAMPLE_RESUME_LINES,
            "Looking for Python.",
            embedder=fake_embedder,
            skill_weight=bad_weight,
        )

    with pytest.raises(ValueError, match="skill_weight"):
        match_files(
            sample_resume_pdf,
            sample_jd_file,
            embedder=fake_embedder,
            skill_weight=bad_weight,
        )


def test_skills_only_and_embedding_only_modes(
    fake_embedder: TokenBagEmbedder,
) -> None:
    jd_text = "Looking for Python, FastAPI, Docker, and AWS."

    skills_only = match_resume_to_jd(
        SAMPLE_RESUME_LINES,
        jd_text,
        skill_weight=1.0,
    )
    assert skills_only.skill_score == 50.0
    assert skills_only.embedding_score is None
    assert skills_only.match_score == 50.0

    embedding_only = match_resume_to_jd(
        SAMPLE_RESUME_LINES,
        jd_text,
        embedder=fake_embedder,
        skill_weight=0.0,
    )
    assert embedding_only.skill_score == 50.0
    assert embedding_only.embedding_score is not None
    assert embedding_only.match_score == embedding_only.embedding_score


def test_relevant_text_at_end_of_long_resume_increases_scores() -> None:
    filler_lines = [
        f"Coordinated archival inventory packet alpha{i} beta{i} gamma{i} delta{i} "
        f"epsilon{i} zeta{i} eta{i} theta{i} iota{i} kappa{i}"
        for i in range(45)
    ]
    assert sum(len(line.split()) for line in filler_lines) >= 500

    jd_text = (
        "Seeking a specialist in telemetry pipeline observability, "
        "distributed tracing instrumentation, and latency regression diagnostics."
    )
    relevant_tail_line = (
        "Led telemetry pipeline observability, distributed tracing instrumentation, "
        "and latency regression diagnostics across production clusters."
    )

    without_tail = match_resume_to_jd(
        filler_lines,
        jd_text,
        embedder=TokenBagEmbedder(max_tokens=120),
    )
    with_tail = match_resume_to_jd(
        filler_lines + [relevant_tail_line],
        jd_text,
        embedder=TokenBagEmbedder(max_tokens=120),
    )

    assert without_tail.embedding_score is not None
    assert with_tail.embedding_score is not None
    assert with_tail.embedding_score > without_tail.embedding_score
    assert with_tail.match_score > without_tail.match_score


@pytest.mark.parametrize(
    ("jd_text", "skill_weight"),
    [
        ("Looking for Python, FastAPI, Docker, and AWS.", DEFAULT_SKILL_WEIGHT),
        ("Looking for Python, FastAPI, Docker, and AWS.", 1.0),
        ("Looking for Python, FastAPI, Docker, and AWS.", 0.0),
        ("Looking for a collaborative teammate with strong communication skills.", DEFAULT_SKILL_WEIGHT),
        ("Looking for a collaborative teammate with strong communication skills.", 1.0),
        ("Looking for a collaborative teammate with strong communication skills.", 0.0),
    ],
)
def test_match_resume_with_embedding_similarity_matches_match_resume_to_jd(
    fake_embedder: TokenBagEmbedder,
    jd_text: str,
    skill_weight: float,
) -> None:
    expected = match_resume_to_jd(
        SAMPLE_RESUME_LINES,
        jd_text,
        embedder=fake_embedder,
        skill_weight=skill_weight,
    )
    precomputed_sim = (
        compute_embedding_similarity(
            "\n".join(SAMPLE_RESUME_LINES),
            jd_text,
            fake_embedder,
        )
        if skill_weight < 1.0
        else None
    )
    actual = match_resume_with_embedding_similarity(
        SAMPLE_RESUME_LINES,
        jd_text,
        precomputed_sim,
        skill_weight=skill_weight,
    )
    assert actual == expected
