"""Unit tests for skills taxonomy loading and alias matching."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from resume_matcher.skills import (
    DEFAULT_SKILLS_PATH,
    extract_skills_from_lines,
    extract_skills_from_text,
    load_skills,
)


@pytest.fixture()
def default_skills() -> dict[str, list[str]]:
    return load_skills()


def test_alias_normalization(default_skills: dict[str, list[str]]) -> None:
    lines = [
        "Built interactive dashboards with JS and ReactJS.",
        "Managed Postgres schemas and deployed workloads on K8s.",
        "Wrote backend data pipelines in Python 3.",
    ]
    result = extract_skills_from_lines(lines, default_skills)

    assert "JavaScript" in result
    assert "React" in result
    assert "PostgreSQL" in result
    assert "Kubernetes" in result
    assert "Python" in result


def test_case_insensitivity(default_skills: dict[str, list[str]]) -> None:
    text = "Experience with js, python, and fastapi microservices."
    found = extract_skills_from_text(text, default_skills)

    assert {"JavaScript", "Python", "FastAPI"}.issubset(found)


def test_boundary_safety(default_skills: dict[str, list[str]]) -> None:
    assert "JavaScript" not in extract_skills_from_text(
        "Need to adjust project timelines.", default_skills
    )

    js_only = extract_skills_from_text(
        "Developed frontend modules using JavaScript.", default_skills
    )
    assert "JavaScript" in js_only
    assert "Java" not in js_only

    node_only = extract_skills_from_text(
        "Maintained backend services in NodeJS.", default_skills
    )
    assert "Node.js" in node_only
    assert "JavaScript" not in node_only

    pg_only = extract_skills_from_text(
        "Tuned indexes in PostgreSQL for low-latency reads.", default_skills
    )
    assert "PostgreSQL" in pg_only
    assert "SQL" not in pg_only

    dotted_js = extract_skills_from_text(
        "Built UIs in React.js and APIs in Node.js.", default_skills
    )
    assert {"React", "Node.js"}.issubset(dotted_js)
    assert "JavaScript" not in dotted_js

    sentence_end_js = extract_skills_from_text("Primary language: JS.", default_skills)
    assert "JavaScript" in sentence_end_js


def test_punctuation_skills(default_skills: dict[str, list[str]]) -> None:
    text = "Built systems in C++, C#, and Node.js with automated CI/CD pipelines."
    found = extract_skills_from_text(text, default_skills)

    assert {"C++", "C#", "Node.js", "CI/CD"}.issubset(found)


def test_verbatim_lines_and_deduplication(default_skills: dict[str, list[str]]) -> None:
    line_a = "  Migrated legacy JS widgets to modern JavaScript ES6 modules.  "
    line_b = "Built unit tests with pytest."
    lines = [line_a, line_b, line_a]

    result = extract_skills_from_lines(lines, default_skills)

    assert result["JavaScript"] == [line_a]
    assert result["pytest"] == [line_b]


def test_extract_skills_from_text_exact_set(default_skills: dict[str, list[str]]) -> None:
    text = (
        "Seeking an engineer skilled in Python 3, Fast API, ReactJS, "
        "pg_vector, Docker Compose, and sklearn."
    )
    found = extract_skills_from_text(text, default_skills)

    assert found == {
        "Python",
        "FastAPI",
        "React",
        "pgvector",
        "Docker",
        "scikit-learn",
    }


def test_load_default_skills_contains_expected_keys() -> None:
    assert DEFAULT_SKILLS_PATH.exists()
    skills = load_skills()

    expected_keys = {
        "JavaScript",
        "TypeScript",
        "Python",
        "FastAPI",
        "React",
        "Node.js",
        "PostgreSQL",
        "pgvector",
        "SQL",
        "MySQL",
        "MongoDB",
        "Redis",
        "Docker",
        "Kubernetes",
        "AWS",
        "GCP",
        "Azure",
        "Git",
        "CI/CD",
        "Linux",
        "REST API",
        "GraphQL",
        "HTML",
        "CSS",
        "Vite",
        "Next.js",
        "Vue.js",
        "C++",
        "C#",
        "Java",
        "Golang",
        "Rust",
        "Machine Learning",
        "Natural Language Processing",
        "PyTorch",
        "scikit-learn",
        "sentence-transformers",
        "pytest",
        "Terraform",
    }
    assert expected_keys.issubset(skills.keys())


def test_load_custom_valid_skills_file(tmp_path: Path) -> None:
    custom_path = tmp_path / "custom_skills.json"
    custom_data = {"Elixir": ["Phoenix"], "SQLite": []}
    custom_path.write_text(json.dumps(custom_data), encoding="utf-8")

    loaded = load_skills(custom_path)
    assert loaded == custom_data


def test_load_missing_skills_file(tmp_path: Path) -> None:
    missing_path = tmp_path / "does_not_exist.json"
    with pytest.raises(FileNotFoundError, match="not found"):
        load_skills(missing_path)


def test_load_invalid_json_skills_file(tmp_path: Path) -> None:
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not valid json", encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid JSON"):
        load_skills(bad_json)


@pytest.mark.parametrize(
    "payload",
    [
        ["Python", "JS"],
        {"": ["JS"]},
        {"Python": "Python 3"},
        {"Python": [123]},
        {"Python": ["   "]},
    ],
)
def test_load_invalid_schema_skills_file(tmp_path: Path, payload: object) -> None:
    bad_schema = tmp_path / "bad_schema.json"
    bad_schema.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError):
        load_skills(bad_schema)
