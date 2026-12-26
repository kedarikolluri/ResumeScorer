"""Tests for the resume_matcher CLI and module entrypoint."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from conftest import (
    TokenBagEmbedder,
    make_corrupt_pdf,
    make_encrypted_pdf,
    make_scanned_pdf,
    make_text_pdf,
)

from resume_matcher.cli import format_match_result, main
from resume_matcher.matcher import MatchResult


def test_main_matches_sample_resume_and_jd(
    sample_resume_pdf: Path,
    sample_jd_file: Path,
    fake_embedder: TokenBagEmbedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(
        [str(sample_resume_pdf), str(sample_jd_file)],
        embedder=fake_embedder,
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""

    lines = captured.out.strip().splitlines()
    assert lines[0].startswith("Match Score: ") and lines[0].endswith(" / 100")
    assert lines[1] == "  Skill Overlap: 71.4 / 100"
    assert lines[2].startswith("  Embedding Similarity: ") and lines[2].endswith(" / 100")
    assert lines[3] == ""

    expected_body = "\n".join(
        [
            "Matched Skills (5):",
            "- FastAPI",
            "  > Developed REST APIs with Python 3 and FastAPI.",
            "- JavaScript",
            "  > Built interactive web dashboards using JS and ReactJS.",
            "- PostgreSQL",
            "  > Managed relational data in Postgres with optimized queries.",
            "- Python",
            "  > Developed REST APIs with Python 3 and FastAPI.",
            "- React",
            "  > Built interactive web dashboards using JS and ReactJS.",
            "",
            "Missing Skills (2):",
            "- AWS",
            "- Docker",
        ]
    )
    assert "\n".join(lines[4:]) == expected_body


def test_python_module_entrypoint(
    sample_resume_pdf: Path,
    sample_jd_file: Path,
) -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "resume_matcher",
            str(sample_resume_pdf),
            str(sample_jd_file),
            "--skill-weight",
            "1.0",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0
    assert proc.stderr == ""
    assert "Match Score: 71.4 / 100" in proc.stdout
    assert "  Skill Overlap: 71.4 / 100" in proc.stdout
    assert "  Embedding Similarity: N/A" in proc.stdout
    assert "Matched Skills (5):" in proc.stdout
    assert "- JavaScript\n  > Built interactive web dashboards using JS and ReactJS." in proc.stdout
    assert "- PostgreSQL\n  > Managed relational data in Postgres with optimized queries." in proc.stdout
    assert "Missing Skills (2):\n- AWS\n- Docker" in proc.stdout


def test_main_supports_custom_skills_json(
    tmp_path: Path,
    fake_embedder: TokenBagEmbedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    resume_pdf = make_text_pdf(
        tmp_path / "custom_resume.pdf",
        ["Jordan Lee", "Built pipelines with Apache Spark and Airflow."],
    )
    jd_file = tmp_path / "custom_jd.txt"
    jd_file.write_text("Seeking experience in Spark, Airflow, and Snowflake.\n", encoding="utf-8")

    skills_file = tmp_path / "custom_skills.json"
    skills_file.write_text(
        json.dumps(
            {
                "Apache Spark": ["Spark"],
                "Apache Airflow": ["Airflow"],
                "Snowflake": [],
            }
        ),
        encoding="utf-8",
    )

    exit_code = main(
        [str(resume_pdf), str(jd_file), "--skills", str(skills_file)],
        embedder=fake_embedder,
    )
    captured = capsys.readouterr()

    assert exit_code == 0
    assert captured.err == ""
    lines = captured.out.strip().splitlines()
    assert lines[0].startswith("Match Score: ") and lines[0].endswith(" / 100")
    assert lines[1] == "  Skill Overlap: 66.7 / 100"
    assert lines[2].startswith("  Embedding Similarity: ") and lines[2].endswith(" / 100")
    assert "\n".join(lines[4:]) == "\n".join(
        [
            "Matched Skills (2):",
            "- Apache Airflow",
            "  > Built pipelines with Apache Spark and Airflow.",
            "- Apache Spark",
            "  > Built pipelines with Apache Spark and Airflow.",
            "",
            "Missing Skills (1):",
            "- Snowflake",
        ]
    )


def test_main_skill_weight_flag_and_invalid_values(
    sample_resume_pdf: Path,
    sample_jd_file: Path,
    fake_embedder: TokenBagEmbedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    exit_code = main(
        [str(sample_resume_pdf), str(sample_jd_file), "--skill-weight", "1.0"],
        embedder=fake_embedder,
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    assert "Match Score: 71.4 / 100" in captured.out
    assert "  Skill Overlap: 71.4 / 100" in captured.out
    assert "  Embedding Similarity: N/A" in captured.out

    exit_code = main(
        [str(sample_resume_pdf), str(sample_jd_file), "--skill-weight", "0.0"],
        embedder=fake_embedder,
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert captured.err == ""
    lines = captured.out.strip().splitlines()
    score_val = lines[0].removeprefix("Match Score: ")
    embed_val = lines[2].removeprefix("  Embedding Similarity: ")
    assert score_val == embed_val
    assert lines[1] == "  Skill Overlap: 71.4 / 100"

    for bad_weight in ("-0.1", "1.5"):
        exit_code = main(
            [str(sample_resume_pdf), str(sample_jd_file), "--skill-weight", bad_weight],
            embedder=fake_embedder,
        )
        captured = capsys.readouterr()
        assert exit_code == 1
        assert captured.out == ""
        assert captured.err.startswith("Error:")
        assert "skill_weight" in captured.err


def test_main_corrupt_pdf_returns_error(
    tmp_path: Path,
    sample_jd_file: Path,
    fake_embedder: TokenBagEmbedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corrupt_pdf = make_corrupt_pdf(tmp_path / "corrupt.pdf")

    exit_code = main([str(corrupt_pdf), str(sample_jd_file)], embedder=fake_embedder)
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.startswith("Error:")
    assert "corrupted" in captured.err.lower() or "unreadable" in captured.err.lower()


def test_main_encrypted_pdf_returns_error(
    tmp_path: Path,
    sample_jd_file: Path,
    fake_embedder: TokenBagEmbedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    encrypted_pdf = make_encrypted_pdf(tmp_path / "encrypted.pdf")

    exit_code = main([str(encrypted_pdf), str(sample_jd_file)], embedder=fake_embedder)
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.startswith("Error:")
    assert "password" in captured.err.lower() or "encrypted" in captured.err.lower()


def test_main_scanned_pdf_returns_error(
    tmp_path: Path,
    sample_jd_file: Path,
    fake_embedder: TokenBagEmbedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    scanned_pdf = make_scanned_pdf(tmp_path / "scanned.pdf")

    exit_code = main([str(scanned_pdf), str(sample_jd_file)], embedder=fake_embedder)
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.startswith("Error:")
    err_lower = captured.err.lower()
    assert "scanned" in err_lower or "image-only" in err_lower or "no extractable text" in err_lower


def test_main_missing_resume_pdf_returns_error(
    tmp_path: Path,
    sample_jd_file: Path,
    fake_embedder: TokenBagEmbedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing_pdf = tmp_path / "does_not_exist.pdf"

    exit_code = main([str(missing_pdf), str(sample_jd_file)], embedder=fake_embedder)
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.startswith("Error:")
    assert "not found" in captured.err.lower()


def test_main_missing_jd_file_returns_error(
    tmp_path: Path,
    sample_resume_pdf: Path,
    fake_embedder: TokenBagEmbedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    missing_jd = tmp_path / "missing_jd.txt"

    exit_code = main([str(sample_resume_pdf), str(missing_jd)], embedder=fake_embedder)
    captured = capsys.readouterr()

    assert exit_code == 1
    assert captured.out == ""
    assert captured.err.startswith("Error:")
    assert "not found" in captured.err.lower()


def test_format_match_result_no_recognized_skills() -> None:
    result = MatchResult(
        matched_skills=[],
        missing_skills=[],
        supporting_lines={},
        match_score=0.0,
        skill_score=None,
        embedding_score=None,
    )
    output = format_match_result(result)

    assert "Match Score: 0.0 / 100" in output
    assert "  Skill Overlap: N/A" in output
    assert "  Embedding Similarity: N/A" in output
    assert "no recognized skills" in output.lower()
    assert "Matched Skills (0):\n  (none)" in output
    assert "Missing Skills (0):\n  (none)" in output
