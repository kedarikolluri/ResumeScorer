"""Unit tests for the read-only pairs.csv evaluation harness."""

from __future__ import annotations

import csv
import math
import re
from pathlib import Path

import pytest

from conftest import TokenBagEmbedder, make_text_pdf
from resume_matcher.embeddings import compute_embedding_similarity
from resume_matcher.evaluate import (
    DEFAULT_SKILL_WEIGHT,
    DEFAULT_TEST_RATIO,
    LABEL_TO_ORDINAL,
    VALID_LABELS,
    LabeledPair,
    PairScores,
    compute_method_metrics,
    format_evaluation_report,
    load_pairs_csv,
    main,
    score_pairs,
    spearman_rank_correlation,
    stratified_split,
    tune_skill_weight,
)


def _write_csv(path: Path, headers: list[str], rows: list[list[str]]) -> Path:
    with path.open(mode="w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        writer.writerows(rows)
    return path


class _DictEmbedder:
    """Deterministic embedder mapping marker tokens to controlled cosine similarities."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            lower = text.lower()
            if "emb_hi" in lower:
                vectors.append([1.0, 0.0])
            elif "emb_mid" in lower:
                vectors.append([0.6, 0.8])
            elif "emb_lo" in lower:
                vectors.append([0.0, 1.0])
            else:
                vectors.append([0.0, 1.0])
        return vectors


def _make_pair(row_index: int, label: str, resume: str = "r", job: str = "j") -> LabeledPair:
    return LabeledPair(
        row_index=row_index,
        resume_source=resume,
        job_source=job,
        label=label,
        resume_lines=[resume],
        job_text=job,
    )


def test_load_pairs_csv_inline_and_long_text_read_only(tmp_path: Path) -> None:
    long_inline = ("Python FastAPI engineer " * 40).strip()
    assert len(long_inline) > 512
    multiline_resume = "Alex Rivera\nBuilt REST APIs with Python\nManaged PostgreSQL"

    csv_path = _write_csv(
        tmp_path / "inline_pairs.csv",
        ["  Resume ", "JOB", " Label "],
        [
            [multiline_resume, long_inline, "  Good "],
            ["Java developer", "Need Docker and AWS", "POOR"],
            ["Python scripts", "Need Python and SQL", "average"],
        ],
    )
    original_bytes = csv_path.read_bytes()

    pairs = load_pairs_csv(csv_path)

    assert len(pairs) == 3
    assert pairs[0].row_index == 1
    assert pairs[0].label == "good"
    assert pairs[0].resume_lines == [
        "Alex Rivera",
        "Built REST APIs with Python",
        "Managed PostgreSQL",
    ]
    assert pairs[0].job_text == long_inline
    assert pairs[1].label == "poor"
    assert pairs[2].label == "average"
    assert csv_path.read_bytes() == original_bytes


def test_load_pairs_csv_file_paths_pdf_and_txt(tmp_path: Path) -> None:
    resume_pdf = make_text_pdf(
        tmp_path / "resume_a.pdf",
        ["Synthetic Resume", "Built APIs with Python and FastAPI."],
    )
    resume_txt = tmp_path / "resume_b.txt"
    resume_txt.write_text("Line 1\n\n  Line 2 with Docker  \n", encoding="utf-8")
    jd_file = tmp_path / "jd.txt"
    jd_file.write_text("Need Python and Docker.", encoding="utf-8")

    csv_path = _write_csv(
        tmp_path / "file_pairs.csv",
        ["resume", "job", "my_label"],
        [
            [resume_pdf.name, jd_file.name, "good"],
            [str(resume_txt), str(jd_file), "average"],
        ],
    )
    original_bytes = csv_path.read_bytes()

    pairs = load_pairs_csv(csv_path)

    assert len(pairs) == 2
    assert any("Python" in line for line in pairs[0].resume_lines)
    assert pairs[0].job_text == "Need Python and Docker."
    assert pairs[1].resume_lines == ["Line 1", "Line 2 with Docker"]
    assert pairs[1].label == "average"
    assert csv_path.read_bytes() == original_bytes


@pytest.mark.parametrize("header_name", ["label", "my_label", "my label", "My Label"])
def test_load_pairs_csv_supported_label_headers(tmp_path: Path, header_name: str) -> None:
    csv_path = _write_csv(
        tmp_path / "headers.csv",
        ["resume", "job", header_name],
        [["Python dev", "Python role", "good"]],
    )
    pairs = load_pairs_csv(csv_path)
    assert len(pairs) == 1
    assert pairs[0].label == "good"


def test_load_pairs_csv_validation_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="not found"):
        load_pairs_csv(tmp_path / "missing.csv")

    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="empty|header"):
        load_pairs_csv(empty_file)

    header_only = _write_csv(tmp_path / "header_only.csv", ["resume", "job", "label"], [])
    with pytest.raises(ValueError, match="no data rows"):
        load_pairs_csv(header_only)

    missing_cols = _write_csv(tmp_path / "missing_cols.csv", ["resume", "label"], [["r", "good"]])
    with pytest.raises(ValueError, match="job"):
        load_pairs_csv(missing_cols)

    invalid_label = _write_csv(
        tmp_path / "invalid_label.csv",
        ["resume", "job", "label"],
        [["r1", "j1", "good"], ["r2", "j2", "amazing"]],
    )
    with pytest.raises(ValueError, match=r"Row 2.*invalid"):
        load_pairs_csv(invalid_label)

    missing_label = _write_csv(
        tmp_path / "missing_label.csv",
        ["resume", "job", "label"],
        [["r1", "j1", ""]],
    )
    with pytest.raises(ValueError, match=r"Row 1.*invalid|missing"):
        load_pairs_csv(missing_label)


def test_stratified_split_deterministic_disjoint_and_75_25() -> None:
    assert DEFAULT_TEST_RATIO == 0.25
    pairs = [
        _make_pair(i, label)
        for i, label in enumerate(
            [label for label in VALID_LABELS for _ in range(4)],
            start=1,
        )
    ]

    dev_a, test_a = stratified_split(pairs, seed=42)
    dev_b, test_b = stratified_split(pairs, seed=42)

    assert dev_a == dev_b
    assert test_a == test_b
    assert len(dev_a) == 9
    assert len(test_a) == 3

    dev_ids = {p.row_index for p in dev_a}
    test_ids = {p.row_index for p in test_a}
    assert dev_ids.isdisjoint(test_ids)
    assert dev_ids | test_ids == {p.row_index for p in pairs}

    assert {p.label for p in test_a} == set(VALID_LABELS)
    for label in VALID_LABELS:
        assert sum(1 for p in test_a if p.label == label) == 1
        assert sum(1 for p in dev_a if p.label == label) == 3

    assert [p.row_index for p in dev_a] == sorted(p.row_index for p in dev_a)
    assert [p.row_index for p in test_a] == sorted(p.row_index for p in test_a)


def test_stratified_split_single_per_label_and_invalid_ratio() -> None:
    tiny = [
        _make_pair(1, "good"),
        _make_pair(2, "average"),
        _make_pair(3, "poor"),
    ]
    dev, test = stratified_split(tiny, seed=7)
    assert len(dev) == 2
    assert len(test) == 1
    assert {p.row_index for p in dev} | {p.row_index for p in test} == {1, 2, 3}

    with pytest.raises(ValueError, match="test_ratio"):
        stratified_split(tiny, test_ratio=0.0)
    with pytest.raises(ValueError, match="test_ratio"):
        stratified_split(tiny, test_ratio=1.0)


def test_spearman_rank_correlation_cases() -> None:
    assert spearman_rank_correlation([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman_rank_correlation([1, 2, 3, 4], [40, 30, 20, 10]) == pytest.approx(-1.0)

    # Ties: xs=[1, 2, 2, 3] -> ranks [1, 2.5, 2.5, 4] (mean 2.5, centered [-1.5, 0, 0, 1.5])
    # ys=[10, 20, 30, 40] -> ranks [1, 2, 3, 4] (mean 2.5, centered [-1.5, -0.5, 0.5, 1.5])
    # cov = 2.25 + 2.25 = 4.5, var_x = 4.5, var_y = 5.0
    expected_tie = 4.5 / math.sqrt(4.5 * 5.0)
    assert spearman_rank_correlation([1, 2, 2, 3], [10, 20, 30, 40]) == pytest.approx(expected_tie)

    assert spearman_rank_correlation([5], [1]) is None
    assert spearman_rank_correlation([5, 5, 5], [1, 2, 3]) is None
    assert spearman_rank_correlation([1, 2, 3], [2, 2, 2]) is None

    with pytest.raises(ValueError, match="equal length"):
        spearman_rank_correlation([1, 2], [1, 2, 3])


def test_compute_method_metrics_exact_values() -> None:
    labels = ["good", "good", "average", "poor"]
    scores = [90.0, 70.0, 70.0, 20.0]

    metrics = compute_method_metrics("TestMethod", labels, scores)

    assert metrics.method_name == "TestMethod"
    assert metrics.total_pairs == 4
    assert metrics.label_counts == {"good": 2, "average": 1, "poor": 1}
    assert metrics.label_means["good"] == pytest.approx(80.0)
    assert metrics.label_means["average"] == pytest.approx(70.0)
    assert metrics.label_means["poor"] == pytest.approx(20.0)
    assert metrics.good_poor_gap == pytest.approx(60.0)
    assert metrics.spearman_n == 4
    assert metrics.spearman_rho == pytest.approx(
        spearman_rank_correlation(scores, [LABEL_TO_ORDINAL[l] for l in labels])
    )
    # Ordered label pairs:
    # (good 90, avg 70) correct
    # (good 70, avg 70) tie -> incorrect (strict >)
    # (good 90, poor 20) correct
    # (good 70, poor 20) correct
    # (avg 70, poor 20) correct
    assert metrics.pairwise_total == 5
    assert metrics.pairwise_correct == 4
    assert metrics.pairwise_accuracy == pytest.approx(4 / 5)


def test_score_pairs_three_methods_including_zero_jd_skills() -> None:
    skills_map = {"Python": ["python"], "Docker": ["docker"]}
    embedder = TokenBagEmbedder(max_tokens=120)
    pairs = [
        LabeledPair(
            row_index=1,
            resume_source="r1",
            job_source="j1",
            label="good",
            resume_lines=["Experienced with Python and Docker."],
            job_text="Seeking Python and Docker skills.",
        ),
        LabeledPair(
            row_index=2,
            resume_source="r2",
            job_source="j2",
            label="poor",
            resume_lines=["Marketing strategy and copywriting."],
            job_text="Brand storytelling and communications.",
        ),
    ]

    scored = score_pairs(pairs, skills_map, embedder, skill_weight=0.6)
    assert len(scored) == 2

    emb1 = round(
        100.0 * compute_embedding_similarity(pairs[0].resume_lines[0], pairs[0].job_text, embedder),
        1,
    )
    assert scored[0].skill_score == 100.0
    assert scored[0].embedding_score == emb1
    assert scored[0].skills_only_score == 100.0
    assert scored[0].embedding_only_score == emb1
    assert scored[0].combined_score == round(0.6 * 100.0 + 0.4 * emb1, 1)

    emb2 = round(
        100.0 * compute_embedding_similarity(pairs[1].resume_lines[0], pairs[1].job_text, embedder),
        1,
    )
    assert scored[1].skill_score is None
    assert scored[1].skills_only_score == 0.0
    assert scored[1].embedding_only_score == emb2
    assert scored[1].combined_score == emb2


def test_tune_skill_weight_dev_only_zero_test_leakage(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # Build 12 pairs (4 per label). With test_ratio=0.25, seed=42 -> 9 dev, 3 test.
    # On dev: skills match the label perfectly, while embeddings are intentionally inverted.
    # Changing labels inside the test split MUST NOT change the selected best_skill_weight.
    skills_map = {"Python": ["python"], "Docker": ["docker"]}
    skills_file = tmp_path / "skills.json"
    skills_file.write_text('{"Python": ["python"], "Docker": ["docker"]}', encoding="utf-8")

    base_rows: list[list[str]] = []
    for label in VALID_LABELS:
        for idx in range(4):
            if label == "good":
                resume = f"Python Docker emb_lo row{label}{idx}"
                job = f"Python Docker emb_hi row{label}{idx}"
            elif label == "average":
                resume = f"Python emb_mid row{label}{idx}"
                job = f"Python Docker emb_hi row{label}{idx}"
            else:
                resume = f"Cooking emb_hi row{label}{idx}"
                job = f"Python Docker emb_hi row{label}{idx}"
            base_rows.append([resume, job, label])

    csv_a = _write_csv(tmp_path / "pairs_a.csv", ["resume", "job", "label"], base_rows)
    pairs_a = load_pairs_csv(csv_a)
    dev_a, test_a = stratified_split(pairs_a, test_ratio=0.25, seed=42)
    test_row_indices = {p.row_index for p in test_a}
    assert len(dev_a) == 9
    assert len(test_a) == 3

    # Invert labels strictly inside the test split.
    flip = {"good": "poor", "average": "good", "poor": "average"}
    mutated_rows = [
        [r, j, flip[lbl] if row_num in test_row_indices else lbl]
        for row_num, (r, j, lbl) in enumerate(base_rows, start=1)
    ]
    csv_b = _write_csv(tmp_path / "pairs_b.csv", ["resume", "job", "label"], mutated_rows)

    embedder = _DictEmbedder()
    dev_scored = score_pairs(dev_a, skills_map, embedder)
    tuning_unit = tune_skill_weight(dev_scored)
    assert tuning_unit.dev_pairs == 9
    assert tuning_unit.best_skill_weight > 0.5

    # Run CLI with --tune-weight on both CSVs and confirm identical selected weight.
    rc_a = main(
        [str(csv_a), "--tune-weight", "--skills", str(skills_file)],
        embedder=embedder,
    )
    out_a = capsys.readouterr().out
    rc_b = main(
        [str(csv_b), "--tune-weight", "--skills", str(skills_file)],
        embedder=embedder,
    )
    out_b = capsys.readouterr().out

    assert rc_a == 0
    assert rc_b == 0
    match_a = re.search(r"Selected skill_weight:\s*([0-9.]+)", out_a)
    match_b = re.search(r"Selected skill_weight:\s*([0-9.]+)", out_b)
    assert match_a and match_b
    assert match_a.group(1) == match_b.group(1)

    # Also verify --split test --tune-weight freezes the exact same dev-tuned weight.
    rc_test = main(
        [str(csv_a), "--split", "test", "--tune-weight", "--skills", str(skills_file)],
        embedder=embedder,
    )
    out_test = capsys.readouterr().out
    assert rc_test == 0
    match_test = re.search(r"Selected skill_weight:\s*([0-9.]+)", out_test)
    assert match_test
    assert match_test.group(1) == match_a.group(1)
    assert f"Combined (skill_weight={match_a.group(1)})" in out_test
    assert "Evaluated split: test (n=3)" in out_test


def test_report_includes_three_methods_and_pair_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = []
    for label in VALID_LABELS:
        for i in range(4):
            rows.append([f"Python role {label}{i}", f"Need Python {label}{i}", label])
    csv_path = _write_csv(tmp_path / "report_pairs.csv", ["resume", "job", "label"], rows)
    embedder = TokenBagEmbedder(max_tokens=120)

    rc = main([str(csv_path), "--tune-weight"], embedder=embedder)
    out = capsys.readouterr().out
    assert rc == 0

    assert "Total pairs: n=12" in out
    assert "Dev pairs: n=9" in out
    assert "Held-out test pairs: n=3" in out
    assert "Evaluated split: dev (n=9)" in out
    assert "Weight Tuning (dev only, n=9):" in out
    assert "Per-Pair Scores (n=9):" in out

    for method_header in ("Skills-only", "Embedding-only", "Combined (skill_weight="):
        assert method_header in out

    # Every metric line must explicitly include pair counts.
    assert out.count("Pairs evaluated: n=9") == 3
    assert len(re.findall(r"Spearman rho: .+ \(n=9\)", out)) == 3
    assert len(re.findall(r"Pairwise accuracy: .+ \(\d+/\d+ ordered label pairs, n=9 pairs\)", out)) == 3
    assert len(re.findall(r"good mean: .+ \(n=3\)", out)) == 3
    assert len(re.findall(r"average mean: .+ \(n=3\)", out)) == 3
    assert len(re.findall(r"poor mean: .+ \(n=3\)", out)) == 3
    assert len(re.findall(r"good - poor gap: .+ \(n_good=3, n_poor=3\)", out)) == 3

    # Direct format_evaluation_report call smoke check with custom counts
    sample_scores = [
        PairScores(1, "good", 100.0, 80.0, 100.0, 80.0, 92.0),
        PairScores(2, "poor", 0.0, 20.0, 0.0, 20.0, 8.0),
    ]
    direct = format_evaluation_report(
        total_pairs=4,
        dev_pairs=2,
        test_pairs=2,
        evaluated_split="dev",
        scored_pairs=sample_scores,
        skill_weight=DEFAULT_SKILL_WEIGHT,
    )
    assert "average mean: N/A (n=0)" in direct
    assert "good - poor gap: 100.0 (n_good=1, n_poor=1)" in direct
    assert "Per-Pair Scores (n=2):" in direct


def test_cli_default_dev_split_and_test_split_isolation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [
        [f"Python dev{i}", f"Python job{i}", label]
        for i, label in enumerate([lbl for lbl in VALID_LABELS for _ in range(4)], start=1)
    ]
    csv_path = _write_csv(tmp_path / "split_pairs.csv", ["resume", "job", "label"], rows)
    pairs = load_pairs_csv(csv_path)
    dev_pairs, test_pairs = stratified_split(pairs, test_ratio=0.25, seed=42)
    embedder = TokenBagEmbedder(max_tokens=120)

    rc_dev = main([str(csv_path)], embedder=embedder)
    out_dev = capsys.readouterr().out
    assert rc_dev == 0
    assert "Evaluated split: dev (n=9)" in out_dev

    dev_table_section = out_dev.split("Per-Pair Scores (n=9):")[1]
    dev_table_rows = {
        int(m.group(1))
        for m in re.finditer(r"^\s+(\d+)\s+\|", dev_table_section, flags=re.MULTILINE)
    }
    assert dev_table_rows == {p.row_index for p in dev_pairs}
    assert dev_table_rows.isdisjoint({p.row_index for p in test_pairs})

    rc_test = main([str(csv_path), "--split", "test"], embedder=embedder)
    out_test = capsys.readouterr().out
    assert rc_test == 0
    assert "Evaluated split: test (n=3)" in out_test

    test_table_section = out_test.split("Per-Pair Scores (n=3):")[1]
    test_table_rows = {
        int(m.group(1))
        for m in re.finditer(r"^\s+(\d+)\s+\|", test_table_section, flags=re.MULTILINE)
    }
    assert test_table_rows == {p.row_index for p in test_pairs}


def test_cli_error_cases(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    embedder = TokenBagEmbedder(max_tokens=120)

    rc_missing = main([str(tmp_path / "nonexistent.csv")], embedder=embedder)
    err_missing = capsys.readouterr().err
    assert rc_missing == 1
    assert err_missing.startswith("Error:")

    bad_label_csv = _write_csv(
        tmp_path / "bad_label.csv",
        ["resume", "job", "label"],
        [["Python dev", "Python job", "great"]],
    )
    rc_bad_label = main([str(bad_label_csv)], embedder=embedder)
    err_bad_label = capsys.readouterr().err
    assert rc_bad_label == 1
    assert err_bad_label.startswith("Error:")
    assert "Row 1" in err_bad_label

    good_csv = _write_csv(
        tmp_path / "ok.csv",
        ["resume", "job", "label"],
        [["Python dev", "Python job", "good"]],
    )
    for bad_weight in ("-0.1", "1.5"):
        rc_weight = main([str(good_csv), "--skill-weight", bad_weight], embedder=embedder)
        err_weight = capsys.readouterr().err
        assert rc_weight == 1
        assert err_weight.startswith("Error:")
