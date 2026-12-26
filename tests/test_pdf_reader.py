"""Unit tests for resume_matcher.pdf_reader."""

from pathlib import Path

import pytest
from conftest import (
    SAMPLE_RESUME_LINES,
    make_corrupt_pdf,
    make_encrypted_pdf,
    make_scanned_pdf,
    make_text_pdf,
)
from fpdf import FPDF

from resume_matcher.pdf_reader import (
    PDFExtractionError,
    ScannedPDFError,
    UnreadablePDFError,
    extract_resume_lines,
    extract_resume_lines_from_bytes,
)


def test_extract_sample_resume_pdf_returns_verbatim_lines(
    sample_resume_pdf: Path,
) -> None:
    lines = extract_resume_lines(sample_resume_pdf)
    assert lines == SAMPLE_RESUME_LINES


def test_extract_multipage_pdf_preserves_order_and_drops_blank_lines(
    tmp_path: Path,
) -> None:
    pdf_path = tmp_path / "multipage.pdf"
    pdf = FPDF()
    pdf.set_font("Helvetica", size=11)

    pdf.add_page()
    pdf.multi_cell(0, 7, text="  Jordan Lee  ", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(7)
    pdf.multi_cell(
        0, 7, text="Built APIs with Python and FastAPI.", new_x="LMARGIN", new_y="NEXT"
    )

    pdf.add_page()
    pdf.multi_cell(
        0, 7, text="Deployed services using Docker and AWS.", new_x="LMARGIN", new_y="NEXT"
    )
    pdf.output(str(pdf_path))

    lines = extract_resume_lines(str(pdf_path))
    assert lines == [
        "Jordan Lee",
        "Built APIs with Python and FastAPI.",
        "Deployed services using Docker and AWS.",
    ]


def test_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.pdf"
    with pytest.raises(FileNotFoundError, match=str(missing)):
        extract_resume_lines(missing)


def test_directory_path_raises_unreadable_pdf_error(tmp_path: Path) -> None:
    with pytest.raises(UnreadablePDFError, match="directory"):
        extract_resume_lines(tmp_path)


def test_corrupt_pdf_raises_unreadable_pdf_error(tmp_path: Path) -> None:
    corrupt_path = make_corrupt_pdf(tmp_path / "corrupt.pdf")
    with pytest.raises(UnreadablePDFError, match="(?i)corrupt|unreadable"):
        extract_resume_lines(corrupt_path)


def test_empty_pdf_raises_unreadable_pdf_error(tmp_path: Path) -> None:
    empty_path = tmp_path / "empty.pdf"
    empty_path.write_bytes(b"")
    with pytest.raises(UnreadablePDFError, match="(?i)corrupt|unreadable"):
        extract_resume_lines(empty_path)


def test_encrypted_pdf_raises_unreadable_pdf_error(tmp_path: Path) -> None:
    encrypted_path = make_encrypted_pdf(tmp_path / "encrypted.pdf", password="secret")
    with pytest.raises(UnreadablePDFError, match="(?i)password|encrypted"):
        extract_resume_lines(encrypted_path)


def test_scanned_blank_pdf_raises_scanned_pdf_error(tmp_path: Path) -> None:
    scanned_path = make_scanned_pdf(tmp_path / "scanned.pdf")
    with pytest.raises(
        ScannedPDFError, match="(?i)scanned|image-only|no extractable text"
    ):
        extract_resume_lines(scanned_path)


def test_punctuation_only_pdf_raises_scanned_pdf_error(tmp_path: Path) -> None:
    punct_path = make_text_pdf(tmp_path / "punctuation.pdf", ["---", "... !!! ***"])
    with pytest.raises(
        ScannedPDFError, match="(?i)scanned|image-only|no extractable text"
    ):
        extract_resume_lines(punct_path)


def test_exception_hierarchy() -> None:
    assert issubclass(UnreadablePDFError, PDFExtractionError)
    assert issubclass(ScannedPDFError, PDFExtractionError)


def test_extract_resume_lines_from_bytes_valid_pdf(
    sample_resume_pdf: Path,
) -> None:
    pdf_bytes = sample_resume_pdf.read_bytes()
    lines = extract_resume_lines_from_bytes(pdf_bytes, source_name="resume.pdf")
    assert lines == SAMPLE_RESUME_LINES


def test_extract_resume_lines_from_bytes_empty_bytes() -> None:
    with pytest.raises(UnreadablePDFError, match="(?i)empty|unreadable"):
        extract_resume_lines_from_bytes(b"", source_name="empty.pdf")


def test_extract_resume_lines_from_bytes_corrupt_bytes() -> None:
    with pytest.raises(UnreadablePDFError, match="(?i)corrupt|unreadable"):
        extract_resume_lines_from_bytes(b"%PDF-1.4\nnot valid pdf data", source_name="bad.pdf")


def test_extract_resume_lines_from_bytes_encrypted_pdf(tmp_path: Path) -> None:
    encrypted_path = make_encrypted_pdf(tmp_path / "encrypted.pdf", password="secret")
    with pytest.raises(UnreadablePDFError, match="(?i)password|encrypted"):
        extract_resume_lines_from_bytes(
            encrypted_path.read_bytes(), source_name="encrypted.pdf"
        )


def test_extract_resume_lines_from_bytes_scanned_blank_pdf(tmp_path: Path) -> None:
    scanned_path = make_scanned_pdf(tmp_path / "scanned.pdf")
    with pytest.raises(
        ScannedPDFError, match="(?i)scanned|image-only|no extractable text"
    ):
        extract_resume_lines_from_bytes(
            scanned_path.read_bytes(), source_name="scanned.pdf"
        )
