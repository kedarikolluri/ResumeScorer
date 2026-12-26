"""PDF text extraction for resume files."""

from __future__ import annotations

import io
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import EmptyFileError, FileNotDecryptedError, PdfReadError

_PDF_READ_ERRORS = (
    PdfReadError,
    EmptyFileError,
    FileNotDecryptedError,
    ValueError,
    OSError,
    KeyError,
    TypeError,
    IndexError,
    AttributeError,
    NotImplementedError,
)


class PDFExtractionError(Exception):
    """Base exception for resume PDF extraction failures."""


class UnreadablePDFError(PDFExtractionError):
    """Raised when a PDF file is corrupted, unreadable, or password-protected."""


class ScannedPDFError(PDFExtractionError):
    """Raised when a PDF has no extractable text (e.g., scanned or image-only)."""


def _extract_lines_from_reader(reader: PdfReader, source_label: str) -> list[str]:
    """Extract non-empty verbatim lines from an initialized ``PdfReader``."""
    if reader.is_encrypted:
        try:
            decrypted = reader.decrypt("")
        except Exception as exc:
            raise UnreadablePDFError(
                f"Resume PDF '{source_label}' is password-protected or encrypted and cannot be read."
            ) from exc
        if decrypted == 0:
            raise UnreadablePDFError(
                f"Resume PDF '{source_label}' is password-protected or encrypted and cannot be read."
            )

    try:
        pages = list(reader.pages)
    except _PDF_READ_ERRORS as exc:
        raise UnreadablePDFError(
            f"Could not read pages from resume PDF '{source_label}': the file appears to be corrupted or unreadable."
        ) from exc

    if len(pages) == 0:
        raise ScannedPDFError(
            f"Resume PDF '{source_label}' has no pages and no extractable text; it may be scanned or image-only."
        )

    lines: list[str] = []
    for page in pages:
        try:
            text = page.extract_text() or ""
        except _PDF_READ_ERRORS as exc:
            raise UnreadablePDFError(
                f"Failed to extract text from resume PDF '{source_label}': the file appears to be corrupted or unreadable."
            ) from exc

        for raw_line in text.splitlines():
            stripped = raw_line.strip()
            if stripped:
                lines.append(stripped)

    if not lines or not any(ch.isalnum() for line in lines for ch in line):
        raise ScannedPDFError(
            f"Resume PDF '{source_label}' appears to be scanned or image-only and has no extractable text."
        )

    return lines


def extract_resume_lines_from_bytes(
    pdf_bytes: bytes,
    source_name: str = "uploaded.pdf",
) -> list[str]:
    """Extract non-empty verbatim lines of text from raw PDF bytes in memory.

    Raises:
        UnreadablePDFError: If ``pdf_bytes`` is empty, corrupted, unreadable,
            or password-protected.
        ScannedPDFError: If the PDF has no pages or no extractable
            alphanumeric text.
    """
    if not pdf_bytes:
        raise UnreadablePDFError(
            f"Resume PDF '{source_name}' is empty or unreadable."
        )

    try:
        reader = PdfReader(io.BytesIO(pdf_bytes))
    except _PDF_READ_ERRORS as exc:
        raise UnreadablePDFError(
            f"Could not read resume PDF '{source_name}': the file appears to be corrupted or unreadable."
        ) from exc

    return _extract_lines_from_reader(reader, source_name)


def extract_resume_lines(pdf_path: str | Path) -> list[str]:
    """Extract non-empty verbatim lines of text from a resume PDF.

    Preserves the exact text of each line, only stripping surrounding
    whitespace and dropping blank lines.

    Raises:
        FileNotFoundError: If ``pdf_path`` does not exist.
        UnreadablePDFError: If the file is a directory, corrupted, unreadable,
            or password-protected.
        ScannedPDFError: If the PDF has no pages or no extractable
            alphanumeric text.
    """
    path = Path(pdf_path)

    if not path.exists():
        raise FileNotFoundError(f"Resume PDF not found: {path}")

    if not path.is_file():
        raise UnreadablePDFError(
            f"Resume PDF path is not a readable file (may be a directory): {path}"
        )

    try:
        reader = PdfReader(str(path))
    except _PDF_READ_ERRORS as exc:
        raise UnreadablePDFError(
            f"Could not read resume PDF '{path}': the file appears to be corrupted or unreadable."
        ) from exc

    return _extract_lines_from_reader(reader, str(path))
