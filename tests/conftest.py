"""Shared pytest helpers and synthetic fixtures (no real resumes)."""

from __future__ import annotations

import hashlib
import math
import re
from pathlib import Path

import pytest
from fpdf import FPDF
from pypdf import PdfWriter


SAMPLE_RESUME_LINES = [
    "Alex Rivera",
    "Software Engineer",
    "Built interactive web dashboards using JS and ReactJS.",
    "Developed REST APIs with Python 3 and FastAPI.",
    "Managed relational data in Postgres with optimized queries.",
    "Deployed microservices to K8s clusters on Linux servers.",
    "Collaborated with Git and automated CI/CD pipelines.",
]

SAMPLE_JD_TEXT = """Senior Full-Stack Engineer

Requirements:
- Strong proficiency in JavaScript and React
- Backend experience with Python and FastAPI
- Experience with PostgreSQL databases
- Hands-on Docker and AWS experience
"""

_TOKEN_RE = re.compile(r"[a-z0-9+#]+")


class TokenBagEmbedder:
    """Deterministic offline embedder that simulates a model token limit.

    Maps lowercased tokens into a hashed bag-of-words L2-normalized vector.
    When ``max_tokens`` is set, each input text is truncated to its first
    ``max_tokens`` whitespace-delimited words before hashing so tests can
    verify chunking captures text beyond a model's context window.
    """

    def __init__(self, dim: int = 256, max_tokens: int | None = 120) -> None:
        self.dim = dim
        self.max_tokens = max_tokens
        self.seen_texts: list[str] = []

    def _vectorize(self, text: str) -> list[float]:
        if self.max_tokens is not None:
            words = text.split()[: self.max_tokens]
            effective = " ".join(words)
        else:
            effective = text

        vec = [0.0] * self.dim
        for token in _TOKEN_RE.findall(effective.lower()):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest, "big") % self.dim
            vec[idx] += 1.0

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            return vec
        return [v / norm for v in vec]

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed each text independently after applying ``max_tokens``."""
        self.seen_texts.extend(texts)
        return [self._vectorize(text) for text in texts]


def make_text_pdf(path: Path, lines: list[str]) -> Path:
    """Create a synthetic text-based PDF containing the given lines."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    for line in lines:
        pdf.multi_cell(0, 7, text=line, new_x="LMARGIN", new_y="NEXT")
    pdf.output(str(path))
    return path


def make_scanned_pdf(path: Path) -> Path:
    """Create a synthetic PDF with a blank/image-only page (no extractable text)."""
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    with path.open("wb") as f:
        writer.write(f)
    return path


def make_corrupt_pdf(path: Path) -> Path:
    """Create a corrupted / non-PDF file with a .pdf extension."""
    path.write_bytes(b"not a valid pdf file %%broken")
    return path


def make_encrypted_pdf(path: Path, password: str = "secret") -> Path:
    """Create a password-protected synthetic PDF."""
    raw_pdf = path.with_name(f"{path.stem}_raw.pdf")
    make_text_pdf(raw_pdf, ["Protected synthetic resume line with Python."])
    writer = PdfWriter(clone_from=str(raw_pdf))
    writer.encrypt(password)
    with path.open("wb") as f:
        writer.write(f)
    raw_pdf.unlink()
    return path


@pytest.fixture
def sample_resume_pdf(tmp_path: Path) -> Path:
    """Return path to a synthetic sample resume PDF."""
    return make_text_pdf(tmp_path / "sample_resume.pdf", SAMPLE_RESUME_LINES)


@pytest.fixture
def sample_jd_file(tmp_path: Path) -> Path:
    """Return path to a synthetic sample job description text file."""
    jd_path = tmp_path / "sample_jd.txt"
    jd_path.write_text(SAMPLE_JD_TEXT, encoding="utf-8")
    return jd_path


@pytest.fixture
def fake_embedder() -> TokenBagEmbedder:
    """Return a deterministic offline embedder with a simulated 120-word limit."""
    return TokenBagEmbedder(max_tokens=120)
