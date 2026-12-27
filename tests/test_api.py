"""Offline TestClient suite for the FastAPI backend."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

# Importing resume_matcher.api constructs the default module-level app, which
# calls load_dotenv(). Restore os.environ afterwards so offline pytest runs
# never leak local .env secrets into unrelated or live-only tests.
_ENV_BEFORE_API_IMPORT = dict(os.environ)
from resume_matcher import api as _api_module  # noqa: E402
from resume_matcher.api import (  # noqa: E402
    MAX_JD_CHARS,
    MAX_PDF_BYTES,
    MAX_RESUME_CHARS,
    SlidingWindowRateLimiter,
    create_app,
)

os.environ.clear()
os.environ.update(_ENV_BEFORE_API_IMPORT)
del _ENV_BEFORE_API_IMPORT


@pytest.fixture(autouse=True)
def _disable_dotenv_in_api_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_api_module, "load_dotenv", lambda *args, **kwargs: False)
from resume_matcher.db import InMemoryJobStore
from resume_matcher.matcher import match_resume_to_jd
from resume_matcher.pdf_reader import extract_resume_lines_from_bytes
from resume_matcher.skills import load_skills
from resume_matcher.suggestions import (
    REDACTED_EMAIL,
    REDACTED_LINK,
    REDACTED_PHONE,
    UNAVAILABLE_SUGGESTIONS_NOTICE,
    FakeSuggestionProvider,
    FallbackSuggestionProvider,
    OpenAICompatibleSuggestionProvider,
    SuggestionItem,
    SuggestionProvider,
)
from conftest import (
    SAMPLE_JD_TEXT,
    SAMPLE_RESUME_LINES,
    TokenBagEmbedder,
    make_corrupt_pdf,
    make_encrypted_pdf,
    make_scanned_pdf,
    make_text_pdf,
)

SESSION_A = "session-alpha-1234567890"
SESSION_B = "session-bravo-0987654321"


def _build_client(
    *,
    embedder: TokenBagEmbedder | None = None,
    job_store: InMemoryJobStore | None = None,
    suggestion_provider: SuggestionProvider | None = None,
    max_jobs_per_session: int = 20,
    general_rate_limiter: SlidingWindowRateLimiter | None = None,
    llm_rate_limiter: SlidingWindowRateLimiter | None = None,
    trust_proxy_headers: bool | None = None,
    trusted_proxy_hops: int | None = None,
    static_dir: str | Path | None = None,
) -> tuple[TestClient, TokenBagEmbedder, InMemoryJobStore | None, SuggestionProvider]:
    active_embedder = embedder or TokenBagEmbedder(dim=256, max_tokens=120)
    active_store = job_store
    active_provider = (
        suggestion_provider
        if suggestion_provider is not None
        else FakeSuggestionProvider()
    )
    app = create_app(
        embedder=active_embedder,
        job_store=active_store,
        suggestion_provider=active_provider,
        skills_map=load_skills(),
        max_jobs_per_session=max_jobs_per_session,
        general_rate_limiter=general_rate_limiter
        or SlidingWindowRateLimiter(max_requests=100, window_seconds=60),
        llm_rate_limiter=llm_rate_limiter
        or SlidingWindowRateLimiter(max_requests=20, window_seconds=60),
        trust_proxy_headers=trust_proxy_headers,
        trusted_proxy_hops=trusted_proxy_hops,
        static_dir=static_dir,
    )
    return TestClient(app), active_embedder, active_store, active_provider


def _pdf_bytes(tmp_path: Path, name: str, lines: list[str]) -> bytes:
    path = make_text_pdf(tmp_path / name, lines)
    return path.read_bytes()


def test_health_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "")
    embedder = TokenBagEmbedder(dim=256)
    store = InMemoryJobStore(embedding_dim=embedder.dim)
    provider = FakeSuggestionProvider(provider_name="fake-test")
    client, _, _, _ = _build_client(
        embedder=embedder,
        job_store=store,
        suggestion_provider=provider,
        max_jobs_per_session=15,
    )

    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data == {
        "status": "ok",
        "database_configured": True,
        "llm_configured": True,
        "llm_provider": "fake-test",
        "llm_primary_provider": "fake-test",
        "llm_fallback_provider": None,
        "llm_fallback_configured": False,
        "max_jobs_per_session": 15,
        "max_pdf_bytes": MAX_PDF_BYTES,
        "max_resume_chars": MAX_RESUME_CHARS,
        "max_jd_chars": MAX_JD_CHARS,
    }


def test_match_matches_cli_and_skips_llm_by_default(tmp_path: Path) -> None:
    embedder = TokenBagEmbedder(dim=256)
    store = InMemoryJobStore(embedding_dim=embedder.dim)
    provider = FakeSuggestionProvider()
    client, _, _, _ = _build_client(
        embedder=embedder,
        job_store=store,
        suggestion_provider=provider,
    )

    pdf_data = _pdf_bytes(tmp_path, "resume.pdf", SAMPLE_RESUME_LINES)
    extracted_lines = extract_resume_lines_from_bytes(pdf_data, "resume.pdf")
    expected = match_resume_to_jd(
        extracted_lines,
        SAMPLE_JD_TEXT,
        load_skills(),
        embedder=embedder,
        skill_weight=0.6,
    )

    resp = client.post(
        "/api/match",
        files={"resume": ("resume.pdf", pdf_data, "application/pdf")},
        data={
            "job_description": SAMPLE_JD_TEXT,
            "skill_weight": "0.6",
            "include_suggestions": "false",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["match_score"] == expected.match_score
    assert body["skill_score"] == expected.skill_score
    assert body["embedding_score"] == expected.embedding_score
    assert body["matched_skills"] == expected.matched_skills
    assert body["missing_skills"] == expected.missing_skills
    assert body["supporting_lines"] == expected.supporting_lines
    assert body["suggestions"] is None
    assert body["discarded_suggestions_count"] == 0
    assert provider.call_count == 0


def test_match_suggestions_consent_redaction_and_grounding(tmp_path: Path) -> None:
    pii_lines = [
        "Alex Rivera",
        "Contact: alex.rivera@example.com | (555) 123-4567 | https://github.com/alexrivera",
        "Built interactive web dashboards using JS and ReactJS.",
        "Developed REST APIs with Python 3 and FastAPI.",
        "Managed relational data in Postgres with optimized queries.",
    ]
    pdf_data = _pdf_bytes(tmp_path, "pii_resume.pdf", pii_lines)

    hallucinated = SuggestionItem(
        suggestion="Highlight your Rust kernel development.",
        cited_line="Built a distributed database from scratch in Rust.",
    )
    valid = SuggestionItem(
        suggestion="Clarify API scope using only facts already stated on this line.",
        cited_line="Developed REST APIs with Python 3 and FastAPI.",
    )
    provider = FakeSuggestionProvider(
        suggestions=[valid, hallucinated],
        provider_name="fake-grounded",
    )
    embedder = TokenBagEmbedder(dim=256)
    store = InMemoryJobStore(embedding_dim=embedder.dim)
    client, _, _, _ = _build_client(
        embedder=embedder,
        job_store=store,
        suggestion_provider=provider,
    )

    # Without explicit consent -> 400 and LLM never called
    no_consent = client.post(
        "/api/match",
        files={"resume": ("pii_resume.pdf", pdf_data, "application/pdf")},
        data={
            "job_description": SAMPLE_JD_TEXT,
            "include_suggestions": "true",
            "llm_consent": "false",
        },
    )
    assert no_consent.status_code == 400
    assert provider.call_count == 0

    # With consent -> redacted PII, grounded citations only, honest missing-skill guidance
    with_consent = client.post(
        "/api/match",
        files={"resume": ("pii_resume.pdf", pdf_data, "application/pdf")},
        data={
            "job_description": SAMPLE_JD_TEXT,
            "include_suggestions": "true",
            "llm_consent": "true",
        },
    )
    assert with_consent.status_code == 200
    assert provider.call_count == 1
    sent_text = "\n".join(provider.last_redacted_lines)
    assert "alex.rivera@example.com" not in sent_text
    assert "555" not in sent_text
    assert "github.com/alexrivera" not in sent_text
    assert REDACTED_EMAIL in sent_text
    assert REDACTED_PHONE in sent_text
    assert REDACTED_LINK in sent_text

    body = with_consent.json()
    assert body["suggestions_provider"] == "fake-grounded"
    assert body["discarded_suggestions_count"] == 1
    assert body["suggestions"] == [
        {
            "suggestion": valid.suggestion,
            "cited_line": valid.cited_line,
        }
    ]
    assert body["missing_skills"]
    guidance = body["missing_skill_guidance"]
    assert len(guidance) == len(body["missing_skills"])
    for item in guidance:
        assert "add this only if you have used it" in item["message"]


def test_match_suggestions_returns_503_when_llm_unconfigured(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    embedder = TokenBagEmbedder(dim=256)
    store = InMemoryJobStore(embedding_dim=embedder.dim)
    unconfigured = OpenAICompatibleSuggestionProvider(api_key="")
    client, _, _, _ = _build_client(
        embedder=embedder,
        job_store=store,
        suggestion_provider=unconfigured,
    )

    health = client.get("/api/health").json()
    assert health["llm_configured"] is False

    pdf_data = _pdf_bytes(tmp_path, "resume.pdf", SAMPLE_RESUME_LINES)
    resp = client.post(
        "/api/match",
        files={"resume": ("resume.pdf", pdf_data, "application/pdf")},
        data={
            "job_description": SAMPLE_JD_TEXT,
            "include_suggestions": "true",
            "llm_consent": "true",
        },
    )
    assert resp.status_code == 503


def test_validation_and_pdf_only_enforcement(tmp_path: Path) -> None:
    embedder = TokenBagEmbedder(dim=256)
    store = InMemoryJobStore(embedding_dim=embedder.dim)
    client, _, _, _ = _build_client(embedder=embedder, job_store=store)

    # .txt file rejected
    resp_txt = client.post(
        "/api/match",
        files={"resume": ("resume.txt", b"Python FastAPI", "text/plain")},
        data={"job_description": SAMPLE_JD_TEXT},
    )
    assert resp_txt.status_code == 400

    # .pdf without %PDF- magic bytes rejected
    resp_fake_pdf = client.post(
        "/api/match",
        files={"resume": ("fake.pdf", b"not really a pdf", "application/pdf")},
        data={"job_description": SAMPLE_JD_TEXT},
    )
    assert resp_fake_pdf.status_code == 400

    # Oversized >5 MB PDF rejected with 413
    oversized = b"%PDF-1.4\n" + (b"A" * MAX_PDF_BYTES)
    resp_big = client.post(
        "/api/match",
        files={"resume": ("big.pdf", oversized, "application/pdf")},
        data={"job_description": SAMPLE_JD_TEXT},
    )
    assert resp_big.status_code == 413

    # Corrupt PDF rejected
    corrupt_bytes = make_corrupt_pdf(tmp_path / "corrupt.pdf").read_bytes()
    resp_corrupt = client.post(
        "/api/match",
        files={"resume": ("corrupt.pdf", corrupt_bytes, "application/pdf")},
        data={"job_description": SAMPLE_JD_TEXT},
    )
    assert resp_corrupt.status_code == 400

    # Encrypted PDF rejected
    encrypted_bytes = make_encrypted_pdf(tmp_path / "encrypted.pdf").read_bytes()
    resp_encrypted = client.post(
        "/api/match",
        files={"resume": ("encrypted.pdf", encrypted_bytes, "application/pdf")},
        data={"job_description": SAMPLE_JD_TEXT},
    )
    assert resp_encrypted.status_code == 400

    # Scanned (blank/image-only) PDF rejected
    scanned_bytes = make_scanned_pdf(tmp_path / "scanned.pdf").read_bytes()
    resp_scanned = client.post(
        "/api/match",
        files={"resume": ("scanned.pdf", scanned_bytes, "application/pdf")},
        data={"job_description": SAMPLE_JD_TEXT},
    )
    assert resp_scanned.status_code == 400

    valid_pdf = _pdf_bytes(tmp_path, "valid.pdf", SAMPLE_RESUME_LINES)

    # Empty JD rejected
    resp_empty_jd = client.post(
        "/api/match",
        files={"resume": ("valid.pdf", valid_pdf, "application/pdf")},
        data={"job_description": "   \n  "},
    )
    assert resp_empty_jd.status_code == 400

    # Oversized JD rejected
    resp_long_jd = client.post(
        "/api/match",
        files={"resume": ("valid.pdf", valid_pdf, "application/pdf")},
        data={"job_description": "x" * (MAX_JD_CHARS + 1)},
    )
    assert resp_long_jd.status_code == 400

    # Extracted resume text >50,000 chars rejected
    long_line = " ".join(["python"] * 150)  # 1,049 chars
    long_lines = [long_line for _ in range(52)]  # >54,000 chars, tiny PDF bytes
    long_pdf = _pdf_bytes(tmp_path, "long_text.pdf", long_lines)
    assert len(long_pdf) < MAX_PDF_BYTES
    resp_long_resume = client.post(
        "/api/match",
        files={"resume": ("long_text.pdf", long_pdf, "application/pdf")},
        data={"job_description": SAMPLE_JD_TEXT},
    )
    assert resp_long_resume.status_code == 400

    # Invalid skill_weight rejected
    for bad_weight in ("-0.1", "1.5"):
        resp_weight = client.post(
            "/api/match",
            files={"resume": ("valid.pdf", valid_pdf, "application/pdf")},
            data={"job_description": SAMPLE_JD_TEXT, "skill_weight": bad_weight},
        )
        assert resp_weight.status_code == 400


def test_session_isolation(tmp_path: Path) -> None:
    embedder = TokenBagEmbedder(dim=256)
    store = InMemoryJobStore(embedding_dim=embedder.dim)
    client, _, _, _ = _build_client(embedder=embedder, job_store=store)
    pdf_data = _pdf_bytes(tmp_path, "resume.pdf", SAMPLE_RESUME_LINES)

    # Missing or invalid X-Session-Id -> 400
    for bad_headers in ({}, {"X-Session-Id": "short"}):
        assert client.get("/api/jobs", headers=bad_headers).status_code == 400
        assert (
            client.post(
                "/api/jobs",
                headers=bad_headers,
                json={"title": "Role", "description": "Python FastAPI"},
            ).status_code
            == 400
        )
        assert (
            client.delete("/api/jobs/00000000-0000-0000-0000-000000000000", headers=bad_headers).status_code
            == 400
        )
        assert (
            client.post(
                "/api/jobs/rank",
                headers=bad_headers,
                files={"resume": ("resume.pdf", pdf_data, "application/pdf")},
            ).status_code
            == 400
        )

    headers_a = {"X-Session-Id": SESSION_A}
    headers_b = {"X-Session-Id": SESSION_B}

    job_a1 = client.post(
        "/api/jobs",
        headers=headers_a,
        json={"title": "Backend Engineer", "description": "Python and FastAPI APIs."},
    )
    job_a2 = client.post(
        "/api/jobs",
        headers=headers_a,
        json={"title": "Platform Engineer", "description": "Kubernetes and Linux."},
    )
    assert job_a1.status_code == 201
    assert job_a2.status_code == 201
    job_a1_id = job_a1.json()["id"]

    # Session B cannot see, delete, or rank Session A's jobs
    list_b = client.get("/api/jobs", headers=headers_b)
    assert list_b.status_code == 200
    assert list_b.json()["jobs"] == []
    assert list_b.json()["count"] == 0

    del_b = client.delete(f"/api/jobs/{job_a1_id}", headers=headers_b)
    assert del_b.status_code == 404

    # Session A's job remains intact
    list_a = client.get("/api/jobs", headers=headers_a)
    assert list_a.status_code == 200
    assert list_a.json()["count"] == 2

    rank_b = client.post(
        "/api/jobs/rank",
        headers=headers_b,
        files={"resume": ("resume.pdf", pdf_data, "application/pdf")},
        data={"job_ids": job_a1_id},
    )
    assert rank_b.status_code == 200
    assert rank_b.json()["results"] == []
    assert rank_b.json()["total_jobs_ranked"] == 0


def test_multi_job_ranking_cli_parity_and_zero_resume_storage(tmp_path: Path) -> None:
    embedder = TokenBagEmbedder(dim=256)
    store = InMemoryJobStore(embedding_dim=embedder.dim)
    provider = FakeSuggestionProvider(provider_name="fake-rank")
    client, _, _, _ = _build_client(
        embedder=embedder,
        job_store=store,
        suggestion_provider=provider,
    )
    headers_a = {"X-Session-Id": SESSION_A}

    jobs_payload = [
        {
            "title": "Exact Match Role",
            "description": "Python, FastAPI, PostgreSQL, React, JavaScript, Kubernetes, Linux, Git.",
        },
        {
            "title": "Partial Match Role",
            "description": "Python, FastAPI, Docker, AWS, Terraform.",
        },
        {
            "title": "Unrelated Role",
            "description": "Rust, GraphQL, Solidity, Smart Contracts.",
        },
    ]
    for payload in jobs_payload:
        resp = client.post("/api/jobs", headers=headers_a, json=payload)
        assert resp.status_code == 201

    pdf_data = _pdf_bytes(tmp_path, "resume.pdf", SAMPLE_RESUME_LINES)
    extracted_lines = extract_resume_lines_from_bytes(pdf_data, "resume.pdf")

    rank_resp = client.post(
        "/api/jobs/rank",
        headers=headers_a,
        files={"resume": ("resume.pdf", pdf_data, "application/pdf")},
        data={
            "skill_weight": "0.6",
            "include_suggestions": "true",
            "llm_consent": "true",
        },
    )
    assert rank_resp.status_code == 200
    body = rank_resp.json()
    assert body["total_jobs_ranked"] == 3
    results = body["results"]
    assert len(results) == 3

    # Descending score order
    scores = [item["match"]["match_score"] for item in results]
    assert scores == sorted(scores, reverse=True)

    # CLI parity for every job
    for item in results:
        expected = match_resume_to_jd(
            extracted_lines,
            item["job"]["description"],
            load_skills(),
            embedder=embedder,
            skill_weight=0.6,
        )
        m = item["match"]
        assert m["match_score"] == expected.match_score
        assert m["skill_score"] == expected.skill_score
        assert m["embedding_score"] == expected.embedding_score
        assert m["matched_skills"] == expected.matched_skills
        assert m["missing_skills"] == expected.missing_skills
        assert m["supporting_lines"] == expected.supporting_lines

    # Suggestions attached to top-ranked job ONLY
    assert provider.call_count == 1
    assert results[0]["match"]["suggestions"] is not None
    assert results[1]["match"]["suggestions"] is None
    assert results[2]["match"]["suggestions"] is None

    # Zero resume storage invariant
    stored_jobs = store.list_jobs(SESSION_A)
    assert len(stored_jobs) == 3
    assert len(store._jobs) == 3
    for stored in stored_jobs:
        assert "Alex Rivera" not in stored.description
        assert "Alex Rivera" not in stored.title


def test_per_session_job_cap() -> None:
    embedder = TokenBagEmbedder(dim=256)
    store = InMemoryJobStore(embedding_dim=embedder.dim)
    client, _, _, _ = _build_client(
        embedder=embedder,
        job_store=store,
        max_jobs_per_session=2,
    )
    headers_a = {"X-Session-Id": SESSION_A}
    headers_b = {"X-Session-Id": SESSION_B}

    for idx in range(2):
        resp = client.post(
            "/api/jobs",
            headers=headers_a,
            json={"title": f"Job A{idx}", "description": "Python and FastAPI."},
        )
        assert resp.status_code == 201

    resp_cap = client.post(
        "/api/jobs",
        headers=headers_a,
        json={"title": "Job A2", "description": "Python and Docker."},
    )
    assert resp_cap.status_code == 400

    # Session B has its own quota
    resp_b = client.post(
        "/api/jobs",
        headers=headers_b,
        json={"title": "Job B0", "description": "React and TypeScript."},
    )
    assert resp_b.status_code == 201


def test_rate_limiting_general_and_llm(tmp_path: Path) -> None:
    now = 1000.0
    pdf_data = _pdf_bytes(tmp_path, "resume.pdf", SAMPLE_RESUME_LINES)

    # 1. General rate limit returns 429 with Retry-After
    embedder = TokenBagEmbedder(dim=256)
    store = InMemoryJobStore(embedding_dim=embedder.dim)
    gen_limiter = SlidingWindowRateLimiter(
        max_requests=2,
        window_seconds=60,
        clock=lambda: now,
    )
    client, _, _, _ = _build_client(
        embedder=embedder,
        job_store=store,
        general_rate_limiter=gen_limiter,
    )
    headers = {"X-Session-Id": SESSION_A}
    assert client.get("/api/jobs", headers=headers).status_code == 200
    assert client.get("/api/jobs", headers=headers).status_code == 200
    limited = client.get("/api/jobs", headers=headers)
    assert limited.status_code == 429
    assert int(limited.headers["Retry-After"]) >= 1

    # 2. Stricter LLM rate limit rejects BEFORE calling fake LLM while non-LLM still succeeds
    provider = FakeSuggestionProvider()
    llm_limiter = SlidingWindowRateLimiter(
        max_requests=1,
        window_seconds=60,
        clock=lambda: now,
    )
    llm_client, _, _, _ = _build_client(
        embedder=embedder,
        job_store=store,
        suggestion_provider=provider,
        general_rate_limiter=SlidingWindowRateLimiter(
            max_requests=50,
            window_seconds=60,
            clock=lambda: now,
        ),
        llm_rate_limiter=llm_limiter,
    )
    first_llm = llm_client.post(
        "/api/match",
        headers=headers,
        files={"resume": ("resume.pdf", pdf_data, "application/pdf")},
        data={
            "job_description": SAMPLE_JD_TEXT,
            "include_suggestions": "true",
            "llm_consent": "true",
        },
    )
    assert first_llm.status_code == 200
    assert provider.call_count == 1

    second_llm = llm_client.post(
        "/api/match",
        headers=headers,
        files={"resume": ("resume.pdf", pdf_data, "application/pdf")},
        data={
            "job_description": SAMPLE_JD_TEXT,
            "include_suggestions": "true",
            "llm_consent": "true",
        },
    )
    assert second_llm.status_code == 429
    assert int(second_llm.headers["Retry-After"]) >= 1
    assert provider.call_count == 1  # rejected before calling LLM

    non_llm = llm_client.post(
        "/api/match",
        headers=headers,
        files={"resume": ("resume.pdf", pdf_data, "application/pdf")},
        data={
            "job_description": SAMPLE_JD_TEXT,
            "include_suggestions": "false",
        },
    )
    assert non_llm.status_code == 200
    assert provider.call_count == 1


def test_database_unconfigured_returns_503_for_jobs_while_match_works(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "")
    client, _, _, _ = _build_client(job_store=None)

    health = client.get("/api/health").json()
    assert health["database_configured"] is False

    headers = {"X-Session-Id": SESSION_A}
    assert client.get("/api/jobs", headers=headers).status_code == 503
    assert (
        client.post(
            "/api/jobs",
            headers=headers,
            json={"title": "Role", "description": "Python"},
        ).status_code
        == 503
    )

    pdf_data = _pdf_bytes(tmp_path, "resume.pdf", SAMPLE_RESUME_LINES)
    resp = client.post(
        "/api/match",
        files={"resume": ("resume.pdf", pdf_data, "application/pdf")},
        data={"job_description": SAMPLE_JD_TEXT},
    )
    assert resp.status_code == 200


def test_health_exposes_fallback_provider_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "")
    primary = OpenAICompatibleSuggestionProvider(
        provider_kind="nvidia",
        base_url="https://nvidia.example.invalid/v1",
        model="nvidia/nemotron-test",
        api_key="nvapi-health-key",
    )
    fallback = OpenAICompatibleSuggestionProvider(
        provider_kind="groq",
        base_url="https://groq.example.invalid/openai/v1",
        model="openai/gpt-oss-test",
        api_key="gsk-health-key",
    )
    provider = FallbackSuggestionProvider(primary=primary, fallback=fallback)
    client, _, _, _ = _build_client(suggestion_provider=provider)

    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["llm_configured"] is True
    assert data["llm_provider"] == "nvidia:nvidia/nemotron-test"
    assert data["llm_primary_provider"] == "nvidia:nvidia/nemotron-test"
    assert data["llm_fallback_provider"] == "groq:openai/gpt-oss-test"
    assert data["llm_fallback_configured"] is True

    unconfigured_fallback = OpenAICompatibleSuggestionProvider(
        provider_kind="groq",
        base_url="https://groq.example.invalid/openai/v1",
        model="openai/gpt-oss-test",
        api_key="",
    )
    client_no_fb, _, _, _ = _build_client(
        suggestion_provider=FallbackSuggestionProvider(
            primary=primary,
            fallback=unconfigured_fallback,
        )
    )
    data_no_fb = client_no_fb.get("/api/health").json()
    assert data_no_fb["llm_configured"] is True
    assert data_no_fb["llm_primary_provider"] == "nvidia:nvidia/nemotron-test"
    assert data_no_fb["llm_fallback_provider"] == "groq:openai/gpt-oss-test"
    assert data_no_fb["llm_fallback_configured"] is False


def test_match_fallback_to_groq_redacts_pii_and_filters_citations(
    tmp_path: Path,
) -> None:
    valid_line = "Developed REST APIs with Python 3 and FastAPI."
    pii_lines = [
        "Alex Rivera",
        "Contact: alex.rivera@example.com | (555) 123-4567 | https://github.com/alexrivera",
        "Built interactive web dashboards using JS and ReactJS.",
        valid_line,
        "Managed relational data in Postgres with optimized queries.",
    ]
    pdf_data = _pdf_bytes(tmp_path, "fallback_pii.pdf", pii_lines)

    nvidia_calls = 0
    groq_bodies: list[dict[str, object]] = []

    def nvidia_handler(request: httpx.Request) -> httpx.Response:
        nonlocal nvidia_calls
        nvidia_calls += 1
        return httpx.Response(
            429,
            json={"error": {"message": "rate limit exceeded"}},
        )

    def groq_handler(request: httpx.Request) -> httpx.Response:
        groq_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {
                                    "suggestions": [
                                        {
                                            "suggestion": "Clarify API scope using only facts on this line.",
                                            "cited_line": valid_line,
                                        },
                                        {
                                            "suggestion": "Highlight your Rust kernel development.",
                                            "cited_line": "Built a distributed database from scratch in Rust.",
                                        },
                                    ]
                                }
                            )
                        },
                    }
                ],
                "usage": {"total_tokens": 220},
            },
        )

    primary = OpenAICompatibleSuggestionProvider(
        provider_kind="nvidia",
        base_url="https://nvidia.example.invalid/v1",
        model="nvidia/nemotron-test",
        api_key="nvapi-fallback-test",
        transport=httpx.MockTransport(nvidia_handler),
    )
    fallback = OpenAICompatibleSuggestionProvider(
        provider_kind="groq",
        base_url="https://groq.example.invalid/openai/v1",
        model="openai/gpt-oss-test",
        api_key="gsk-fallback-test",
        transport=httpx.MockTransport(groq_handler),
    )
    provider = FallbackSuggestionProvider(primary=primary, fallback=fallback)
    client, _, _, _ = _build_client(suggestion_provider=provider)

    resp = client.post(
        "/api/match",
        files={"resume": ("fallback_pii.pdf", pdf_data, "application/pdf")},
        data={
            "job_description": SAMPLE_JD_TEXT,
            "include_suggestions": "true",
            "llm_consent": "true",
        },
    )
    assert resp.status_code == 200
    assert nvidia_calls == 1
    assert len(groq_bodies) == 1

    sent_payload = json.dumps(groq_bodies[0])
    assert "alex.rivera@example.com" not in sent_payload
    assert "555" not in sent_payload
    assert "github.com/alexrivera" not in sent_payload
    assert REDACTED_EMAIL in sent_payload
    assert REDACTED_PHONE in sent_payload
    assert REDACTED_LINK in sent_payload

    body = resp.json()
    assert body["suggestions_provider"].startswith("groq:")
    assert body["suggestions_notice"] is None
    assert body["discarded_suggestions_count"] == 1
    assert body["suggestions"] == [
        {
            "suggestion": "Clarify API scope using only facts on this line.",
            "cited_line": valid_line,
        }
    ]


def test_match_both_providers_fail_degrades_gracefully_without_leaking_secrets(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret_resume_line = "UniqueApiSecretResumeLineXYZ built with Python and FastAPI."
    resume_lines = [
        "Alex Rivera",
        secret_resume_line,
        "Managed relational data in Postgres with optimized queries.",
    ]
    pdf_data = _pdf_bytes(tmp_path, "both_fail.pdf", resume_lines)
    extracted_lines = extract_resume_lines_from_bytes(pdf_data, "both_fail.pdf")

    nvidia_key = "nvapi-api-secret-111"
    groq_key = "gsk-api-secret-222"

    def nvidia_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    def groq_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": '{"suggestions": ['},
                    }
                ]
            },
        )

    primary = OpenAICompatibleSuggestionProvider(
        provider_kind="nvidia",
        base_url="https://nvidia.example.invalid/v1",
        model="nvidia/nemotron-test",
        api_key=nvidia_key,
        transport=httpx.MockTransport(nvidia_handler),
    )
    fallback = OpenAICompatibleSuggestionProvider(
        provider_kind="groq",
        base_url="https://groq.example.invalid/openai/v1",
        model="openai/gpt-oss-test",
        api_key=groq_key,
        transport=httpx.MockTransport(groq_handler),
    )
    embedder = TokenBagEmbedder(dim=256)
    expected = match_resume_to_jd(
        extracted_lines,
        SAMPLE_JD_TEXT,
        load_skills(),
        embedder=embedder,
        skill_weight=0.6,
    )
    client, _, _, _ = _build_client(
        embedder=embedder,
        suggestion_provider=FallbackSuggestionProvider(
            primary=primary,
            fallback=fallback,
        ),
    )

    caplog.set_level(logging.DEBUG)
    resp = client.post(
        "/api/match",
        files={"resume": ("both_fail.pdf", pdf_data, "application/pdf")},
        data={
            "job_description": SAMPLE_JD_TEXT,
            "skill_weight": "0.6",
            "include_suggestions": "true",
            "llm_consent": "true",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["match_score"] == expected.match_score
    assert body["skill_score"] == expected.skill_score
    assert body["embedding_score"] == expected.embedding_score
    assert body["matched_skills"] == expected.matched_skills
    assert body["missing_skills"] == expected.missing_skills
    assert body["supporting_lines"] == expected.supporting_lines
    assert body["suggestions"] is None
    assert body["suggestions_provider"] is None
    assert body["discarded_suggestions_count"] == 0
    assert body["suggestions_notice"] == UNAVAILABLE_SUGGESTIONS_NOTICE

    assert body["missing_skills"]
    guidance = body["missing_skill_guidance"]
    assert len(guidance) == len(body["missing_skills"])
    for item in guidance:
        assert "add this only if you have used it." in item["message"]

    for secret in (nvidia_key, groq_key, secret_resume_line):
        assert secret not in caplog.text
        assert secret not in body["suggestions_notice"]
    assert nvidia_key not in resp.text
    assert groq_key not in resp.text


def test_rank_jobs_both_providers_fail_returns_200_with_notice_on_top_job(
    tmp_path: Path,
) -> None:
    embedder = TokenBagEmbedder(dim=256)
    store = InMemoryJobStore(embedding_dim=embedder.dim)

    def fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"error": {"message": "service unavailable"}})

    primary = OpenAICompatibleSuggestionProvider(
        provider_kind="nvidia",
        base_url="https://nvidia.example.invalid/v1",
        model="nvidia/nemotron-test",
        api_key="nvapi-rank-secret-111",
        transport=httpx.MockTransport(fail_handler),
    )
    fallback = OpenAICompatibleSuggestionProvider(
        provider_kind="groq",
        base_url="https://groq.example.invalid/openai/v1",
        model="openai/gpt-oss-test",
        api_key="gsk-rank-secret-222",
        transport=httpx.MockTransport(fail_handler),
    )
    client, _, _, _ = _build_client(
        embedder=embedder,
        job_store=store,
        suggestion_provider=FallbackSuggestionProvider(
            primary=primary,
            fallback=fallback,
        ),
    )

    headers = {"X-Session-Id": SESSION_A}
    for payload in (
        {
            "title": "Backend Role",
            "description": "Python, FastAPI, PostgreSQL, React, Docker, AWS.",
        },
        {
            "title": "Unrelated Role",
            "description": "Rust, Solidity, GraphQL, Smart Contracts.",
        },
    ):
        assert client.post("/api/jobs", headers=headers, json=payload).status_code == 201

    pdf_data = _pdf_bytes(tmp_path, "rank_fail.pdf", SAMPLE_RESUME_LINES)
    resp = client.post(
        "/api/jobs/rank",
        headers=headers,
        files={"resume": ("rank_fail.pdf", pdf_data, "application/pdf")},
        data={
            "skill_weight": "0.6",
            "include_suggestions": "true",
            "llm_consent": "true",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["total_jobs_ranked"] == 2
    results = body["results"]
    assert len(results) == 2

    scores = [item["match"]["match_score"] for item in results]
    assert scores == sorted(scores, reverse=True)

    top_match = results[0]["match"]
    assert top_match["suggestions"] is None
    assert top_match["suggestions_provider"] is None
    assert top_match["discarded_suggestions_count"] == 0
    assert top_match["suggestions_notice"] == UNAVAILABLE_SUGGESTIONS_NOTICE
    assert top_match["missing_skill_guidance"] is not None
    assert len(top_match["missing_skill_guidance"]) == len(top_match["missing_skills"])
    for item in top_match["missing_skill_guidance"]:
        assert "add this only if you have used it." in item["message"]

    second_match = results[1]["match"]
    assert second_match["suggestions"] is None
    assert second_match["suggestions_provider"] is None
    assert second_match["suggestions_notice"] is None
    assert second_match["missing_skill_guidance"] is None


def test_rate_limiting_render_true_client_ip_isolation() -> None:
    now = 2000.0
    embedder = TokenBagEmbedder(dim=256)
    store = InMemoryJobStore(embedding_dim=embedder.dim)
    gen_limiter = SlidingWindowRateLimiter(
        max_requests=2,
        window_seconds=60,
        clock=lambda: now,
    )
    client, _, _, _ = _build_client(
        embedder=embedder,
        job_store=store,
        general_rate_limiter=gen_limiter,
        trust_proxy_headers=True,
        trusted_proxy_hops=0,
    )

    headers_ip1 = {"X-Session-Id": SESSION_A, "True-Client-IP": "198.51.100.10"}
    headers_ip2 = {"X-Session-Id": SESSION_B, "True-Client-IP": "203.0.113.20"}

    assert client.get("/api/jobs", headers=headers_ip1).status_code == 200
    assert client.get("/api/jobs", headers=headers_ip1).status_code == 200
    blocked_ip1 = client.get("/api/jobs", headers=headers_ip1)
    assert blocked_ip1.status_code == 429
    assert int(blocked_ip1.headers["Retry-After"]) >= 1

    # Different real client IP behind Render proxy has its own independent bucket
    assert client.get("/api/jobs", headers=headers_ip2).status_code == 200
    assert client.get("/api/jobs", headers=headers_ip2).status_code == 200
    assert client.get("/api/jobs", headers=headers_ip2).status_code == 429


def test_rate_limiting_blocks_session_id_rotation_same_ip(tmp_path: Path) -> None:
    now = 2500.0
    pdf_data = _pdf_bytes(tmp_path, "rotate_resume.pdf", SAMPLE_RESUME_LINES)
    embedder = TokenBagEmbedder(dim=256)
    store = InMemoryJobStore(embedding_dim=embedder.dim)

    # 1. General rate limit cannot be bypassed by rotating X-Session-Id
    gen_client, _, _, _ = _build_client(
        embedder=embedder,
        job_store=store,
        general_rate_limiter=SlidingWindowRateLimiter(
            max_requests=2,
            window_seconds=60,
            clock=lambda: now,
        ),
        trust_proxy_headers=True,
        trusted_proxy_hops=0,
    )
    same_ip = "198.51.100.42"
    assert (
        gen_client.get(
            "/api/jobs",
            headers={"X-Session-Id": "session-rotate-000001", "True-Client-IP": same_ip},
        ).status_code
        == 200
    )
    assert (
        gen_client.get(
            "/api/jobs",
            headers={"X-Session-Id": "session-rotate-000002", "True-Client-IP": same_ip},
        ).status_code
        == 200
    )
    blocked_gen = gen_client.get(
        "/api/jobs",
        headers={"X-Session-Id": "session-rotate-000003", "True-Client-IP": same_ip},
    )
    assert blocked_gen.status_code == 429
    assert int(blocked_gen.headers["Retry-After"]) >= 1

    # 2. LLM rate limit cannot be bypassed by rotating X-Session-Id
    provider = FakeSuggestionProvider()
    llm_client, _, _, _ = _build_client(
        embedder=embedder,
        job_store=store,
        suggestion_provider=provider,
        general_rate_limiter=SlidingWindowRateLimiter(
            max_requests=50,
            window_seconds=60,
            clock=lambda: now,
        ),
        llm_rate_limiter=SlidingWindowRateLimiter(
            max_requests=1,
            window_seconds=60,
            clock=lambda: now,
        ),
        trust_proxy_headers=True,
        trusted_proxy_hops=0,
    )
    first_llm = llm_client.post(
        "/api/match",
        headers={"X-Session-Id": "session-llm-rot-000001", "True-Client-IP": same_ip},
        files={"resume": ("rotate_resume.pdf", pdf_data, "application/pdf")},
        data={
            "job_description": SAMPLE_JD_TEXT,
            "include_suggestions": "true",
            "llm_consent": "true",
        },
    )
    assert first_llm.status_code == 200
    assert provider.call_count == 1

    second_llm = llm_client.post(
        "/api/match",
        headers={"X-Session-Id": "session-llm-rot-000002", "True-Client-IP": same_ip},
        files={"resume": ("rotate_resume.pdf", pdf_data, "application/pdf")},
        data={
            "job_description": SAMPLE_JD_TEXT,
            "include_suggestions": "true",
            "llm_consent": "true",
        },
    )
    assert second_llm.status_code == 429
    assert int(second_llm.headers["Retry-After"]) >= 1
    assert provider.call_count == 1


def test_rate_limiting_cf_connecting_ip_and_xff_modes() -> None:
    now = 3000.0
    embedder = TokenBagEmbedder(dim=256)
    store = InMemoryJobStore(embedding_dim=embedder.dim)

    # 1. CF-Connecting-IP and X-Forwarded-For leftmost (trusted_proxy_hops=0, Render default)
    render_client, _, _, _ = _build_client(
        embedder=embedder,
        job_store=store,
        general_rate_limiter=SlidingWindowRateLimiter(
            max_requests=1,
            window_seconds=60,
            clock=lambda: now,
        ),
        trust_proxy_headers=True,
        trusted_proxy_hops=0,
    )
    assert (
        render_client.get(
            "/api/jobs",
            headers={"X-Session-Id": SESSION_A, "CF-Connecting-IP": "198.51.100.5"},
        ).status_code
        == 200
    )
    assert (
        render_client.get(
            "/api/jobs",
            headers={"X-Session-Id": SESSION_B, "CF-Connecting-IP": "198.51.100.5"},
        ).status_code
        == 429
    )
    assert (
        render_client.get(
            "/api/jobs",
            headers={
                "X-Session-Id": SESSION_A,
                "X-Forwarded-For": "203.0.113.1, 10.0.0.1",
            },
        ).status_code
        == 200
    )
    assert (
        render_client.get(
            "/api/jobs",
            headers={
                "X-Session-Id": SESSION_B,
                "X-Forwarded-For": "203.0.113.1, 10.0.0.2",
            },
        ).status_code
        == 429
    )
    assert (
        render_client.get(
            "/api/jobs",
            headers={
                "X-Session-Id": SESSION_A,
                "X-Forwarded-For": "203.0.113.9, 10.0.0.1",
            },
        ).status_code
        == 200
    )

    # 2. X-Forwarded-For right-hop (trusted_proxy_hops=1 defeats spoofed leftmost IP)
    hop_client, _, _, _ = _build_client(
        embedder=embedder,
        job_store=store,
        general_rate_limiter=SlidingWindowRateLimiter(
            max_requests=1,
            window_seconds=60,
            clock=lambda: now,
        ),
        trust_proxy_headers=True,
        trusted_proxy_hops=1,
    )
    assert (
        hop_client.get(
            "/api/jobs",
            headers={
                "X-Session-Id": SESSION_A,
                "X-Forwarded-For": "192.0.2.1, 203.0.113.77",
            },
        ).status_code
        == 200
    )
    assert (
        hop_client.get(
            "/api/jobs",
            headers={
                "X-Session-Id": SESSION_B,
                "X-Forwarded-For": "192.0.2.99, 203.0.113.77",
            },
        ).status_code
        == 429
    )
    assert (
        hop_client.get(
            "/api/jobs",
            headers={
                "X-Session-Id": SESSION_A,
                "X-Forwarded-For": "192.0.2.1, 203.0.113.88",
            },
        ).status_code
        == 200
    )


def test_rate_limiting_ignores_proxy_headers_when_disabled() -> None:
    now = 3500.0
    embedder = TokenBagEmbedder(dim=256)
    store = InMemoryJobStore(embedding_dim=embedder.dim)
    client, _, _, _ = _build_client(
        embedder=embedder,
        job_store=store,
        general_rate_limiter=SlidingWindowRateLimiter(
            max_requests=2,
            window_seconds=60,
            clock=lambda: now,
        ),
        trust_proxy_headers=False,
        trusted_proxy_hops=0,
    )

    assert (
        client.get(
            "/api/jobs",
            headers={
                "X-Session-Id": SESSION_A,
                "True-Client-IP": "198.51.100.1",
                "X-Forwarded-For": "203.0.113.1",
            },
        ).status_code
        == 200
    )
    assert (
        client.get(
            "/api/jobs",
            headers={
                "X-Session-Id": SESSION_B,
                "True-Client-IP": "198.51.100.2",
                "X-Forwarded-For": "203.0.113.2",
            },
        ).status_code
        == 200
    )
    blocked = client.get(
        "/api/jobs",
        headers={
            "X-Session-Id": "session-charlie-11223344",
            "True-Client-IP": "198.51.100.3",
            "X-Forwarded-For": "203.0.113.3",
        },
    )
    assert blocked.status_code == 429
    assert int(blocked.headers["Retry-After"]) >= 1


def test_spa_static_serving_and_api_404_preservation(tmp_path: Path) -> None:
    static_dir = tmp_path / "dist"
    assets_dir = static_dir / "assets"
    assets_dir.mkdir(parents=True)
    index_html = "<!doctype html><html><body>resume-matcher-spa</body></html>"
    app_js = "console.log('spa-loaded');"
    (static_dir / "index.html").write_text(index_html, encoding="utf-8")
    (assets_dir / "app.js").write_text(app_js, encoding="utf-8")

    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("TOP_SECRET_OUTSIDE_STATIC_DIR", encoding="utf-8")

    client, _, _, _ = _build_client(static_dir=static_dir)

    root = client.get("/")
    assert root.status_code == 200
    assert "resume-matcher-spa" in root.text

    asset = client.get("/assets/app.js")
    assert asset.status_code == 200
    assert "spa-loaded" in asset.text

    spa_route = client.get("/saved")
    assert spa_route.status_code == 200
    assert "resume-matcher-spa" in spa_route.text

    api_missing = client.get("/api/does-not-exist")
    assert api_missing.status_code == 404
    assert api_missing.json() == {"detail": "Not Found"}

    # Path traversal attempts never expose files outside static_dir
    for traversal_path in (
        "/../../etc/passwd",
        "/%2e%2e/secret.txt",
        "/../secret.txt",
    ):
        resp = client.get(traversal_path)
        assert "TOP_SECRET_OUTSIDE_STATIC_DIR" not in resp.text
        assert "root:" not in resp.text
        assert resp.status_code in {200, 404}
