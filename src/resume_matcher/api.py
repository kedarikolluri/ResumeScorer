"""FastAPI backend for Resume and Job Matcher.

Privacy invariant: uploaded PDFs and extracted resume text are processed
strictly in memory and are never written to disk or any database table.
"""

from __future__ import annotations

import ipaddress
import logging
import math
import os
import re
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from resume_matcher.db import (
    JobRecord,
    JobStore,
    PostgresJobStore,
    SessionJobLimitError,
    rank_session_jobs,
)
from resume_matcher.embeddings import (
    DEFAULT_EMBEDDING_DIM,
    Embedder,
    embed_text_chunks,
    get_default_embedder,
)
from resume_matcher.matcher import DEFAULT_SKILL_WEIGHT, MatchResult, match_resume_to_jd
from resume_matcher.pdf_reader import PDFExtractionError, extract_resume_lines_from_bytes
from resume_matcher.skills import load_skills
from resume_matcher.suggestions import (
    FallbackSuggestionProvider,
    SuggestionProvider,
    SuggestionProviderError,
    SuggestionsResult,
    UNAVAILABLE_SUGGESTIONS_NOTICE,
    build_default_suggestion_provider,
    build_missing_skill_guidance,
    generate_grounded_suggestions,
)

logger = logging.getLogger(__name__)

MAX_PDF_BYTES = 5 * 1024 * 1024  # 5 MB
MAX_RESUME_CHARS = 50_000
MAX_JD_CHARS = 30_000
MAX_JOB_TITLE_CHARS = 200

DEFAULT_MAX_JOBS_PER_SESSION = 20
DEFAULT_GENERAL_RATE_LIMIT = 30
DEFAULT_GENERAL_WINDOW_SECONDS = 60
DEFAULT_LLM_RATE_LIMIT = 5
DEFAULT_LLM_WINDOW_SECONDS = 60

SESSION_ID_RE = re.compile(r"^[A-Za-z0-9-]{16,64}$")
ALLOWED_PDF_CONTENT_TYPES = {
    "",
    "application/pdf",
    "application/x-pdf",
    "application/octet-stream",
}


class SlidingWindowRateLimiter:
    """Thread-safe per-key sliding-window rate limiter."""

    def __init__(
        self,
        max_requests: int,
        window_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_requests <= 0:
            raise ValueError(f"max_requests must be positive, got {max_requests}.")
        if window_seconds <= 0:
            raise ValueError(f"window_seconds must be positive, got {window_seconds}.")
        self.max_requests = max_requests
        self.window_seconds = float(window_seconds)
        self._clock = clock
        self._lock = threading.Lock()
        self._requests: dict[str, deque[float]] = {}

    def check(self, key: str) -> tuple[bool, int]:
        """Record a request for ``key`` if allowed, else return ``(False, retry_after)``."""
        now = self._clock()
        cutoff = now - self.window_seconds

        with self._lock:
            timestamps = self._requests.get(key)
            if timestamps is None:
                timestamps = deque()
                self._requests[key] = timestamps

            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()

            if len(timestamps) >= self.max_requests:
                remaining = self.window_seconds - (now - timestamps[0])
                retry_after = max(1, int(math.ceil(remaining)))
                return False, retry_after

            timestamps.append(now)
            return True, 0


def _parse_int_env(name: str, default: int) -> int:
    """Read an integer environment variable, falling back to ``default``."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError:
        return default


def _parse_float_env(name: str, default: float) -> float:
    """Read a finite float environment variable, falling back to ``default``."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    return value if math.isfinite(value) else default


def _validate_session_id(session_id: str | None) -> str:
    """Validate and return a session ID from ``X-Session-Id``."""
    if session_id is None or not SESSION_ID_RE.fullmatch(session_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "A valid X-Session-Id header is required "
                "(16-64 alphanumeric characters or hyphens)."
            ),
        )
    return session_id


def _parse_bool_env(name: str, default: bool) -> bool:
    """Read a boolean environment variable, falling back to ``default``."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    cleaned = raw.strip().lower()
    if cleaned in {"1", "true", "yes", "on"}:
        return True
    if cleaned in {"0", "false", "no", "off"}:
        return False
    return default


def _parse_ip(raw: str | None) -> str | None:
    """Validate and normalize an IPv4/IPv6 address string."""
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    try:
        return str(ipaddress.ip_address(cleaned))
    except ValueError:
        return None


def _resolve_client_ip(
    request: Request,
    *,
    trust_proxy_headers: bool,
    trusted_proxy_hops: int,
) -> str:
    """Resolve the client IP, optionally trusting reverse-proxy headers."""
    if trust_proxy_headers:
        true_client_ip = _parse_ip(request.headers.get("true-client-ip"))
        if true_client_ip is not None:
            return true_client_ip

        cf_connecting_ip = _parse_ip(request.headers.get("cf-connecting-ip"))
        if cf_connecting_ip is not None:
            return cf_connecting_ip

        xff = request.headers.get("x-forwarded-for")
        if xff:
            valid_ips = [
                ip for part in xff.split(",") if (ip := _parse_ip(part)) is not None
            ]
            if valid_ips:
                if trusted_proxy_hops > 0:
                    return valid_ips[max(0, len(valid_ips) - trusted_proxy_hops)]
                return valid_ips[0]

    return request.client.host if request.client else "unknown"


def _rate_limit_key(
    request: Request,
    *,
    trust_proxy_headers: bool,
    trusted_proxy_hops: int,
) -> str:
    """Derive a rate-limit key strictly from the resolved client IP.

    Session IDs are intentionally excluded so callers cannot bypass general or
    LLM rate limits by rotating ``X-Session-Id`` headers.
    """
    client_ip = _resolve_client_ip(
        request,
        trust_proxy_headers=trust_proxy_headers,
        trusted_proxy_hops=trusted_proxy_hops,
    )
    return f"ip:{client_ip}"


def _enforce_rate_limit(
    limiter: SlidingWindowRateLimiter,
    key: str,
    detail: str,
) -> None:
    """Raise HTTP 429 with ``Retry-After`` when ``limiter`` rejects ``key``."""
    allowed, retry_after = limiter.check(key)
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=detail,
            headers={"Retry-After": str(retry_after)},
        )


def _validate_skill_weight(skill_weight: float) -> None:
    """Ensure ``skill_weight`` is a finite number in ``[0.0, 1.0]``."""
    if not (0.0 <= skill_weight <= 1.0):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="skill_weight must be between 0.0 and 1.0.",
        )


def _is_llm_configured(provider: SuggestionProvider | None) -> bool:
    """Return whether a suggestion provider is present and configured."""
    if provider is None:
        return False
    if hasattr(provider, "is_configured"):
        return bool(provider.is_configured())
    return True


def _require_job_store(job_store: JobStore | None) -> JobStore:
    """Ensure a session job store is configured, else raise HTTP 503."""
    if job_store is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database is not configured (set DATABASE_URL to enable saved jobs).",
        )
    return job_store


def _check_llm_preconditions(
    *,
    llm_consent: bool,
    llm_limiter: SlidingWindowRateLimiter,
    rate_key: str,
    provider: SuggestionProvider | None,
) -> SuggestionProvider:
    """Enforce consent, LLM rate limiting, and provider configuration."""
    if not llm_consent:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Explicit consent (llm_consent=true) is required before sending "
                "resume text to the LLM provider."
            ),
        )
    _enforce_rate_limit(
        llm_limiter,
        rate_key,
        "LLM suggestion rate limit exceeded. Please wait before trying again.",
    )
    if provider is None or not _is_llm_configured(provider):
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM suggestion provider is not configured (set LLM_API_KEY).",
        )
    return provider


async def _read_and_validate_pdf(upload: UploadFile) -> list[str]:
    """Validate and extract verbatim text lines from an uploaded PDF purely in memory."""
    filename = (upload.filename or "").strip()
    if not filename or not filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files (.pdf) are accepted for resumes.",
        )

    raw_content_type = (upload.content_type or "").split(";", 1)[0].strip().lower()
    if raw_content_type not in ALLOWED_PDF_CONTENT_TYPES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF content types are accepted for resumes.",
        )

    pdf_bytes = await upload.read(MAX_PDF_BYTES + 1)
    if len(pdf_bytes) > MAX_PDF_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail="Resume PDF exceeds the 5 MB file size limit.",
        )

    if not pdf_bytes.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is not a valid PDF.",
        )

    try:
        lines = extract_resume_lines_from_bytes(pdf_bytes, source_name=filename)
    except PDFExtractionError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    total_chars = sum(len(line) for line in lines) + max(0, len(lines) - 1)
    if total_chars > MAX_RESUME_CHARS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Extracted resume text exceeds the 50,000 character limit.",
        )

    return lines


def _generate_suggestions_or_fallback(
    resume_lines: list[str],
    job_description: str,
    match_result: MatchResult,
    provider: SuggestionProvider,
) -> tuple[SuggestionsResult | None, str | None]:
    """Invoke grounded suggestion generation and degrade gracefully on provider error."""
    try:
        return (
            generate_grounded_suggestions(
                resume_lines,
                job_description,
                match_result,
                provider,
            ),
            None,
        )
    except SuggestionProviderError as exc:
        logger.warning(
            "LLM suggestions unavailable (reason=%s); returning match results without suggestions.",
            exc.reason,
        )
        return None, UNAVAILABLE_SUGGESTIONS_NOTICE


class CreateJobRequest(BaseModel):
    """Payload for saving a job description under the caller's session."""

    title: str
    description: str


class JobResponse(BaseModel):
    """Serialized representation of a saved job description."""

    id: str
    title: str
    description: str
    chunk_count: int
    created_at: str


class SuggestionItemResponse(BaseModel):
    """A single citation-verified resume improvement suggestion."""

    suggestion: str
    cited_line: str


class MissingSkillGuidanceResponse(BaseModel):
    """Non-fabricated guidance for a skill absent from the resume."""

    skill: str
    message: str


class MatchResponse(BaseModel):
    """Grounded resume-to-job match result and optional verified suggestions."""

    match_score: float
    skill_score: float | None
    embedding_score: float | None
    matched_skills: list[str]
    missing_skills: list[str]
    supporting_lines: dict[str, list[str]]
    suggestions: list[SuggestionItemResponse] | None = None
    missing_skill_guidance: list[MissingSkillGuidanceResponse] | None = None
    suggestions_provider: str | None = None
    discarded_suggestions_count: int = 0
    suggestions_notice: str | None = None


class RankedJobResponse(BaseModel):
    """A saved session job paired with its transient match result."""

    job: JobResponse
    match: MatchResponse


def _job_to_response(job: JobRecord) -> JobResponse:
    return JobResponse(
        id=job.id,
        title=job.title,
        description=job.description,
        chunk_count=job.chunk_count,
        created_at=job.created_at.isoformat(),
    )


def _match_to_response(
    result: MatchResult,
    suggestions_result: SuggestionsResult | None = None,
    suggestions_notice: str | None = None,
) -> MatchResponse:
    if suggestions_result is None:
        guidance = (
            [
                MissingSkillGuidanceResponse(skill=g.skill, message=g.message)
                for g in build_missing_skill_guidance(result.missing_skills)
            ]
            if suggestions_notice is not None
            else None
        )
        return MatchResponse(
            match_score=result.match_score,
            skill_score=result.skill_score,
            embedding_score=result.embedding_score,
            matched_skills=result.matched_skills,
            missing_skills=result.missing_skills,
            supporting_lines=result.supporting_lines,
            missing_skill_guidance=guidance,
            suggestions_notice=suggestions_notice,
        )

    return MatchResponse(
        match_score=result.match_score,
        skill_score=result.skill_score,
        embedding_score=result.embedding_score,
        matched_skills=result.matched_skills,
        missing_skills=result.missing_skills,
        supporting_lines=result.supporting_lines,
        suggestions=[
            SuggestionItemResponse(
                suggestion=item.suggestion,
                cited_line=item.cited_line,
            )
            for item in suggestions_result.suggestions
        ],
        missing_skill_guidance=[
            MissingSkillGuidanceResponse(skill=g.skill, message=g.message)
            for g in suggestions_result.missing_skill_guidance
        ],
        suggestions_provider=suggestions_result.provider,
        discarded_suggestions_count=suggestions_result.discarded_count,
        suggestions_notice=suggestions_notice,
    )


def _parse_job_ids(job_ids: str | None) -> list[str] | None:
    if job_ids is None:
        return None
    parts = [part.strip() for part in job_ids.split(",") if part.strip()]
    return parts or None


def create_app(
    *,
    embedder: Embedder | None = None,
    job_store: JobStore | None = None,
    suggestion_provider: SuggestionProvider | None = None,
    skills_map: dict[str, list[str]] | None = None,
    max_jobs_per_session: int | None = None,
    general_rate_limiter: SlidingWindowRateLimiter | None = None,
    llm_rate_limiter: SlidingWindowRateLimiter | None = None,
    cors_origins: list[str] | None = None,
    trust_proxy_headers: bool | None = None,
    trusted_proxy_hops: int | None = None,
    static_dir: str | Path | None = None,
) -> FastAPI:
    """Create and configure the Resume Matcher FastAPI application."""
    load_dotenv(override=False)

    active_embedder: Embedder = (
        embedder if embedder is not None else get_default_embedder()
    )

    if job_store is not None:
        active_store: JobStore | None = job_store
    else:
        db_url = os.environ.get("DATABASE_URL", "").strip()
        if db_url:
            embedding_dim = _parse_int_env("EMBEDDING_DIM", DEFAULT_EMBEDDING_DIM)
            active_store = PostgresJobStore(db_url, embedding_dim=embedding_dim)
        else:
            active_store = None

    active_provider: SuggestionProvider | None = (
        suggestion_provider
        if suggestion_provider is not None
        else build_default_suggestion_provider()
    )
    active_skills: dict[str, list[str]] = (
        skills_map if skills_map is not None else load_skills()
    )
    max_jobs = (
        max_jobs_per_session
        if max_jobs_per_session is not None
        else _parse_int_env("MAX_JOBS_PER_SESSION", DEFAULT_MAX_JOBS_PER_SESSION)
    )
    general_limiter = (
        general_rate_limiter
        if general_rate_limiter is not None
        else SlidingWindowRateLimiter(
            max_requests=_parse_int_env("RATE_LIMIT_REQUESTS", DEFAULT_GENERAL_RATE_LIMIT),
            window_seconds=_parse_float_env(
                "RATE_LIMIT_WINDOW_SECONDS",
                float(DEFAULT_GENERAL_WINDOW_SECONDS),
            ),
        )
    )
    llm_limiter = (
        llm_rate_limiter
        if llm_rate_limiter is not None
        else SlidingWindowRateLimiter(
            max_requests=_parse_int_env("LLM_RATE_LIMIT_REQUESTS", DEFAULT_LLM_RATE_LIMIT),
            window_seconds=_parse_float_env(
                "LLM_RATE_LIMIT_WINDOW_SECONDS",
                float(DEFAULT_LLM_WINDOW_SECONDS),
            ),
        )
    )

    active_trust_proxy_headers = (
        trust_proxy_headers
        if trust_proxy_headers is not None
        else _parse_bool_env("TRUST_PROXY_HEADERS", False)
    )
    active_trusted_proxy_hops = max(
        0,
        trusted_proxy_hops
        if trusted_proxy_hops is not None
        else _parse_int_env("TRUSTED_PROXY_HOPS", 0),
    )
    active_static_dir: str | Path | None = (
        static_dir
        if static_dir is not None
        else (os.environ.get("STATIC_DIR", "").strip() or None)
    )
    if isinstance(active_static_dir, str):
        active_static_dir = active_static_dir.strip() or None

    if cors_origins is not None:
        resolved_cors_origins = list(cors_origins)
    else:
        raw_origins = os.environ.get("CORS_ORIGINS", "http://localhost:5173")
        resolved_cors_origins = [
            origin.strip() for origin in raw_origins.split(",") if origin.strip()
        ] or ["http://localhost:5173"]

    application = FastAPI(title="Resume and Job Matcher API")
    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Session-Id"],
        expose_headers=["Retry-After"],
    )

    @application.get("/api/health")
    def health() -> dict[str, Any]:
        llm_provider = (
            getattr(active_provider, "provider_name", None)
            if active_provider is not None
            else None
        )
        llm_primary_provider = (
            active_provider.primary_provider_name
            if active_provider is not None
            and (
                isinstance(active_provider, FallbackSuggestionProvider)
                or hasattr(active_provider, "primary_provider_name")
            )
            else llm_provider
        )
        llm_fallback_provider = (
            active_provider.fallback_provider_name
            if active_provider is not None
            and (
                isinstance(active_provider, FallbackSuggestionProvider)
                or hasattr(active_provider, "fallback_provider_name")
            )
            else None
        )
        llm_fallback_configured = (
            bool(active_provider.is_fallback_configured())
            if active_provider is not None
            and hasattr(active_provider, "is_fallback_configured")
            else False
        )
        return {
            "status": "ok",
            "database_configured": active_store is not None,
            "llm_configured": _is_llm_configured(active_provider),
            "llm_provider": llm_provider,
            "llm_primary_provider": llm_primary_provider,
            "llm_fallback_provider": llm_fallback_provider,
            "llm_fallback_configured": llm_fallback_configured,
            "max_jobs_per_session": max_jobs,
            "max_pdf_bytes": MAX_PDF_BYTES,
            "max_resume_chars": MAX_RESUME_CHARS,
            "max_jd_chars": MAX_JD_CHARS,
        }

    @application.post("/api/match", response_model=MatchResponse)
    async def match_endpoint(
        request: Request,
        resume: UploadFile = File(...),
        job_description: str = Form(...),
        skill_weight: float = Form(DEFAULT_SKILL_WEIGHT),
        include_suggestions: bool = Form(False),
        llm_consent: bool = Form(False),
    ) -> MatchResponse:
        rate_key = _rate_limit_key(
            request,
            trust_proxy_headers=active_trust_proxy_headers,
            trusted_proxy_hops=active_trusted_proxy_hops,
        )
        _enforce_rate_limit(
            general_limiter,
            rate_key,
            "Rate limit exceeded. Please wait before trying again.",
        )

        if not job_description.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Job description must not be empty.",
            )
        if len(job_description) > MAX_JD_CHARS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Job description exceeds the 30,000 character limit.",
            )

        _validate_skill_weight(skill_weight)

        provider_to_use: SuggestionProvider | None = None
        if include_suggestions:
            provider_to_use = _check_llm_preconditions(
                llm_consent=llm_consent,
                llm_limiter=llm_limiter,
                rate_key=rate_key,
                provider=active_provider,
            )

        resume_lines = await _read_and_validate_pdf(resume)
        result = match_resume_to_jd(
            resume_lines,
            job_description,
            active_skills,
            embedder=active_embedder,
            skill_weight=skill_weight,
        )

        suggestions_result: SuggestionsResult | None = None
        suggestions_notice: str | None = None
        if include_suggestions and provider_to_use is not None:
            suggestions_result, suggestions_notice = _generate_suggestions_or_fallback(
                resume_lines,
                job_description,
                result,
                provider_to_use,
            )

        return _match_to_response(result, suggestions_result, suggestions_notice)

    @application.get("/api/jobs")
    def list_jobs(
        request: Request,
        x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
    ) -> dict[str, Any]:
        session_id = _validate_session_id(x_session_id)
        store = _require_job_store(active_store)
        _enforce_rate_limit(
            general_limiter,
            _rate_limit_key(
                request,
                trust_proxy_headers=active_trust_proxy_headers,
                trusted_proxy_hops=active_trusted_proxy_hops,
            ),
            "Rate limit exceeded. Please wait before trying again.",
        )

        jobs = store.list_jobs(session_id)
        return {
            "jobs": [_job_to_response(job).model_dump() for job in jobs],
            "count": len(jobs),
            "max_jobs_per_session": max_jobs,
        }

    @application.post(
        "/api/jobs",
        response_model=JobResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def create_job(
        request: Request,
        payload: CreateJobRequest,
        x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
    ) -> JobResponse:
        session_id = _validate_session_id(x_session_id)
        store = _require_job_store(active_store)
        _enforce_rate_limit(
            general_limiter,
            _rate_limit_key(
                request,
                trust_proxy_headers=active_trust_proxy_headers,
                trusted_proxy_hops=active_trusted_proxy_hops,
            ),
            "Rate limit exceeded. Please wait before trying again.",
        )

        title = payload.title.strip()
        if not title or len(title) > MAX_JOB_TITLE_CHARS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Job title must be between 1 and {MAX_JOB_TITLE_CHARS} characters.",
            )

        description = payload.description.strip()
        if not description or len(description) > MAX_JD_CHARS:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Job description must be between 1 and {MAX_JD_CHARS} characters.",
            )

        chunks, vectors = embed_text_chunks(description, active_embedder)
        try:
            record = store.create_job(
                session_id,
                title,
                description,
                chunks,
                vectors,
                max_jobs_per_session=max_jobs,
            )
        except SessionJobLimitError as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=str(exc),
            ) from exc

        return _job_to_response(record)

    @application.delete("/api/jobs/{job_id}")
    def delete_job(
        job_id: str,
        request: Request,
        x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
    ) -> dict[str, Any]:
        session_id = _validate_session_id(x_session_id)
        store = _require_job_store(active_store)
        _enforce_rate_limit(
            general_limiter,
            _rate_limit_key(
                request,
                trust_proxy_headers=active_trust_proxy_headers,
                trusted_proxy_hops=active_trusted_proxy_hops,
            ),
            "Rate limit exceeded. Please wait before trying again.",
        )

        deleted = store.delete_job(job_id, session_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Job not found for this session.",
            )
        return {"deleted": True, "id": job_id}

    @application.post("/api/jobs/rank")
    async def rank_jobs(
        request: Request,
        resume: UploadFile = File(...),
        skill_weight: float = Form(DEFAULT_SKILL_WEIGHT),
        job_ids: str | None = Form(None),
        include_suggestions: bool = Form(False),
        llm_consent: bool = Form(False),
        x_session_id: str | None = Header(default=None, alias="X-Session-Id"),
    ) -> dict[str, Any]:
        session_id = _validate_session_id(x_session_id)
        store = _require_job_store(active_store)
        rate_key = _rate_limit_key(
            request,
            trust_proxy_headers=active_trust_proxy_headers,
            trusted_proxy_hops=active_trusted_proxy_hops,
        )
        _enforce_rate_limit(
            general_limiter,
            rate_key,
            "Rate limit exceeded. Please wait before trying again.",
        )

        _validate_skill_weight(skill_weight)

        provider_to_use: SuggestionProvider | None = None
        if include_suggestions:
            provider_to_use = _check_llm_preconditions(
                llm_consent=llm_consent,
                llm_limiter=llm_limiter,
                rate_key=rate_key,
                provider=active_provider,
            )

        resume_lines = await _read_and_validate_pdf(resume)
        parsed_job_ids = _parse_job_ids(job_ids)
        ranked = rank_session_jobs(
            store,
            session_id,
            resume_lines,
            active_embedder,
            skills_map=active_skills,
            skill_weight=skill_weight,
            job_ids=parsed_job_ids,
        )

        results: list[RankedJobResponse] = []
        for idx, (job, match_result) in enumerate(ranked):
            suggestions_result: SuggestionsResult | None = None
            suggestions_notice: str | None = None
            if idx == 0 and include_suggestions and provider_to_use is not None:
                suggestions_result, suggestions_notice = _generate_suggestions_or_fallback(
                    resume_lines,
                    job.description,
                    match_result,
                    provider_to_use,
                )
            results.append(
                RankedJobResponse(
                    job=_job_to_response(job),
                    match=_match_to_response(
                        match_result,
                        suggestions_result,
                        suggestions_notice,
                    ),
                )
            )

        return {
            "results": [item.model_dump() for item in results],
            "total_jobs_ranked": len(ranked),
        }

    if active_static_dir is not None:
        resolved_static_dir = Path(active_static_dir).resolve()
        index_file = resolved_static_dir / "index.html"
        if index_file.is_file():
            assets_dir = resolved_static_dir / "assets"
            if assets_dir.is_dir():
                application.mount(
                    "/assets",
                    StaticFiles(directory=str(assets_dir)),
                    name="assets",
                )

            @application.get("/{full_path:path}", include_in_schema=False)
            def serve_spa(full_path: str) -> FileResponse:
                if full_path == "api" or full_path.startswith("api/"):
                    raise HTTPException(
                        status_code=status.HTTP_404_NOT_FOUND,
                        detail="Not Found",
                    )
                if full_path:
                    candidate = (resolved_static_dir / full_path).resolve()
                    if candidate.is_relative_to(resolved_static_dir) and candidate.is_file():
                        return FileResponse(candidate)
                return FileResponse(index_file)

    return application


app = create_app()


def run() -> None:
    """Run the FastAPI server with uvicorn."""
    host = os.environ.get("API_HOST", "127.0.0.1")
    port = _parse_int_env("PORT", _parse_int_env("API_PORT", 8000))
    proxy_headers = _parse_bool_env("TRUST_PROXY_HEADERS", False)
    kwargs: dict[str, Any] = {
        "host": host,
        "port": port,
        "proxy_headers": proxy_headers,
    }
    if proxy_headers:
        kwargs["forwarded_allow_ips"] = os.environ.get("FORWARDED_ALLOW_IPS", "*")
    uvicorn.run("resume_matcher.api:app", **kwargs)
