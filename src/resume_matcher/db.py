"""Session-scoped job description storage backed by PostgreSQL + pgvector.

Privacy invariant: only job descriptions and their chunk embeddings are stored.
Resumes and resume embeddings are strictly transient in memory / query parameters
and are never written to any database table.
"""

from __future__ import annotations

import math
import threading
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol, runtime_checkable

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector

from resume_matcher.embeddings import (
    DEFAULT_EMBEDDING_DIM,
    Embedder,
    compute_similarity_from_vectors,
    embed_text_chunks,
)
from resume_matcher.matcher import (
    DEFAULT_SKILL_WEIGHT,
    MatchResult,
    match_resume_with_embedding_similarity,
)


class SessionJobLimitError(ValueError):
    """Raised when creating a job would exceed a session's configured limit."""


@dataclass(frozen=True)
class JobRecord:
    """Stored metadata for a single session-scoped job description."""

    id: str
    session_id: str
    title: str
    description: str
    chunk_count: int
    created_at: datetime


@dataclass(frozen=True)
class JobSimilarity:
    """A stored job paired with its transient cosine similarity score."""

    job: JobRecord
    embedding_similarity: float


@runtime_checkable
class JobStore(Protocol):
    """Protocol for session-scoped job description stores."""

    def count_jobs(self, session_id: str) -> int:
        """Return the number of jobs belonging to ``session_id``."""
        ...

    def create_job(
        self,
        session_id: str,
        title: str,
        description: str,
        chunks: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        *,
        max_jobs_per_session: int | None = None,
    ) -> JobRecord:
        """Persist a job and its chunk embeddings under ``session_id``."""
        ...

    def list_jobs(self, session_id: str) -> list[JobRecord]:
        """List all jobs belonging to ``session_id``."""
        ...

    def delete_job(self, job_id: str, session_id: str) -> bool:
        """Delete ``job_id`` if and only if it belongs to ``session_id``."""
        ...

    def score_jobs_by_vectors(
        self,
        session_id: str,
        resume_vectors: Sequence[Sequence[float]],
        job_ids: Sequence[str] | None = None,
    ) -> list[JobSimilarity]:
        """Score session jobs against transient in-memory ``resume_vectors``."""
        ...


def _validate_embedding_dim(embedding_dim: int) -> int:
    """Ensure ``embedding_dim`` is a positive integer."""
    if isinstance(embedding_dim, bool) or not isinstance(embedding_dim, int) or embedding_dim <= 0:
        raise ValueError(
            f"embedding_dim must be a positive integer, got {embedding_dim!r}."
        )
    return embedding_dim


def _validate_session_id(session_id: str) -> str:
    """Ensure ``session_id`` is a non-empty string."""
    if not isinstance(session_id, str) or not session_id.strip():
        raise ValueError("session_id must be a non-empty string.")
    return session_id


def _validate_max_jobs_per_session(max_jobs_per_session: int | None) -> None:
    """Ensure ``max_jobs_per_session`` is ``None`` or a non-negative integer."""
    if max_jobs_per_session is None:
        return
    if (
        isinstance(max_jobs_per_session, bool)
        or not isinstance(max_jobs_per_session, int)
        or max_jobs_per_session < 0
    ):
        raise ValueError(
            f"max_jobs_per_session must be a non-negative integer, got {max_jobs_per_session!r}."
        )


def _validate_vectors(
    vectors: Sequence[Sequence[float]],
    embedding_dim: int,
    *,
    label: str,
) -> list[list[float]]:
    """Validate that every vector has length ``embedding_dim`` and return float lists."""
    validated: list[list[float]] = []
    for idx, vec in enumerate(vectors):
        if len(vec) != embedding_dim:
            raise ValueError(
                f"{label}[{idx}] has length {len(vec)}, expected {embedding_dim}."
            )
        validated.append([float(x) for x in vec])
    return validated


def _validate_chunks_and_embeddings(
    chunks: Sequence[str],
    embeddings: Sequence[Sequence[float]],
    embedding_dim: int,
) -> list[list[float]]:
    """Validate alignment and dimensionality of job chunks and embeddings."""
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Number of chunks ({len(chunks)}) must match number of embeddings ({len(embeddings)})."
        )
    return _validate_vectors(embeddings, embedding_dim, label="embeddings")


def _parse_uuid(value: str) -> uuid.UUID | None:
    """Parse ``value`` as a UUID, returning ``None`` if invalid."""
    try:
        return uuid.UUID(str(value))
    except (ValueError, TypeError, AttributeError):
        return None


def _parse_valid_uuids(values: Sequence[str]) -> list[uuid.UUID]:
    """Return deduplicated valid UUIDs from ``values``, preserving order."""
    parsed: list[uuid.UUID] = []
    seen: set[uuid.UUID] = set()
    for raw in values:
        uid = _parse_uuid(raw)
        if uid is not None and uid not in seen:
            seen.add(uid)
            parsed.append(uid)
    return parsed


def _clamp_similarity(value: float | None) -> float:
    """Clamp a similarity score into ``[0.0, 1.0]``, mapping non-finite values to ``0.0``."""
    if value is None:
        return 0.0
    numeric = float(value)
    if not math.isfinite(numeric):
        return 0.0
    return max(0.0, min(1.0, numeric))


def _build_schema_sql(embedding_dim: int) -> str:
    """Build idempotent PostgreSQL + pgvector DDL with RLS locked down."""
    dim = _validate_embedding_dim(embedding_dim)
    return f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS jobs (
    id UUID PRIMARY KEY,
    session_id TEXT NOT NULL,
    title TEXT NOT NULL,
    description TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS job_chunks (
    id BIGSERIAL PRIMARY KEY,
    job_id UUID NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
    chunk_index INT NOT NULL,
    chunk_text TEXT NOT NULL,
    embedding vector({dim}) NOT NULL,
    UNIQUE (job_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_jobs_session_id ON jobs (session_id);
CREATE INDEX IF NOT EXISTS idx_job_chunks_job_id ON job_chunks (job_id);

ALTER TABLE jobs ENABLE ROW LEVEL SECURITY;
ALTER TABLE job_chunks ENABLE ROW LEVEL SECURITY;

DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'anon') THEN
        REVOKE ALL PRIVILEGES ON TABLE jobs, job_chunks FROM anon;
        IF to_regclass('job_chunks_id_seq') IS NOT NULL THEN
            REVOKE ALL PRIVILEGES ON SEQUENCE job_chunks_id_seq FROM anon;
        END IF;
    END IF;

    IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'authenticated') THEN
        REVOKE ALL PRIVILEGES ON TABLE jobs, job_chunks FROM authenticated;
        IF to_regclass('job_chunks_id_seq') IS NOT NULL THEN
            REVOKE ALL PRIVILEGES ON SEQUENCE job_chunks_id_seq FROM authenticated;
        END IF;
    END IF;
END $$;
""".strip()


class PostgresJobStore:
    """PostgreSQL + pgvector implementation of ``JobStore``.

    Uses ``prepare_threshold=None`` on connections for Supabase PgBouncer
    transaction-mode compatibility.
    """

    def __init__(
        self,
        database_url: str,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
    ) -> None:
        if not isinstance(database_url, str) or not database_url.strip():
            raise ValueError("database_url must be a non-empty string.")
        self.database_url = database_url.strip()
        self.embedding_dim = _validate_embedding_dim(embedding_dim)

    def _connect(self, *, register_vec: bool = True) -> psycopg.Connection[Any]:
        """Open a PgBouncer-compatible psycopg connection with pgvector registered."""
        conn = psycopg.connect(self.database_url, prepare_threshold=None)
        if register_vec:
            try:
                register_vector(conn)
            except Exception:
                conn.close()
                raise
        return conn

    def init_schema(self) -> None:
        """Create tables, indexes, and RLS lockdown idempotently."""
        ddl = _build_schema_sql(self.embedding_dim)
        with self._connect(register_vec=False) as conn:
            with conn.cursor() as cur:
                cur.execute(ddl)

    def count_jobs(self, session_id: str) -> int:
        """Return the number of stored jobs for ``session_id``."""
        _validate_session_id(session_id)
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT COUNT(*) FROM jobs WHERE session_id = %s",
                    (session_id,),
                )
                row = cur.fetchone()
                return int(row[0]) if row is not None else 0

    def create_job(
        self,
        session_id: str,
        title: str,
        description: str,
        chunks: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        *,
        max_jobs_per_session: int | None = None,
    ) -> JobRecord:
        """Persist a job and its chunk embeddings atomically under ``session_id``."""
        _validate_session_id(session_id)
        _validate_max_jobs_per_session(max_jobs_per_session)
        validated_embeddings = _validate_chunks_and_embeddings(
            chunks,
            embeddings,
            self.embedding_dim,
        )

        job_id = uuid.uuid4()
        with self._connect() as conn:
            with conn.cursor() as cur:
                if max_jobs_per_session is not None:
                    cur.execute(
                        "SELECT pg_advisory_xact_lock(hashtext(%s))",
                        (session_id,),
                    )
                    cur.execute(
                        "SELECT COUNT(*) FROM jobs WHERE session_id = %s",
                        (session_id,),
                    )
                    count_row = cur.fetchone()
                    current_count = int(count_row[0]) if count_row is not None else 0
                    if current_count >= max_jobs_per_session:
                        raise SessionJobLimitError(
                            f"Session job limit reached ({max_jobs_per_session})."
                        )

                cur.execute(
                    """
                    INSERT INTO jobs (id, session_id, title, description)
                    VALUES (%s, %s, %s, %s)
                    RETURNING id, session_id, title, description, created_at
                    """,
                    (job_id, session_id, title, description),
                )
                row = cur.fetchone()
                if row is None:
                    raise RuntimeError("Failed to insert job record.")

                if chunks:
                    chunk_rows = [
                        (job_id, idx, chunk_text, Vector(vec))
                        for idx, (chunk_text, vec) in enumerate(
                            zip(chunks, validated_embeddings)
                        )
                    ]
                    cur.executemany(
                        """
                        INSERT INTO job_chunks (job_id, chunk_index, chunk_text, embedding)
                        VALUES (%s, %s, %s, %s)
                        """,
                        chunk_rows,
                    )

        return JobRecord(
            id=str(row[0]),
            session_id=row[1],
            title=row[2],
            description=row[3],
            chunk_count=len(chunks),
            created_at=row[4],
        )

    def list_jobs(self, session_id: str) -> list[JobRecord]:
        """List all jobs belonging to ``session_id`` newest first."""
        _validate_session_id(session_id)
        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        j.id,
                        j.session_id,
                        j.title,
                        j.description,
                        COUNT(jc.id) AS chunk_count,
                        j.created_at
                    FROM jobs j
                    LEFT JOIN job_chunks jc ON jc.job_id = j.id
                    WHERE j.session_id = %s
                    GROUP BY j.id
                    ORDER BY j.created_at DESC, j.title ASC
                    """,
                    (session_id,),
                )
                rows = cur.fetchall()

        return [
            JobRecord(
                id=str(row[0]),
                session_id=row[1],
                title=row[2],
                description=row[3],
                chunk_count=int(row[4]),
                created_at=row[5],
            )
            for row in rows
        ]

    def delete_job(self, job_id: str, session_id: str) -> bool:
        """Delete ``job_id`` if it is a valid UUID owned by ``session_id``."""
        _validate_session_id(session_id)
        parsed_job_id = _parse_uuid(job_id)
        if parsed_job_id is None:
            return False

        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM jobs WHERE id = %s AND session_id = %s",
                    (parsed_job_id, session_id),
                )
                return bool(cur.rowcount and cur.rowcount > 0)

    def score_jobs_by_vectors(
        self,
        session_id: str,
        resume_vectors: Sequence[Sequence[float]],
        job_ids: Sequence[str] | None = None,
    ) -> list[JobSimilarity]:
        """Score session jobs using transient ``resume_vectors`` via pgvector cosine distance."""
        _validate_session_id(session_id)

        parsed_job_ids: list[uuid.UUID] | None = None
        if job_ids is not None:
            parsed_job_ids = _parse_valid_uuids(job_ids)
            if not parsed_job_ids:
                return []

        if not resume_vectors:
            jobs = self.list_jobs(session_id)
            if parsed_job_ids is not None:
                allowed = {str(uid) for uid in parsed_job_ids}
                jobs = [job for job in jobs if job.id in allowed]
            return [JobSimilarity(job=job, embedding_similarity=0.0) for job in jobs]

        validated_resume_vectors = _validate_vectors(
            resume_vectors,
            self.embedding_dim,
            label="resume_vectors",
        )
        vector_params = [Vector(vec) for vec in validated_resume_vectors]

        query = """
            SELECT
                j.id,
                j.session_id,
                j.title,
                j.description,
                COUNT(jc.id) AS chunk_count,
                j.created_at,
                COALESCE(AVG(GREATEST(0.0, LEAST(1.0, best.max_sim))), 0.0) AS embedding_sim
            FROM jobs j
            LEFT JOIN job_chunks jc ON jc.job_id = j.id
            LEFT JOIN LATERAL (
                SELECT MAX(1.0 - (jc.embedding <=> rv.vec)) AS max_sim
                FROM unnest(%s::vector[]) AS rv(vec)
            ) best ON jc.id IS NOT NULL
            WHERE j.session_id = %s
        """
        params: list[Any] = [vector_params, session_id]

        if parsed_job_ids is not None:
            query += "\n            AND j.id = ANY(%s::uuid[])"
            params.append(parsed_job_ids)

        query += "\n            GROUP BY j.id"

        with self._connect() as conn:
            with conn.cursor() as cur:
                cur.execute(query, params)
                rows = cur.fetchall()

        return [
            JobSimilarity(
                job=JobRecord(
                    id=str(row[0]),
                    session_id=row[1],
                    title=row[2],
                    description=row[3],
                    chunk_count=int(row[4]),
                    created_at=row[5],
                ),
                embedding_similarity=_clamp_similarity(row[6]),
            )
            for row in rows
        ]


@dataclass(frozen=True)
class _StoredJob:
    record: JobRecord
    embeddings: tuple[tuple[float, ...], ...]


class InMemoryJobStore:
    """Thread-safe pure in-memory ``JobStore`` for offline tests."""

    def __init__(self, embedding_dim: int = DEFAULT_EMBEDDING_DIM) -> None:
        self.embedding_dim = _validate_embedding_dim(embedding_dim)
        self._lock = threading.RLock()
        self._jobs: dict[str, _StoredJob] = {}

    def count_jobs(self, session_id: str) -> int:
        """Return the number of stored jobs for ``session_id``."""
        _validate_session_id(session_id)
        with self._lock:
            return sum(
                1 for stored in self._jobs.values() if stored.record.session_id == session_id
            )

    def create_job(
        self,
        session_id: str,
        title: str,
        description: str,
        chunks: Sequence[str],
        embeddings: Sequence[Sequence[float]],
        *,
        max_jobs_per_session: int | None = None,
    ) -> JobRecord:
        """Store a job and its chunk embeddings in memory under ``session_id``."""
        _validate_session_id(session_id)
        _validate_max_jobs_per_session(max_jobs_per_session)
        validated_embeddings = _validate_chunks_and_embeddings(
            chunks,
            embeddings,
            self.embedding_dim,
        )

        with self._lock:
            if max_jobs_per_session is not None:
                current_count = sum(
                    1
                    for stored in self._jobs.values()
                    if stored.record.session_id == session_id
                )
                if current_count >= max_jobs_per_session:
                    raise SessionJobLimitError(
                        f"Session job limit reached ({max_jobs_per_session})."
                    )

            record = JobRecord(
                id=str(uuid.uuid4()),
                session_id=session_id,
                title=title,
                description=description,
                chunk_count=len(chunks),
                created_at=datetime.now(timezone.utc),
            )
            self._jobs[record.id] = _StoredJob(
                record=record,
                embeddings=tuple(tuple(vec) for vec in validated_embeddings),
            )
            return record

    def list_jobs(self, session_id: str) -> list[JobRecord]:
        """List all jobs belonging to ``session_id`` newest first."""
        _validate_session_id(session_id)
        with self._lock:
            records = [
                stored.record
                for stored in self._jobs.values()
                if stored.record.session_id == session_id
            ]
        records.sort(key=lambda r: r.title)
        records.sort(key=lambda r: r.created_at, reverse=True)
        return records

    def delete_job(self, job_id: str, session_id: str) -> bool:
        """Delete ``job_id`` if it is a valid UUID owned by ``session_id``."""
        _validate_session_id(session_id)
        parsed_job_id = _parse_uuid(job_id)
        if parsed_job_id is None:
            return False

        canonical_id = str(parsed_job_id)
        with self._lock:
            stored = self._jobs.get(canonical_id)
            if stored is None or stored.record.session_id != session_id:
                return False
            del self._jobs[canonical_id]
            return True

    def score_jobs_by_vectors(
        self,
        session_id: str,
        resume_vectors: Sequence[Sequence[float]],
        job_ids: Sequence[str] | None = None,
    ) -> list[JobSimilarity]:
        """Score session jobs using ``compute_similarity_from_vectors``."""
        _validate_session_id(session_id)

        allowed_ids: set[str] | None = None
        if job_ids is not None:
            parsed_job_ids = _parse_valid_uuids(job_ids)
            if not parsed_job_ids:
                return []
            allowed_ids = {str(uid) for uid in parsed_job_ids}

        validated_resume_vectors = (
            _validate_vectors(
                resume_vectors,
                self.embedding_dim,
                label="resume_vectors",
            )
            if resume_vectors
            else []
        )

        with self._lock:
            matches = [
                stored
                for stored in self._jobs.values()
                if stored.record.session_id == session_id
                and (allowed_ids is None or stored.record.id in allowed_ids)
            ]

        results: list[JobSimilarity] = []
        for stored in matches:
            if not validated_resume_vectors or not stored.embeddings:
                sim = 0.0
            else:
                sim = _clamp_similarity(
                    compute_similarity_from_vectors(
                        validated_resume_vectors,
                        stored.embeddings,
                    )
                )
            results.append(JobSimilarity(job=stored.record, embedding_similarity=sim))
        return results


def rank_session_jobs(
    store: JobStore,
    session_id: str,
    resume_lines: list[str],
    embedder: Embedder,
    *,
    skills_map: dict[str, list[str]] | None = None,
    skill_weight: float = DEFAULT_SKILL_WEIGHT,
    job_ids: Sequence[str] | None = None,
) -> list[tuple[JobRecord, MatchResult]]:
    """Rank jobs saved in ``session_id`` against an in-memory resume.

    The resume is chunked and embedded once in memory when ``skill_weight < 1.0``
    and is never written to ``store``.
    """
    if not (0.0 <= skill_weight <= 1.0):
        raise ValueError(
            f"skill_weight must be between 0.0 and 1.0, got {skill_weight}."
        )
    _validate_session_id(session_id)

    scored_pairs: list[tuple[JobRecord, float | None]]
    if skill_weight < 1.0:
        _, resume_vectors = embed_text_chunks("\n".join(resume_lines), embedder)
        similarities = store.score_jobs_by_vectors(
            session_id,
            resume_vectors,
            job_ids=job_ids,
        )
        scored_pairs = [
            (entry.job, entry.embedding_similarity) for entry in similarities
        ]
    else:
        jobs = store.list_jobs(session_id)
        if job_ids is not None:
            allowed_ids = {str(uid) for uid in _parse_valid_uuids(job_ids)}
            jobs = [job for job in jobs if job.id in allowed_ids]
        scored_pairs = [(job, None) for job in jobs]

    ranked: list[tuple[JobRecord, MatchResult]] = []
    for job, embedding_sim in scored_pairs:
        match_result = match_resume_with_embedding_similarity(
            resume_lines,
            job.description,
            embedding_sim,
            skills_map=skills_map,
            skill_weight=skill_weight,
        )
        ranked.append((job, match_result))

    ranked.sort(
        key=lambda item: (
            -item[1].match_score,
            -(item[1].skill_score if item[1].skill_score is not None else -1.0),
            item[0].title.lower(),
        )
    )
    return ranked
