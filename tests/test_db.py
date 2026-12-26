"""Unit tests (and optional live pgvector integration test) for resume_matcher.db."""

from __future__ import annotations

import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from conftest import SAMPLE_RESUME_LINES, TokenBagEmbedder

from resume_matcher.db import (
    InMemoryJobStore,
    JobRecord,
    JobSimilarity,
    JobStore,
    PostgresJobStore,
    SessionJobLimitError,
    rank_session_jobs,
)
from resume_matcher.embeddings import embed_text_chunks
from resume_matcher.matcher import DEFAULT_SKILL_WEIGHT, match_resume_to_jd

SYNTHETIC_JOBS = [
    (
        "High Match Full-Stack Engineer",
        """Requirements:
- Strong proficiency in JavaScript and React
- Backend experience with Python and FastAPI
- Experience with PostgreSQL databases
- Deploy microservices to Kubernetes on Linux with Git and CI/CD
""",
    ),
    (
        "Medium Match Backend Engineer",
        """Requirements:
- Backend experience with Python and FastAPI
- Experience with PostgreSQL databases
- Hands-on Docker and AWS experience
""",
    ),
    (
        "Low Match Rust Cloud Engineer",
        """Requirements:
- Deep expertise in Rust and Terraform
- Hands-on AWS and GCP infrastructure design
- Experience with Kafka and GraphQL
""",
    ),
]


def _save_job(
    store: JobStore,
    session_id: str,
    title: str,
    description: str,
    embedder: TokenBagEmbedder,
    *,
    max_jobs_per_session: int | None = None,
) -> JobRecord:
    chunks, vectors = embed_text_chunks(description, embedder)
    return store.create_job(
        session_id,
        title,
        description,
        chunks,
        vectors,
        max_jobs_per_session=max_jobs_per_session,
    )


def test_in_memory_store_crud_chunk_count_and_session_limit() -> None:
    embedder = TokenBagEmbedder(dim=384, max_tokens=100)
    store = InMemoryJobStore(embedding_dim=384)
    assert isinstance(store, JobStore)

    session_id = "session-crud"
    assert store.count_jobs(session_id) == 0
    assert store.list_jobs(session_id) == []

    first_title, first_desc = SYNTHETIC_JOBS[0]
    first_chunks, first_vectors = embed_text_chunks(first_desc, embedder)
    first_job = store.create_job(
        session_id,
        first_title,
        first_desc,
        first_chunks,
        first_vectors,
        max_jobs_per_session=2,
    )
    assert first_job.session_id == session_id
    assert first_job.title == first_title
    assert first_job.description == first_desc
    assert first_job.chunk_count == len(first_chunks)
    assert store.count_jobs(session_id) == 1

    second_title, second_desc = SYNTHETIC_JOBS[1]
    second_job = _save_job(
        store,
        session_id,
        second_title,
        second_desc,
        embedder,
        max_jobs_per_session=2,
    )
    assert store.count_jobs(session_id) == 2
    assert {job.id for job in store.list_jobs(session_id)} == {
        first_job.id,
        second_job.id,
    }

    with pytest.raises(SessionJobLimitError):
        _save_job(
            store,
            session_id,
            SYNTHETIC_JOBS[2][0],
            SYNTHETIC_JOBS[2][1],
            embedder,
            max_jobs_per_session=2,
        )
    assert store.count_jobs(session_id) == 2

    assert store.delete_job("not-a-uuid", session_id) is False
    assert store.delete_job(first_job.id, session_id) is True
    assert store.delete_job(first_job.id, session_id) is False
    assert store.count_jobs(session_id) == 1
    assert [job.id for job in store.list_jobs(session_id)] == [second_job.id]


def test_in_memory_store_validation_errors() -> None:
    store = InMemoryJobStore(embedding_dim=4)
    with pytest.raises(ValueError, match="must match"):
        store.create_job("s1", "t", "d", ["chunk"], [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])

    with pytest.raises(ValueError, match="expected 4"):
        store.create_job("s1", "t", "d", ["chunk"], [[1.0, 0.0]])

    with pytest.raises(ValueError, match="expected 4"):
        store.score_jobs_by_vectors("s1", [[1.0, 0.0]])

    assert store.score_jobs_by_vectors("s1", [[1.0, 0.0, 0.0, 0.0]], job_ids=["invalid"]) == []


def test_strict_cross_session_isolation() -> None:
    embedder = TokenBagEmbedder(dim=384, max_tokens=100)
    store = InMemoryJobStore(embedding_dim=384)

    session_a = "session-a"
    session_b = "session-b"
    job_a = _save_job(store, session_a, SYNTHETIC_JOBS[0][0], SYNTHETIC_JOBS[0][1], embedder)

    assert store.count_jobs(session_a) == 1
    assert store.count_jobs(session_b) == 0
    assert store.list_jobs(session_b) == []
    assert store.delete_job(job_a.id, session_b) is False
    assert store.count_jobs(session_a) == 1

    _, resume_vectors = embed_text_chunks("\n".join(SAMPLE_RESUME_LINES), embedder)
    assert store.score_jobs_by_vectors(session_b, resume_vectors) == []
    assert store.score_jobs_by_vectors(session_b, resume_vectors, job_ids=[job_a.id]) == []
    assert (
        rank_session_jobs(
            store,
            session_b,
            SAMPLE_RESUME_LINES,
            embedder,
            job_ids=[job_a.id],
        )
        == []
    )
    assert (
        rank_session_jobs(
            store,
            session_b,
            SAMPLE_RESUME_LINES,
            embedder,
            skill_weight=1.0,
            job_ids=[job_a.id],
        )
        == []
    )


def test_rank_session_jobs_exact_cli_parity() -> None:
    embedder = TokenBagEmbedder(dim=384, max_tokens=100)
    store = InMemoryJobStore(embedding_dim=384)
    session_id = "session-parity"

    for title, desc in SYNTHETIC_JOBS:
        _save_job(store, session_id, title, desc, embedder)

    ranked = rank_session_jobs(
        store,
        session_id,
        SAMPLE_RESUME_LINES,
        embedder,
        skill_weight=DEFAULT_SKILL_WEIGHT,
    )
    assert len(ranked) == 3

    expected_by_title = {
        title: match_resume_to_jd(
            SAMPLE_RESUME_LINES,
            desc,
            embedder=TokenBagEmbedder(dim=384, max_tokens=100),
            skill_weight=DEFAULT_SKILL_WEIGHT,
        )
        for title, desc in SYNTHETIC_JOBS
    }

    for job, result in ranked:
        expected = expected_by_title[job.title]
        assert result.match_score == expected.match_score
        assert result.skill_score == expected.skill_score
        assert result.embedding_score == expected.embedding_score
        assert result.matched_skills == expected.matched_skills
        assert result.missing_skills == expected.missing_skills
        assert result.supporting_lines == expected.supporting_lines

    scores = [result.match_score for _, result in ranked]
    assert scores == sorted(scores, reverse=True)
    assert [job.title for job, _ in ranked] == [
        "High Match Full-Stack Engineer",
        "Medium Match Backend Engineer",
        "Low Match Rust Cloud Engineer",
    ]


def test_rank_session_jobs_skills_only_skips_embedder() -> None:
    save_embedder = TokenBagEmbedder(dim=384, max_tokens=100)
    store = InMemoryJobStore(embedding_dim=384)
    session_id = "session-skills-only"

    saved_jobs = [
        _save_job(store, session_id, title, desc, save_embedder)
        for title, desc in SYNTHETIC_JOBS
    ]

    class ExplodingEmbedder:
        def embed(self, texts: list[str]) -> list[list[float]]:
            raise AssertionError("Embedder must not be called when skill_weight == 1.0")

    ranked = rank_session_jobs(
        store,
        session_id,
        SAMPLE_RESUME_LINES,
        ExplodingEmbedder(),
        skill_weight=1.0,
        job_ids=[saved_jobs[0].id, saved_jobs[2].id],
    )
    assert len(ranked) == 2
    assert [job.title for job, _ in ranked] == [
        "High Match Full-Stack Engineer",
        "Low Match Rust Cloud Engineer",
    ]
    for _, result in ranked:
        assert result.embedding_score is None


def test_rank_session_jobs_invalid_skill_weight() -> None:
    embedder = TokenBagEmbedder(dim=384, max_tokens=100)
    store = InMemoryJobStore(embedding_dim=384)
    with pytest.raises(ValueError, match="skill_weight"):
        rank_session_jobs(
            store,
            "session-invalid",
            SAMPLE_RESUME_LINES,
            embedder,
            skill_weight=1.2,
        )


def test_schema_sql_security_and_privacy_invariants() -> None:
    schema_path = Path(__file__).resolve().parent.parent / "sql" / "schema.sql"
    sql = schema_path.read_text(encoding="utf-8")
    upper = sql.upper()

    assert "CREATE EXTENSION IF NOT EXISTS VECTOR" in upper
    assert "CREATE TABLE IF NOT EXISTS JOBS" in upper
    assert "CREATE TABLE IF NOT EXISTS JOB_CHUNKS" in upper
    assert "IDX_JOBS_SESSION_ID" in upper
    assert "IDX_JOB_CHUNKS_JOB_ID" in upper
    assert "ALTER TABLE JOBS ENABLE ROW LEVEL SECURITY" in upper
    assert "ALTER TABLE JOB_CHUNKS ENABLE ROW LEVEL SECURITY" in upper
    assert "REVOKE ALL PRIVILEGES" in upper
    assert "ANON" in upper
    assert "AUTHENTICATED" in upper
    assert "CREATE POLICY" not in upper
    assert re.search(r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?\w*RESUME", upper) is None


class _FakeCursor:
    def __init__(
        self,
        executed: list[tuple[str, Any]],
        fetch_results: list[Any] | None = None,
    ) -> None:
        self.executed = executed
        self._fetch_results = list(fetch_results or [])
        self.rowcount = 1

    def __enter__(self) -> _FakeCursor:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def execute(self, sql: str, params: Any = None) -> None:
        self.executed.append((sql, params))

    def executemany(self, sql: str, params_seq: Any) -> None:
        self.executed.append((sql, list(params_seq)))

    def fetchone(self) -> Any:
        return self._fetch_results.pop(0) if self._fetch_results else None

    def fetchall(self) -> list[Any]:
        result = self._fetch_results.pop(0) if self._fetch_results else []
        return list(result)


class _FakeConnection:
    def __init__(self, cursor: _FakeCursor) -> None:
        self._cursor = cursor
        self.closed = False

    def __enter__(self) -> _FakeConnection:
        return self

    def __exit__(self, *args: object) -> None:
        self.closed = True

    def cursor(self) -> _FakeCursor:
        return self._cursor

    def close(self) -> None:
        self.closed = True


def test_postgres_job_store_mocked_queries_and_security() -> None:
    executed: list[tuple[str, Any]] = []
    job_uuid = uuid.uuid4()
    now = datetime.now(timezone.utc)
    fake_url = "postgresql://user:pass@localhost:5432/postgres"
    store = PostgresJobStore(fake_url, embedding_dim=3)

    connect_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    register_calls: list[Any] = []

    def make_fake_connect(fetch_results: list[Any] | None = None):
        def _fake_connect(*args: Any, **kwargs: Any) -> _FakeConnection:
            connect_calls.append((args, kwargs))
            return _FakeConnection(_FakeCursor(executed, fetch_results=fetch_results))

        return _fake_connect

    with (
        patch(
            "resume_matcher.db.psycopg.connect",
            side_effect=make_fake_connect(),
        ),
        patch(
            "resume_matcher.db.register_vector",
            side_effect=lambda conn: register_calls.append(conn),
        ),
    ):
        store.init_schema()

    assert connect_calls[0] == ((fake_url,), {"prepare_threshold": None})
    assert register_calls == []
    ddl_sql = executed[0][0].upper()
    assert "ALTER TABLE JOBS ENABLE ROW LEVEL SECURITY" in ddl_sql
    assert "ALTER TABLE JOB_CHUNKS ENABLE ROW LEVEL SECURITY" in ddl_sql
    assert "CREATE POLICY" not in ddl_sql
    assert re.search(r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?\w*RESUME", ddl_sql) is None

    executed.clear()
    with (
        patch(
            "resume_matcher.db.psycopg.connect",
            side_effect=make_fake_connect(
                fetch_results=[
                    (0,),
                    (job_uuid, "sess-1", "Engineer", "Python role", now),
                ]
            ),
        ),
        patch(
            "resume_matcher.db.register_vector",
            side_effect=lambda conn: register_calls.append(conn),
        ),
    ):
        created = store.create_job(
            "sess-1",
            "Engineer",
            "Python role",
            ["Python role"],
            [[1.0, 0.0, 0.0]],
            max_jobs_per_session=5,
        )

    assert len(register_calls) == 1
    assert created.id == str(job_uuid)
    assert connect_calls[-1] == ((fake_url,), {"prepare_threshold": None})
    for sql, _ in executed:
        assert "INSERT INTO RESUME" not in sql.upper()
    assert any("INSERT INTO JOBS" in sql.upper() for sql, _ in executed)
    assert any("INSERT INTO JOB_CHUNKS" in sql.upper() for sql, _ in executed)

    executed.clear()
    with (
        patch(
            "resume_matcher.db.psycopg.connect",
            side_effect=make_fake_connect(
                fetch_results=[
                    [(job_uuid, "sess-1", "Engineer", "Python role", 1, now, 1.3)]
                ]
            ),
        ),
        patch(
            "resume_matcher.db.register_vector",
            side_effect=lambda conn: register_calls.append(conn),
        ),
    ):
        scored = store.score_jobs_by_vectors(
            "sess-1",
            [[1.0, 0.0, 0.0]],
            job_ids=[str(job_uuid)],
        )

    assert len(scored) == 1
    assert isinstance(scored[0], JobSimilarity)
    assert scored[0].embedding_similarity == 1.0
    score_sql, score_params = executed[0]
    assert "<=>" in score_sql
    assert "WHERE j.session_id = %s" in score_sql
    assert "j.id = ANY(%s::uuid[])" in score_sql
    assert score_params[1] == "sess-1"
    assert score_params[2] == [job_uuid]


def test_postgres_job_store_validates_inputs() -> None:
    with pytest.raises(ValueError, match="database_url"):
        PostgresJobStore("   ")
    with pytest.raises(ValueError, match="embedding_dim"):
        PostgresJobStore("postgresql://localhost/test", embedding_dim=0)

    store = PostgresJobStore("postgresql://localhost/test", embedding_dim=3)
    assert store.score_jobs_by_vectors("sess-1", [[1.0, 0.0, 0.0]], job_ids=["bad-uuid"]) == []
    assert store.delete_job("bad-uuid", "sess-1") is False


@pytest.mark.skipif(
    not os.environ.get("DATABASE_URL"),
    reason="DATABASE_URL not set; skipping live pgvector integration test",
)
def test_live_pgvector_roundtrip_and_cli_parity() -> None:
    database_url = os.environ["DATABASE_URL"]
    store = PostgresJobStore(database_url, embedding_dim=384)
    store.init_schema()

    session_id = f"test-{uuid.uuid4()}"
    embedder = TokenBagEmbedder(dim=384, max_tokens=100)
    saved_ids: list[str] = []

    try:
        for title, desc in SYNTHETIC_JOBS:
            job = _save_job(store, session_id, title, desc, embedder)
            saved_ids.append(job.id)

        assert store.count_jobs(session_id) == 3

        ranked = rank_session_jobs(
            store,
            session_id,
            SAMPLE_RESUME_LINES,
            embedder,
            skill_weight=DEFAULT_SKILL_WEIGHT,
        )
        assert len(ranked) == 3

        expected_by_title = {
            title: match_resume_to_jd(
                SAMPLE_RESUME_LINES,
                desc,
                embedder=TokenBagEmbedder(dim=384, max_tokens=100),
                skill_weight=DEFAULT_SKILL_WEIGHT,
            )
            for title, desc in SYNTHETIC_JOBS
        }

        for job, result in ranked:
            expected = expected_by_title[job.title]
            assert result.skill_score == expected.skill_score
            assert result.embedding_score is not None
            assert expected.embedding_score is not None
            assert abs(result.embedding_score - expected.embedding_score) <= 0.2
            assert abs(result.match_score - expected.match_score) <= 0.2

        assert [job.title for job, _ in ranked] == [
            "High Match Full-Stack Engineer",
            "Medium Match Backend Engineer",
            "Low Match Rust Cloud Engineer",
        ]
    finally:
        for job_id in saved_ids:
            store.delete_job(job_id, session_id)
