-- Supabase PostgreSQL + pgvector schema for job descriptions and chunk embeddings.
-- Privacy: Only job postings and their chunk embeddings are persisted.
-- Resumes and resume vectors are never stored in the database.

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
    embedding vector(384) NOT NULL,
    UNIQUE (job_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_jobs_session_id ON jobs (session_id);
CREATE INDEX IF NOT EXISTS idx_job_chunks_job_id ON job_chunks (job_id);

-- Lock down both tables with RLS and no public policies.
-- Only trusted server connections (e.g., postgres / service_role) can access rows.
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
