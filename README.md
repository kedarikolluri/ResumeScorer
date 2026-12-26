# Resume Scorer ✨

Match your PDF resume to any job description, see a transparent **0–100 score**, spot **matched and missing skills**, and inspect the **exact resume lines** backing every match—without ever inventing experience.

---

## Highlights

- **Hybrid 0–100 Match Score** — Combines alias-aware skill overlap (`JS` → `JavaScript`, `Postgres` → `PostgreSQL`, `K8s` → `Kubernetes`) with chunked `sentence-transformers` (`all-MiniLM-L6-v2`) cosine similarity. Default blend is **60% skills / 40% embeddings**, configurable.
- **Tokenizer-Verified Chunking** — Splits long resumes and job descriptions into overlapping chunks strictly within the embedding model's 256-token limit so relevant experience at the end of a long resume is never truncated.
- **Grounded Evidence Only** — Every matched skill cites verbatim lines from your PDF. Clear errors are shown for unreadable, encrypted, or scanned/image-only PDFs.
- **Multi-Job Ranking (Supabase + `pgvector`)** — Save job descriptions in your private browser session (no account required) and rank them against one resume using the exact same scoring engine as the CLI.
- **Optional, Citation-Checked AI Suggestions** — Opt-in only, with **NVIDIA** as primary and **Groq** (`openai/gpt-oss-120b`) as automatic fallback. Every suggestion must cite an existing resume line (unverified ones are discarded), and missing skills are honestly labeled *"add this only if you have used it."*
- **Read-Only Evaluation Harness** — Compare **skills-only**, **embedding-only**, and **combined** scoring on your own labeled `pairs.csv` with a stratified 75/25 `dev`/`test` holdout and dev-only weight tuning.

---

## Privacy & Safety First 🔒

- **Resumes are never stored** — Uploaded PDFs are parsed in memory and discarded immediately after scoring. Only saved job descriptions and job chunk embeddings live in PostgreSQL.
- **Session isolation + RLS** — Each browser gets a random `X-Session-Id` (no login needed). Row Level Security is enabled on `jobs` and `job_chunks` with no public policies.
- **PII stripped before LLM calls** — Emails, phone numbers, and links are removed before any text is sent to NVIDIA or Groq, and requests require explicit user consent.
- **Built-in guardrails** — PDF-only upload checks (`%PDF-` header), 5 MB file limit, text size limits, per-session job cap, rate limits, and Groq 8,000 TPM budget enforcement.

---

## Tech Stack

| Layer | Tools |
| :--- | :--- |
| **Backend & CLI** | Python 3.11, FastAPI, `pypdf`, `httpx` |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`) |
| **Database** | Supabase PostgreSQL + `pgvector` (`psycopg`) |
| **Frontend** | React, TypeScript, Vite, Vitest |
| **Optional LLM** | NVIDIA NIM (primary) + Groq (fallback) |

---

## Quick Start

### 1. Backend Setup

```bash
uv sync --python 3.11
cp .env.example .env
```

Fill in `.env` with your Supabase `DATABASE_URL` (optional if you only use single-job matching) and optional NVIDIA / Groq API keys. Never commit `.env`.

If using saved jobs & multi-job ranking, run [`sql/schema.sql`](sql/schema.sql) once in your Supabase SQL Editor.

Start the API server (`http://127.0.0.1:8000`):

```bash
.venv/bin/resume-matcher-api
```

### 2. Frontend Setup

```bash
npm --prefix frontend install
npm --prefix frontend run dev
```

Open `http://localhost:5173` (Vite proxies `/api` requests to FastAPI automatically).

---

## CLI & Evaluation Usage

**Match a PDF resume against a job description file:**

```bash
.venv/bin/resume-matcher path/to/resume.pdf path/to/job_description.txt
```

**Evaluate against your own labeled `pairs.csv` (`resume,job,label` with `good`/`average`/`poor`):**

```bash
# Tune weight strictly on the 75% dev split (holds out 25% for final testing)
.venv/bin/resume-matcher-eval pairs.csv --tune-weight

# Final evaluation on the held-out 25% test split using the dev-tuned weight
.venv/bin/resume-matcher-eval pairs.csv --split test --tune-weight
```

---

## Running Tests

All unit and API tests run **100% offline** with a fake embedder, fake LLM, and in-memory job store:

```bash
# Python tests (162 offline tests; 3 live tests skip unless env keys are set)
.venv/bin/pytest -v

# Frontend tests & production build
npm --prefix frontend test
npm --prefix frontend run build
```

**Optional live integration tests** (load `.env` in your shell first):

```bash
set -a && source .env && set +a
.venv/bin/pytest -v tests/test_db.py -k test_live_pgvector_roundtrip_and_cli_parity
.venv/bin/pytest -v tests/test_suggestions.py -k "test_live_nvidia_provider_directly or test_live_groq_provider_directly"
```

---

## Project Layout

```text
resume-matcher/
├── .env.example              # Environment variable template
├── sql/schema.sql            # Supabase PostgreSQL + pgvector schema (RLS enabled)
├── src/resume_matcher/
│   ├── pdf_reader.py         # PDF text extraction (file & in-memory bytes)
│   ├── skills.py             # Boundary-safe skill & alias matcher
│   ├── embeddings.py         # Tokenizer-verified chunking & cosine similarity
│   ├── matcher.py            # Shared 0–100 hybrid scoring engine
│   ├── db.py                 # pgvector & in-memory session-scoped job stores
│   ├── suggestions.py        # PII redaction, NVIDIA + Groq fallback, citation checks
│   ├── api.py                # FastAPI endpoints, validation & rate limiting
│   ├── cli.py                # Command-line matcher
│   └── evaluate.py           # Read-only 3-method evaluation & dev weight tuning
├── tests/                    # Offline pytest suite + optional live tests
└── frontend/                 # React + Vite + TypeScript app & Vitest suite
```
