# Progress

## Phase 1 — CLI Resume & Job Matcher (Complete)

**Completed:** 2026-12-27

### What Was Built
- **Scaffolding & git hygiene:** `.gitignore`, `.python-version` (`3.11`), `pyproject.toml`, `src/resume_matcher/__init__.py`, and synthetic test helpers in `tests/conftest.py`.
- **PDF Reader (`src/resume_matcher/pdf_reader.py`):** Extracts verbatim non-empty lines from PDFs via `pypdf`, raising explicit errors for missing files, unreadable/corrupted/encrypted PDFs (`UnreadablePDFError`), and blank/scanned/image-only PDFs (`ScannedPDFError`).
- **Skills Taxonomy & Alias Matcher (`src/resume_matcher/data/skills.json`, `src/resume_matcher/skills.py`):** 39 canonical skills with aliases (`JS` -> `JavaScript`, `Postgres` -> `PostgreSQL`, `ReactJS` -> `React`, `K8s` -> `Kubernetes`), boundary-aware regex matching including `.` lookbehind exclusion so `React.js`/`Node.js` never falsely match `JavaScript`.
- **Matcher (`src/resume_matcher/matcher.py`):** Strict JD-grounded `MatchResult` with verbatim deduplicated supporting resume lines.
- **CLI (`src/resume_matcher/cli.py`, `src/resume_matcher/__main__.py`):** `resume-matcher <resume.pdf> <job_description.txt> [--skills <path>]`.

### Verification (Phase 1)
- Full suite (`.venv/bin/pytest -v`): **43 passed in 0.12s**.

---

## Phase 2 — Hybrid 0–100 Score & Read-Only Evaluation (Complete)

**Completed:** 2026-12-27

### What Was Built
- **Git hygiene & dependencies:** Added `pairs.csv`, `*pairs*.csv`, `*.docx`, `*.doc`, `jobs/`, `job_descriptions/`, `data/jobs/`, and `data/eval/` to `.gitignore`; added `sentence-transformers>=3.0.0` (`6.3.0`) and `resume-matcher-eval`.
- **Chunked embeddings & similarity (`src/resume_matcher/embeddings.py`):** Overlapping chunking, max-per-job-chunk average cosine similarity, lazy `SentenceTransformerEmbedder` (`all-MiniLM-L6-v2`).
- **0–100 scoring & CLI (`src/resume_matcher/matcher.py`, `src/resume_matcher/cli.py`):** Default 60/40 blend (`--skill-weight`), skills-only (`1.0`), embedding-only (`0.0`), no-JD-skill fallback.
- **Read-only evaluation harness (`src/resume_matcher/evaluate.py`):** Strictly read-only `pairs.csv`, deterministic stratified 75/25 `dev`/`test` holdout, dev-only weight tuning, three-method comparison (**Skills-only**, **Embedding-only**, **Combined**), and explicit pair counts behind every metric.

### Verification (Phase 2)
- Full suite (`.venv/bin/pytest -v`): **86 passed in 0.18s**.
- Live `all-MiniLM-L6-v2` CLI smoke test: exit `0`, `Match Score: 66.0 / 100`.

---

## Phase 3 — FastAPI Backend, Supabase `pgvector`, Grounded Suggestions & React (Vite) Frontend (Complete)

**Completed:** 2026-12-27

### What Was Built
- **Config & git hygiene (`.env.example`, `.gitignore`, `pyproject.toml`):** Added `frontend/node_modules/` and `frontend/dist/` to `.gitignore`; created safe `.env.example` template (`DATABASE_URL`, `EMBEDDING_MODEL`, `EMBEDDING_DIM`, `LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, rate limits, `MAX_JOBS_PER_SESSION`); added `fastapi`, `uvicorn`, `python-multipart`, `python-dotenv`, `psycopg[binary]`, `pgvector`, and `httpx`.
- **In-memory PDF parsing, tokenizer-verified chunking & shared scoring (`pdf_reader.py`, `embeddings.py`, `matcher.py`):**
  - Added `extract_resume_lines_from_bytes()` using `io.BytesIO` (never writes uploaded PDFs to disk).
  - Upgraded `chunk_text()` and added `chunk_for_embedder()` to verify EVERY chunk against the model's tokenizer (`len(encode(..., add_special_tokens=True)) <= max_seq_length`) and subdivide oversized word/URL/punctuation chunks until 0 chunks exceed the limit.
  - Extracted `compute_similarity_from_vectors()`, `embed_text_chunks()`, and `match_resume_with_embedding_similarity()` so CLI and API/DB ranking share 100% of scoring logic.
- **Supabase PostgreSQL + `pgvector` job store (`sql/schema.sql`, `src/resume_matcher/db.py`):**
  - Creates ONLY `jobs` and `job_chunks` (never stores resumes or resume embeddings).
  - Enables Row Level Security (`ALTER TABLE ... ENABLE ROW LEVEL SECURITY`) on both tables with **no public access policies** and revokes `anon`/`authenticated` privileges inside a guarded `DO $$` block.
  - Connects via `psycopg` with `prepare_threshold=None` for Supabase PgBouncer transaction pooler compatibility.
  - Strictly isolates all `list`, `rank`, `count`, and `delete` operations by `session_id`; enforces per-session job caps (`SessionJobLimitError`).
  - Ranks multiple jobs via transient `pgvector` `<=>` cosine distance query with exact parity to CLI scoring.
  - Includes optional live `pgvector` integration test skipped cleanly when `DATABASE_URL` is unset.
- **Optional, PII-redacted, citation-verified LLM suggestions (`src/resume_matcher/suggestions.py`):**
  - Redacts emails (`[REDACTED_EMAIL]`), URLs/links (`[REDACTED_LINK]`), and US/international phone numbers (`[REDACTED_PHONE]`) BEFORE sending resume text to the LLM, while preserving `Node.js`, `React.js`, `Python 3.11`, and employment year ranges.
  - OpenAI-compatible provider configured via `LLM_BASE_URL`, `LLM_MODEL`, and `LLM_API_KEY` in `.env`.
  - Requires explicit consent (`include_suggestions=true` AND `llm_consent=true`), verifies every suggestion cites an exact existing (redacted) resume line and discards any that do not, and outputs `"<skill>: add this only if you have used it."` for missing skills.
- **FastAPI backend (`src/resume_matcher/api.py`):**
  - Endpoints: `GET /api/health`, `POST /api/match`, `GET /api/jobs`, `POST /api/jobs`, `DELETE /api/jobs/{job_id}`, `POST /api/jobs/rank`.
  - Random browser `X-Session-Id` header enforcement (`^[A-Za-z0-9-]{16,64}$`), PDF-only + `%PDF-` magic-byte check, 5 MB file limit, 50k extracted resume text limit, 30k JD limit, thread-safe per-session/IP sliding-window rate limiting (general + stricter LLM limit returning HTTP `429` + `Retry-After`).
- **React (Vite + TypeScript) frontend (`frontend/`):**
  - Auto-generates and persists a random browser session ID in `localStorage` sent as `X-Session-Id` (no accounts).
  - Two tabs: **Match Single Job** and **Saved Jobs & Rank**.
  - Client-side PDF-only and 5 MB validation, live JD char counter (`30,000`), skill-weight slider (`0.6` default), unchecked-by-default LLM suggestions checkbox with clear privacy notice, grounded `MatchResultsCard` with score bar, verbatim supporting lines, cited suggestions, and missing-skill guidance.

### Subagent Tasks (Phase 3)
1. **Core & Tokenizer Engineer:** `pdf_reader.py`, `embeddings.py`, `matcher.py` + tests — 63 passed
2. **Database & pgvector Engineer:** `sql/schema.sql`, `db.py` + `tests/test_db.py` — 9 passed, 1 skipped (`DATABASE_URL` unset)
3. **LLM Suggestions Engineer:** `suggestions.py` + `tests/test_suggestions.py` — 14 passed
4. **FastAPI Backend Engineer:** `api.py` + `tests/test_api.py` — 10 passed
5. **Frontend Engineer:** `frontend/` (React + Vite + TypeScript + Vitest) — 6 passed (after orchestrator added Node 26 `localStorage` polyfill in `src/test-setup.ts` and tightened textbox selector in `src/App.test.tsx`)

### Verification (Phase 3)
- Python suite (`.venv/bin/pytest -v`): **137 passed, 1 skipped in 0.80s** (0 failures, 0 warnings).
- Real `all-MiniLM-L6-v2` tokenizer verification across normal, URL-heavy (draft chunk was 770 tokens before splitting), punctuation/camelCase, 1,000-word paragraph, and 1,500-char monolithic token inputs: **573 chunks, max_observed=256/256, violations=0**.
- Frontend tests (`npm test`): **6 passed (6) in 1.06s** (100% offline with mocked `fetch`).
- Frontend build (`npm run build` — `tsc --noEmit && vite build`): **passed cleanly in 172ms**.
- Workspace check confirmed no `.env`, `pairs.csv`, or `.pdf` files exist in the repository.

### Next Steps
- Add your real `DATABASE_URL` (and optional `LLM_BASE_URL` / `LLM_MODEL` / `LLM_API_KEY`) to a local `.env` file, run `sql/schema.sql` against Supabase, optionally run the live `DATABASE_URL` integration test, or plan Phase 4 (Docker containerization) upon request.

---

## Phase 3 Update — NVIDIA Primary + Groq Fallback LLM Suggestions (Complete)

**Completed:** 2026-12-27

### What Was Built
- **`.env.example`:** Added NVIDIA primary (`LLM_BASE_URL`, `LLM_MODEL`, `LLM_API_KEY`, `LLM_TIMEOUT_SECONDS=30`) and Groq fallback (`LLM_FALLBACK_BASE_URL`, `LLM_FALLBACK_MODEL`, `LLM_FALLBACK_API_KEY`, `LLM_FALLBACK_TIMEOUT_SECONDS=15`, `LLM_FALLBACK_TPM_LIMIT=8000`) placeholders.
- **Provider-isolated fallback suggestions (`src/resume_matcher/suggestions.py`):**
  - **NVIDIA payload:** Default model `nvidia/nemotron-3.5-lightning-30b-a3b`, `chat_template_kwargs: {"enable_thinking": false}`, `max_tokens: 1024`, default `30s` timeout. Never sends Groq parameters.
  - **Groq (`openai/gpt-oss-120b`) payload:** `reasoning_effort: "low"`, `include_reasoning: false`, `max_completion_tokens: 1500` (NO `reasoning_format` and NO NVIDIA parameters), default `15s` timeout.
  - **Groq 8,000 TPM budget:** Whole-line prompt trimming + rolling 60s `TokenBudgetLimiter` explicitly counting `max_completion_tokens=1500`.
  - **Final-answer-only parsing:** Checks `finish_reason == "length"` first (treated as failure and logged), ignores `reasoning`/`reasoning_content`, and strips `<think>...</think>` blocks.
  - **Fallback triggers (tried once each):** timeout, HTTP `429`, `5xx`, model unavailable (`404`/`410`/`400`), invalid primary key (`401`/`403`, logged clearly), `finish_reason="length"`, and unparseable output.
  - **Privacy & grounding:** Same contact-detail/link redaction and verbatim citation check applied to both providers; zero API keys, resume text, or job text ever logged.
  - Added optional direct live provider tests (`test_live_nvidia_provider_directly`, `test_live_groq_provider_directly`) skipped when their API keys are unset.
- **FastAPI graceful degradation (`src/resume_matcher/api.py`):**
  - Default provider switched to `build_default_suggestion_provider()`.
  - `/api/health` now exposes `llm_primary_provider`, `llm_fallback_provider`, and `llm_fallback_configured`.
  - When both providers fail at runtime, `/api/match` and `/api/jobs/rank` still return HTTP `200` with full grounded match results, deterministic missing-skill guidance, and `suggestions_notice`.
  - Hermetic test isolation in `tests/test_api.py` so importing `resume_matcher.api` during offline pytest runs never leaks local `.env` values into `os.environ`.
- **Frontend (`frontend/`):**
  - Privacy notice explicitly names both **NVIDIA** (primary) and **Groq** (fallback).
  - Timeouts raised to `60s` client-side (`api.ts`) and `65s` on Vite's `/api` proxy (`vite.config.ts`) to cover NVIDIA (30s) + Groq (15s) + overhead.
  - `MatchResultsCard.tsx` displays `suggestions_notice` (`role="status"`) while preserving full match results and guidance.

### Verification
- Python suite (`.venv/bin/pytest -v`): **162 passed, 3 skipped in 0.72s** (skipped: `test_live_pgvector_roundtrip_and_cli_parity`, `test_live_nvidia_provider_directly`, `test_live_groq_provider_directly`).
- Frontend tests (`npm test`): **8 passed (8) in 1.18s**.
- Frontend build (`npm run build`): **passed cleanly in 217ms**.
