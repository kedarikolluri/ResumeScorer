# Resume-Scorer ✨

Match your PDF resume to any job description, see a transparent **0–100 score**, spot **matched and missing skills**, and inspect the **exact resume lines** backing every match—without ever inventing experience.

---

## Highlights

- **Hybrid 0–100 Match Score** — Combines alias-aware skill overlap (`JS` → `JavaScript`, `Postgres` → `PostgreSQL`, `K8s` → `Kubernetes`) with chunked `all-MiniLM-L6-v2` cosine similarity. Default blend is **60% skills / 40% embeddings**, configurable.
- **Lean ONNX Runtime in Production (Zero PyTorch)** — Runs `all-MiniLM-L6-v2` via `onnxruntime` + `tokenizers` with **0.00 score difference** vs PyTorch across our synthetic benchmarks, fitting comfortably inside **512 MB RAM** (~256 MiB peak).
- **Tokenizer-Verified Chunking** — Splits long resumes and job descriptions into overlapping chunks strictly within the model's 256-token limit so relevant experience at the end of a long resume is never truncated.
- **Grounded Evidence Only** — Every matched skill cites verbatim lines from your PDF. Clear errors are shown for unreadable, encrypted, or scanned/image-only PDFs.
- **Multi-Job Ranking (Supabase + `pgvector`)** — Save job descriptions in your private browser session (no account required) and rank them against one resume using the exact same scoring engine as the CLI.
- **Optional, Citation-Checked AI Suggestions** — Opt-in only, with **NVIDIA** (`nvidia/nemotron-3.5-lightning-30b-a3b`) as primary and **Groq** (`openai/gpt-oss-120b`) as automatic fallback. Every suggestion must cite an existing resume line (unverified ones are discarded), and missing skills are honestly labeled *"add this only if you have used it."*
- **Read-Only Evaluation Harness** — Compare **skills-only**, **embedding-only**, and **combined** scoring on your own labeled `pairs.csv` with a stratified 75/25 `dev`/`test` holdout and dev-only weight tuning.

---

## Privacy & Safety First 🔒

- **Resumes are never stored** — Uploaded PDFs are parsed in memory and discarded immediately after scoring. Only saved job descriptions and job chunk embeddings live in PostgreSQL.
- **Session isolation + RLS** — Each browser gets a random `X-Session-Id` (no login needed). Row Level Security is enabled on `jobs` and `job_chunks` with no public policies.
- **Proxy-aware IP rate limiting** — Rate limits key strictly on the resolved client IP (so rotating `X-Session-Id` cannot bypass limits). On Render, `True-Client-IP` / `CF-Connecting-IP` / leftmost `X-Forwarded-For` are supported via `TRUST_PROXY_HEADERS=true` and `TRUSTED_PROXY_HOPS=0`.
- **PII stripped before LLM calls** — Emails, phone numbers, and links are removed before any text is sent to NVIDIA or Groq, and requests require explicit user consent.
- **Built-in guardrails** — PDF-only upload checks (`%PDF-` header), 5 MB file limit, 50k resume / 30k JD limits, per-session job cap, and Groq 8,000 TPM budget enforcement.

---

## Tech Stack

| Layer | Tools |
| :--- | :--- |
| **Backend & CLI** | Python 3.11, FastAPI, Uvicorn, `pypdf`, `httpx` |
| **Embeddings (Prod)** | **ONNX Runtime** + `tokenizers` (`all-MiniLM-L6-v2`, **no PyTorch**) |
| **Embeddings (Dev Optional)** | `sentence-transformers` (`--extra torch` / dev group for comparisons) |
| **Database** | Supabase PostgreSQL + `pgvector` (`psycopg`) |
| **Frontend** | React, TypeScript, Vite, Vitest |
| **Optional LLM** | NVIDIA NIM (primary) + Groq (fallback) |
| **Container & CI** | Multi-stage Docker (non-root, 512 MB RAM safe) + GitHub Actions |

---

## Quick Start (Local Development)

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

## Docker (Single Container: React + FastAPI + ONNX)

Build the production image (pre-downloads the 86 MB ONNX model at build time; excludes `.env`, `pairs.csv`, and all PDFs via `.dockerignore`):

```bash
docker build -t resume-matcher .
```

Run locally with the same **512 MB** memory limit as Render's free tier:

```bash
docker run --rm --env-file .env --memory=512m --memory-swap=512m -p 10000:10000 resume-matcher
```

Open `http://127.0.0.1:10000`.

### Measured Footprint (Local Docker Benchmark at `--memory=512m --memory-swap=512m`)

| Metric | Value |
| :--- | :--- |
| Image size | **209 MB** compressed (**725 MB** unpacked, model pre-baked) |
| PyTorch in image | **None** (`torch`, `sentence_transformers`, `transformers` absent) |
| Idle RAM | **63.6 MiB** (`11.0%` of 512 MiB) |
| Peak RAM — `POST /api/match` (standard + long multi-chunk PDF) | **255.9 MiB** (`48.5%` of 512 MiB) |
| Peak RAM — Save 5 jobs + `match` + `POST /api/jobs/rank` (single worker) | **256.1 MiB** (`48.6%` of 512 MiB) |
| OOMKilled | **`false`** (~256 MiB headroom) |

---

## Deploy to Render (Free Tier — 512 MB RAM)

1. Push your repository to GitHub (confirm `.env`, `pairs.csv`, and any real resumes are **not** committed).
2. In the [Render Dashboard](https://dashboard.render.com), click **New → Web Service**.
3. Connect your GitHub repository and select:
   - **Runtime:** `Docker` (uses the root `Dockerfile`)
   - **Instance Type:** `Free` (**512 MB RAM**, 0.1 CPU)
   - **Health Check Path:** `/api/health`
4. Add environment variables in Render (**Environment** tab):

   | Variable | Value |
   | :--- | :--- |
   | `TRUST_PROXY_HEADERS` | `true` |
   | `TRUSTED_PROXY_HOPS` | `0` *(uses `True-Client-IP` → `CF-Connecting-IP` → leftmost `X-Forwarded-For`)* |
   | `DATABASE_URL` | Your Supabase PostgreSQL pooler connection string *(optional; required for Saved Jobs & Rank)* |
   | `LLM_BASE_URL` | `https://integrate.api.nvidia.com/v1` *(optional)* |
   | `LLM_MODEL` | `nvidia/nemotron-3.5-lightning-30b-a3b` *(optional)* |
   | `LLM_API_KEY` | Your NVIDIA API key *(optional)* |
   | `LLM_FALLBACK_BASE_URL` | `https://api.groq.com/openai/v1` *(optional)* |
   | `LLM_FALLBACK_MODEL` | `openai/gpt-oss-120b` *(optional)* |
   | `LLM_FALLBACK_API_KEY` | Your Groq API key *(optional)* |
   | `MAX_JOBS_PER_SESSION` | `20` *(optional)* |

   *(Note: Render automatically injects `PORT` and our `Dockerfile` binds `0.0.0.0:${PORT:-10000}` with `--proxy-headers --workers 1`. Do **not** increase `--workers` above 1 on the 512 MB plan.)*
5. Click **Create Web Service**. After the build completes, open your Render URL to verify `/` loads the React UI and `/api/health` returns `{"status":"ok",...}`.

### Render Proxy & Spin-Down Notes
- **Client IP headers:** Render routes traffic through Cloudflare and internal load balancers, setting `True-Client-IP` (and `CF-Connecting-IP`) to the real client IP and placing the real client IP leftmost in `X-Forwarded-For`. Our rate limiter reads them in that order when `TRUST_PROXY_HEADERS=true` and `TRUSTED_PROXY_HOPS=0`, and always keys by resolved client IP so rotating `X-Session-Id` cannot bypass limits.
- **Cold starts:** Render's Free Tier spins down after ~15 minutes of inactivity. Because the ONNX model is pre-baked inside the Docker image, cold starts load locally without hitting Hugging Face.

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

## Running Tests & CI

GitHub Actions (`.github/workflows/ci.yml`) runs on every push and pull request to `main` with **zero secrets** and **100% offline** tests:
- `backend-tests`: Installs core ONNX package (verifies `torch` is absent), runs `pytest -v` with `HF_HUB_OFFLINE=1` & `TRANSFORMERS_OFFLINE=1`.
- `frontend-tests`: Runs `npm ci`, `npm test`, and `npm run build` on Node 22.
- `docker-smoke`: Builds the image (`PRELOAD_MODEL=false`), confirms no `torch` / `sentence_transformers` / `.env`, runs under `--memory=512m --memory-swap=512m`, and verifies `/` + `/api/health`.

Run locally:

```bash
# Python tests (all offline; live DB/NVIDIA/Groq tests skip unless env keys are set)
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
├── .dockerignore             # Excludes .env, PDFs, pairs.csv, tests, venv, node_modules
├── .env.example              # Environment variable template
├── .github/workflows/ci.yml  # Offline CI (backend, frontend, Docker 512m smoke test)
├── Dockerfile                # Multi-stage non-root build (React + FastAPI + ONNX, no PyTorch)
├── sql/schema.sql            # Supabase PostgreSQL + pgvector schema (RLS enabled)
├── src/resume_matcher/
│   ├── pdf_reader.py         # PDF text extraction (file & in-memory bytes)
│   ├── skills.py             # Boundary-safe skill & alias matcher
│   ├── embeddings.py         # ONNX Runtime + optional PyTorch, tokenizer-verified chunking
│   ├── matcher.py            # Shared 0–100 hybrid scoring engine
│   ├── db.py                 # pgvector & in-memory session-scoped job stores
│   ├── suggestions.py        # PII redaction, NVIDIA + Groq fallback, citation checks
│   ├── api.py                # FastAPI endpoints, proxy-aware rate limiting & SPA serving
│   ├── cli.py                # Command-line matcher
│   └── evaluate.py           # Read-only 3-method evaluation & dev weight tuning
├── tests/                    # Offline pytest suite + optional live tests
└── frontend/                 # React + Vite + TypeScript app & Vitest suite
```
