# Resume and Job Matcher

## Overview

A user uploads a PDF resume, pastes a job description, and gets a match score, matched and missing skills, and the resume lines that support each match.

## Tech Stack

- **Backend:** Python, FastAPI
- **Embeddings / Matching:** `sentence-transformers`
- **Database:** PostgreSQL with `pgvector`
- **Frontend:** React (Vite)
- **Containerization:** Docker

## Orchestration & Engineering Rules

1. Plan before coding and wait for user approval.
2. Give each subagent one small task with a clear test.
3. Run tests before reporting a task as done, and show the output.
4. Never invent skills or experience in results or suggestions.
5. Keep API keys in `.env`, and keep `.env` and real resumes out of git.
6. At the end of each phase, update `PROGRESS.md`.

## Status

`PROJECT.md` created. No code written yet; ready to draft an implementation plan when requested.
