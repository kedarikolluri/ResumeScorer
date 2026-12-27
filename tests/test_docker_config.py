"""Offline validation tests for Docker and CI configuration files."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCKERIGNORE_PATH = REPO_ROOT / ".dockerignore"
DOCKERFILE_PATH = REPO_ROOT / "Dockerfile"
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"


def _active_lines(path: Path) -> list[str]:
    """Return stripped non-empty, non-comment lines from a config file."""
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def test_dockerignore_excludes_sensitive_and_local_paths() -> None:
    assert DOCKERIGNORE_PATH.is_file(), ".dockerignore is missing"
    entries = set(_active_lines(DOCKERIGNORE_PATH))

    required_entries = {
        ".env",
        ".env.*",
        "*.pdf",
        "pairs.csv",
        "resumes/",
        "jobs/",
        ".venv/",
        "frontend/node_modules/",
        "tests/",
        ".git/",
    }
    missing = sorted(required_entries - entries)
    assert not missing, f".dockerignore is missing required entries: {missing}"


def test_dockerfile_multistage_onnx_nonroot_configuration() -> None:
    assert DOCKERFILE_PATH.is_file(), "Dockerfile is missing"
    raw_content = DOCKERFILE_PATH.read_text(encoding="utf-8")
    active = "\n".join(_active_lines(DOCKERFILE_PATH))
    lower_active = active.lower()

    # Multi-stage build with required stage names
    for stage in ("frontend-builder", "backend-builder", "runtime"):
        assert re.search(rf"^FROM\s+.+\s+AS\s+{re.escape(stage)}$", active, re.MULTILINE), (
            f"Dockerfile missing stage {stage!r}"
        )

    # Core ONNX package installed without PyTorch, sentence-transformers, or CUDA
    assert "pip install --no-cache-dir ." in active
    for forbidden in ("torch", "sentence-transformers", "sentence_transformers", "cuda", "nvidia"):
        assert forbidden not in lower_active, f"Dockerfile must not reference {forbidden!r}"

    # Preload ONNX model at build time with configurable arg
    assert "ARG PRELOAD_MODEL=true" in active
    assert "python -m resume_matcher.embeddings --download" in active

    # Static frontend assets copied into /app/static
    assert re.search(
        r"COPY\s+--from=frontend-builder.*\/frontend\/dist\s+\/app\/static",
        active,
    ), "Dockerfile must copy /frontend/dist to /app/static"

    # Non-root execution
    assert re.search(r"^USER\s+appuser$", active, re.MULTILINE), (
        "Dockerfile must run as non-root USER appuser"
    )

    # Required runtime environment settings
    for env_setting in (
        "MALLOC_ARENA_MAX=2",
        "TRUST_PROXY_HEADERS=true",
        "TRUSTED_PROXY_HOPS=0",
        "STATIC_DIR=/app/static",
        "EMBEDDING_BACKEND=onnx",
    ):
        assert env_setting in active, f"Dockerfile missing env setting {env_setting!r}"

    # Proxy headers and dynamic PORT handling in CMD
    assert "--proxy-headers" in active
    assert "${PORT:-10000}" in active

    # Never copy .env files
    copy_lines = [line for line in _active_lines(DOCKERFILE_PATH) if line.upper().startswith("COPY ")]
    for line in copy_lines:
        assert ".env" not in line, f"Dockerfile must never COPY .env files: {line}"

    # Sanity check HEALTHCHECK exists
    assert "HEALTHCHECK" in raw_content


def test_ci_workflow_offline_and_secret_free() -> None:
    assert CI_WORKFLOW_PATH.is_file(), ".github/workflows/ci.yml is missing"
    raw_content = CI_WORKFLOW_PATH.read_text(encoding="utf-8")
    assert "${{ secrets." not in raw_content, "CI workflow must not reference GitHub secrets"

    workflow = yaml.safe_load(raw_content)
    assert isinstance(workflow, dict)

    # PyYAML 1.1 parses bare `on:` as boolean True
    triggers = workflow.get("on", workflow.get(True))
    assert isinstance(triggers, dict), "CI workflow must define push and pull_request triggers"
    assert triggers.get("push", {}).get("branches") == ["main"]
    assert triggers.get("pull_request", {}).get("branches") == ["main"]

    jobs = workflow.get("jobs")
    assert isinstance(jobs, dict)
    for job_name in ("backend-tests", "frontend-tests", "docker-smoke"):
        assert job_name in jobs, f"CI workflow missing job {job_name!r}"

    # Offline flags for backend tests
    backend_text = yaml.safe_dump(jobs["backend-tests"])
    assert "HF_HUB_OFFLINE" in backend_text
    assert "TRANSFORMERS_OFFLINE" in backend_text

    # 512 MiB memory limit in docker-smoke
    smoke_text = yaml.safe_dump(jobs["docker-smoke"])
    assert "--memory=512m" in smoke_text
