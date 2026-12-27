FROM node:22-alpine AS frontend-builder
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim AS backend-builder
WORKDIR /build
RUN python -m venv /opt/venv
COPY pyproject.toml ./
COPY src/ ./src/
RUN /opt/venv/bin/pip install --no-cache-dir --upgrade pip \
    && /opt/venv/bin/pip install --no-cache-dir .
ARG PRELOAD_MODEL=true
RUN mkdir -p /app/models/all-MiniLM-L6-v2 \
    && if [ "$PRELOAD_MODEL" = "true" ]; then \
        /opt/venv/bin/python -m resume_matcher.embeddings --download /app/models/all-MiniLM-L6-v2; \
    fi

FROM python:3.11-slim AS runtime
RUN useradd --create-home --shell /usr/sbin/nologin appuser
WORKDIR /app
COPY --from=backend-builder /opt/venv /opt/venv
COPY --from=backend-builder --chown=appuser:appuser /app/models /app/models
COPY --from=frontend-builder --chown=appuser:appuser /frontend/dist /app/static

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    EMBEDDING_BACKEND=onnx \
    ONNX_MODEL_DIR=/app/models/all-MiniLM-L6-v2 \
    STATIC_DIR=/app/static \
    TRUST_PROXY_HEADERS=true \
    TRUSTED_PROXY_HOPS=0 \
    API_HOST=0.0.0.0 \
    PORT=10000 \
    OMP_NUM_THREADS=1 \
    ORT_DISABLE_ALL_TELEMETRY=1 \
    MALLOC_ARENA_MAX=2

USER appuser
EXPOSE 10000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"10000\")}/api/health', timeout=3)" || exit 1

CMD ["sh", "-c", "exec uvicorn resume_matcher.api:app --host 0.0.0.0 --port ${PORT:-10000} --proxy-headers --forwarded-allow-ips='*' --workers 1"]
