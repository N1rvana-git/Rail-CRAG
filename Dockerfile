# .dockerignore. Every COPY below names an explicit runtime path; there is no
# scripts, models, logs or dotenv files.
#
# Base image is pinned to the linux/amd64 manifest digest resolved from the
# local `python:3.11-slim` RepoDigests (2026-12-26, Docker Desktop
# containerd store). Refresh the digest for another architecture.
FROM python:3.11-slim@sha256:9c900dea9e8fb7e16277c179b555cc72d29a352dbc33cff48ad5a0412fd5bfc7

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=5 \
    PYTHONPATH=/app \
    CHROMA_PERSIST_DIR=/app/chroma_db \
    EMBEDDING_CACHE_DIR=/tmp/rail-crag/embedding-cache \
    HOME=/home/railcrag

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Fixed unprivileged runtime identity. The only writable locations are the
# Chroma mount and per-process scratch/cache under /tmp.
RUN groupadd --gid 10001 railcrag \
 && useradd --uid 10001 --gid 10001 --home-dir /home/railcrag --create-home --shell /usr/sbin/nologin railcrag \
 && mkdir -p /app/chroma_db /tmp/rail-crag/embedding-cache \
 && chown -R railcrag:railcrag /app/chroma_db /tmp/rail-crag /home/railcrag

COPY --chown=railcrag:railcrag docker-entrypoint.sh /usr/local/bin/rail-crag-entrypoint
RUN sed -i 's/\r$//' /usr/local/bin/rail-crag-entrypoint \
 && chmod 0755 /usr/local/bin/rail-crag-entrypoint

# Runtime code and only the structured data those code paths read:
#   data/standards_meta.json     generator / query understanding / ingestion
#   data/aliases.json            query understanding
#   data/ocr_corrections.json    ingestion normalization
#   data/text_normalization.json ingestion normalization
#   data/table_registry.json     ingestion table lookup
#   data/tables/*.json           ingestion table lookup (all 17 registry rows)
COPY --chown=railcrag:railcrag ui.py ./
COPY --chown=railcrag:railcrag src ./src
COPY --chown=railcrag:railcrag data/standards_meta.json data/aliases.json data/ocr_corrections.json data/text_normalization.json data/table_registry.json ./data/
COPY --chown=railcrag:railcrag data/tables ./data/tables

EXPOSE 8000 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=3)"

# The entrypoint only adjusts the declared Chroma mount when started as root
# (Compose uses that to keep Linux bind mounts working) and then execs the
# command as uid/gid 10001. Standalone `docker run` starts as USER railcrag.
ENTRYPOINT ["rail-crag-entrypoint"]
USER railcrag

# API by default; docker-compose overrides the command for the Streamlit UI.
CMD ["uvicorn", "src.server:app", "--host", "0.0.0.0", "--port", "8000"]
