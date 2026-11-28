FROM ghcr.io/astral-sh/uv:0.11.21 AS uv
FROM python:3.12-slim

COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CLASSIFICATOR_DATA_DIR=/app/data \
    FASTEMBED_CACHE_PATH=/app/data/model-cache \
    PATH="/app/.venv/bin:$PATH"

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --extra embeddings \
    && useradd --create-home --uid 10001 app \
    && mkdir -p data \
    && chown app:app data

COPY app.py setup_local.py make_demo.py ./
COPY classificator_app/ classificator_app/
COPY legacy/suggest_codes.py legacy/suggest_codes.py
COPY static/ static/
COPY templates/ templates/
USER app
EXPOSE 8001

# The original job manager lives in memory, so all requests need one worker.
CMD ["gunicorn", "--bind", "0.0.0.0:8001", "--workers", "1", "--threads", "4", "--timeout", "180", "app:app"]
