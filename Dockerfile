FROM python:3.12-slim

COPY --from=astral/uv:0.9 /uv /usr/local/bin/uv

WORKDIR /srv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy MODEL_CACHE_DIR=/srv/models PATH="/srv/.venv/bin:$PATH"

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev

# Bake the models in, so a container starts without downloading anything.
COPY app ./app
RUN python -m app.rag.encoders && chmod -R a+rX models

COPY data ./data
RUN useradd --create-home app
USER app

EXPOSE 8000
# Ingestion is a no-op when the database already holds this corpus.
CMD ["sh", "-c", "python -m app.rag.ingest && exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
