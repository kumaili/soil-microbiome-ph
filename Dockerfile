# Prediction service: the final model behind a small FastAPI app.
#   docker build -t soil-microbiome-ph .
#   docker run -p 8000:8000 soil-microbiome-ph
# The image holds only what serving needs (CPU-only PyTorch, no Snakemake or Quarto).
# The pipeline and the report run with `uv run snakemake`, locally or in CI.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home app && mkdir /app && chown app /app

USER app
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 PATH="/app/.venv/bin:$PATH"

# Dependencies first, so this layer is cached. On Linux the lock file pins the CPU-only PyTorch wheel.
COPY --chown=app pyproject.toml uv.lock ./
RUN uv sync --frozen --no-default-groups --no-cache

COPY --chown=app config.yaml ./
COPY --chown=app soilph ./soilph
COPY --chown=app data/processed ./data/processed

# Train the final model at build time, so the container can answer straight away.
RUN python -m soilph.train --table data/processed/family_table.csv --samples data/processed/samples.csv --outdir results/model

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["uvicorn", "soilph.api:app", "--host", "0.0.0.0", "--port", "8000"]
