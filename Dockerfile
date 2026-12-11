# Prediction service and pipeline in one image.
#   docker build -t soil-microbiome-ph .
#   docker run -p 8000:8000 soil-microbiome-ph                      # serve the model
#   docker run soil-microbiome-ph snakemake -s workflow/Snakefile --cores 2   # rebuild results and report
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends curl unzip && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH="/app/.venv/bin:$PATH" QUARTO_PYTHON=/app/.venv/bin/python

# Dependencies first, so this layer is cached. On Linux the lock file pins the CPU-only PyTorch wheel.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY config.yaml ./
COPY soilph ./soilph
COPY workflow ./workflow
COPY report/index.qmd ./report/index.qmd
COPY data/processed ./data/processed

# Train the final model at build time, so the image can serve predictions straight away.
RUN python -m soilph.train --table data/processed/family_table.csv --samples data/processed/samples.csv --outdir results/model

RUN useradd --create-home app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD curl -fsS http://localhost:8000/health || exit 1
CMD ["uvicorn", "soilph.api:app", "--host", "0.0.0.0", "--port", "8000"]
