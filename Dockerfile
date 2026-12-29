FROM node:24-bookworm-slim AS client
WORKDIR /client
COPY web/package*.json ./
RUN npm ci --ignore-scripts --no-audit --no-fund
COPY web/ ./
RUN npm run build

FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /usr/local/bin/uv
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && apt-get clean && useradd --create-home --uid 10001 analyst
COPY pyproject.toml uv.lock CONTEXT.md ./
RUN uv sync --frozen --no-dev --no-cache --no-install-project
COPY src ./src
RUN uv sync --frozen --no-dev --no-cache
COPY artifacts ./artifacts
COPY --from=client /client/dist ./web/dist
USER analyst
RUN link-sieve verify
EXPOSE 8000
HEALTHCHECK --interval=5s --timeout=5s --retries=12 CMD ["python","-c","from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health',timeout=4)"]
CMD ["uvicorn","link_sieve.api:app","--host","0.0.0.0","--port","8000"]
