FROM ghcr.io/astral-sh/uv:0.9.18 AS uv
FROM python:3.13.11-slim-bookworm
COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /srv
ENV PATH="/srv/.venv/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev
COPY tools/model.py tools/model.sha256 tools/
RUN python tools/model.py
COPY . .
CMD ["uvicorn","app.api:app","--host","0.0.0.0","--port","8000","--no-access-log"]
