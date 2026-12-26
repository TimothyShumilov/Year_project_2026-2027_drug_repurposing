FROM debian:trixie-slim AS base

ARG DEBIAN_MIRROR=http://deb.debian.org
RUN sed -i "s|http://deb.debian.org|${DEBIAN_MIRROR}|g" /etc/apt/sources.list.d/debian.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        alembic python3-fastapi python3-jwt python3-psycopg python3-pydantic-settings \
        python3-rdkit python3-sqlalchemy python3-uvicorn \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --uid 10001 --create-home app

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY alembic.ini .
COPY migrations/ migrations/
COPY api/ api/
USER app

FROM base AS test
USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3-pytest python3-httpx \
    && rm -rf /var/lib/apt/lists/*
COPY tests/ tests/
USER app
CMD ["python3", "-m", "pytest", "-q", "-p", "no:cacheprovider"]

FROM base AS service
CMD ["sh", "-ec", "alembic upgrade head && exec python3 -m uvicorn api.main:create_app --factory --host 0.0.0.0 --port 8000"]
