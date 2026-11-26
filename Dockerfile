# ──────────────────────────────────────────────
# Stage 1: Builder — устанавливаем зависимости
# ──────────────────────────────────────────────
# 1. Базовый образ
FROM python:3.12-slim AS builder

RUN apt-get update && apt-get install -y --no-install-recommends gcc libpq-dev && rm -rf /var/lib/apt/lists/*

# Poetry живёт отдельно, чтобы его зависимости не конфликтовали с зависимостями приложения.
RUN python -m venv /opt/poetry \
    && /opt/poetry/bin/pip install --no-cache-dir "poetry==2.5.2"
ENV PATH="/opt/poetry/bin:${PATH}"

WORKDIR /app
COPY pyproject.toml poetry.lock ./

RUN poetry config virtualenvs.in-project true \
    && poetry install --without dev --no-root

# ──────────────────────────────────────────────
# Stage 2: Runtime — финальный образ
# ──────────────────────────────────────────────
FROM python:3.12-slim AS runtime

RUN apt-get update && apt-get install -y --no-install-recommends libpq5 && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 appuser

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:${PATH}"

# Копируем код и сразу назначаем владельца через --chown
COPY --chown=appuser:appuser src/ src/
COPY --chown=appuser:appuser alembic/ alembic/
COPY --chown=appuser:appuser alembic.ini ./
COPY --chown=appuser:appuser keys/generate_rsa_keys.py /app/keys/generate_rsa_keys.py
COPY --chown=appuser:appuser entrypoint.sh /entrypoint.sh

RUN chmod +x /entrypoint.sh

RUN mkdir -p uploads && chown appuser:appuser uploads
RUN mkdir -p /app/keys && chown appuser:appuser /app/keys

# Создаем папку для кэша моделей и отдаем права appuser
RUN mkdir -p /app/.cache/fastembed && chown -R appuser:appuser /app/.cache
# Указываем fastembed использовать эту папку
ENV FASTEMBED_CACHE_PATH="/app/.cache/fastembed"

USER appuser

ENV PYTHONPATH="/app/src"
ENV PYTHONUNBUFFERED=1

CMD ["uvicorn", "eka.main:app", "--host", "0.0.0.0", "--port", "8000"]