FROM python:3.11-slim

WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV DATABASE_PATH=/app/data/neural_lab.db

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Run as a non-root user; only the data directory needs to be writable.
# Secrets are never baked into the image (.dockerignore excludes .env);
# pass API_KEY / LLM_API_KEY at runtime, e.g. `docker run -e API_KEY=...`.
RUN groupadd --gid 10001 appgroup \
    && useradd --uid 10001 --gid appgroup --no-create-home appuser \
    && mkdir -p /app/data \
    && chown -R appuser:appgroup /app

COPY --chown=appuser:appgroup . .

USER appuser
EXPOSE 8000

# /health is exempt from API-key auth and rate limiting by design.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
