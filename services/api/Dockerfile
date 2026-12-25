# Note: the build context is the repo root (see infra/docker-compose.dev.yml) —
# so that packages/quant_core can be copied into the image too.
FROM python:3.11-slim
# Unicode font for Turkish characters in PDF reports (app/report_pdf.py).
RUN apt-get update && apt-get install -y --no-install-recommends fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY packages/quant_core /packages/quant_core
RUN pip install --no-cache-dir -e /packages/quant_core
COPY services/api/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY services/api/app ./app
COPY services/api/alembic ./alembic
COPY services/api/alembic.ini .
ENV PYTHONPATH=/app
# The service does not start before the schema migrations are applied (HLD 3.8.1).
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
