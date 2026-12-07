FROM python:3.11-slim
WORKDIR /app
COPY packages/quant_core /packages/quant_core
RUN pip install --no-cache-dir -e /packages/quant_core
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY services/worker/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY services/worker/app ./app
ENV PYTHONPATH=/app
CMD ["python", "-m", "app.main"]
