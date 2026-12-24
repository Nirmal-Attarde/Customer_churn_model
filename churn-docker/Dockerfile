FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY server.py .
RUN mkdir -p /app/model && chmod 0755 /app /app/model && chmod 0644 /app/server.py
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=3 CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/health', timeout=3)"]
CMD ["python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]

# Local default build bundles an export. CI delivers only the runtime stage above.
FROM runtime AS bundled
USER root
COPY model/churn.ubj model/config.json /app/model/
RUN chmod 0755 /app/model && chmod 0644 /app/model/config.json /app/model/churn.ubj
USER 10001:10001
RUN python -c "from server import load_model; load_model()"
