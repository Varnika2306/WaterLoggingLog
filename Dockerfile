# Stage 1: Build the unified Expo Web bundle (mobile/dist)
FROM node:22-slim AS web-builder
WORKDIR /app/mobile
COPY mobile/package.json mobile/package-lock.json ./
RUN npm ci
COPY mobile/ ./
ENV EXPO_NO_TELEMETRY=1
RUN npm run export:web

# Stage 2: Lean Python runtime for FastAPI + ML + Bengaluru road graph
FROM python:3.12-slim AS runtime
WORKDIR /app

# System libraries required by LightGBM (OpenMP) and GeoPandas/Shapely
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    curl \
 && rm -rf /var/lib/apt/lists/*

COPY requirements-server.txt ./
RUN pip install --no-cache-dir -r requirements-server.txt

COPY config.py server.py ./
COPY pipeline/ ./pipeline/
COPY combined_models/ ./combined_models/
COPY data/ ./data/
COPY outputs/ ./outputs/
COPY web/ ./web/
COPY --from=web-builder /app/mobile/dist ./mobile/dist

# Hugging Face Spaces runs containers as non-root (uid 1000); ensure cache/data dirs are writable.
RUN mkdir -p /app/data/processed /app/data/raw /app/cache \
 && chmod -R 777 /app/data /app/cache /app/outputs

ENV HOST=0.0.0.0
ENV PORT=7860
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD curl -fsS http://127.0.0.1:${PORT}/api/health || exit 1

CMD ["sh", "-c", "python server.py"]
