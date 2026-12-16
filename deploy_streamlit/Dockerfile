# Türkiye Enflasyon & Makro Senaryo Analiz Platformu — All-in-One (App + Embedded WebDAV + Hot-Reload)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Bootstrap için iki ayrı seed klasörü: /app/seed/app (kodlar) ve /app/seed/data (veri + çıktılar)
COPY .streamlit/ /app/seed/app/.streamlit/
COPY web_app/    /app/seed/app/web_app/
COPY model/      /app/seed/app/model/
COPY data/       /app/seed/data/data/
COPY outputs/    /app/seed/data/outputs/

COPY webdav_server.py /app/webdav_server.py
COPY entrypoint.sh    /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh \
    && mkdir -p /app/mount_app /app/mount_data /app/dav_root \
    && ln -sfn /app/mount_app  /app/dav_root/app \
    && ln -sfn /app/mount_data /app/dav_root/data \
    && chmod -R 777 /app/mount_app /app/mount_data /app/dav_root

EXPOSE 8501 8080

HEALTHCHECK --interval=30s --timeout=10s --start-period=25s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["/app/entrypoint.sh"]
