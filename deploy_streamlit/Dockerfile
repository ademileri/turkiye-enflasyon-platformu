# Türkiye Enflasyon & Makro Senaryo Analiz Platformu — Production Dockerfile
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Sistem bağımlılıkları (healthcheck için curl + derleme araçları gerekirse)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Önce bağımlılıkları kur (Docker layer cache avantajı)
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Uygulama dosyalarını kopyala
COPY .streamlit/ ./.streamlit/
COPY data/ ./data/
COPY model/ ./model/
COPY outputs/ ./outputs/
COPY web_app/ ./web_app/

# Güvenlik: root olmayan kullanıcı ile çalıştır
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=10s --start-period=20s --retries=3 \
    CMD curl --fail http://localhost:8501/_stcore/health || exit 1

CMD ["streamlit", "run", "web_app/app.py", \
     "--server.port=8501", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
