# Türkiye Enflasyon & Makro Senaryo Analiz Platformu (VPS Docker Paketi)

Bu paket **Model #1A (CORED BVARX-SVO v1)**, **Model #1B (Manşet CPI BVARX-SVO v2)** ve **Model #2 (Kara & Sarıkaya 2021 Tam-18 Kalman TVP-Phillips — CORED & CPI)** modellerini Linux x64 VPS üzerinde Docker + Watchtower ile şifre korumalı olarak 7/24 yayınlamak için hazırlanmıştır.

## 1. İmaj Oluşturma (GitHub Actions — Manuel)
- GitHub → **Actions** → **Build & Push Docker Image (linux/amd64)** → **Run workflow**
- İmaj `ghcr.io/ademileri/turkiye-enflasyon-platformu:latest` adresine basılır.

## 2. VPS Üzerinde Başlatma
```bash
cp .env.example .env
nano .env   # APP_PASSWORD ve APP_PORT değerlerini belirleyin

docker compose up -d
```

- **Watchtower** her 5 dakikada bir (`300 sn`) yeni imaj kontrolü yapar ve yalnızca `turkiye-enflasyon-platformu` konteynerini otomatik günceller.
- Uygulama `http://<VPS_IP>:8501` adresinde yayına geçer.
