# Türkiye Enflasyon & Makro Senaryo Analiz Platformu (Streamlit Cloud Paketi)

Bu klasör, **Model #1A (CORED BVARX-SVO v1)**, **Model #1B (Manşet CPI BVARX-SVO v2)** ve **Model #2 (Ortho3 TVP-Phillips)** modellerini **GitHub + Streamlit Community Cloud** üzerinden şifre korumalı olarak 7/24 yayınlamak için gereken tüm dosyaları (~35 MB) içerir.

## 3 Dakikada Yayınlama (Deploy) Adımları

1. **GitHub Deposu Oluşturun:**
   - GitHub'da yeni bir repo açın (**Private** veya Public).
   - Bu `deploy_streamlit/` klasörünün **içindeki** tüm dosya ve alt klasörleri (`web_app/`, `model/`, `data/`, `outputs/`, `.streamlit/`, `requirements.txt`, `.gitignore`) repo köküne yükleyin (`git push` veya GitHub web arayüzünden sürükle-bırak).

2. **Streamlit Community Cloud'a Bağlayın:**
   - [share.streamlit.io](https://share.streamlit.io) adresine GitHub hesabınızla giriş yapın.
   - **New app** → oluşturduğunuz repoyu seçin.
   - **Main file path** alanına şunu yazın:
     ```
     web_app/app.py
     ```
   - **Advanced settings → Secrets** kısmına kendi şifrenizi ekleyin:
     ```toml
     APP_PASSWORD = "KendiBelirlediginizSifre"
     ```
     *(Secrets girilmezse varsayılan geçici şifre `BBVA2026` olarak çalışır; mutlaka Secrets üzerinden değiştirmeniz önerilir.)*
   - **Deploy!** butonuna basın.

3. **Paylaşım & Kullanım:**
   - 2–3 dakika içinde kalıcı linkiniz (`https://...-enflasyon.streamlit.app`) açılır.
   - Bilgisayarınız kapalıyken bile linki ve şifreyi paylaştığınız herkes kendi tarayıcısından girip **CORED (v1)** veya **CPI (v2)** seçebilir, **5. Sekmede** kendi varsayımlarını girerek simülasyon çalıştırabilir ve **6. Sekmeden** kendi Excel (`.xlsx`) raporunu indirebilir.
