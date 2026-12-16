#!/bin/sh
set -e

# 1) app klasörü boşsa imaj içindeki kodlardan bootstrap et
if [ ! -f /app/mount_app/web_app/app.py ]; then
  echo "[entrypoint] app klasörü boş: kodlar bootstrap ediliyor..."
  mkdir -p /app/mount_app
  cp -a /app/seed/app/. /app/mount_app/
fi

# 2) data klasörü boşsa imaj içindeki veri ve çıktılardan bootstrap et
if [ ! -f /app/mount_data/data/data.xlsx ]; then
  echo "[entrypoint] data klasörü boş: veri ve model çıktıları bootstrap ediliyor..."
  mkdir -p /app/mount_data
  cp -a /app/seed/data/. /app/mount_data/
fi

# 3) Python Path(__file__).resolve().parent.parent yollarının bozulmaması için mount_app içinden data & outputs'a bağla
ln -sfn /app/mount_data/data    /app/mount_app/data
ln -sfn /app/mount_data/outputs /app/mount_app/outputs

# 4) WebDAV kök klasörü (/app/dav_root/app ve /app/dav_root/data)
mkdir -p /app/dav_root
ln -sfn /app/mount_app  /app/dav_root/app
ln -sfn /app/mount_data /app/dav_root/data

# 5) Gömülü WebDAV sunucusunu arka planda başlat (port 8080)
python /app/webdav_server.py &

# 6) Ana uygulamayı hot-reload ile başlat (port 8501)
cd /app/mount_app
exec streamlit run /app/mount_app/web_app/app.py \
  --server.port=8501 \
  --server.address=0.0.0.0 \
  --server.headless=true \
  --server.runOnSave=true \
  --server.fileWatcherType=poll \
  --browser.gatherUsageStats=false
