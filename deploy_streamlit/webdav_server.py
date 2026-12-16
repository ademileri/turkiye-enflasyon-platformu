"""Gömülü WebDAV Sunucusu (WsgiDAV + Cheroot) — /app/dav_root (app + data) için Basic Auth."""

import os
from cheroot import wsgi
from wsgidav.wsgidav_app import WsgiDAVApp


def main() -> None:
    user = os.environ.get("WEBDAV_USER", "admin")
    pwd = os.environ.get("WEBDAV_PASSWORD", "")
    port = int(os.environ.get("WEBDAV_INTERNAL_PORT", "8080"))
    root_path = os.environ.get("WEBDAV_ROOT", "/app/dav_root")

    if not pwd:
        print("[webdav] WEBDAV_PASSWORD boş — WebDAV başlatılmadı.", flush=True)
        return

    config = {
        "host": "0.0.0.0",
        "port": port,
        "provider_mapping": {
            "/app": "/app/mount_app",
            "/data": "/app/mount_data",
        },
        "simple_dc": {
            "user_mapping": {
                "*": {
                    user: {"password": pwd, "roles": ["admin"]},
                }
            }
        },
        "http_authenticator": {
            "domain_controller": "wsgidav.dc.simple_dc.SimpleDomainController",
            "accept_basic": True,
            "accept_digest": False,
            "default_to_digest": False,
        },
        "dir_browser": {"enable": True},
        "verbose": 1,
    }
    app = WsgiDAVApp(config)
    server = wsgi.Server(bind_addr=("0.0.0.0", port), wsgi_app=app, numthreads=4)
    print(f"[webdav] Dinleniyor: 0.0.0.0:{port} -> {root_path} (kullanıcı: {user})", flush=True)
    server.start()


if __name__ == "__main__":
    main()
