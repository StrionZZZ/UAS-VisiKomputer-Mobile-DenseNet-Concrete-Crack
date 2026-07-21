"""
Google Colab Web App Launcher Script
Jalankan skrip ini di sel Google Colab untuk membuka Web Application publik langsung dari Colab.
"""

import os
import sys

# Protected pyngrok import with # type: ignore and automatic fallback
try:
    from pyngrok import ngrok  # type: ignore
except ImportError:
    print("[INFO] pyngrok belum terpasang. Menginstall pyngrok...")
    os.system("pip install -q pyngrok")
    try:
        from pyngrok import ngrok  # type: ignore
    except ImportError:
        ngrok = None  # type: ignore

try:
    from app import app, load_or_build_model  # type: ignore
except ImportError:
    from web_app.app import app, load_or_build_model  # type: ignore

# Optional NGROK_TOKEN setting
# NGROK_TOKEN = "YOUR_NGROK_AUTHTOKEN"
# if ngrok and NGROK_TOKEN != "YOUR_NGROK_AUTHTOKEN":
#     ngrok.set_auth_token(NGROK_TOKEN)

def launch():
    print("Memuat model Mobile-DenseNet...")
    load_or_build_model()
    
    if ngrok:
        # Buka tunnel port 5000
        public_url = ngrok.connect(5000)
        print("\n=======================================================")
        print(f"[SUCCESS] WEB APPLICATION DETEKSI RETAKAN BETON BERHASIL AKTIF!")
        print(f"Buka Link Ini di Browser Anda: {public_url}")
        print("=======================================================\n")
    else:
        print("\n=======================================================")
        print("[INFO] Menjalankan di Localhost http://localhost:5000")
        print("=======================================================\n")
    
    app.run(port=5000)

if __name__ == '__main__':
    launch()
