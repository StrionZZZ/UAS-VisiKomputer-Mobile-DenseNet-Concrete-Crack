"""
========================================================================================
SKRIP PELUNCUR WEB APPLICATION DI GOOGLE COLAB (NGROK TUNNEL)
========================================================================================
Deskripsi:
Jalankan skrip ini di Google Colab untuk membuat Web Application publik secara instan.
Aplikasi akan dapat diakses oleh siapa saja melalui tautan URL Publik ngrok.

Pengembang : Muhammad Afif Nur Rasyad (NIM: C2C023157)
Mata Kuliah: Visi Komputer (UAS)
========================================================================================
"""

import os
import sys

# Pemasangan otomatis pyngrok jika belum terinstall
try:
    from pyngrok import ngrok
except ImportError:
    print("Menginstall pyngrok...")
    os.system("pip install -q pyngrok")
    from pyngrok import ngrok

from app import app, load_or_build_model

def launch():
    """Memuat model dan mengaktifkan tunnel publik ngrok pada port 5000."""
    print("Memuat model Mobile-DenseNet...")
    load_or_build_model()
    
    # Membuka tunnel port 5000 ke publik
    public_url = ngrok.connect(5000)
    print("\n=================================================================")
    print(f"🚀 WEB APPLICATION DETEKSI RETAKAN BETON BERHASIL AKTIF!")
    print(f"Buka Link Ini di Browser Anda: {public_url}")
    print("=================================================================\n")
    
    app.run(port=5000)

if __name__ == '__main__':
    launch()
