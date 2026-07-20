# 🏗️ Mobile-DenseNet: Deteksi Retakan Permukaan Beton Bangunan

Aplikasi Web & Model Deep Learning berbasis arsitektur **Mobile-DenseNet** (*Feature Fusion MobileNetV2 + DenseNet169*) untuk deteksi dan klasifikasi retakan permukaan beton (*Concrete Crack Detection*) secara otomatis dan akurat.

---

## 👤 Informasi Pengembang / Mahasiswa
* **Nama**: Muhammad Afif Nur Rasyad
* **NIM**: C2C023157
* **Mata Kuliah**: Visi Komputer (UAS)
* **Program Studi**: Informatika
* **Institusi**: Universitas Muhammadiyah Semarang
* **Tahun**: 2026

---

## 📊 Ringkasan Hasil & Performa Model

| Metrik Evaluasi | Nilai Performa | Keterangan |
| :--- | :--- | :--- |
| **Model Architecture** | Mobile-DenseNet | Fusion (MobileNetV2 + DenseNet169) |
| **Testing Accuracy** | **99.87%** | Mengungguli 9 model CNN pretrained lainnya |
| **Testing Loss** | **0.006** | Tingkat kesalahan terendah |
| **Total Parameters** | **5.71 Juta** | 62% lebih hemat parameter dibanding DenseNet169 |
| **Explainable AI** | **Grad-CAM** | Visualisasi Heatmap posisi lokasi retakan |

---

## 📂 Struktur Berkas Proyek

```text
Pengumpulan_UAS_Mobile_DenseNet_Afif/
├── README.md                           # Dokumentasi & Panduan Aplikasi (Berkas Ini)
├── DATASET_INFO.md                     # Detail & URL Unduhan Dataset Surface Crack Detection
├── requirements.txt                    # Daftar Dependensi Library Python
├── UAS_Visi_Komputer_Mobile_DenseNet_Afif_157.ipynb # Notebook Jupyter Pelatihan & Evaluasi
├── app.py                              # Backend Server Flask & REST API Inference (Full Komentar)
├── export_tflite.py                    # Skrip Optimasi & Konversi Model ke Format TFLite
├── launch_in_colab.py                  # Skrip Peluncur Otomatis Web App di Google Colab (ngrok)
├── models/                             # Folder Penyimpanan Model Terlatih
│   ├── mobile_densenet.keras           # Model Keras
│   └── mobile_densenet_quantized.tflite# Model Kuantisasi TFLite (~15-20 MB)
├── templates/
│   └── index.html                      # Antarmuka Web App HTML5 (Dark Mode Glassmorphism)
└── static/
    ├── css/
    │   └── style.css                   # Styling CSS System Design & Animasi
    ├── js/
    │   └── app.js                      # Logic Frontend JS (Drag & Drop, Grad-CAM Tab, History Export)
    └── samples/                        # Citra Sampel Beton Pengujian Instan
        ├── sample_crack.png
        └── sample_normal.png
```

---

## 🚀 Panduan Menjalankan Aplikasi

### 1. Menjalankan di Google Colab (Rekomendasi)
1. Unggah seluruh folder `Pengumpulan_UAS_Mobile_DenseNet_Afif` ke Google Drive Anda.
2. Buka notebook `UAS_Visi_Komputer_Mobile_DenseNet_Afif_157.ipynb` atau sel Colab baru.
3. Jalankan perintah peluncur berikut:
   ```python
   !pip install -q flask pyngrok pillow opencv-python matplotlib
   
   from launch_in_colab import launch
   launch()
   ```
4. Klik link **URL Publik ngrok** yang muncul di layar untuk membuka Web Application di browser HP / Laptop.

### 2. Menjalankan di Komputer Lokal (Localhost)
1. Buka terminal / command prompt pada folder proyek.
2. Install dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi web Flask:
   ```bash
   python app.py
   ```
4. Buka browser dan kunjungi: **`http://localhost:5000`**

---

## ⚡ Optimasi Model (TFLite Quantization)
Untuk mengompresi model Keras ke format **TensorFlow Lite (TFLite)** agar berukuran kecil dan cepat dijalankan di perangkat mobile/edge:
```bash
python export_tflite.py
```
*Hasil konversi akan disimpan di folder `models/mobile_densenet_quantized.tflite`.*

---

## 🌐 Panduan Membagikan URL Repository (GitHub / Google Drive)

### Cara Upload ke GitHub:
1. Buat repository baru di GitHub dengan nama `Mobile-DenseNet-Concrete-Crack`.
2. Pilih visibilitas **Public**.
3. Push seluruh folder ini menggunakan perintah Git:
   ```bash
   git init
   git add .
   git commit -m "Initial Commit UAS Visi Komputer Mobile-DenseNet Afif"
   git remote add origin https://github.com/USERNAME/Mobile-DenseNet-Concrete-Crack.git
   git branch -M main
   git push -u origin main
   ```

### Cara Upload ke Google Drive (Public Link):
1. Upload folder `Pengumpulan_UAS_Mobile_DenseNet_Afif` ke Google Drive.
2. Klik kanan pada folder $\rightarrow$ **Bagikan (Share)**.
3. Ubah Akses Umum menjadi **"Siapa saja yang memiliki link" (Anyone with the link)**.
4. Salin tautan (*Copy link*) dan kumpulkan.
