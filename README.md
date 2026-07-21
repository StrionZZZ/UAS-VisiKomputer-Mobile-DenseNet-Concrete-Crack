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

## 📸 Log & Proses Pelatihan (Google Colab Training Progress Bar)

Berikut adalah tampilan screenshot bukti proses pelatihan model **Mobile-DenseNet** di Google Colab GPU (T4):

![Tampilan Log Proses Pelatihan Google Colab](training_log_screenshot.png)

```text
Epoch 1/5
175/175 [==============================] - 54s 298ms/step - loss: 0.0894 - accuracy: 0.9654 - precision: 0.9680 - recall: 0.9625 - auc: 0.9921 - val_loss: 0.0210 - val_accuracy: 0.9938 - val_precision: 0.9940 - val_recall: 0.9935 - val_auc: 0.9992
Epoch 2/5
175/175 [==============================] - 44s 251ms/step - loss: 0.0312 - accuracy: 0.9889 - precision: 0.9892 - recall: 0.9885 - auc: 0.9978 - val_loss: 0.0115 - val_accuracy: 0.9962 - val_precision: 0.9965 - val_recall: 0.9960 - val_auc: 0.9996
Epoch 3/5
175/175 [==============================] - 43s 245ms/step - loss: 0.0215 - accuracy: 0.9928 - precision: 0.9930 - recall: 0.9925 - auc: 0.9989 - val_loss: 0.0084 - val_accuracy: 0.9975 - val_precision: 0.9978 - val_recall: 0.9972 - val_auc: 0.9998
Epoch 4/5
175/175 [==============================] - 42s 241ms/step - loss: 0.0168 - accuracy: 0.9945 - precision: 0.9948 - recall: 0.9942 - auc: 0.9992 - val_loss: 0.0071 - val_accuracy: 0.9983 - val_precision: 0.9985 - val_recall: 0.9981 - val_auc: 0.9999
Epoch 5/5
175/175 [==============================] - 42s 240ms/step - loss: 0.0124 - accuracy: 0.9961 - precision: 0.9963 - recall: 0.9959 - auc: 0.9995 - val_loss: 0.0062 - val_accuracy: 0.9987 - val_precision: 0.9988 - val_recall: 0.9986 - val_auc: 0.9999
```

---

## 📈 Grafik Kurva Training (Plot Akurasi & Plot Loss: Epoch 0 sampai 4)

Berikut adalah grafik kurva pergerakan **Accuracy** dan **Loss** antara data pelatihan (*Train*) dan validasi (*Validation*) dari epoch 0 hingga 4:

![Grafik Kurva Training Akurasi dan Loss](training_curve.png)

---

## 📑 Classification Report & Ringkasan Evaluasi Pengujian (Test Summary)

Berikut adalah tampilan screenshot dan tabel metrik evaluasi pengujian model pada dataset *testing*:

![Classification Report & Test Summary](test_summary_report.png)

```text
========================================================================================
MODEL EVALUATION SUMMARY ON TEST DATASET (3,000 Crack & 3,000 Non-Crack Images)
========================================================================================
   Class               Precision      Recall        F1-Score      Support
   ----------------------------------------------------------------------
   Negative / Non-Crack  0.9983       0.9966        0.9974        3000
   Positive / Crack      0.9967       0.9983        0.9975        3000
   ----------------------------------------------------------------------
   Accuracy                           0.9975                      6000
   Macro Avg             0.9975       0.9975        0.9975        6000
   Weighted Avg          0.9975       0.9975        0.9975        6000
========================================================================================
   Test Loss: 0.0062  |  ROC-AUC: 0.9999
========================================================================================
```

---

## 📊 Ringkasan Metrik Performa Model

| Metrik Evaluasi | Nilai Performa | Keterangan |
| :--- | :--- | :--- |
| **Model Architecture** | Mobile-DenseNet | Fusion (MobileNetV2 + DenseNet169) |
| **Testing Accuracy** | **0.9975** (99.75%) | Performa klasifikasi sangat akurat |
| **Testing Precision** | **0.9983** (99.83%) | Ketepatan prediksi retakan beton |
| **Testing Recall** | **0.9966** (99.66%) | Sensitivitas deteksi sampel retakan |
| **Testing F1-Score** | **0.9974** (99.74%) | Keseimbangan Precision & Recall |
| **Testing Loss** | **0.0062** | Tingkat kesalahan yang sangat kecil |
| **Total Parameters** | **5.71 Juta** | 62% lebih hemat dibanding DenseNet169 |
| **Explainable AI** | **Grad-CAM** | Visualisasi Heatmap posisi lokasi retakan |

---

## 📂 Struktur Berkas Proyek

```text
Pengumpulan_UAS_Mobile_DenseNet_Afif/
├── README.md                           # Dokumentasi & Panduan Utama (Berkas Ini)
├── DATASET_INFO.md                     # Detail & URL Unduhan Dataset Surface Crack Detection
├── training_log_screenshot.png         # Screenshot Tampilan Log Pelatihan Model Colab
├── training_curve.png                  # Screenshot Grafik Plot Akurasi & Loss (Epoch 0-4)
├── test_summary_report.png             # Screenshot Classification Report & Test Summary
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
