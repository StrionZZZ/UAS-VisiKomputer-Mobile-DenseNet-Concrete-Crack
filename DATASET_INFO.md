# 📦 Informasi Dataset: Surface Crack Detection Dataset

Dokumen ini berisi rincian informasi dan tautan unduhan dataset yang digunakan dalam penelitian **Mobile-DenseNet untuk Deteksi Retakan Beton**.

---

## ℹ️ Deskripsi Dataset

Dataset yang digunakan adalah **Surface Crack Detection Dataset** yang dipublikasikan secara terbuka untuk pengujian model machine learning dan computer vision dalam mendeteksi retakan permukaan beton bangunan.

* **Total Citra**: 40.000 citra
* **Resolusi Asli**: $227 \times 227 \times 3$ piksel (RGB)
* **Resolusi Preprocessing**: $96 \times 96 \times 3$ piksel
* **Format File**: `.jpg`

---

## 🗂️ Pembagian Kelas Dataset

| Folder / Kelas | Label Numerik | Jumlah Citra | Deskripsi |
| :--- | :---: | :---: | :--- |
| **Negative** | `0` | 20.000 | Citra permukaan beton mulus / tanpa retakan (*Non-Crack*) |
| **Positive** | `1` | 20.000 | Citra permukaan beton dengan retakan visual (*Crack*) |

---

## 📊 Pembagian Data (*Data Split*)

* **Training Set (70%)**: 28.000 citra (14.000 Negative, 14.000 Positive)
* **Validation Set (15%)**: 6.000 citra (3.000 Negative, 3.000 Positive)
* **Test Set (15%)**: 6.000 citra (3.000 Negative, 3.000 Positive)

---

## 🔗 Tautan Unduhan Dataset (Public URL)

Anda dapat mengunduh dataset publik ini melalui salah satu tautan berikut:

1. **Kaggle Dataset**:
   [https://www.kaggle.com/datasets/arunrk7/surface-crack-detection](https://www.kaggle.com/datasets/arunrk7/surface-crack-detection)

2. **Mendeley Data Repository / Road & Surface Crack**:
   [https://data.mendeley.com/datasets/5y9wdsg2zt/2](https://data.mendeley.com/datasets/5y9wdsg2zt/2)

---

## 📁 Struktur Folder Dataset Setelah Diunduh

```text
crack_dataset/
├── Negative/
│   ├── 00001.jpg
│   ├── 00002.jpg
│   └── ... (20.000 file)
└── Positive/
    ├── 00001.jpg
    ├── 00002.jpg
    └── ... (20.000 file)
```
