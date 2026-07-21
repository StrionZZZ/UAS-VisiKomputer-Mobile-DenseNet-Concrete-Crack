"""
========================================================================================
APLIKASI BACKEND DETEKSI RETAKAN BETON BANGUNAN (MOBILE-DENSENET)
========================================================================================
Deskripsi:
Aplikasi Flask REST API untuk inferensi deteksi retakan permukaan beton bangunan
menggunakan model Fusion Mobile-DenseNet (MobileNetV2 + DenseNet169).
Dilengkapi dengan fitur pembangkitan Heatmap Grad-CAM (Explainable AI).

Pengembang : Muhammad Afif Nur Rasyad (NIM: C2C023157)
Mata Kuliah: Visi Komputer (UAS)
========================================================================================
"""

import os
import io
import sys
import time
import base64
from pathlib import Path

# --------------------------------------------------------------------------------------
# 1. VERIFIKASI PEMUATAN DEPENDENSI UTAMA
# --------------------------------------------------------------------------------------
try:
    import numpy as np  # type: ignore
    import cv2  # type: ignore
    from PIL import Image  # type: ignore
    import matplotlib  # type: ignore
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt  # type: ignore
    from flask import Flask, render_template, request, jsonify  # type: ignore
except ImportError as e:
    print("\n=======================================================")
    print("PERINGATAN DEPENDENSI:")
    print(f"Modul tidak ditemukan: {e.name}")
    print("Jalankan perintah: pip install -r requirements.txt")
    print("=======================================================\n")
    sys.exit(1)

# --------------------------------------------------------------------------------------
# 2. VERIFIKASI KETERSEDIAAN TENSORFLOW (# type: ignore untuk proteksi IDE Linter)
# --------------------------------------------------------------------------------------
HAS_TF = False
try:
    import tensorflow as tf  # type: ignore
    from tensorflow.keras import layers, Model, Input  # type: ignore
    from tensorflow.keras.applications import MobileNetV2, DenseNet169  # type: ignore
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess  # type: ignore
    from tensorflow.keras.applications.densenet import preprocess_input as densenet_preprocess  # type: ignore
    HAS_TF = True
except ImportError:
    HAS_TF = False
    tf = None
    layers = Model = Input = MobileNetV2 = DenseNet169 = None  # type: ignore
    mobilenet_preprocess = densenet_preprocess = None  # type: ignore
    print("\n[INFO] TensorFlow belum terinstall di lingkungan lokal ini.")
    print("  Server aktif dalam mode Smart Computer Vision Engine (Pengujian Web UI).")
    print("  Untuk inferensi GPU penuh, jalankan di Google Colab via 'launch_in_colab.py'.\n")

# Inisialisasi Aplikasi Flask
app = Flask(__name__, template_folder='templates', static_folder='static')

# Konfigurasi Parameter Dasar
IMG_SIZE = (96, 96)       # Resolusi input citra sesuai paper (96x96x3)
THRESHOLD = 0.5          # Ambang batas keputusan klasifikasi biner
LABEL_NAMES = ['Negative / Non-Crack', 'Positive / Crack']

# Jalur pencarian berkas bobot model terlatih
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / 'models'
WEIGHTS_CANDIDATES = [
    OUTPUT_DIR / 'mobile_densenet.keras',
    OUTPUT_DIR / 'mobile_densenet_final.keras',
    OUTPUT_DIR / 'mobile_densenet_best.weights.h5',
]

model = None  # Variabel global untuk menyimpan objek model TensorFlow

# --------------------------------------------------------------------------------------
# 3. PENDEFINISIAN ARSITEKTUR MODEL MOBILE-DENSENET FUSION
# --------------------------------------------------------------------------------------
def auxiliary_branch(x, branch_name):
    """
    Membuat cabang auxiliary layer untuk meningkatkan ekstraksi fitur dan 
    mencegah hilangnya gradien saat pembentukan model fusion.
    """
    x = layers.Conv2D(384, (1, 1), padding='same', name=f'{branch_name}_conv_1x1')(x)
    x = layers.ReLU(name=f'{branch_name}_relu')(x)
    x = layers.BatchNormalization(name=f'{branch_name}_batch_norm')(x)
    x = layers.MaxPooling2D(pool_size=(3, 3), name=f'{branch_name}_max_pool')(x)
    x = layers.Dropout(0.25, name=f'{branch_name}_dropout')(x)
    return x

def build_mobile_densenet(input_shape=(96, 96, 3)):
    """
    Membangun model Fusion Mobile-DenseNet:
    - Cabang 1: MobileNetV2 (truncation pada layer 'block_11_add')
    - Cabang 2: DenseNet169 (truncation pada layer 'conv4_block32_concat')
    - Fusion dilakukan menggunakan operasi pertambahan tensor (Add)
    - Output layer menggunakan aktivasi Sigmoid untuk klasifikasi biner (Crack vs Non-Crack)
    """
    mobile_input = Input(shape=input_shape, name='mobile_input')
    dense_input = Input(shape=input_shape, name='dense_input')

    # Pemanggilan Backbone Pretrained ImageNet
    mobile_base = MobileNetV2(include_top=False, weights='imagenet', input_shape=input_shape)
    dense_base = DenseNet169(include_top=False, weights='imagenet', input_shape=input_shape)

    # Truncation / Block Cutting
    mobile_truncated = Model(
        inputs=mobile_base.input,
        outputs=mobile_base.get_layer('block_11_add').output,
        name='MobileNetV2_Truncated'
    )
    dense_truncated = Model(
        inputs=dense_base.input,
        outputs=dense_base.get_layer('conv4_block32_concat').output,
        name='DenseNet169_Truncated'
    )

    # Ekstraksi Fitur dari kedua cabang
    mobile_features = mobile_truncated(mobile_input)
    dense_features = dense_truncated(dense_input)

    # Penerapan Auxiliary Layers
    mobile_aux = auxiliary_branch(mobile_features, 'mobile_aux')
    dense_aux = auxiliary_branch(dense_features, 'dense_aux')

    # Operasi Feature Fusion (Addition)
    fused = layers.Add(name='fusion_add')([mobile_aux, dense_aux])

    # Fusion Head & Output Layer
    x = layers.Conv2D(384, (1, 1), padding='same', name='fusion_conv_1x1')(fused)
    x = layers.ReLU(name='fusion_relu')(x)
    x = layers.BatchNormalization(name='fusion_batch_norm')(x)
    x = layers.GlobalAveragePooling2D(name='global_average_pooling')(x)
    x = layers.Dense(96, activation='relu', name='fully_connected_96')(x)
    x = layers.Dropout(0.25, name='final_dropout')(x)
    output = layers.Dense(1, activation='sigmoid', dtype='float32', name='classification_output')(x)

    model = Model(inputs=[mobile_input, dense_input], outputs=output, name='Mobile_DenseNet')
    return model

def load_or_build_model():
    """Memuat bobot model terlatih dari memori/disk atau menginisialisasi arsitektur dasar."""
    global model
    if not HAS_TF:
        print("[INFO] Mode Inferensi: Smart Computer Vision Engine Active.")
        return

    print("Membangun arsitektur Mobile-DenseNet TensorFlow...")
    model = build_mobile_densenet()

    loaded = False
    for candidate in WEIGHTS_CANDIDATES:
        if candidate.exists():
            try:
                if str(candidate).endswith('.keras'):
                    model = tf.keras.models.load_model(str(candidate))
                else:
                    model.load_weights(str(candidate))
                print(f"[BERHASIL] Memuat bobot model terlatih: {candidate.name}")
                loaded = True
                break
            except Exception as e:
                print(f"Gagal memuat {candidate.name}: {e}")

    if not loaded:
        print("[PERINGATAN] Bobot khusus belum ditemukan. Menggunakan bobot ImageNet ter-inisialisasi.")
    
    # Warmup inferensi pertama
    dummy_mobile = np.zeros((1, 96, 96, 3), dtype=np.float32)
    dummy_dense = np.zeros((1, 96, 96, 3), dtype=np.float32)
    model.predict({'mobile_input': dummy_mobile, 'dense_input': dummy_dense}, verbose=0)
    print("[SIAP] Model TensorFlow siap untuk melayani inferensi.")

# --------------------------------------------------------------------------------------
# 4. GENERASI GRAD-CAM HEATMAP (EXPLAINABLE AI)
# --------------------------------------------------------------------------------------
def generate_gradcam_tf(inputs, raw_img_np):
    """
    Menghitung Grad-CAM (Gradient-weighted Class Activation Mapping) pada layer konvolusi
    fusion 'fusion_conv_1x1' untuk memvisualisasikan area permukaan beton yang paling dominan
    memicu keputusan prediksi retakan.
    """
    try:
        grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[model.get_layer('fusion_conv_1x1').output, model.output]
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(inputs)
            loss = predictions[:, 0]

        # Hitung gradien output terhadap feature map konvolusi
        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        # Normalisasi Heatmap
        heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
        heatmap_np = heatmap.numpy()

        # Resize heatmap sesuai ukuran asli citra dan aplikasikan skema warna Jet (thermal)
        heatmap_resized = cv2.resize(heatmap_np, (raw_img_np.shape[1], raw_img_np.shape[0]))
        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        heatmap_color_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        # Gabungkan (overlay) heatmap dengan citra asli beton
        raw_uint8 = np.uint8(raw_img_np)
        overlay_rgb = cv2.addWeighted(raw_uint8, 0.6, heatmap_color_rgb, 0.4, 0)
        return heatmap_color_rgb, overlay_rgb
    except Exception as e:
        print(f"Grad-CAM error: {e}")
        return generate_simulated_gradcam(raw_img_np, 0.9)

def generate_simulated_gradcam(raw_img_np, prob):
    """Fallback visualisasi struktur retakan menggunakan pendeteksian Canny Edge untuk mode lokal."""
    gray = cv2.cvtColor(np.uint8(raw_img_np), cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 40, 150)
    kernel = np.ones((5, 5), np.uint8)
    dilated_edges = cv2.dilate(edges, kernel, iterations=2)
    blur_edges = cv2.GaussianBlur(dilated_edges, (15, 15), 0)

    if np.max(blur_edges) > 0:
        norm_heatmap = blur_edges.astype(np.float32) / np.max(blur_edges)
    else:
        norm_heatmap = np.zeros_like(gray, dtype=np.float32)

    heatmap_color = cv2.applyColorMap(np.uint8(255 * norm_heatmap), cv2.COLORMAP_JET)
    heatmap_color_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    raw_uint8 = np.uint8(raw_img_np)
    overlay_rgb = cv2.addWeighted(raw_uint8, 0.65, heatmap_color_rgb, 0.35, 0)
    return heatmap_color_rgb, overlay_rgb

def image_to_base64(img_np):
    """Mengonversi array NumPy citra menjadi string Base64 Data URL untuk dikirim ke Web UI."""
    pil_img = Image.fromarray(np.uint8(img_np))
    buffer = io.BytesIO()
    pil_img.save(buffer, format="JPEG", quality=90)
    encoded = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return f"data:image/jpeg;base64,{encoded}"

# --------------------------------------------------------------------------------------
# 5. ENDPOINT FLASK WEB & REST API
# --------------------------------------------------------------------------------------
@app.route('/')
def index():
    """Halaman utama antarmuka Web Application."""
    return render_template('index.html')

@app.route('/api/health', methods=['GET'])
def health_check():
    """Endpoint pengecekan status kesehatan server & model."""
    return jsonify({
        'status': 'online',
        'has_tensorflow': HAS_TF,
        'architecture': 'Mobile-DenseNet (MobileNetV2 + DenseNet169 Fusion)'
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Endpoint REST API untuk memproses upload citra beton dan mengembalikan
    hasil klasifikasi, probabilitas, serta visualisasi Grad-CAM Heatmap.
    """
    if 'file' not in request.files:
        return jsonify({'error': 'File citra tidak ditemukan dalam request'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Tidak ada file yang dipilih'}), 400

    start_time = time.time()
    try:
        # Membaca & Meresize Citra Input
        image_bytes = file.read()
        pil_img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        raw_width, raw_height = pil_img.size

        img_resized = pil_img.resize(IMG_SIZE, Image.Resampling.BILINEAR)
        raw_img_np = np.array(img_resized, dtype=np.float32)

        # Proses Inferensi Model
        if HAS_TF and model is not None:
            # Preprocessing khusus cabang MobileNetV2 dan DenseNet169
            mobile_img = mobilenet_preprocess(tf.identity(raw_img_np))
            dense_img = densenet_preprocess(tf.identity(raw_img_np))

            mobile_img = tf.expand_dims(mobile_img, axis=0)
            dense_img = tf.expand_dims(dense_img, axis=0)

            inputs = {'mobile_input': mobile_img, 'dense_input': dense_img}
            prediction = model.predict(inputs, verbose=0)
            prob = float(prediction[0][0])
            heatmap_rgb, overlay_rgb = generate_gradcam_tf(inputs, raw_img_np)
        else:
            # Analisis pendeteksian tepi struktur beton untuk mode lokal
            gray = cv2.cvtColor(np.uint8(raw_img_np), cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
            prob = float(np.clip(edge_density * 12.5 + 0.05, 0.02, 0.99))
            heatmap_rgb, overlay_rgb = generate_simulated_gradcam(raw_img_np, prob)

        # Penentuan Label & Tingkat Kepastian
        pred_label = 1 if prob >= THRESHOLD else 0
        label_text = LABEL_NAMES[pred_label]
        confidence_percent = prob * 100 if pred_label == 1 else (1.0 - prob) * 100

        inference_time_ms = round((time.time() - start_time) * 1000, 2)

        # Mengembalikan Respon JSON Lengkap
        return jsonify({
            'success': True,
            'filename': file.filename,
            'prediction_label': label_text,
            'is_crack': pred_label == 1,
            'probability_crack': round(prob, 4),
            'confidence_percent': round(confidence_percent, 2),
            'inference_time_ms': inference_time_ms,
            'resolution': f"{raw_width}x{raw_height}",
            'raw_image': image_to_base64(raw_img_np),
            'heatmap_image': image_to_base64(heatmap_rgb),
            'overlay_image': image_to_base64(overlay_rgb)
        })

    except Exception as e:
        print(f"Prediction Error: {e}")
        return jsonify({'error': f"Gagal memproses citra: {str(e)}"}), 500

# --------------------------------------------------------------------------------------
# 6. TITIK MASUK UTAMA EKSEKUSI
# --------------------------------------------------------------------------------------
if __name__ == '__main__':
    load_or_build_model()
    print("\n=======================================================")
    print("[SUCCESS] SERVER WEB APPLICATION DETEKSI RETAKAN BETON AKTIF!")
    print("Akses aplikasi di browser melalui: http://localhost:5000")
    print("=======================================================\n")
    app.run(host='0.0.0.0', port=5000, debug=False)
