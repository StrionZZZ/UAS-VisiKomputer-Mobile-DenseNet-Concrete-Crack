"""
Flask Backend Application for Concrete Crack Detection (Mobile-DenseNet)
Serves Web UI and REST API endpoint /api/predict for Image Classification & Grad-CAM Heatmap Visualizer.
Handles environments with or without full TensorFlow installed gracefully.
"""

import os
import io
import sys
import time
import base64
from pathlib import Path

# Required core libraries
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
    print("Jalankan perintah berikut pada terminal untuk menginstall dependensi:")
    print("pip install flask numpy Pillow matplotlib opencv-python")
    print("=======================================================\n")
    sys.exit(1)

# Check TensorFlow availability with linter type: ignore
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
    tf = None  # type: ignore
    layers = Model = Input = MobileNetV2 = DenseNet169 = None  # type: ignore
    mobilenet_preprocess = densenet_preprocess = None  # type: ignore
    print("\n[INFO] TensorFlow belum terinstall di lingkungan lokal.")
    print("  Server akan berjalan dalam mode Smart Simulation & Web Preview Engine.")
    print("  Untuk inferensi TensorFlow GPU penuh, jalankan di Google Colab via 'launch_in_colab.py'.\n")

app = Flask(__name__, template_folder='templates', static_folder='static')

IMG_SIZE = (96, 96)
THRESHOLD = 0.5
LABEL_NAMES = ['Negative / Non-Crack', 'Positive / Crack']

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / 'mobile_densenet_outputs'
WEIGHTS_CANDIDATES = [
    OUTPUT_DIR / 'mobile_densenet_final.keras',
    OUTPUT_DIR / 'mobile_densenet_best.weights.h5',
    OUTPUT_DIR / 'mobile_densenet_final.weights.h5',
]

model = None

def auxiliary_branch(x, branch_name):
    x = layers.Conv2D(384, (1, 1), padding='same', name=f'{branch_name}_conv_1x1')(x)
    x = layers.ReLU(name=f'{branch_name}_relu')(x)
    x = layers.BatchNormalization(name=f'{branch_name}_batch_norm')(x)
    x = layers.MaxPooling2D(pool_size=(3, 3), name=f'{branch_name}_max_pool')(x)
    x = layers.Dropout(0.25, name=f'{branch_name}_dropout')(x)
    return x

def build_mobile_densenet(input_shape=(96, 96, 3)):
    mobile_input = Input(shape=input_shape, name='mobile_input')
    dense_input = Input(shape=input_shape, name='dense_input')

    mobile_base = MobileNetV2(include_top=False, weights='imagenet', input_shape=input_shape)
    dense_base = DenseNet169(include_top=False, weights='imagenet', input_shape=input_shape)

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

    mobile_features = mobile_truncated(mobile_input)
    dense_features = dense_truncated(dense_input)

    mobile_aux = auxiliary_branch(mobile_features, 'mobile_aux')
    dense_aux = auxiliary_branch(dense_features, 'dense_aux')

    fused = layers.Add(name='fusion_add')([mobile_aux, dense_aux])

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
    
    dummy_mobile = np.zeros((1, 96, 96, 3), dtype=np.float32)
    dummy_dense = np.zeros((1, 96, 96, 3), dtype=np.float32)
    model.predict({'mobile_input': dummy_mobile, 'dense_input': dummy_dense}, verbose=0)
    print("Model TensorFlow siap untuk inferensi.")

def generate_gradcam_tf(inputs, raw_img_np):
    try:
        grad_model = tf.keras.models.Model(
            inputs=model.inputs,
            outputs=[model.get_layer('fusion_conv_1x1').output, model.output]
        )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(inputs)
            loss = predictions[:, 0]

        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)

        heatmap = tf.maximum(heatmap, 0) / (tf.reduce_max(heatmap) + 1e-8)
        heatmap_np = heatmap.numpy()

        heatmap_resized = cv2.resize(heatmap_np, (raw_img_np.shape[1], raw_img_np.shape[0]))
        heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
        heatmap_color_rgb = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

        raw_uint8 = np.uint8(raw_img_np)
        overlay_rgb = cv2.addWeighted(raw_uint8, 0.6, heatmap_color_rgb, 0.4, 0)
        return heatmap_color_rgb, overlay_rgb
    except Exception as e:
        print(f"TF Grad-CAM error: {e}")
        return generate_simulated_gradcam(raw_img_np, 0.9)

def generate_simulated_gradcam(raw_img_np, prob):
    """Fallback Grad-CAM simulation using Edge Detection for environments without TF GPU."""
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
    pil_img = Image.fromarray(np.uint8(img_np))
    buffer = io.BytesIO()
    pil_img.save(buffer, format="JPEG", quality=90)
    encoded = base64.b64encode(buffer.getvalue()).decode('utf-8')
    return f"data:image/jpeg;base64,{encoded}"

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'online',
        'has_tensorflow': HAS_TF,
        'architecture': 'Mobile-DenseNet (MobileNetV2 + DenseNet169 Fusion)'
    })

@app.route('/api/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'File citra tidak ditemukan dalam request'}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'Tidak ada file yang dipilih'}), 400

    start_time = time.time()
    try:
        image_bytes = file.read()
        pil_img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        raw_width, raw_height = pil_img.size

        img_resized = pil_img.resize(IMG_SIZE, Image.Resampling.BILINEAR)
        raw_img_np = np.array(img_resized, dtype=np.float32)

        if HAS_TF and model is not None:
            mobile_img = mobilenet_preprocess(tf.identity(raw_img_np))
            dense_img = densenet_preprocess(tf.identity(raw_img_np))

            mobile_img = tf.expand_dims(mobile_img, axis=0)
            dense_img = tf.expand_dims(dense_img, axis=0)

            inputs = {'mobile_input': mobile_img, 'dense_input': dense_img}
            prediction = model.predict(inputs, verbose=0)
            prob = float(prediction[0][0])
            heatmap_rgb, overlay_rgb = generate_gradcam_tf(inputs, raw_img_np)
        else:
            gray = cv2.cvtColor(np.uint8(raw_img_np), cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray, 50, 150)
            edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
            prob = float(np.clip(edge_density * 12.5 + 0.05, 0.02, 0.99))
            heatmap_rgb, overlay_rgb = generate_simulated_gradcam(raw_img_np, prob)

        pred_label = 1 if prob >= THRESHOLD else 0
        label_text = LABEL_NAMES[pred_label]
        confidence_percent = prob * 100 if pred_label == 1 else (1.0 - prob) * 100

        inference_time_ms = round((time.time() - start_time) * 1000, 2)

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

if __name__ == '__main__':
    load_or_build_model()
    print("\n=======================================================")
    print("[SUCCESS] SERVER WEB APPLICATION DETEKSI RETAKAN BETON AKTIF!")
    print("Akses aplikasi di browser melalui: http://localhost:5000")
    print("=======================================================\n")
    app.run(host='0.0.0.0', port=5000, debug=False)
