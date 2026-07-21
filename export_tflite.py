"""
========================================================================================
SKRIP OPTIMASI & EKSPOR MODEL MOBILE-DENSENET (TENSORFLOW LITE)
========================================================================================
Deskripsi:
Skrip ini digunakan untuk melakukan optimasi model Keras Mobile-DenseNet dan
mengonversinya ke format TensorFlow Lite (TFLite Quantized).
Tujuannya adalah menghasilkan model berukuran kecil (~15-20 MB) dengan inferensi
cepat yang sangat efisien untuk dipasang di aplikasi web/mobile atau edge device.

Pengembang : Muhammad Afif Nur Rasyad (NIM: C2C023157)
Mata Kuliah: Visi Komputer (UAS)
========================================================================================
"""

import os
import sys
from pathlib import Path

# Protect import with # type: ignore and try-except
HAS_TF = False
try:
    import tensorflow as tf  # type: ignore
    from tensorflow.keras import layers, Model, Input  # type: ignore
    from tensorflow.keras.applications import MobileNetV2, DenseNet169  # type: ignore
    HAS_TF = True
except ImportError:
    HAS_TF = False
    tf = None  # type: ignore
    layers = Model = Input = MobileNetV2 = DenseNet169 = None  # type: ignore
    print("\n[PERINGATAN] TensorFlow belum terpasang di interpreter lokal ini.")
    print("Jalankan di Google Colab GPU atau install via: pip install tensorflow\n")

IMG_SIZE = (96, 96)

def auxiliary_branch(x, branch_name):
    """Auxiliary layers untuk penstabilan gradien dan fitur ekstraksi."""
    x = layers.Conv2D(384, (1, 1), padding='same', name=f'{branch_name}_conv_1x1')(x)
    x = layers.ReLU(name=f'{branch_name}_relu')(x)
    x = layers.BatchNormalization(name=f'{branch_name}_batch_norm')(x)
    x = layers.MaxPooling2D(pool_size=(3, 3), name=f'{branch_name}_max_pool')(x)
    x = layers.Dropout(0.25, name=f'{branch_name}_dropout')(x)
    return x

def build_mobile_densenet(input_shape=(96, 96, 3)):
    """Membangun arsitektur Mobile-DenseNet Fusion."""
    mobile_input = Input(shape=input_shape, name='mobile_input')
    dense_input = Input(shape=input_shape, name='dense_input')

    mobile_base = MobileNetV2(include_top=False, weights='imagenet', input_shape=input_shape)
    dense_base = DenseNet169(include_top=False, weights='imagenet', input_shape=input_shape)

    # Pemotongan blok (truncation)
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

    # Fusion (Addition)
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

def optimize_and_export(output_dir="models"):
    """Mengonversi dan mengompresi model Keras ke format TFLite Quantized."""
    if not HAS_TF:
        print("[INFO] TensorFlow tidak tersedia di lingkungan lokal ini.")
        return

    os.makedirs(output_dir, exist_ok=True)
    print("1. Membangun model Mobile-DenseNet...")
    model = build_mobile_densenet()
    
    keras_path = os.path.join(output_dir, "mobile_densenet.keras")
    model.save(keras_path)
    print(f"   [OK] Model Keras tersimpan di: {keras_path}")

    print("2. Mengonversi model ke TFLite dengan Dynamic Range Quantization...")
    converter = tf.lite.TFLiteConverter.from_keras_model(model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    tflite_quant_model = converter.convert()

    tflite_path = os.path.join(output_dir, "mobile_densenet_quantized.tflite")
    with open(tflite_path, "wb") as f:
        f.write(tflite_quant_model)

    print(f"   [OK] Model TFLite Quantized tersimpan di: {tflite_path}")
    print(f"   [UKURAN FILE] {os.path.getsize(tflite_path) / (1024 * 1024):.2f} MB")

if __name__ == "__main__":
    optimize_and_export()
