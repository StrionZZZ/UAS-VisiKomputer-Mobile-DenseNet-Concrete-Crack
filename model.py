"""
========================================================================================
MODEL.PY - INISIALISASI ARSITEKTUR FUSION MOBILE-DENSENET
========================================================================================
Deskripsi:
Modul terpisah untuk membangun arsitektur model Mobile-DenseNet:
- Feature Fusion dari MobileNetV2 (truncation 'block_11_add') dan DenseNet169 (truncation 'conv4_block32_concat')
- Pemotongan blok (5 truncation MobileNetV2, 1 truncation DenseNet169)
- Penambahan Auxiliary Layers (Conv 1x1, ReLU, Batch Normalization, MaxPool 3x3, Dropout 0.25)
- Operasi Fusion menggunakan addition tensor (Add)
- Output Sigmoid untuk klasifikasi biner beton retak (Crack) dan normal (Non-Crack).

Pengembang : Muhammad Afif Nur Rasyad (NIM: C2C023157)
Mata Kuliah: Visi Komputer (UAS)
========================================================================================
"""

import sys

# Import TensorFlow dengan proteksi Linter (# type: ignore) & Graceful Fallback
HAS_TF = False
try:
    import tensorflow as tf  # type: ignore
    from tensorflow.keras import layers, Model, Input  # type: ignore
    from tensorflow.keras.applications import MobileNetV2, DenseNet169  # type: ignore
    HAS_TF = True
except ImportError:
    HAS_TF = False
    tf = None
    layers = Model = Input = MobileNetV2 = DenseNet169 = None  # type: ignore

def auxiliary_branch(x, branch_name):
    """Auxiliary Branch untuk ekstraksi fitur lanjutan dan regularisasi."""
    x = layers.Conv2D(384, (1, 1), padding='same', name=f'{branch_name}_conv_1x1')(x)
    x = layers.ReLU(name=f'{branch_name}_relu')(x)
    x = layers.BatchNormalization(name=f'{branch_name}_batch_norm')(x)
    x = layers.MaxPooling2D(pool_size=(3, 3), name=f'{branch_name}_max_pool')(x)
    x = layers.Dropout(0.25, name=f'{branch_name}_dropout')(x)
    return x

def build_mobile_densenet(input_shape=(96, 96, 3), freeze_backbones=True):
    """
    Fungsi utama pembentukan arsitektur Mobile-DenseNet Fusion.
    """
    if not HAS_TF:
        print("[INFO] TensorFlow tidak terpasang di interpreter Python lokal ini.")
        print("       Jalankan di Google Colab GPU untuk pelatihan & inferensi penuh.")
        return None

    mobile_input = Input(shape=input_shape, name='mobile_input')
    dense_input = Input(shape=input_shape, name='dense_input')

    # Base Pretrained ImageNet Models
    mobile_base = MobileNetV2(include_top=False, weights='imagenet', input_shape=input_shape)
    dense_base = DenseNet169(include_top=False, weights='imagenet', input_shape=input_shape)

    # Layer Freezing
    mobile_base.trainable = not freeze_backbones
    dense_base.trainable = not freeze_backbones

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

    # Fitur Cabang
    mobile_features = mobile_truncated(mobile_input)
    dense_features = dense_truncated(dense_input)

    # Auxiliary Layers
    mobile_aux = auxiliary_branch(mobile_features, 'mobile_aux')
    dense_aux = auxiliary_branch(dense_features, 'dense_aux')

    # Feature Fusion (Addition)
    fused = layers.Add(name='fusion_add')([mobile_aux, dense_aux])

    # Classifier Head
    x = layers.Conv2D(384, (1, 1), padding='same', name='fusion_conv_1x1')(fused)
    x = layers.ReLU(name='fusion_relu')(x)
    x = layers.BatchNormalization(name='fusion_batch_norm')(x)
    x = layers.GlobalAveragePooling2D(name='global_average_pooling')(x)
    x = layers.Dense(96, activation='relu', name='fully_connected_96')(x)
    x = layers.Dropout(0.25, name='final_dropout')(x)
    output = layers.Dense(1, activation='sigmoid', dtype='float32', name='classification_output')(x)

    model = Model(inputs=[mobile_input, dense_input], outputs=output, name='Mobile_DenseNet')
    return model

if __name__ == '__main__':
    model = build_mobile_densenet()
    if model is not None:
        model.summary()
