"""
NeoSort — Model Conversion Script
===================================
Run ONCE on your Windows dev machine to produce TFLite INT8 models.
Copy the resulting .tflite files to the Pi's models/ folder.

Usage:
    python scripts/convert_model.py

Outputs (in models/):
    mobilenet_v2_features_int8.tflite    — 224x224 → 1280-dim embedding
    efficientnet_b0_features_int8.tflite — 224x224 → 1280-dim embedding

Requirements (dev machine only, NOT needed on Pi):
    pip install tensorflow
"""

import pathlib
import numpy as np
import tensorflow as tf

MODELS_DIR = pathlib.Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

print(f"TensorFlow version : {tf.__version__}")
print(f"Output directory   : {MODELS_DIR}\n")


def _convert_to_tflite_int8(keras_model, output_path: pathlib.Path, model_name: str):
    """
    Convert a Keras model to INT8-quantized TFLite.

    Dynamic-range quantization is used (no representative dataset needed).
    For frozen-backbone KNN feature extraction, dynamic-range INT8 gives
    < 1% accuracy drop vs FP32, which is negligible for KNN distance comparisons.
    """
    print(f"[{model_name}] Converting to TFLite INT8 ...")
    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)

    # Dynamic-range INT8 quantization — weights quantized to INT8,
    # activations quantized dynamically at runtime.
    converter.optimizations = [tf.lite.Optimize.DEFAULT]

    tflite_model = converter.convert()
    output_path.write_bytes(tflite_model)

    size_kb = len(tflite_model) / 1024
    print(f"[{model_name}] Saved  : {output_path.name}  ({size_kb:.0f} KB)\n")


def _verify_tflite(tflite_path: pathlib.Path, expected_output_dim: int, model_name: str):
    """Run a dummy forward pass to confirm the model loads and produces correct output shape."""
    print(f"[{model_name}] Verifying ...")
    interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
    interpreter.allocate_tensors()

    inp  = interpreter.get_input_details()[0]
    out  = interpreter.get_output_details()[0]

    # Feed a dummy 224x224 RGB image
    dummy = np.zeros((1, 224, 224, 3), dtype=np.float32)
    interpreter.set_tensor(inp["index"], dummy)
    interpreter.invoke()
    embedding = interpreter.get_tensor(out["index"])

    assert embedding.shape == (1, expected_output_dim), (
        f"Unexpected output shape: {embedding.shape}"
    )
    print(f"[{model_name}] Output shape : {embedding.shape}  OK")
    print(f"[{model_name}] Input dtype  : {inp['dtype'].__name__}")
    print(f"[{model_name}] Output dtype : {out['dtype'].__name__}\n")


# ── 1. MobileNetV2 ────────────────────────────────────────────────────────────
# MobileNetV2 expects [-1, 1] input but has NO internal preprocessing.
# We wrap it in a Rescaling layer so the TFLite model accepts [0, 255] float32,
# matching EfficientNet's convention. Both models now have identical input format.

print("=" * 60)
print("  1 / 2 — MobileNetV2  (with baked-in preprocessing)")
print("=" * 60)

_mn_backbone = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    pooling="avg",
    weights="imagenet",
)
_mn_backbone.trainable = False

# Bake pixel/127.5 - 1 into the graph so the TFLite model accepts [0,255] float32
_mn_inputs  = tf.keras.Input(shape=(224, 224, 3), dtype=tf.float32, name="image")
_mn_scaled  = tf.keras.layers.Rescaling(scale=1/127.5, offset=-1)(_mn_inputs)
_mn_outputs = _mn_backbone(_mn_scaled)
mobilenet   = tf.keras.Model(inputs=_mn_inputs, outputs=_mn_outputs, name="mobilenetv2_with_preprocess")
print(f"Parameters: {mobilenet.count_params():,}")
print(f"Output dim: {mobilenet.output_shape[-1]}\n")

mn_path = MODELS_DIR / "mobilenet_v2_features_int8.tflite"
_convert_to_tflite_int8(mobilenet, mn_path, "MobileNetV2")
_verify_tflite(mn_path, expected_output_dim=1280, model_name="MobileNetV2")


# ── 2. EfficientNet-B0 ────────────────────────────────────────────────────────
# EfficientNetB0 already contains an internal Rescaling + normalization layer.
# It expects [0, 255] float32 — no wrapper needed.

print("=" * 60)
print("  2 / 2 — EfficientNet-B0  (preprocessing already built-in)")
print("=" * 60)

efficientnet = tf.keras.applications.EfficientNetB0(
    input_shape=(224, 224, 3),
    include_top=False,
    pooling="avg",
    weights="imagenet",
)
efficientnet.trainable = False
print(f"Parameters: {efficientnet.count_params():,}")
print(f"Output dim: {efficientnet.output_shape[-1]}\n")

en_path = MODELS_DIR / "efficientnet_b0_features_int8.tflite"
_convert_to_tflite_int8(efficientnet, en_path, "EfficientNet-B0")
_verify_tflite(en_path, expected_output_dim=1280, model_name="EfficientNet-B0")


# ── Summary ───────────────────────────────────────────────────────────────────

print("=" * 60)
print("  DONE")
print("=" * 60)
for f in sorted(MODELS_DIR.glob("*.tflite")):
    print(f"  {f.name:<50} {f.stat().st_size / 1024:.0f} KB")
print()
print("Next steps:")
print("  1. Copy both .tflite files to the Pi's models/ folder.")
print("  2. Set TFLITE_MODEL in feature_extractor.py to choose which model to use.")
print("  3. Run: pip install tflite-runtime  (on the Pi, NOT this machine)")
