"""
NeoSort - Feature Extractor (TFLite)

Frozen, ImageNet-pretrained backbone used purely as a fixed feature extractor.
Runs via TFLite INT8 on the Raspberry Pi 5 (tflite-runtime).
Falls back to TensorFlow's built-in TFLite interpreter on dev machines.

Step 2.2: Replaces the PyTorch backbone with TFLite for 3-5x faster inference
          and 4x less RAM on embedded hardware.
Step 2.3: EfficientNet-B0 is a drop-in alternative — change TFLITE_MODEL below.
Step 2.4: 3x3 median blur applied before feature extraction to reduce sensor noise.

To switch between models, change TFLITE_MODEL to one of:
    "mobilenet_v2_features_int8.tflite"      (default, well-documented)
    "efficientnet_b0_features_int8.tflite"   (potentially higher accuracy)

Run scripts/convert_model.py once on Windows to generate both .tflite files.
"""

from pathlib import Path

import cv2
import numpy as np

# ── Model selection ───────────────────────────────────────────────────────────
# Change this line to switch between MobileNetV2 and EfficientNet-B0.
# Both produce a 1280-dim embedding and use identical preprocessing.
TFLITE_MODEL = "efficientnet_b0_features_int8.tflite"  # or "mobilenet_v2_features_int8.tflite"

MODELS_DIR  = Path(__file__).resolve().parent / "models"
MODEL_PATH  = MODELS_DIR / TFLITE_MODEL


# ── TFLite interpreter loader (tflite-runtime on Pi, TF on dev machine) ───────

def _load_interpreter(model_path: Path):
    """
    Load a TFLite interpreter.
    - On Raspberry Pi: uses tflite-runtime (lightweight, ~2 MB install).
    - On Windows dev: uses tensorflow.lite (bundled with full TF install).
    The public API is identical between the two.
    """
    try:
        # Load the optional Raspberry Pi dependency dynamically so static
        # analyzers do not flag it when it is unavailable on development PCs.
        from importlib import import_module
        tflite = import_module("tflite_runtime.interpreter")
        interpreter = tflite.Interpreter(model_path=str(model_path))
    except ImportError:
        # Fall back to TensorFlow's built-in TFLite (dev machine)
        import tensorflow as tf
        interpreter = tf.lite.Interpreter(model_path=str(model_path))

    interpreter.allocate_tensors()
    return interpreter


# ── Feature extractor class ───────────────────────────────────────────────────

class MobileNetV2FeatureExtractor:
    """
    TFLite-based CNN feature extractor.
    Public interface is identical to the old PyTorch version:
        extract(bgr_image: np.ndarray) -> np.ndarray   shape (1280,)

    Named MobileNetV2FeatureExtractor for backward compatibility with pipeline.py.
    Internally uses whichever .tflite model TFLITE_MODEL points to.
    """

    def __init__(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"TFLite model not found: {MODEL_PATH}\n"
                f"Run  python scripts/convert_model.py  on your dev machine first,\n"
                f"then copy the .tflite file to the models/ folder."
            )

        self._interpreter = _load_interpreter(MODEL_PATH)
        self._input_details  = self._interpreter.get_input_details()
        self._output_details = self._interpreter.get_output_details()

        # Confirm output dimension at init time to catch wrong model files early
        dummy = np.zeros((1, 224, 224, 3), dtype=np.float32)
        self._interpreter.set_tensor(self._input_details[0]["index"], dummy)
        self._interpreter.invoke()
        out = self._interpreter.get_tensor(self._output_details[0]["index"])
        self._embedding_dim = out.shape[-1]

        print(f"[FeatureExtractor] Loaded : {TFLITE_MODEL}")
        print(f"[FeatureExtractor] Output : ({self._embedding_dim},) embeddings")

    def extract(self, bgr_image: np.ndarray) -> np.ndarray:
        """
        Takes an OpenCV BGR image (as read by cv2.imread / cv2.imdecode),
        returns a 1280-dim embedding vector (numpy float32 array).

        Preprocessing pipeline (must match convert_model.py input expectations):
          1. BGR → RGB
          2. 3×3 median blur  (Step 2.4 — reduces sensor noise)
          3. Resize to 224×224
          4. Normalize to [-1, 1]  (MobileNetV2 / EfficientNet convention)
          5. Add batch dimension
        """
        # Step 1: colour conversion
        rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

        # Step 2.4: median blur — smooths camera sensor noise without blurring edges
        rgb = cv2.medianBlur(rgb, 3)

        # Step 3: resize to model input size
        rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)

        # Step 4: cast to float32 in [0, 255] and add batch dimension
        # (normalization is already baked into the TFLite model)
        img = np.expand_dims(rgb.astype(np.float32), axis=0)

        self._interpreter.set_tensor(self._input_details[0]["index"], img)
        self._interpreter.invoke()
        embedding = self._interpreter.get_tensor(self._output_details[0]["index"])

        return embedding.flatten().astype(np.float32)   # (1280,)
