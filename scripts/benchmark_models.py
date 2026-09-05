"""
NeoSort — Model Comparison Benchmark
======================================
Compares MobileNetV2 vs EfficientNet-B0 side-by-side on:
  1. Inference speed (works without any dataset)
  2. KNN cross-validation accuracy (requires captured images in dataset/)

Usage:
    python scripts/benchmark_models.py

No server needed. Just run from the project root.
"""

import glob
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# suppress TF startup noise
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODELS_DIR  = ROOT / "models"
DATASET_DIR = ROOT / "dataset"

MN_PATH = MODELS_DIR / "mobilenet_v2_features_int8.tflite"
EN_PATH = MODELS_DIR / "efficientnet_b0_features_int8.tflite"

MODELS = [
    ("MobileNetV2",    MN_PATH),
    ("EfficientNet-B0", EN_PATH),
]

# ── helpers ───────────────────────────────────────────────────────────────────

def load_interpreter(path):
    try:
        # Import dynamically so environments without the optional runtime do
        # not report an unresolved import before the TensorFlow fallback runs.
        import importlib
        tflite = importlib.import_module("tflite_runtime.interpreter")
        interp = tflite.Interpreter(model_path=str(path))
    except ImportError:
        import tensorflow as tf
        interp = tf.lite.Interpreter(model_path=str(path))
    interp.allocate_tensors()
    return interp


def preprocess(bgr_image):
    """Same pipeline as feature_extractor.py — must be identical."""
    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    rgb = cv2.medianBlur(rgb, 3)
    rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
    # Both TFLite models have preprocessing baked-in → pass raw [0,255] float32
    return np.expand_dims(rgb.astype(np.float32), axis=0)


def extract_embedding(interp, inp_data):
    inp_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    interp.set_tensor(inp_det["index"], inp_data)
    interp.invoke()
    return interp.get_tensor(out_det["index"]).flatten().astype(np.float32)


def measure_speed(interp, n_runs=30):
    """Warm up then measure steady-state inference time."""
    dummy = np.zeros((1, 224, 224, 3), dtype=np.float32)
    inp_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]

    # warm up
    for _ in range(3):
        interp.set_tensor(inp_det["index"], dummy)
        interp.invoke()

    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        interp.set_tensor(inp_det["index"], dummy)
        interp.invoke()
        interp.get_tensor(out_det["index"])
        times.append((time.perf_counter() - t0) * 1000)

    return np.mean(times), np.std(times), np.min(times)


def load_dataset_images():
    """Return {category: [bgr_image, ...]} from dataset/ folder."""
    images = {}
    if not DATASET_DIR.exists():
        return images
    for cat_dir in sorted(DATASET_DIR.iterdir()):
        if not cat_dir.is_dir():
            continue
        paths = glob.glob(str(cat_dir / "*.jpg"))
        if not paths:
            continue
        imgs = []
        for p in paths:
            img = cv2.imread(p)
            if img is not None:
                imgs.append(img)
        if imgs:
            images[cat_dir.name] = imgs
    return images


def compute_embeddings(interp, dataset):
    """Extract embeddings for all images in dataset."""
    X, y = [], []
    for cat, imgs in dataset.items():
        for img in imgs:
            emb = extract_embedding(interp, preprocess(img))
            X.append(emb)
            y.append(cat)
    return np.array(X), np.array(y)


def run_cv_accuracy(X, y, k, n_splits):
    from sklearn.preprocessing import StandardScaler, normalize
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import accuracy_score

    scaler = StandardScaler()
    X_scaled = normalize(scaler.fit_transform(X), norm="l2")

    knn = KNeighborsClassifier(n_neighbors=k, weights="distance", metric="cosine")
    cv  = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_pred = cross_val_predict(knn, X_scaled, y, cv=cv)
    return float(accuracy_score(y, y_pred))


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    SEP = "=" * 62

    print(SEP)
    print("  NeoSort — Model Comparison Benchmark")
    print(SEP)

    # ── 1. Speed test ─────────────────────────────────────────────────────────
    print("\n[1/2] INFERENCE SPEED (30 warm runs each)\n")
    print(f"  {'Model':<20} {'Mean':>8} {'Std':>8} {'Min':>8}")
    print(f"  {'-'*20} {'-'*8} {'-'*8} {'-'*8}")

    interpreters = {}
    for name, path in MODELS:
        if not path.exists():
            print(f"  {name:<20}  model file not found: {path}")
            continue
        interp = load_interpreter(path)
        interpreters[name] = interp
        mean_ms, std_ms, min_ms = measure_speed(interp)
        print(f"  {name:<20} {mean_ms:>7.1f}ms {std_ms:>7.1f}ms {min_ms:>7.1f}ms")

    # ── 2. Accuracy test ──────────────────────────────────────────────────────
    print(f"\n[2/2] KNN ACCURACY (cross-validation on your dataset)\n")

    dataset = load_dataset_images()

    if not dataset or len(dataset) < 2:
        print("  No dataset found (or only 1 category).")
        print("  To test accuracy:")
        print("  1. Open the dashboard  (uvicorn main:app --host 0.0.0.0 --port 8000)")
        print("  2. Capture 10+ images per category")
        print("  3. Re-run this script")
        print()
    else:
        # summary of what's available
        total = sum(len(v) for v in dataset.values())
        min_count = min(len(v) for v in dataset.values())
        print(f"  Dataset: {len(dataset)} categories, {total} images total")
        for cat, imgs in dataset.items():
            print(f"    {cat}: {len(imgs)} images")
        print()

        n_splits = min(5, min_count)
        k_cap    = 3 if min_count < 30 else 5
        k        = min(k_cap, total)
        if k % 2 == 0:
            k = max(1, k - 1)
        print(f"  k={k}, {n_splits}-fold CV (same settings as pipeline.py)\n")

        print(f"  {'Model':<20} {'CV Accuracy':>12} {'Embed time':>12}")
        print(f"  {'-'*20} {'-'*12} {'-'*12}")

        results = {}
        for name, path in MODELS:
            if name not in interpreters:
                continue
            interp = interpreters[name]

            t0 = time.perf_counter()
            X, y = compute_embeddings(interp, dataset)
            embed_sec = time.perf_counter() - t0

            acc = run_cv_accuracy(X, y, k, n_splits)
            results[name] = acc

            print(f"  {name:<20} {acc*100:>11.1f}% {embed_sec:>10.1f}s")

        if len(results) == 2:
            names = list(results.keys())
            diff  = results[names[1]] - results[names[0]]
            print()
            if abs(diff) < 0.02:
                print(f"  VERDICT: Both models within 2% — use MobileNetV2 (smaller, faster)")
            elif diff > 0:
                print(f"  VERDICT: EfficientNet-B0 is {diff*100:.1f}% better — switch to it")
            else:
                print(f"  VERDICT: MobileNetV2 is {-diff*100:.1f}% better — keep it")

    print()
    print(SEP)
    print("  To switch models: edit TFLITE_MODEL in feature_extractor.py")
    print("  Then click Train in the dashboard to re-embed with the new model.")
    print(SEP)


if __name__ == "__main__":
    main()
