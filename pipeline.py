"""
NeoSort - Pipeline Core

"""

import base64
import glob
import re
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from feature_extractor import MobileNetV2FeatureExtractor

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_PATH = BASE_DIR / "models" / "neosort_knn_model.joblib"
CONFIDENCE_THRESHOLD = 0.7

DATASET_DIR.mkdir(exist_ok=True)

_CATEGORY_RE = re.compile(r'^[A-Za-z0-9_\-]+$')


def _validate_category_name(name: str) -> None:
    """Reject category names that could escape the dataset/ directory."""
    if not name:
        raise ValueError("Category name cannot be empty.")
    if not _CATEGORY_RE.match(name):
        raise ValueError(
            f"Invalid category name '{name}'. "
            "Use only letters, numbers, underscores, or hyphens."
        )

# --- In-memory state -------------------------------------------------------

_extractor: Optional[MobileNetV2FeatureExtractor] = None
_model_bundle: Optional[dict] = None  # {"knn", "scaler", "categories", "last_report"}
_model_lock = threading.Lock()        # guards all reads/writes to _model_bundle
_last_train_report: Optional[dict] = None


def get_extractor() -> MobileNetV2FeatureExtractor:
    """Lazy-load the (relatively expensive) MobileNetV2 backbone once."""
    global _extractor
    if _extractor is None:
        _extractor = MobileNetV2FeatureExtractor()
    return _extractor


def _try_load_model_from_disk() -> None:
    global _model_bundle, _last_train_report
    with _model_lock:
        if _model_bundle is None and MODEL_PATH.exists():
            _model_bundle = joblib.load(MODEL_PATH)
            # Restore report from bundle if it was persisted (new format)
            if _last_train_report is None:
                _last_train_report = _model_bundle.get("last_report")


# --- Image decoding ----------------------------------------------------------

def decode_base64_image(data_url: str) -> np.ndarray:
    """
    Accepts either a raw base64 string or a data URL
    ('data:image/jpeg;base64,...') from the browser's canvas/getUserMedia
    capture, returns a BGR OpenCV image.
    """
    if "," in data_url and data_url.strip().startswith("data:"):
        data_url = data_url.split(",", 1)[1]
    img_bytes = base64.b64decode(data_url)
    arr = np.frombuffer(img_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image data.")
    return img


# --- Dataset / capture -------------------------------------------------------

def get_categories() -> dict:
    """Category name -> image count, read straight off disk."""
    counts = {}
    if not DATASET_DIR.exists():
        return counts
    for d in sorted(DATASET_DIR.iterdir()):
        if d.is_dir():
            counts[d.name] = len(list(d.glob("*.jpg")))
    return counts


def save_capture(category: str, image_b64: str) -> int:
    """Save one captured frame under dataset/<category>/, return new count."""
    category = category.strip()
    _validate_category_name(category)

    img = decode_base64_image(image_b64)
    out_dir = DATASET_DIR / category
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = len(list(out_dir.glob("*.jpg")))
    filename = out_dir / f"{existing:03d}_{int(time.time() * 1000)}.jpg"
    cv2.imwrite(str(filename), img)

    return existing + 1


def delete_category(category: str) -> None:
    import shutil
    _validate_category_name(category)
    out_dir = DATASET_DIR / category
    if out_dir.exists():
        shutil.rmtree(out_dir)


# --- Training -----------------------------------------------------------------

def _load_embeddings():
    categories = sorted(
        d.name for d in DATASET_DIR.iterdir()
        if d.is_dir() and any(d.glob("*.jpg"))
    )
    if len(categories) < 2:
        raise ValueError(
            f"Need at least 2 categories with images. Found: {categories}. "
            f"Capture some images for at least one more category first."
        )

    extractor = get_extractor()
    X, y = [], []
    counts = {}
    for category in categories:
        image_paths = glob.glob(str(DATASET_DIR / category / "*.jpg"))
        counts[category] = len(image_paths)
        for path in image_paths:
            img = cv2.imread(path)
            if img is None:
                continue
            X.append(extractor.extract(img))
            y.append(category)

    return np.array(X), np.array(y), categories, counts


def train() -> dict:
    """
    Re-runs the full training pipeline against whatever is currently in
    dataset/, saves the new model bundle to disk, and swaps it into memory.
    Returns a JSON-able report for the dashboard to render.
    """
    global _model_bundle, _last_train_report

    X, y, categories, counts = _load_embeddings()

    min_class_count = min(counts.values())
    if min_class_count < 2:
        raise ValueError(
            "Every category needs at least 2 images to do a train/test split. "
            f"Counts: {counts}"
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    k = min(5, len(X_train))   # never exceed training-set size
    if k % 2 == 0:
        k = max(1, k - 1)      # go DOWN to stay odd and within bounds
    knn = KNeighborsClassifier(n_neighbors=k, weights="distance")
    knn.fit(X_train_scaled, y_train)

    y_pred = knn.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0, output_dict=True)

    _last_train_report = {
        "accuracy": acc,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "k": k,
        "categories": categories,
        "counts_per_category": counts,
        "classification_report": report,
        "trained_at": time.time(),
    }

    bundle = {
        "knn": knn,
        "scaler": scaler,
        "categories": categories,
        "last_report": _last_train_report,   # persisted so it survives restart
    }
    joblib.dump(bundle, MODEL_PATH)
    with _model_lock:
        _model_bundle = bundle

    return _last_train_report


def get_last_train_report() -> Optional[dict]:
    return _last_train_report


# --- Classification -----------------------------------------------------------

def classify(image_b64: str) -> dict:
    _try_load_model_from_disk()
    with _model_lock:
        bundle = _model_bundle          # snapshot under lock; safe to use freely after
    if bundle is None:
        raise ValueError("No trained model yet. Train the pipeline first.")

    img = decode_base64_image(image_b64)
    extractor = get_extractor()
    embedding = extractor.extract(img).reshape(1, -1)
    embedding_scaled = bundle["scaler"].transform(embedding)

    knn = bundle["knn"]
    proba = knn.predict_proba(embedding_scaled)[0]
    confidence = float(max(proba))
    pred = knn.predict(embedding_scaled)[0]

    is_unknown = confidence < CONFIDENCE_THRESHOLD
    return {
        "label": "Unknown" if is_unknown else str(pred),
        "raw_prediction": str(pred),
        "confidence": confidence,
        "is_unknown": is_unknown,
        "threshold": CONFIDENCE_THRESHOLD,
    }


# --- Status ---------------------------------------------------------------------

def get_status() -> dict:
    _try_load_model_from_disk()
    return {
        "model_loaded": _model_bundle is not None,
        "categories_trained": _model_bundle["categories"] if _model_bundle else [],
        "dataset_categories": get_categories(),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "last_train_report": _last_train_report,
    }
