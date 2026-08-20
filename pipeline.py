"""
NeoSort - Pipeline Core

Consolidated replacement for capture_images.py, train_and_test.py, and live_demo.py.
Same underlying logic (frozen MobileNetV2 embeddings -> StandardScaler -> KNN),
but exposed as plain functions that main.py calls from API routes.

Now includes automatic object cropping (Otsu threshold + largest contour)
to reduce background interference during both training and classification.
"""

import base64
import glob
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
MODEL_PATH = BASE_DIR / "neosort_knn_model.joblib"
CONFIDENCE_THRESHOLD = 0.7

DATASET_DIR.mkdir(exist_ok=True)

# --- In-memory state -------------------------------------------------------

_extractor: Optional[MobileNetV2FeatureExtractor] = None
_model_bundle: Optional[dict] = None  # {"knn", "scaler", "categories"}
_last_train_report: Optional[dict] = None


# --- Automatic object cropping --------------------------------------------

def crop_to_object(frame, pad=20):
    """
    Automatically crop the largest object from the frame using Otsu thresholding
    and contour detection. Works best with a plain, uniform background and a
    single object in the frame. If no object is found, the original frame is
    returned unchanged.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # OpenCV 4 returns two values, OpenCV 3 returns three
    contours = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(contours) == 3:
        _, contours, _ = contours
    else:
        contours = contours[1] if len(contours) == 2 else contours[0]

    if not contours:
        return frame  # fallback: no object found

    # Take the largest contour as the object
    c = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(c)

    # Add padding, but keep inside image bounds
    x0 = max(0, x - pad)
    y0 = max(0, y - pad)
    x1 = min(frame.shape[1], x + w + pad)
    y1 = min(frame.shape[0], y + h + pad)

    return frame[y0:y1, x0:x1]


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


def get_extractor() -> MobileNetV2FeatureExtractor:
    """Lazy-load the (relatively expensive) MobileNetV2 backbone once."""
    global _extractor
    if _extractor is None:
        _extractor = MobileNetV2FeatureExtractor()
    return _extractor


def _try_load_model_from_disk() -> None:
    global _model_bundle
    if _model_bundle is None and MODEL_PATH.exists():
        _model_bundle = joblib.load(MODEL_PATH)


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
    if not category:
        raise ValueError("Category name cannot be empty.")

    img = decode_base64_image(image_b64)
    out_dir = DATASET_DIR / category
    out_dir.mkdir(parents=True, exist_ok=True)

    existing = len(list(out_dir.glob("*.jpg")))
    filename = out_dir / f"{existing:03d}_{int(time.time() * 1000)}.jpg"
    cv2.imwrite(str(filename), img)

    return existing + 1


def delete_category(category: str) -> None:
    import shutil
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

            # Apply automatic cropping before feature extraction
            img = crop_to_object(img)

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

    k = min(5, len(X_train))
    if k % 2 == 0:
        k += 1
    knn = KNeighborsClassifier(n_neighbors=k, weights="distance")
    knn.fit(X_train_scaled, y_train)

    y_pred = knn.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0, output_dict=True)

    bundle = {"knn": knn, "scaler": scaler, "categories": categories}
    joblib.dump(bundle, MODEL_PATH)
    _model_bundle = bundle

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
    return _last_train_report


def get_last_train_report() -> Optional[dict]:
    return _last_train_report


# --- Classification -----------------------------------------------------------

def classify(image_b64: str) -> dict:
    _try_load_model_from_disk()
    if _model_bundle is None:
        raise ValueError("No trained model yet. Train the pipeline first.")

    img = decode_base64_image(image_b64)

    # Apply automatic cropping before feature extraction
    img = crop_to_object(img)

    extractor = get_extractor()
    embedding = extractor.extract(img).reshape(1, -1)
    embedding_scaled = _model_bundle["scaler"].transform(embedding)

    knn = _model_bundle["knn"]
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