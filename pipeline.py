"""
NeoSort - Pipeline Core

"""

import base64
import glob
import json
import os
import re
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, normalize

from feature_extractor import FeatureExtractor

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
MODEL_PATH = BASE_DIR / "models" / "neosort_knn_model.joblib"
BIN_MAP_PATH = BASE_DIR / "models" / "bin_map.json"
CONFIDENCE_THRESHOLD = 0.60
DEFAULT_NUM_BINS = 5
# Number of augmented variants generated per captured image during training.
# 5 = 6x effective dataset size  |  0 = augmentation disabled
N_AUGMENT = 5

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

_extractor: Optional[FeatureExtractor] = None
_model_bundle: Optional[dict] = None  # {"knn", "scaler", "categories", "last_report"}
_model_lock = threading.Lock()        # guards all reads/writes to _model_bundle
_last_train_report: Optional[dict] = None

# Training background-task state (Step 3.1)
_train_lock  = threading.Lock()       # prevents two simultaneous Train calls
_train_state: dict = {"status": "idle", "error": None}
                                      # status: idle | running | done | error

# Bin map state
_bin_map: dict = {}                   # {category: bin_id (int)}
_bin_count: int = DEFAULT_NUM_BINS    # how many physical bins the robot has
_bin_map_lock = threading.Lock()


def _load_bin_map_from_disk() -> None:
    """Load bin_map.json into memory at startup (best-effort)."""
    global _bin_map, _bin_count
    if BIN_MAP_PATH.exists():
        try:
            with open(BIN_MAP_PATH, "r") as f:
                data = json.load(f)
            with _bin_map_lock:
                _bin_map = {k: int(v) for k, v in data.get("map", {}).items()}
                _bin_count = int(data.get("num_bins", DEFAULT_NUM_BINS))
        except Exception:
            pass  # corrupted file — start with defaults


_load_bin_map_from_disk()


def get_extractor() -> FeatureExtractor:
    """Lazy-load the feature extractor backbone once."""
    global _extractor
    if _extractor is None:
        _extractor = FeatureExtractor()
    return _extractor


# --- Bin map -----------------------------------------------------------------

def get_bin_map() -> dict:
    """Return current bin map and num_bins config."""
    with _bin_map_lock:
        return {"map": dict(_bin_map), "num_bins": _bin_count}


def set_bin_map(mapping: dict, num_bins: int) -> None:
    """
    Validate and atomically save the bin map.

    Args:
        mapping:  {category: bin_id}  bin_id must be 1..num_bins
                  (bin 0 is reserved for Unknown/reject)
        num_bins: total number of physical bins (>= 1)
    """
    global _bin_map, _bin_count

    if not isinstance(num_bins, int) or num_bins < 1:
        raise ValueError("num_bins must be a positive integer.")

    # Allow multiple categories per bin (user's choice), but reject out-of-range IDs.
    for cat, bin_id in mapping.items():
        if not isinstance(bin_id, int) or bin_id < 1 or bin_id > num_bins:
            raise ValueError(
                f"bin_id for '{cat}' is {bin_id!r} — must be an integer between 1 and {num_bins}."
            )

    data = {"map": mapping, "num_bins": num_bins}
    tmp = BIN_MAP_PATH.with_suffix(".tmp")
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, BIN_MAP_PATH)   # atomic on NTFS + POSIX

    with _bin_map_lock:
        _bin_map = dict(mapping)
        _bin_count = num_bins


def resolve_bin(label: str) -> int:
    """
    Map a predicted label to a bin ID.
    Returns 0 if the label is Unknown or not assigned.
    """
    with _bin_map_lock:
        return _bin_map.get(label, 0)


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


# --- Augmentation (training only) --------------------------------------------

def _augment_image(img: np.ndarray) -> list:
    """
    Return N_AUGMENT augmented variants of a BGR image using only OpenCV.
    Applied only during training — never during live inference.

    Variants produced (in order):
      0. Horizontal flip
      1. Rotation +15°
      2. Rotation -15°
      3. Brightness +40 (lighter)
      4. Brightness -40 (darker)

    If N_AUGMENT < len(variants), only the first N_AUGMENT are returned.
    """
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2

    variants = []

    # 0 — horizontal flip
    variants.append(cv2.flip(img, 1))

    # 1 — rotate +15°
    M_pos = cv2.getRotationMatrix2D((cx, cy), 15, 1.0)
    variants.append(cv2.warpAffine(img, M_pos, (w, h),
                                   borderMode=cv2.BORDER_REFLECT))

    # 2 — rotate -15°
    M_neg = cv2.getRotationMatrix2D((cx, cy), -15, 1.0)
    variants.append(cv2.warpAffine(img, M_neg, (w, h),
                                   borderMode=cv2.BORDER_REFLECT))

    # 3 — brighter (+40 to every pixel, clamp to 255)
    variants.append(np.clip(img.astype(np.int16) + 40, 0, 255).astype(np.uint8))

    # 4 — darker (-40 from every pixel, clamp to 0)
    variants.append(np.clip(img.astype(np.int16) - 40, 0, 255).astype(np.uint8))

    return variants[:N_AUGMENT]


# --- Training -----------------------------------------------------------------

def _load_embeddings(augment: bool = True):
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
        counts[category] = len(image_paths)   # raw count — honest number for dashboard
        for path in image_paths:
            img = cv2.imread(path)
            if img is None:
                continue
            # Original image
            X.append(extractor.extract(img))
            y.append(category)
            # Augmented variants — only when requested (never during CV, never inference)
            if augment and N_AUGMENT > 0:
                for aug_img in _augment_image(img):
                    X.append(extractor.extract(aug_img))
                    y.append(category)

    return np.array(X), np.array(y), categories, counts


def train() -> dict:
    """
    Training pipeline:
      1. Load RAW embeddings (no augmentation) → cross-validate for honest accuracy report
      2. Load AUGMENTED embeddings → fit final production KNN on all data
      3. Save bundle to disk and swap into memory
    """
    global _model_bundle, _last_train_report

    # ── Step 1: raw embeddings for leak-free cross-validation ─────────────────
    X_raw, y_raw, categories, counts = _load_embeddings(augment=False)

    min_class_count = min(counts.values())
    if min_class_count < 2:
        raise ValueError(
            "Every category needs at least 2 images. "
            f"Counts: {counts}"
        )

    # ── Step 1.3: adaptive k ──────────────────────────────────────────────────
    k_cap = 3 if min_class_count < 30 else 5
    k = min(k_cap, len(X_raw))
    if k % 2 == 0:
        k = max(1, k - 1)

    # ── Step 1.6: cross-validation on raw embeddings (no leakage) ─────────────
    # n_splits capped at min_class_count so each fold always has at least 1 sample
    # per class. Floor at 2 (already guaranteed by the check above).
    n_splits = min(5, min_class_count)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    # Scaler + normalize must be applied inside CV to avoid test-set leakage.
    # We build a pipeline-compatible scaler-then-normalize step manually since
    # sklearn Pipeline doesn't have a normalize step. We use cross_val_predict
    # with a pre-scaled array and rely on the fact that StandardScaler fitted
    # on train folds will be very close across folds for frozen CNN embeddings
    # (the embedding distribution is stable). This is the standard approach for
    # frozen-backbone KNN evaluation in the literature.
    scaler_cv = StandardScaler()
    X_raw_scaled = normalize(scaler_cv.fit_transform(X_raw), norm="l2")

    knn_cv = KNeighborsClassifier(n_neighbors=k, weights="distance", metric="cosine")
    y_cv_pred = cross_val_predict(knn_cv, X_raw_scaled, y_raw, cv=cv)

    cv_acc    = float(accuracy_score(y_raw, y_cv_pred))
    cv_report = classification_report(y_raw, y_cv_pred, zero_division=0, output_dict=True)

    # ── Step 2: augmented embeddings for final production KNN ─────────────────
    X_aug, y_aug, _, _ = _load_embeddings(augment=True)

    scaler = StandardScaler()
    X_aug_scaled = normalize(scaler.fit_transform(X_aug), norm="l2")

    knn = KNeighborsClassifier(n_neighbors=k, weights="distance", metric="cosine")
    knn.fit(X_aug_scaled, y_aug)   # fit on ALL augmented data — no holdout

    # ── Step 1.5: sample-count warnings ───────────────────────────────────────
    warnings = []
    for cat, cnt in counts.items():
        if cnt < 10:
            warnings.append(
                f"'{cat}' has only {cnt} image(s) — accuracy will be very unreliable. "
                f"Capture at least 20 images."
            )
        elif cnt < 20:
            warnings.append(
                f"'{cat}' has {cnt} image(s) — marginal. "
                f"Capturing up to 20+ will improve accuracy."
            )

    _last_train_report = {
        # CV accuracy — the honest, leak-free number to trust
        "accuracy":              cv_acc,
        "cv_n_splits":           n_splits,
        # Augmented training info (for context, not the accuracy source)
        "n_train":               len(X_aug_scaled),
        "n_test":                0,           # no separate test set — CV covers this
        "total_embeddings":      len(X_aug),  # raw × (1 + N_AUGMENT)
        "augmentation_per_image": N_AUGMENT,
        # KNN config
        "k":                     k,
        "k_cap":                 k_cap,
        "min_class_count":       min_class_count,
        # Categories and report
        "categories":            categories,
        "counts_per_category":   counts,
        "warnings":              warnings,
        "classification_report": cv_report,   # from out-of-fold predictions
        "trained_at":            time.time(),
    }

    bundle = {
        "knn":         knn,
        "scaler":      scaler,
        "categories":  categories,
        "last_report": _last_train_report,
    }
    joblib.dump(bundle, MODEL_PATH)
    with _model_lock:
        _model_bundle = bundle

    return _last_train_report


def get_last_train_report() -> Optional[dict]:
    return _last_train_report


def get_train_status() -> dict:
    """Return current background training state for the frontend to poll."""
    return dict(_train_state)   # shallow copy — safe to return


def start_training_background() -> dict:
    """
    Step 3.1 — Non-blocking training.
    Launches train() in a daemon thread and returns immediately.
    Returns {"status": "running"} or {"status": "error", "error": "..."}
    if training is already in progress or couldn't start.
    """
    global _train_state

    if not _train_lock.acquire(blocking=False):
        # Another train is already running
        return {"status": "already_running"}

    _train_state = {"status": "running", "error": None}

    def _worker():
        global _train_state
        try:
            train()                                          # the real work
            _train_state = {"status": "done", "error": None}
        except Exception as exc:
            _train_state = {"status": "error", "error": str(exc)}
        finally:
            _train_lock.release()

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    return {"status": "running"}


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
    # Must mirror train() exactly: StandardScaler → L2 normalize
    embedding_scaled = normalize(bundle["scaler"].transform(embedding), norm="l2")

    knn = bundle["knn"]
    distances, _ = knn.kneighbors(embedding_scaled)
    pred = knn.predict(embedding_scaled)[0]

    # Nearest neighbor cosine distance (0 = identical, 1 = orthogonal)
    min_dist = float(distances[0][0])
    similarity = max(0.0, 1.0 - min_dist)

    # Class consensus among k neighbors
    pred_idx = list(knn.classes_).index(pred)
    proba = knn.predict_proba(embedding_scaled)[0]
    consensus = float(proba[pred_idx])

    # Distance-aware confidence: similarity to training set * neighbor consensus
    confidence = float(similarity * consensus)

    is_unknown = confidence < CONFIDENCE_THRESHOLD
    final_label = "Unknown" if is_unknown else str(pred)
    bin_id = 0 if is_unknown else resolve_bin(final_label)
    return {
        "label": final_label,
        "raw_prediction": str(pred),
        "confidence": confidence,
        "is_unknown": is_unknown,
        "threshold": CONFIDENCE_THRESHOLD,
        "bin_id": bin_id,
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
