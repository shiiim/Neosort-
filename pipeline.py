"""
NeoSort - Pipeline Core

Training pipeline:
  • Extracts frozen-CNN embeddings from every captured image.
  • Trains a KNN classifier on augmented embeddings for production use.
  • Reports leak-free accuracy via StratifiedKFold cross-validation on the
    RAW (unaugmented) embeddings.

Classification path (called by mqtt_bridge when the arm asks for a label):
  • Grabs a frame → extracts embedding → scales → L2 normalize →
    KNN predict → confidence = similarity * neighbor consensus →
    bin_id via bin_map (0 = Unknown/reject).
"""

import base64
import glob
import json
import logging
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
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler, normalize

from feature_extractor import FeatureExtractor

log = logging.getLogger("neosort.pipeline")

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

_CATEGORY_RE = re.compile(r'^[A-Za-z0-9 _\-]+$')


def _validate_category_name(name: str) -> None:
    """Reject category names that could escape the dataset/ directory."""
    if not name or not name.strip():
        raise ValueError("Item name cannot be empty.")
    if not _CATEGORY_RE.match(name):
        raise ValueError(
            f"Invalid item name '{name}'. "
            "Use only letters, numbers, spaces, underscores, or hyphens."
        )


# --- In-memory state -------------------------------------------------------

_extractor: Optional[FeatureExtractor] = None
_model_bundle: Optional[dict] = None  # {"knn", "scaler", "categories", "last_report"}
_model_lock = threading.Lock()        # guards all reads/writes to _model_bundle
_last_train_report: Optional[dict] = None

# Training background-task state
_train_lock = threading.Lock()        # prevents two simultaneous Train calls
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
        except Exception as e:
            log.warning(f"[Pipeline] Could not load bin_map.json: {e}")


_load_bin_map_from_disk()


def get_extractor() -> FeatureExtractor:
    """Lazy-load the feature extractor backbone once."""
    global _extractor
    if _extractor is None:
        log.info("[Pipeline] Loading feature extractor ...")
        _extractor = FeatureExtractor()
        log.info("[Pipeline] Feature extractor ready.")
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
    """
    Load the persisted model bundle into memory if we don't have one yet.
    Safe against a corrupted model file — logs and moves on.
    """
    global _model_bundle, _last_train_report
    with _model_lock:
        if _model_bundle is not None:
            return
        if not MODEL_PATH.exists():
            return
        try:
            bundle = joblib.load(MODEL_PATH)
        except Exception as e:
            log.error(f"[Pipeline] Failed to load model from {MODEL_PATH}: {e}")
            return
        _model_bundle = bundle
        if _last_train_report is None:
            _last_train_report = bundle.get("last_report")
        log.info(f"[Pipeline] Loaded model from disk "
                 f"(categories={bundle.get('categories')}).")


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

    # 3 — brighter (+40)
    variants.append(np.clip(img.astype(np.int16) + 40, 0, 255).astype(np.uint8))

    # 4 — darker (-40)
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
        counts[category] = len(image_paths)
        for path in image_paths:
            img = cv2.imread(path)
            if img is None:
                continue
            X.append(extractor.extract(img))
            y.append(category)
            if augment and N_AUGMENT > 0:
                for aug_img in _augment_image(img):
                    X.append(extractor.extract(aug_img))
                    y.append(category)

    return np.array(X), np.array(y), categories, counts


def train() -> dict:
    """
    Training pipeline:
      1. Load RAW embeddings (no augmentation) → cross-validate for honest accuracy.
      2. Load AUGMENTED embeddings → fit final production KNN on all data.
      3. Save bundle to disk and swap into memory.
    """
    global _model_bundle, _last_train_report

    log.info("[Pipeline] Training started.")
    t0 = time.time()

    # ── Step 1: raw embeddings for leak-free cross-validation ─────────────────
    X_raw, y_raw, categories, counts = _load_embeddings(augment=False)

    min_class_count = min(counts.values())
    if min_class_count < 2:
        raise ValueError(
            "Every category needs at least 2 images. "
            f"Counts: {counts}"
        )

    # ── Adaptive k ────────────────────────────────────────────────────────────
    k_cap = 3 if min_class_count < 30 else 5
    k = min(k_cap, len(X_raw))
    # Must not exceed (min_class_count - 1) so each CV training fold has
    # enough samples per class to satisfy KNN's neighbor count.
    k = min(k, max(1, min_class_count - 1))
    if k % 2 == 0:
        k = max(1, k - 1)

    # ── Cross-validation on raw embeddings ────────────────────────────────────
    n_splits = min(5, min_class_count)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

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

    # ── Sample-count warnings ─────────────────────────────────────────────────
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
        "accuracy":              cv_acc,
        "cv_n_splits":           n_splits,
        "n_train":               len(X_aug_scaled),
        "n_test":                0,
        "total_embeddings":      len(X_aug),
        "augmentation_per_image": N_AUGMENT,
        "k":                     k,
        "k_cap":                 k_cap,
        "min_class_count":       min_class_count,
        "categories":            categories,
        "counts_per_category":   counts,
        "warnings":              warnings,
        "classification_report": cv_report,
        "trained_at":            time.time(),
    }

    bundle = {
        "knn":         knn,
        "scaler":      scaler,
        "categories":  categories,
        "last_report": _last_train_report,
    }

    # Persist + swap under the lock so classify() never sees a half-written bundle.
    with _model_lock:
        joblib.dump(bundle, MODEL_PATH)
        _model_bundle = bundle

    log.info(f"[Pipeline] Training done in {time.time() - t0:.1f}s — "
             f"CV accuracy {cv_acc:.3f}, k={k}, "
             f"{len(X_aug)} augmented embeddings.")
    return _last_train_report


def get_last_train_report() -> Optional[dict]:
    return _last_train_report


def get_train_status() -> dict:
    """Return current background training state for the frontend to poll."""
    return dict(_train_state)


def start_training_background() -> dict:
    """
    Non-blocking training.
    Launches train() in a daemon thread and returns immediately.
    Returns {"status": "running"} or {"status": "already_running"}.
    """
    global _train_state

    if not _train_lock.acquire(blocking=False):
        return {"status": "already_running"}

    _train_state = {"status": "running", "error": None}

    def _worker():
        global _train_state
        try:
            train()
            _train_state = {"status": "done", "error": None}
        except Exception as exc:
            log.exception("[Pipeline] Training failed.")
            _train_state = {"status": "error", "error": str(exc)}
        finally:
            _train_lock.release()

    t = threading.Thread(target=_worker, daemon=True, name="pipeline-train")
    t.start()
    return {"status": "running"}


# --- Classification -----------------------------------------------------------

def classify(image_b64: str) -> dict:
    """
    Classify a single image. Called by mqtt_bridge when the arm asks.

    Returns:
        {
          "label":          "Keys" | "Unknown",
          "raw_prediction": what KNN said before threshold,
          "confidence":     float in [0, 1],
          "is_unknown":     bool,
          "threshold":      CONFIDENCE_THRESHOLD,
          "bin_id":         int (0 = reject)
        }
    """
    _try_load_model_from_disk()
    with _model_lock:
        bundle = _model_bundle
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

    log.info(f"[Pipeline] classify → {final_label} "
             f"(raw={pred}, bin={bin_id}, conf={confidence:.3f})")

    return {
        "label": final_label,
        "raw_prediction": str(pred),
        "confidence": confidence,
        "is_unknown": is_unknown,
        "threshold": CONFIDENCE_THRESHOLD,
        "bin_id": bin_id,
    }


# --- Status -------------------------------------------------------------------

def get_status() -> dict:
    _try_load_model_from_disk()
    with _model_lock:
        bundle = _model_bundle
    return {
        "model_loaded": bundle is not None,
        "categories_trained": bundle["categories"] if bundle else [],
        "dataset_categories": get_categories(),
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "last_train_report": _last_train_report,
    }