# NeoSort — Code-Level System Architecture & Flow Diagram

This document provides a detailed, file-by-file breakdown of the NeoSort system from a pure **Code Implementation Point of View (POV)**. It covers data structures, tensor shapes, function calls, threading, and decision logic across `main.py`, `pipeline.py`, `feature_extractor.py`, and `camera.py`.

---

## 1. High-Level File & Component Map

```
                  ┌──────────────────────────────────────────────┐
                  │             Web Browser Dashboard            │
                  │   templates/index.html + static/js/api.js    │
                  └───────┬──────────────────────────────▲───────┘
                          │ HTTP REST / MJPEG Stream     │ JSON Status / Video
                          ▼                              │
┌────────────────────────────────────────────────────────┴───────────────────────┐
│ FastAPI Application (main.py)                                                  │
│                                                                                │
│  • GET  /video_feed             ─── Streams MJPEG frames from CameraStream     │
│  • POST /api/capture            ─── Saves raw image to dataset/<cat>/*.jpg     │
│  • POST /api/train              ─── Triggers background training thread        │
│  • GET  /api/train/status       ─── Polls training worker status               │
│  • GET  /api/train/report       ─── Returns CV accuracy and category breakdown │
│  • POST /api/classify           ─── Runs live inference on Base64 image        │
└──────────────┬──────────────────────────────────┬──────────────────────────────┘
               │                                  │
               ▼                                  ▼
┌───────────────────────────────┐  ┌─────────────────────────────────────────────┐
│ Camera Engine (camera.py)     │  │ Pipeline Core (pipeline.py)                 │
│                               │  │                                             │
│ • CameraStream background thd │  │ • _model_lock & _train_lock concurrency     │
│ • cv2.VideoCapture(0) @ 30fps │  │ • _augment_image() (OpenCV 5x variants)     │
│ • Auto-reconnect on drop (2s) │  │ • StratifiedKFold Cross-Validation (5-fold) │
│ • JPEG encoding buffer        │  │ • KNeighborsClassifier(k=3, cosine)         │
└───────────────────────────────┘  │ • Confidence gating (threshold = 0.50)      │
                                   └──────────────┬──────────────────────────────┘
                                                  │
                                                  ▼
                                   ┌─────────────────────────────────────────────┐
                                   │ Feature Extractor (feature_extractor.py)    │
                                   │                                             │
                                   │ • MobileNetV2 / EfficientNet-B0 (INT8)      │
                                   │ • 3x3 Median Blur + Resize to 224x224       │
                                   │ • Output: 1280-dimensional float32 vector   │
                                   └─────────────────────────────────────────────┘
```

---

## 2. Live Inference & Classification Pipeline Flow

### 2.1 Text / ASCII Data Flow

```
[Input: Base64 JPEG Frame via POST /api/classify]
         │
         ▼
[pipeline.py : decode_base64_image()]
         │ Output: BGR Image (OpenCV uint8 array: H x W x 3)
         ▼
[feature_extractor.py : extract(bgr_image)]
         │
         ├── 1. Color Conversion: cv2.cvtColor(BGR -> RGB)
         ├── 2. Noise Filter:     cv2.medianBlur(rgb, ksize=3)
         ├── 3. Resizing:         cv2.resize(rgb, (224, 224))
         ├── 4. Batch & Cast:     float32 [0, 255] of shape (1, 224, 224, 3)
         ├── 5. TFLite Invoke:    Interpreter with XNNPACK delegate
         │
         ▼ Output: 1280-Dimensional Embedding Vector (1, 1280)
[pipeline.py : Scaling & Normalization]
         │
         ├── StandardScaler.transform(embedding)
         └── normalize(..., norm="l2")
         │
         ▼ Output: L2-Normalized Vector on Unit Hypersphere
[pipeline.py : KNN Nearest-Neighbor Evaluation]
         │
         ├── knn.kneighbors()   ──> min_dist (Cosine Distance to closest neighbor)
         ├── knn.predict_proba()──> consensus (% of k neighbors agreeing)
         │
         ▼
[Confidence Calculation]
         │ similarity = max(0.0, 1.0 - min_dist)
         │ confidence = similarity * consensus
         │
         ├── IF confidence >= 0.50 ──> Known Category (e.g., "Keys", "Lock")
         │                               │
         │                               ▼
         │                      Publish to MQTT (topic: NeoSort/command)
         │                      {"bin": 1, "category": "Keys", "confidence": 0.94}
         │                               │
         │                               ▼
         │                      ESP32 picks and places object into designated bin
         │
         └── IF confidence < 0.50  ──> Labeled as "Unknown"
                                         │
                                         ▼
                                Robotic arm remains parked (Safety Rejection)
```

### 2.2 Sequence Diagram (Mermaid)

```mermaid
sequenceDiagram
    autonumber
    actor Client as Browser / Camera Feed
    participant API as main.py
    participant Pipe as pipeline.py
    participant Extractor as feature_extractor.py
    participant KNN as _model_bundle (RAM)
    participant MQTT as Mosquitto MQTT Broker
    participant Hardware as ESP32 Robotic Arm

    Client->>API: POST /api/classify {"image": "data:image/jpeg;base64,..."}
    API->>Pipe: classify(image_b64)
    
    Pipe->>Pipe: decode_base64_image() -> ndarray (H, W, 3) uint8
    Pipe->>Extractor: extract(bgr_img)
    
    rect rgb(240, 245, 255)
        Note over Extractor: Feature Extraction Pipeline
        Extractor->>Extractor: cv2.cvtColor(BGR -> RGB)
        Extractor->>Extractor: cv2.medianBlur(ksize=3)
        Extractor->>Extractor: cv2.resize((224, 224))
        Extractor->>Extractor: Cast float32, add batch dimension (1, 224, 224, 3)
        Extractor->>Extractor: TFLite interpreter.invoke()
        Extractor-->>Pipe: Return 1280-d float32 array
    end

    rect rgb(245, 255, 245)
        Note over Pipe, KNN: Inference & Out-of-Distribution Gating
        Pipe->>KNN: scaler.transform(embedding)
        Pipe->>KNN: normalize(norm="l2")
        Pipe->>KNN: kneighbors() -> min_dist
        Pipe->>KNN: predict_proba() -> consensus
        Pipe->>Pipe: confidence = (1.0 - min_dist) * consensus
    end

    alt Confidence >= 0.50 (Recognized Class)
        Pipe-->>API: {"label": "Plastic_bottel", "confidence": 0.96, "is_unknown": false}
        API->>MQTT: Publish to topic "NeoSort/command"
        MQTT->>Hardware: Command received -> Trigger Pick & Place
        Hardware-->>Client: Physical sort completed to Bin
    else Confidence < 0.50 (Out-of-Distribution / Unknown)
        Pipe-->>API: {"label": "Unknown", "confidence": 0.28, "is_unknown": true}
        API-->>Client: Display "Unknown Object" on Web UI (Arm stays parked)
    end
```

---

## 3. Dataset Capture & Background Training Flow

### 3.1 Text / ASCII Flow

```
[User Clicks "Capture" on Web UI]
         │
         ▼ POST /api/capture {"category": "Keys", "image": "..."}
[main.py : api_capture()]
         │
         ▼ pipeline.py : save_capture()
[Write to File System: dataset/<category>/<count>_<timestamp>.jpg]


============================= TRAINING PHASE =============================

[User Clicks "Train Model" on Web UI]
         │
         ▼ POST /api/train
[main.py : api_train()]
         │
         ├── Acquire _train_lock (Rejects overlapping requests with 409)
         ├── Set _train_state = {"status": "running", "error": None}
         ├── Spawn threading.Thread(target=_worker, daemon=True)
         └── Return {"status": "running"} immediately to HTTP caller
         │
         ▼ [Background Daemon Worker Execution in pipeline.py]
         │
         ├── Step 1: Honest Evaluation (Leak-Free Cross-Validation)
         │    ├── Load raw images from disk (augment=False)
         │    ├── Extract 1280-d embeddings with MobileNetV2
         │    ├── StratifiedKFold(n_splits=5, shuffle=True)
         │    ├── Fit CV-Scaler + normalize(L2)
         │    ├── cross_val_predict(KNeighborsClassifier(k=3, cosine))
         │    └── Compute cv_accuracy and classification_report (precision/recall)
         │
         ├── Step 2: Production Dataset Augmentation (5 Variants / Image)
         │    ├── Horizontal Flip (cv2.flip)
         │    ├── Positive Rotation +15° (cv2.warpAffine)
         │    ├── Negative Rotation -15° (cv2.warpAffine)
         │    ├── Brightness Boost +40
         │    └── Brightness Reduction -40
         │    └── Result: 6x effective dataset size
         │
         ├── Step 3: Production Model Fitting
         │    ├── Extract embeddings for all augmented images
         │    ├── Fit production StandardScaler
         │    ├── Normalize all augmented embeddings (L2)
         │    └── Fit production KNeighborsClassifier(k=3, weights='distance')
         │
         ├── Step 4: Atomic Disk & Memory Update
         │    ├── joblib.dump(bundle, "models/neosort_knn_model.joblib")
         │    ├── Acquire _model_lock
         │    ├── Swap _model_bundle in memory
         │    └── Release _model_lock
         │
         └── Step 5: Mark Completion
              └── _train_state = {"status": "done", "error": None}
```

### 3.2 State Transition & Polling Diagram (Mermaid)

```mermaid
stateDiagram-v2
    [*] --> Idle

    Idle --> Running: POST /api/train
    note right of Running
      Background Worker Thread:
      1. Load raw images from dataset/
      2. 5-Fold Stratified Cross-Validation
      3. Generate 5 augmented OpenCV variants
      4. Batch feature extraction (TFLite)
      5. Fit production KNN in RAM
      6. joblib.dump to disk
    end note

    Running --> Done: Training completes successfully
    Running --> Error: Error encountered (< 2 classes, corrupt image)

    Done --> Idle: Reset after client reads report
    Error --> Idle: Reset after client acknowledges error
```

---

## 4. Multi-Threading & Concurrency Architecture

The software architecture implements explicit thread isolation to ensure that real-time video streaming and web serving are never blocked by heavy compute tasks:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                          FASTAPI PROCESS (main.py)                          │
│                                                                             │
│  Thread 1: Main ASGI Server (Uvicorn)                                       │
│  ├── Handles HTTP REST requests (/api/status, /api/categories, /api/classify)
│  └── Streams MJPEG generator (/video_feed)                                 │
│                                                                             │
│  Thread 2: Camera Capture Worker (camera.py: CameraStream._update)          │
│  ├── Continuous loop reading cv2.VideoCapture(0) @ ~30 FPS                  │
│  ├── Thread-safe frame caching guarded by camera.lock                       │
│  └── Automatic reconnection state machine if camera disconnects             │
│                                                                             │
│  Thread 3: Training Worker (pipeline.py: start_training_background)         │
│  ├── Spawned as a daemon thread upon clicking "Train"                       │
│  ├── Runs feature extraction, CV validation, and augmentation               │
│  ├── Writes to _train_state and models/neosort_knn_model.joblib             │
│  └── Atomic swap into _model_bundle guarded by _model_lock                  │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 5. Tensor Shapes & Data Specifications at Each Stage

| Pipeline Stage | Function / Object | Input Format | Output Format / Shape |
| :--- | :--- | :--- | :--- |
| **Frame Capture** | `CameraStream.get_frame()` | Camera Sensor Stream | `(480, 640, 3)` uint8 BGR array |
| **Web Transport** | `CameraStream.encode_jpeg()` | `(480, 640, 3)` ndarray | Base64 JPEG string / bytes |
| **Image Preprocessing** | `feature_extractor.extract()` | BGR uint8 array | `(1, 224, 224, 3)` float32 array |
| **Backbone Inference** | TFLite INT8 Interpreter | `(1, 224, 224, 3)` | `(1280,)` float32 feature vector |
| **Feature Scaling** | `StandardScaler.transform()` | `(1, 1280)` float32 | `(1, 1280)` zero-mean unit-variance |
| **Normalization** | `normalize(norm="l2")` | `(1, 1280)` scaled | `(1, 1280)` unit vector ($\|\mathbf{x}\|_2 = 1$) |
| **KNN Neighbors** | `knn.kneighbors()` | `(1, 1280)` normalized | `distances: (1, k)`, `indices: (1, k)` |
| **KNN Confidence** | Distance $\times$ Consensus | Cosine distances + Probas | `float` confidence score $\in [0.0, 1.0]$ |
| **MQTT Actuation** | Paho-MQTT Client | JSON string | Topic: `NeoSort/command` |
