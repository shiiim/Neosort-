"""
NeoSort - Pipeline Service (Review-II)

Single FastAPI service that provides:
- Web dashboard
- REST API for capture, train, classify
- MJPEG video streaming from server-side camera
- Endpoint to capture a frame from the server camera
"""

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import base64
import time
import threading

import pipeline
from camera import CameraStream

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="NeoSort Pipeline")


# --- Request schemas ---------------------------------------------------------

class CaptureRequest(BaseModel):
    category: str
    image: str  # base64 / data URL


class ClassifyRequest(BaseModel):
    image: str  # base64 / data URL


# --- Server-side camera ------------------------------------------------------

camera: Optional[CameraStream] = None
try:
    camera = CameraStream(camera_index=0)   # Change index if needed
    camera.start()
except RuntimeError as e:
    print(f"Camera error: {e}")
    camera = None


# --- MJPEG video feed --------------------------------------------------------

def generate_mjpeg():
    while True:
        if camera:
            jpeg = camera.encode_jpeg()
            if jpeg:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + jpeg + b'\r\n')
        time.sleep(0.03)


@app.get("/video_feed")
def video_feed():
    """Stream MJPEG frames from the server camera."""
    if camera is None:
        raise HTTPException(status_code=503, detail="Server camera not available")
    return StreamingResponse(
        generate_mjpeg(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.post("/api/capture_server_frame")
def capture_server_frame():
    """Capture a single frame from the server camera and return as base64 data URL."""
    if camera is None:
        raise HTTPException(status_code=503, detail="Server camera not available")
    jpeg = camera.encode_jpeg()
    if jpeg is None:
        raise HTTPException(status_code=503, detail="Camera frame not ready yet")
    b64 = base64.b64encode(jpeg).decode('utf-8')
    return {"image": f"data:image/jpeg;base64,{b64}"}


# --- Dashboard ----------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def dashboard():
    return FileResponse(BASE_DIR / "static" / "index.html")


# --- API: status / categories --------------------------------------------------

@app.get("/api/status")
def api_status():
    return pipeline.get_status()


@app.get("/api/categories")
def api_categories():
    return pipeline.get_categories()


@app.delete("/api/categories/{category}")
def api_delete_category(category: str):
    pipeline.delete_category(category)
    return {"ok": True}


# --- API: capture ---------------------------------------------------------------

@app.post("/api/capture")
def api_capture(req: CaptureRequest):
    try:
        count = pipeline.save_capture(req.category, req.image)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"category": req.category, "count": count}


# --- API: train -----------------------------------------------------------------

@app.post("/api/train")
def api_train():
    try:
        report = pipeline.train()
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return report


# --- API: classify --------------------------------------------------------------

@app.post("/api/classify")
def api_classify(req: ClassifyRequest):
    try:
        result = pipeline.classify(req.image)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return result


# Serve static assets
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")