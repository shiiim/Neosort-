"""
NeoSort - Pipeline Service
"""

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
import base64
import time
import threading

import pipeline
from camera import CameraStream

BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="NeoSort Pipeline")
templates = Jinja2Templates(directory=BASE_DIR / "templates")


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


# --- MJPEG video feed (Step 3.3: generator exits cleanly on disconnect) -------

def generate_mjpeg():
    """
    Yield MJPEG frames until the client disconnects.
    The try/finally ensures the generator is cleaned up even if the client
    closes the tab mid-stream (GeneratorExit is raised by ASGI on disconnect).
    """
    try:
        while True:
            if camera:
                jpeg = camera.encode_jpeg()
                if jpeg:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + jpeg + b'\r\n')
            time.sleep(0.033)   # ~30 FPS cap
    except GeneratorExit:
        pass   # client disconnected — generator cleaned up by ASGI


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
def dashboard(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


# --- API: status / categories --------------------------------------------------

@app.get("/api/status")
def api_status():
    return pipeline.get_status()


@app.get("/api/categories")
def api_categories():
    return pipeline.get_categories()


@app.delete("/api/categories/{category}")
def api_delete_category(category: str):
    try:
        pipeline.delete_category(category)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": True}


# --- API: capture ---------------------------------------------------------------

@app.post("/api/capture")
def api_capture(req: CaptureRequest):
    try:
        count = pipeline.save_capture(req.category, req.image)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"category": req.category, "count": count}


# --- API: train (Step 3.1 — non-blocking) ---------------------------------------

@app.post("/api/train")
def api_train():
    """
    Start training in a background thread and return immediately.
    Poll /api/train/status to check progress.
    When status == 'done', fetch /api/train/report for the full result.
    """
    result = pipeline.start_training_background()
    if result["status"] == "already_running":
        raise HTTPException(status_code=409, detail="Training is already in progress.")
    return result   # {"status": "running"}


@app.get("/api/train/status")
def api_train_status():
    """
    Returns current training state:
      {"status": "idle"}
      {"status": "running"}
      {"status": "done"}
      {"status": "error", "error": "...message..."}
    """
    return pipeline.get_train_status()


@app.get("/api/train/report")
def api_train_report():
    """Return the last completed training report (persists across restarts)."""
    report = pipeline.get_last_train_report()
    if report is None:
        raise HTTPException(status_code=404, detail="No training report yet. Train the model first.")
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


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)