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

import pipeline
import mqtt_bridge
from camera import CameraStream

from contextlib import asynccontextmanager
import asyncio

BASE_DIR = Path(__file__).resolve().parent

# --- Server-side camera & MQTT state -----------------------------------------
camera: Optional[CameraStream] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global camera
    print("[Main] Starting up camera & services ...")
    try:
        camera = CameraStream(camera_index=1)
        camera.start()
        print("[Main] Camera started.")
    except Exception as e:
        print(f"[Main] Camera error: {e}")
        camera = None

    try:
        pipeline._try_load_model_from_disk()
        pipeline.get_extractor()
    except Exception as e:
        print(f"[Main] Model preload warning: {e}")

    try:
        mqtt_bridge.start(camera_stream=camera)
    except Exception as e:
        print(f"[Main] MQTT bridge error: {e}")

    yield

    print("[Main] Shutting down ...")
    try:
        mqtt_bridge.stop()
    except Exception:
        pass
    if camera is not None:
        try:
            camera.stop()
        except Exception:
            pass


app = FastAPI(title="NeoSort Pipeline", lifespan=lifespan)
templates = Jinja2Templates(directory=BASE_DIR / "templates")


# --- Request schemas ---------------------------------------------------------

class CaptureRequest(BaseModel):
    category: str
    image: str


class ClassifyRequest(BaseModel):
    image: str


class BinMapRequest(BaseModel):
    mapping: dict
    num_bins: int


# --- MJPEG video feed --------------------------------------------------------

async def generate_mjpeg(request: Request):
    try:
        while not await request.is_disconnected():
            if camera:
                jpeg = camera.encode_jpeg()
                if jpeg:
                    yield (b'--frame\r\n'
                           b'Content-Type: image/jpeg\r\n\r\n' + jpeg + b'\r\n')
            await asyncio.sleep(0.033)
    except (asyncio.CancelledError, GeneratorExit):
        return


@app.get("/video_feed")
async def video_feed(request: Request):
    if camera is None:
        raise HTTPException(status_code=503, detail="Server camera not available")
    return StreamingResponse(
        generate_mjpeg(request),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={
            "Cache-Control": "no-cache, no-store, must-revalidate",
            "Pragma": "no-cache",
            "Expires": "0",
        }
    )


@app.post("/api/capture_server_frame")
def capture_server_frame():
    if camera is None:
        raise HTTPException(status_code=503, detail="Server camera not available")
    try:
        jpeg = camera.encode_jpeg()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Camera error: {e}")
    if jpeg is None:
        raise HTTPException(status_code=503, detail="Camera frame not ready yet")
    b64 = base64.b64encode(jpeg).decode('utf-8')
    return {"image": f"data:image/jpeg;base64,{b64}"}


# --- Dashboard ---------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


# --- Status / categories -----------------------------------------------------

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


# --- Arm control (MQTT) ------------------------------------------------------

@app.post("/api/arm/start")
def api_arm_start():
    ok = mqtt_bridge.publish_control("start")
    if not ok:
        raise HTTPException(status_code=503, detail="MQTT broker not connected.")
    return {"ok": True, "arm_running": True}


@app.post("/api/arm/stop")
def api_arm_stop():
    ok = mqtt_bridge.publish_control("stop")
    if not ok:
        raise HTTPException(status_code=503, detail="MQTT broker not connected.")
    return {"ok": True, "arm_running": False}


@app.post("/api/arm/look")
def api_arm_look():
    ok = mqtt_bridge.publish_look()
    if not ok:
        raise HTTPException(status_code=503, detail="MQTT broker not connected.")
    return {"ok": True}


@app.get("/api/arm/status")
def api_arm_status():
    return mqtt_bridge.get_state()


@app.get("/api/arm/last_classification")
def api_arm_last_classification():
    """
    Return the most recent arm-triggered classification, including a small
    thumbnail. The dashboard polls this to render the inference telemetry card
    when the arm is classifying autonomously.
    Returns {"timestamp": 0} if nothing has been classified yet.
    """
    c = mqtt_bridge.get_last_classification()
    if c is None:
        return {"timestamp": 0}
    return c


# --- Capture -----------------------------------------------------------------

@app.post("/api/capture")
def api_capture(req: CaptureRequest):
    try:
        count = pipeline.save_capture(req.category, req.image)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"category": req.category, "count": count}


# --- Train -------------------------------------------------------------------

@app.post("/api/train")
def api_train():
    result = pipeline.start_training_background()
    if result["status"] == "already_running":
        raise HTTPException(status_code=409, detail="Training is already in progress.")
    return result


@app.get("/api/train/status")
def api_train_status():
    return pipeline.get_train_status()


@app.get("/api/train/report")
def api_train_report():
    report = pipeline.get_last_train_report()
    if report is None:
        raise HTTPException(status_code=404, detail="No training report yet. Train the model first.")
    return report


# --- Classify ----------------------------------------------------------------

@app.post("/api/classify")
def api_classify(req: ClassifyRequest):
    try:
        result = pipeline.classify(req.image)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Classification error: {e}")
    return result


# --- Bin map -----------------------------------------------------------------

@app.get("/api/bin_map")
def api_get_bin_map():
    return pipeline.get_bin_map()


@app.put("/api/bin_map")
def api_set_bin_map(req: BinMapRequest):
    try:
        mapping = {k: int(v) for k, v in req.mapping.items()}
        pipeline.set_bin_map(mapping, int(req.num_bins))
    except (ValueError, TypeError) as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": True}


# --- Static ------------------------------------------------------------------

app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)