"""
NeoSort - MQTT Bridge
=====================
Bridges the laptop-side FastAPI + classification pipeline to the robotic arm
over MQTT using three dedicated topics:

  neosort/arm/request   (Arm -> Laptop)   payload: "classify"
  neosort/arm/result    (Laptop -> Arm)   payload: A / B / C / D / E / unknown
  neosort/arm/control   (Laptop -> Arm)   payload: start / stop / look
  neosort/arm/status    (Arm -> Laptop)   payload: online / offline (optional LWT)

Every auto-classification triggered by the arm is recorded in
_bridge_state["last_classification"] so the dashboard can display it.
"""

import base64
import logging
import os
import threading
import time
from typing import Optional

import cv2
import paho.mqtt.client as mqtt

import pipeline
from camera import CameraStream

# ── Configuration ─────────────────────────────────────────────────────────────

BROKER_HOST    = "localhost"
BROKER_PORT    = 1883
KEEPALIVE_S    = 60

TOPIC_REQUEST  = "neosort/arm/request"
TOPIC_RESULT   = "neosort/arm/result"
TOPIC_CONTROL  = "neosort/arm/control"
TOPIC_STATUS   = "neosort/arm/status"

BIN_LABELS = ["unknown", "A", "B", "C", "D", "E"]

MAX_RECONNECT_S = 60

# Thumbnail parameters for the dashboard snapshot
THUMB_MAX_W = 320
THUMB_MAX_H = 240
THUMB_QUALITY = 70

log = logging.getLogger("neosort.mqtt")

CLIENT_ID = f"neosort-laptop-{os.getpid()}"

# ── Internal state ─────────────────────────────────────────────────────────────

_camera: Optional[CameraStream] = None
_client: Optional[mqtt.Client]  = None
_stop_event = threading.Event()
_state_lock = threading.Lock()

_bridge_state = {
    "arm_running":         False,
    "arm_connected":       False,
    "broker_connected":    False,
    "last_request_at":     None,
    "last_result_sent":    None,
    "last_look_at":        None,
    "total_classified":    0,
    "error":               None,
    # Full detail of the most recent arm-triggered classification:
    # {
    #   "seq": 1, "letter": "B", "label": "Keys", "bin_id": 2,
    #   "confidence": 0.87, "is_unknown": False,
    #   "timestamp": 1730000000.123,
    #   "image": "data:image/jpeg;base64,..."
    # }
    "last_classification": None,
}


def _set_state(**kwargs):
    with _state_lock:
        _bridge_state.update(kwargs)


def is_connected() -> bool:
    """Return True only when the MQTT client is actively connected to the broker."""
    with _state_lock:
        state_connected = bool(_bridge_state["broker_connected"])
    return bool(state_connected and _client is not None and _client.is_connected())


def get_state() -> dict:
    connected = is_connected()
    with _state_lock:
        state = dict(_bridge_state)
    state["broker_connected"] = connected
    if not connected:
        state["arm_running"] = False
        state["arm_connected"] = False
    return state


def get_last_classification() -> Optional[dict]:
    """Return the most recent arm-triggered classification (or None)."""
    with _state_lock:
        return dict(_bridge_state["last_classification"]) \
            if _bridge_state["last_classification"] else None


# ── Thumbnail helper ──────────────────────────────────────────────────────────

def _make_thumbnail_b64(frame) -> Optional[str]:
    """Resize a BGR frame and return a small data-URL JPEG for the dashboard."""
    try:
        h, w = frame.shape[:2]
        scale = min(THUMB_MAX_W / w, THUMB_MAX_H / h, 1.0)
        if scale < 1.0:
            frame = cv2.resize(
                frame,
                (int(w * scale), int(h * scale)),
                interpolation=cv2.INTER_AREA,
            )
        ok, jpeg = cv2.imencode(
            ".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, THUMB_QUALITY]
        )
        if not ok:
            return None
        return "data:image/jpeg;base64," + base64.b64encode(jpeg.tobytes()).decode("utf-8")
    except Exception as e:
        log.warning(f"[MQTT] thumbnail failed: {e}")
        return None


# ── Bin -> letter translation ─────────────────────────────────────────────────

def _bin_to_letter(bin_id: int) -> str:
    if 0 < bin_id < len(BIN_LABELS):
        return BIN_LABELS[bin_id]
    return "unknown"


# ── Classification handler ────────────────────────────────────────────────────

def _record_classification(letter: str, label: str, bin_id: int,
                           confidence: float, is_unknown: bool,
                           image: Optional[str]) -> None:
    """Store the full classification result so the dashboard can render it."""
    with _state_lock:
        seq = _bridge_state["total_classified"] + 1
        _bridge_state["last_result_sent"] = letter
        _bridge_state["total_classified"] = seq
        _bridge_state["last_classification"] = {
            "seq":         seq,
            "letter":      letter,
            "label":       label,
            "bin_id":      int(bin_id),
            "confidence":  float(confidence),
            "is_unknown":  bool(is_unknown),
            "timestamp":   time.time(),
            "image":       image,
        }


def _do_classify() -> str:
    """
    Grab one frame, run the pipeline, record + return the bin letter label.
    Returns 'A'..'E' for mapped bins 1..5, or 'unknown' on unknown/unmapped/error.
    """
    try:
        if _camera is None:
            log.warning("[MQTT] Camera not initialised — returning unknown")
            _record_classification("unknown", "Unknown", 0, 0.0, True, None)
            return "unknown"

        frame = _camera.get_frame()
        if frame is None:
            log.warning("[MQTT] Camera frame not ready — returning unknown")
            _record_classification("unknown", "Unknown", 0, 0.0, True, None)
            return "unknown"

        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            log.warning("[MQTT] JPEG encode failed — returning unknown")
            _record_classification("unknown", "Unknown", 0, 0.0, True, None)
            return "unknown"

        b64 = "data:image/jpeg;base64," + base64.b64encode(encoded.tobytes()).decode("utf-8")
        result = pipeline.classify(b64)

        label  = result["label"]
        bin_id = result["bin_id"]
        conf   = result["confidence"]

        if result["is_unknown"] or bin_id <= 0:
            letter = "unknown"
            log.info(f"[MQTT] Classify → unknown (label={label}, bin={bin_id}, conf={conf:.2f})")
        else:
            letter = _bin_to_letter(bin_id)
            log.info(f"[MQTT] Classify → {letter} "
                     f"(label={label}, bin={bin_id}, conf={conf:.2f})")

        snapshot = _make_thumbnail_b64(frame)

        _record_classification(
            letter=letter,
            label=label,
            bin_id=bin_id,
            confidence=conf,
            is_unknown=bool(result["is_unknown"]),
            image=snapshot,
        )
        return letter

    except Exception as exc:
        log.error(f"[MQTT] classify error: {exc}")
        _record_classification("unknown", "Unknown", 0, 0.0, True, None)
        return "unknown"


# ── MQTT callbacks (MQTTv5 signatures) ────────────────────────────────────────

def _on_connect(client, userdata, flags, reason_code, properties=None):
    if reason_code == 0:
        log.info(f"[MQTT] Connected to broker {BROKER_HOST}:{BROKER_PORT} as {CLIENT_ID}")
        _set_state(broker_connected=True, error=None)
        client.subscribe(TOPIC_REQUEST, qos=1)
        client.subscribe(TOPIC_STATUS, qos=1)
        log.info(f"[MQTT] Subscribed to {TOPIC_REQUEST} and {TOPIC_STATUS}")
    else:
        log.error(f"[MQTT] Connection failed, reason_code={reason_code}")
        _set_state(
            broker_connected=False,
            arm_connected=False,
            arm_running=False,
            error=f"MQTT broker refused connection ({reason_code})",
        )


def _on_disconnect(client, userdata, disconnect_flags, reason_code, properties=None):
    is_error = reason_code != 0
    _set_state(
        broker_connected=False,
        arm_connected=False,
        arm_running=False,
        error="MQTT broker disconnected" if is_error else None,
    )
    if is_error:
        log.warning(f"[MQTT] Disconnected, reason_code={reason_code}")
    else:
        log.info("[MQTT] Clean disconnect")


def _on_message(client, userdata, msg):
    try:
        payload = msg.payload.decode("utf-8").strip()
        topic   = msg.topic
        log.debug(f"[MQTT] ← {topic}: {payload!r}")

        if topic == TOPIC_STATUS:
            lowered = payload.lower()
            if lowered in ("online", "connected", "ready"):
                _set_state(arm_connected=True)
                log.info(f"[MQTT] Arm status → CONNECTED ({payload!r})")
            elif lowered in ("offline", "disconnected"):
                _set_state(arm_connected=False, arm_running=False)
                log.info(f"[MQTT] Arm status → DISCONNECTED ({payload!r})")
            return

        if topic == TOPIC_REQUEST:
            if payload.lower() != "classify":
                log.warning(f"[MQTT] Unexpected request payload: {payload!r}")
                return

            _set_state(arm_connected=True)

            with _state_lock:
                running = _bridge_state["arm_running"]

            if not running:
                log.info("[MQTT] Received 'classify' but arm is STOPPED — ignoring")
                return

            _set_state(last_request_at=time.time())
            log.info("[MQTT] Classify request received — processing …")

            letter = _do_classify()
            client.publish(TOPIC_RESULT, letter, qos=1)
            log.info(f"[MQTT] → {TOPIC_RESULT}: {letter}")

    except Exception as exc:
        log.error(f"[MQTT] on_message error: {exc}")


# ── Public API ─────────────────────────────────────────────────────────────────

def publish_control(command: str) -> bool:
    cmd = command.strip().lower()
    if cmd not in ("start", "stop"):
        raise ValueError(f"command must be 'start' or 'stop', got {command!r}")
    if _client is None or not is_connected():
        log.warning(f"[MQTT] Cannot send '{cmd}' — MQTT broker is not connected")
        return False

    result = _client.publish(TOPIC_CONTROL, cmd, qos=1)
    if result.rc == mqtt.MQTT_ERR_SUCCESS:
        running = cmd == "start"
        _set_state(arm_running=running)
        log.info(f"[MQTT] → {TOPIC_CONTROL}: {cmd} (arm_running={running})")
        return True
    log.error(f"[MQTT] Failed to publish control: rc={result.rc}")
    return False


def publish_look() -> bool:
    if _client is None or not is_connected():
        log.warning("[MQTT] Cannot send 'look' — MQTT broker is not connected")
        return False

    result = _client.publish(TOPIC_CONTROL, "look", qos=1)
    if result.rc == mqtt.MQTT_ERR_SUCCESS:
        _set_state(last_look_at=time.time())
        log.info(f"[MQTT] → {TOPIC_CONTROL}: look")
        return True
    log.error(f"[MQTT] Failed to publish look: rc={result.rc}")
    return False


# ── Startup / shutdown ────────────────────────────────────────────────────────

def start(camera_stream: Optional[CameraStream] = None) -> None:
    global _camera, _client

    if _client is not None:
        log.warning("[MQTT] start() called twice — ignoring")
        return

    _camera = camera_stream
    _stop_event.clear()

    _client = mqtt.Client(
        callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
        client_id=CLIENT_ID,
        protocol=mqtt.MQTTv5,
    )
    _client.on_connect    = _on_connect
    _client.on_disconnect = _on_disconnect
    _client.on_message    = _on_message

    _client.loop_start()
    _client.reconnect_delay_set(min_delay=1, max_delay=MAX_RECONNECT_S)

    def _connect_worker():
        delay = 1
        while not _stop_event.is_set() and _client is not None:
            try:
                log.info(f"[MQTT] Connecting to {BROKER_HOST}:{BROKER_PORT} ...")
                _client.connect(BROKER_HOST, BROKER_PORT, keepalive=KEEPALIVE_S)
                break
            except OSError as e:
                if _stop_event.is_set():
                    break
                log.warning(f"[MQTT] Broker not reachable ({e}) — retry in {delay}s")
                _set_state(
                    broker_connected=False,
                    arm_connected=False,
                    arm_running=False,
                    error=f"MQTT broker not connected ({BROKER_HOST}:{BROKER_PORT})",
                )
                _stop_event.wait(delay)
                delay = min(delay * 2, MAX_RECONNECT_S)

    t = threading.Thread(target=_connect_worker, daemon=True, name="mqtt-connect")
    t.start()
    log.info(f"[MQTT] Bridge started as {CLIENT_ID} (connecting in background ...)")


def stop() -> None:
    global _client
    _stop_event.set()
    if _client is not None:
        try:
            _client.loop_stop()
            _client.disconnect()
        except Exception:
            pass
        _client = None
    _set_state(broker_connected=False, arm_connected=False, arm_running=False)