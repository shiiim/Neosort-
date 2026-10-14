"""
NeoSort - MQTT Bridge
=====================
Bridges the laptop-side FastAPI + classification pipeline to the robotic arm
over MQTT using three dedicated topics:

  neosort/arm/request   (Arm → Laptop)   payload: "classify"
  neosort/arm/result    (Laptop → Arm)   payload: A / B / C / D / E / UNKNOWN
  neosort/arm/control   (Laptop → Arm)   payload: Start / Stop

State Machine
-------------
  STOPPED (default)
    ← receives Start on control topic → STARTED
  STARTED
    ← receives classify on request topic → grab frame, run pipeline, publish result
    ← receives Stop on control topic → STOPPED

Arm-side contract
-----------------
  • The arm must publish "classify" and wait up to CLASSIFY_TIMEOUT_S for a reply.
  • If no reply arrives within that window, the arm treats it as UNKNOWN (arm-side).
  • The laptop always replies; if the camera/model fails it publishes "UNKNOWN".

Usage
-----
  import mqtt_bridge
  mqtt_bridge.start(camera_stream)   # called once from main.py at startup
  mqtt_bridge.publish_control("Start")  # called by /api/arm/start
  mqtt_bridge.publish_control("Stop")   # called by /api/arm/stop
  mqtt_bridge.get_state()            # returns current bridge state dict
"""

import logging
import threading
import time
from typing import Optional

import paho.mqtt.client as mqtt

import pipeline
from camera import CameraStream

# ── Configuration ─────────────────────────────────────────────────────────────

BROKER_HOST    = "localhost"        # change if broker is on another machine
BROKER_PORT    = 1883
KEEPALIVE_S    = 60

TOPIC_REQUEST  = "neosort/arm/request"    # Arm → Laptop
TOPIC_RESULT   = "neosort/arm/result"     # Laptop → Arm
TOPIC_CONTROL  = "neosort/arm/control"    # Laptop → Arm

# Letter labels for bins 1-5; index 0 = UNKNOWN/reject
BIN_LABELS = ["UNKNOWN", "A", "B", "C", "D", "E"]

RECONNECT_DELAY_S  = 5   # seconds between broker reconnect attempts
MAX_RECONNECT_S    = 60  # cap backoff at 60 s

log = logging.getLogger("neosort.mqtt")

# ── Internal state ─────────────────────────────────────────────────────────────

_camera: Optional[CameraStream] = None
_client: Optional[mqtt.Client]  = None
_state_lock = threading.Lock()

_bridge_state = {
    "arm_running":        False,   # True when arm has received Start
    "broker_connected":   False,
    "last_request_at":    None,    # epoch float of last classify request
    "last_result_sent":   None,    # last label published to arm
    "total_classified":   0,
    "error":              None,
}


def _set_state(**kwargs):
    """Thread-safe update to _bridge_state."""
    with _state_lock:
        _bridge_state.update(kwargs)


def get_state() -> dict:
    """Return a snapshot of the current bridge state (safe to serialise to JSON)."""
    with _state_lock:
        return dict(_bridge_state)


# ── Bin → letter translation ──────────────────────────────────────────────────

def _bin_to_letter(bin_id: int) -> str:
    """
    Map a pipeline bin_id to the letter the arm expects.
      0          → UNKNOWN   (reject / unknown bin)
      1-5        → A-E
      out of range → UNKNOWN
    """
    if 0 < bin_id < len(BIN_LABELS):
        return BIN_LABELS[bin_id]
    return "UNKNOWN"


# ── Classification handler ────────────────────────────────────────────────────

def _do_classify() -> str:
    """
    Grab a frame from the camera, run the pipeline, return the letter label.
    Returns "UNKNOWN" on any error (camera not ready, model not loaded, etc.).
    """
    try:
        if _camera is None:
            log.warning("[MQTT] Camera not initialised — returning UNKNOWN")
            return "UNKNOWN"

        jpeg = _camera.encode_jpeg()
        if jpeg is None:
            log.warning("[MQTT] Camera frame not ready — returning UNKNOWN")
            return "UNKNOWN"

        import base64
        b64 = "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("utf-8")
        result = pipeline.classify(b64)

        label  = result["label"]       # e.g. "Keys" or "Unknown"
        bin_id = result["bin_id"]      # 0..5
        conf   = result["confidence"]

        if result["is_unknown"]:
            letter = "UNKNOWN"
            log.info(f"[MQTT] Classify → UNKNOWN (conf={conf:.2f})")
        else:
            letter = _bin_to_letter(bin_id)
            log.info(f"[MQTT] Classify → {letter} (label={label}, bin={bin_id}, conf={conf:.2f})")

        _set_state(
            last_result_sent=letter,
            total_classified=_bridge_state["total_classified"] + 1,
        )
        return letter

    except Exception as exc:
        log.error(f"[MQTT] classify error: {exc}")
        return "UNKNOWN"


# ── MQTT callbacks ─────────────────────────────────────────────────────────────

def _on_connect(client, userdata, flags, rc, properties=None):
    if rc == 0:
        log.info(f"[MQTT] Connected to broker {BROKER_HOST}:{BROKER_PORT}")
        _set_state(broker_connected=True, error=None)
        # (Re)subscribe after every connect so QoS is restored after reconnect
        client.subscribe(TOPIC_REQUEST, qos=1)
        log.info(f"[MQTT] Subscribed to {TOPIC_REQUEST}")
    else:
        log.error(f"[MQTT] Connection failed, rc={rc}")
        _set_state(broker_connected=False, error=f"Connection refused (rc={rc})")


def _on_disconnect(client, userdata, rc, properties=None, reasonCode=None):
    _set_state(broker_connected=False)
    if rc != 0:
        log.warning(f"[MQTT] Unexpected disconnect (rc={rc}) — paho will reconnect")


def _on_message(client, userdata, msg):
    """
    Handle incoming messages on subscribed topics.
    Currently only neosort/arm/request is subscribed; control is publish-only
    from the laptop, but we handle it here defensively.
    """
    try:
        payload = msg.payload.decode("utf-8").strip()
        topic   = msg.topic
        log.debug(f"[MQTT] ← {topic}: {payload!r}")

        if topic == TOPIC_REQUEST:
            if payload.lower() != "classify":
                log.warning(f"[MQTT] Unexpected request payload: {payload!r}")
                return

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
    """
    Publish Start or Stop on neosort/arm/control.
    Updates internal arm_running state immediately so the dashboard reflects
    it even before the arm acknowledges.

    Returns True if the message was queued, False if broker not connected.
    """
    if command not in ("Start", "Stop"):
        raise ValueError(f"command must be 'Start' or 'Stop', got {command!r}")

    if _client is None:
        log.error("[MQTT] publish_control called before start()")
        return False

    result = _client.publish(TOPIC_CONTROL, command, qos=1)
    if result.rc == mqtt.MQTT_ERR_SUCCESS:
        running = command == "Start"
        _set_state(arm_running=running)
        log.info(f"[MQTT] → {TOPIC_CONTROL}: {command} (arm_running={running})")
        return True
    else:
        log.error(f"[MQTT] Failed to publish control: rc={result.rc}")
        return False


# ── Startup ────────────────────────────────────────────────────────────────────

def start(camera_stream: Optional[CameraStream] = None) -> None:
    """
    Initialise and connect the MQTT client in a background thread.
    Call once from main.py at application startup.

    Args:
        camera_stream: The running CameraStream instance from main.py.
                       Pass None only if the camera is unavailable (the bridge
                       will still function but all classify results will be UNKNOWN).
    """
    global _camera, _client

    _camera = camera_stream

    _client = mqtt.Client(
        client_id="neosort-laptop",
        protocol=mqtt.MQTTv5,
    )
    _client.on_connect    = _on_connect
    _client.on_disconnect = _on_disconnect
    _client.on_message    = _on_message

    # Start the paho network loop in its own daemon thread
    _client.loop_start()

    # Connect with automatic reconnect
    _client.reconnect_delay_set(min_delay=1, max_delay=MAX_RECONNECT_S)

    def _connect_worker():
        delay = 1
        while True:
            try:
                log.info(f"[MQTT] Connecting to {BROKER_HOST}:{BROKER_PORT} …")
                _client.connect(BROKER_HOST, BROKER_PORT, keepalive=KEEPALIVE_S)
                break   # paho loop_start handles reconnects from here
            except OSError as e:
                log.warning(f"[MQTT] Broker not reachable ({e}) — retry in {delay}s")
                _set_state(error=f"Broker unreachable: {e}")
                time.sleep(delay)
                delay = min(delay * 2, MAX_RECONNECT_S)

    t = threading.Thread(target=_connect_worker, daemon=True, name="mqtt-connect")
    t.start()
    log.info("[MQTT] Bridge started (connecting in background …)")
