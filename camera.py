"""
NeoSort - Server-side camera stream.
Uses OpenCV VideoCapture in a background thread to continuously read frames.
Auto-reconnection: if the camera disconnects (USB unplug, Pi reboot, backend
crash), the background thread waits 2 s then tries to reopen it.
"""

import cv2
import threading
import time
from typing import Optional
import numpy as np

RECONNECT_DELAY_S = 2.0   # seconds to wait between reconnect attempts


def _open_capture(index: int) -> cv2.VideoCapture:
    """
    Open the camera with the most reliable backend for the platform.
    On Windows, DirectShow (CAP_DSHOW) is far more stable than the default
    MSMF backend, which throws MF_E_HW_MFT_FAILED_START_STREAMING
    (error -1072875772) on many USB webcams.
    """
    import sys
    backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY

    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        # Last-ditch fallback: let OpenCV pick whatever works.
        cap.release()
        cap = cv2.VideoCapture(index)

    if cap.isOpened():
        # Ask for a common, well-supported format. Ignore failures — many
        # cameras silently ignore some of these and just return what they want.
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
        cap.set(cv2.CAP_PROP_FPS, 30)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

    return cap


class CameraStream:
    def __init__(self, camera_index=0):
        self.camera_index = camera_index
        self.cap: Optional[cv2.VideoCapture] = None
        self.frame: Optional[np.ndarray] = None
        self.jpeg_bytes: Optional[bytes] = None
        self.lock = threading.Lock()
        self.running = False
        self.thread: Optional[threading.Thread] = None

    def start(self):
        """Start the camera capture thread with automatic index fallback."""
        if self.running:
            return

        # Prioritize requested index, then fall back to standard alternates (1, 0)
        indices_to_try = [self.camera_index]
        for alt in (1, 0):
            if alt not in indices_to_try:
                indices_to_try.append(alt)

        opened_cap = None
        actual_index = self.camera_index
        for idx in indices_to_try:
            cap = _open_capture(idx)
            if cap.isOpened():
                ret, test_frame = cap.read()
                if ret and test_frame is not None:
                    opened_cap = cap
                    actual_index = idx
                    break
                cap.release()

        if opened_cap is None:
            raise RuntimeError(f"Could not open any camera (tried indices: {indices_to_try})")

        self.camera_index = actual_index
        self.cap = opened_cap

        # Diagnostic
        w   = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h   = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        print(f"[Camera] Opened index {self.camera_index} @ {w}x{h} ({fps:.0f} fps)")

        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True, name="camera")
        self.thread.start()

    def _try_open(self) -> bool:
        """(Re)open the capture device. Returns True on success."""
        if self.cap:
            self.cap.release()
        self.cap = _open_capture(self.camera_index)
        return self.cap.isOpened()

    def _update(self):
        """Continuously read frames; reconnect on repeated failure."""
        consecutive_failures = 0
        in_outage = False

        while self.running:
            if self.cap is None:
                time.sleep(RECONNECT_DELAY_S)
                if self._try_open():
                    print("[Camera] Reconnected successfully.")
                    in_outage = False
                    consecutive_failures = 0
                continue

            ret, frame = self.cap.read()

            if ret and frame is not None:
                if in_outage:
                    print("[Camera] Stream recovered.")
                    in_outage = False
                consecutive_failures = 0

                # Pre-encode JPEG once per frame to prevent CPU exhaustion on multiple clients
                enc_ok, encoded = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                jpeg_data = encoded.tobytes() if enc_ok else None

                with self.lock:
                    self.frame = frame
                    if jpeg_data:
                        self.jpeg_bytes = jpeg_data

                time.sleep(0.033)   # ~30 FPS cap
            else:
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    if not in_outage:
                        print("[Camera] Read failing repeatedly — reconnecting ...")
                        in_outage = True
                    time.sleep(RECONNECT_DELAY_S)
                    if self._try_open():
                        print("[Camera] Reconnected successfully.")
                        in_outage = False
                        consecutive_failures = 0
                else:
                    time.sleep(0.05)

    def get_frame(self) -> Optional[np.ndarray]:
        """Return a copy of the latest frame (None if camera not ready)."""
        with self.lock:
            if self.frame is None:
                return None
            return self.frame.copy()

    def encode_jpeg(self, quality=80) -> Optional[bytes]:
        """Return latest pre-encoded JPEG bytes (or re-encode if custom quality)."""
        with self.lock:
            if quality == 80 and self.jpeg_bytes is not None:
                return self.jpeg_bytes
            frame = self.frame
            if frame is None:
                return self.jpeg_bytes

        ret, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ret:
            return None
        return jpeg.tobytes()

    def stop(self):
        """Stop the capture thread and release the camera."""
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)
        if self.cap:
            self.cap.release()
            self.cap = None