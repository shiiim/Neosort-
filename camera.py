"""
NeoSort - Server-side camera stream.
Uses OpenCV VideoCapture in a background thread to continuously read frames.
Step 3.2: Auto-reconnection — if the camera disconnects (USB unplug, Pi reboot),
          the background thread waits 2 seconds then tries to reopen it.
"""

import cv2
import threading
import time
from typing import Optional
import numpy as np

RECONNECT_DELAY_S = 2.0    # seconds to wait between reconnect attempts


class CameraStream:
    def __init__(self, camera_index=0):
        self.camera_index = camera_index
        self.cap: Optional[cv2.VideoCapture] = None
        self.frame: Optional[np.ndarray] = None
        self.lock = threading.Lock()
        self.running = False
        self.thread: Optional[threading.Thread] = None

    def start(self):
        """Start the camera capture thread."""
        if self.running:
            return
        self.cap = cv2.VideoCapture(self.camera_index)
        if not self.cap.isOpened():
            raise RuntimeError(f"Could not open camera index {self.camera_index}")
        self.running = True
        self.thread = threading.Thread(target=self._update, daemon=True)
        self.thread.start()

    def _try_open(self) -> bool:
        """(Re)open the capture device. Returns True on success."""
        if self.cap:
            self.cap.release()
        self.cap = cv2.VideoCapture(self.camera_index)
        return self.cap.isOpened()

    def _update(self):
        """
        Step 3.2 — Continuously read frames.
        On read failure, wait RECONNECT_DELAY_S then attempt to reopen.
        This handles USB webcam disconnects and Pi camera restarts.
        """
        consecutive_failures = 0

        while self.running:
            ret, frame = self.cap.read()

            if ret:
                consecutive_failures = 0
                with self.lock:
                    self.frame = frame
                time.sleep(0.033)   # ~30 FPS cap
            else:
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    # Camera dropped — try to reconnect
                    print(f"[Camera] Read failed {consecutive_failures}× — "
                          f"reconnecting in {RECONNECT_DELAY_S}s ...")
                    time.sleep(RECONNECT_DELAY_S)
                    if self._try_open():
                        print("[Camera] Reconnected successfully.")
                        consecutive_failures = 0
                    else:
                        print("[Camera] Reconnect failed — will retry.")
                else:
                    time.sleep(0.05)   # short pause before retry

    def get_frame(self) -> Optional[np.ndarray]:
        """Return a copy of the latest frame (None if camera not ready)."""
        with self.lock:
            if self.frame is None:
                return None
            return self.frame.copy()

    def encode_jpeg(self, quality=85) -> Optional[bytes]:
        """Encode the latest frame as JPEG bytes."""
        frame = self.get_frame()
        if frame is None:
            return None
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