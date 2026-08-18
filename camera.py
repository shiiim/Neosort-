"""
NeoSort - Server-side camera stream for remote viewing and frame capture.
Uses OpenCV VideoCapture in a background thread to continuously read frames.
"""

import cv2
import threading
import time
from typing import Optional
import numpy as np


class CameraStream:
    def __init__(self, camera_index=0):
        self.camera_index = camera_index
        self.cap = None
        self.frame: Optional[np.ndarray] = None
        self.lock = threading.Lock()
        self.running = False
        self.thread = None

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

    def _update(self):
        """Continuously read frames from the camera."""
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.frame = frame
            time.sleep(0.03)  # ~33 ms → ~30 FPS

    def get_frame(self) -> Optional[np.ndarray]:
        """Return a copy of the latest frame."""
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
            self.thread.join(timeout=1)
        if self.cap:
            self.cap.release()