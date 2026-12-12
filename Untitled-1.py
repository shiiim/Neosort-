"""
Scan all camera indices 0-9 and print which ones return a real frame.
Run with the USB webcam plugged in and no other app using a camera.

Usage:
    python list_cameras.py
"""

import cv2
import sys

BACKEND = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY

print("Scanning camera indices 0-9 ...\n")

found = []
for i in range(10):
    cap = cv2.VideoCapture(i, BACKEND)
    if not cap.isOpened():
        print(f"  index {i}: not present")
        cap.release()
        continue

    # Try to read a frame — some devices open but never deliver.
    ok, frame = cap.read()
    if ok and frame is not None:
        h, w = frame.shape[:2]
        print(f"  index {i}: OK   {w}x{h}")
        found.append((i, w, h))
    else:
        print(f"  index {i}: opened but no frame")

    cap.release()

print()
if not found:
    print("No cameras found. Check:")
    print("  - USB webcam is plugged in")
    print("  - No other app (Teams / Zoom / Camera / OBS) is using it")
    print("  - Try a different USB cable / port")
else:
    print(f"Usable indices: {[i for i, _, _ in found]}")
    print("The higher-resolution one is usually your USB webcam.")