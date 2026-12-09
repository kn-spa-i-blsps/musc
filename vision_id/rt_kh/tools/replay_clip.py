"""Replay a live.py clip with its logged gyro rotation through the C++ receiver.

    python3 rt/tools/replay_clip.py CLIP_DIR [--no-gyro]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "build"))
import ledrx  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("clip")
ap.add_argument("--no-gyro", action="store_true")
args = ap.parse_args()
d = Path(args.clip)
ts = np.load(d / "ts.npy")
log = [json.loads(line) for line in (d / "log.jsonl").read_text().splitlines()]
cap = cv2.VideoCapture(str(d / "raw.avi"), cv2.CAP_OPENCV_MJPEG)
rx = ledrx.Receiver(20.0)
times, ids = [], []
for i, t in enumerate(ts):
    ok, frame = cap.read()
    if not ok:
        break
    rot = None if args.no_gyro else log[min(i, len(log) - 1)].get("cam_rot")
    t0 = time.perf_counter()
    drones = rx.process(frame, float(t), rot)
    times.append((time.perf_counter() - t0) * 1000)
    ids.append(any(dr.drone_id == 5 for dr in drones))
times = np.array(times)
print(f"{d.name}: detect median {np.median(times):.2f} ms, p90 {np.percentile(times, 90):.2f}, max {times.max():.2f}; "
      f"frames with ID 5: {100 * np.mean(ids):.0f}%")
