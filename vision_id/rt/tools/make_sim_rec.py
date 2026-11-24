"""Synthetic station recording (raw.avi + ts.npy + info.json) for testing without the camera.

    python3 rt/tools/make_sim_rec.py OUT_DIR [--seconds 15] [--id 5] [--seed 1]

1332x990 @ 60 fps like the Pi station with 250 us exposure: dark blue sky, small red/green
LEDs blinking the ID code at 20 Hz and moving, plus a steady lamp, a randomly flickering
light and sensor noise.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from protocol import encode_frame  # noqa: E402

W, H, FPS = 1332, 990, 60.0
EXPOSURE_MS = 0.25


def led_on(chips, chip_ms, phase_ms, t_ms):
    return chips[int(((t_ms + phase_ms) // chip_ms) % len(chips))]


def blob(img, x, y, color, sigma, gain):
    r = int(4 * sigma + 2)
    x0, y0 = max(int(x) - r, 0), max(int(y) - r, 0)
    x1, y1 = min(int(x) + r + 1, W), min(int(y) + r + 1, H)
    if x1 <= x0 or y1 <= y0:
        return
    gy, gx = np.mgrid[y0:y1, x0:x1]
    g = np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / (2 * sigma ** 2)) * gain
    img[y0:y1, x0:x1] += g[..., None] * np.array(color, np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seconds", type=float, default=15.0)
    ap.add_argument("--id", type=int, default=5)
    ap.add_argument("--chip-hz", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--auto-exposure", action="store_true",
                    help="add a warm wall and slowly vary the whole image brightness")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    nrng = np.random.default_rng(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    chips = encode_frame(args.id)
    chip_ms = 1000.0 / args.chip_hz * rng.uniform(0.995, 1.005)
    phase = rng.uniform(0, len(chips) * chip_ms)
    leds = [((40, 40, 255), (-14, -6)), ((40, 255, 60), (14, -6)), ((40, 40, 255), (-14, 8)), ((40, 255, 60), (14, 8))]

    sky = np.zeros((H, W, 3), np.float32)
    sky[..., 0] = np.linspace(14, 26, H)[:, None]
    sky[..., 1] = np.linspace(5, 9, H)[:, None]
    sky[..., 2] = np.linspace(2, 4, H)[:, None]

    if args.auto_exposure:
        sky[600:, :500] = (30, 70, 110)
    n = int(args.seconds * FPS)
    ts = np.cumsum(np.r_[0, nrng.normal(1000 / FPS, 0.05, n - 1)])
    writer = cv2.VideoWriter(str(out / "raw.avi"), cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H))
    flicker_on = False
    for i, t in enumerate(ts):
        img = sky.copy()
        cx = W / 2 + 330 * math.sin(2 * math.pi * t / 7000)
        cy = H / 2 + 160 * math.sin(2 * math.pi * t / 4300)
        scale = 1.0 + 0.4 * math.sin(2 * math.pi * t / 9000)
        lit = led_on(chips, chip_ms, phase, t) + led_on(chips, chip_ms, phase, t + EXPOSURE_MS)
        for k, (color, (dx, dy)) in enumerate(leds):
            if lit and not (k == 3 and 5000 < t < 7000):
                blob(img, cx + dx * scale, cy + dy * scale, color, 1.1, 0.9 * lit / 2)
        blob(img, 180, 160, (120, 200, 255), 2.0, 1.0)
        if rng.random() < 0.15:
            flicker_on = not flicker_on
        if flicker_on:
            blob(img, 1100, 780, (60, 150, 255), 1.5, 1.0)
        if args.auto_exposure:
            img *= 1.0 + 0.15 * math.sin(2 * math.pi * t / 3000)
        img += nrng.normal(0, 2.0, img.shape).astype(np.float32)
        writer.write(np.clip(img, 0, 255).astype(np.uint8))
    writer.release()
    np.save(out / "ts.npy", ts)
    info = {"size": [W, H], "fps_set": FPS, "frames": n, "arduino": f"ID={args.id} HZ={args.chip_hz:g} (synthetic)"}
    (out / "info.json").write_text(json.dumps(info, indent=1))
    print(out)


if __name__ == "__main__":
    main()
