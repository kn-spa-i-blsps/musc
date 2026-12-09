"""
Fit how the flight controller is mounted relative to the camera, from a station recording.

    python3 fc_calib.py ~/recordings/06_kalibracja [--save]

The recording needs still LEDs in view while the camera (with the FC) turns left/right, up/down
and around the lens axis. LED blobs give the image motion between frames, gyro.npy the FC
rotation over the same interval; the fit finds the right-angle mounting, gyro scale and latency.
Turn the camera about itself: sideways motion near the LEDs looks like extra rotation.
--save writes ~/vision_id_rt/fc_mount.json (read by live.py --fc).
"""

import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

MOUNT_FILE = Path.home() / "vision_id_rt" / "fc_mount.json"
AXES = ("roll", "pitch", "yaw")


def led_blobs(path: Path, thr: int = 40, keep: int = 4):
    cap = cv2.VideoCapture(str(path))
    out = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        b, g, r = cv2.split(f.astype(np.int16))
        nb = np.clip(np.maximum(r, g) - b, 0, 255).astype(np.uint8)
        n, _, st, cen = cv2.connectedComponentsWithStats((nb > thr).astype(np.uint8))
        bl = sorted(((st[k, 4], cen[k][0], cen[k][1]) for k in range(1, n) if st[k, 4] >= 3), reverse=True)
        out.append(np.array([(x, y) for _, x, y in bl[:keep]]).reshape(-1, 2))
        h, w = f.shape[:2]
    return out, w, h


def match_shifts(blobs, max_px: float = 100.0):
    """(frame, u_mid, v_mid, du, dv) for blobs whose nearest blob in the previous frame is unambiguous."""
    rows = []
    for i in range(1, len(blobs)):
        a, b = blobs[i - 1], blobs[i]
        if not len(a) or not len(b):
            continue
        for x, y in b:
            d = np.hypot(a[:, 0] - x, a[:, 1] - y)
            k = np.argsort(d)
            if d[k[0]] > max_px or (len(k) > 1 and d[k[0]] > 0.5 * d[k[1]]):
                continue
            px, py = a[k[0]]
            rows.append((i, (x + px) / 2, (y + py) / 2, x - px, y - py))
    return np.array(rows).reshape(-1, 5)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--hfov", type=float, default=65.0, help="must match live.py --hfov")
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--min-corr", type=float, default=0.8)
    args = ap.parse_args()
    d = Path(args.dir)
    ts = np.load(d / "ts.npy")
    ts = ts - ts[0]
    gyro = np.load(d / "gyro.npy")
    blobs, w, h = led_blobs(d / "raw.avi")
    fx = (w / 2) / np.tan(np.radians(args.hfov) / 2)
    rows = match_shifts(blobs)
    if len(rows) < 100:
        raise SystemExit(f"only {len(rows)} LED shifts: keep still LEDs in view while moving the camera")

    tg = gyro[:, 0]
    cum = np.vstack([np.zeros(3), np.cumsum(0.5 * (gyro[1:, 1:4] + gyro[:-1, 1:4]) * np.diff(tg)[:, None], 0)])
    cum *= np.pi / 180 / 1000  # raw as deg/s, ms -> rad
    fi = rows[:, 0].astype(int)
    u, v = rows[:, 1] - w / 2, rows[:, 2] - h / 2
    y = np.concatenate([rows[:, 3], rows[:, 4]])

    def rot(lag):
        c = lambda t: np.stack([np.interp(t, tg, cum[:, k]) for k in range(3)], 1)
        return c(ts[fi] - lag) - c(ts[fi - 1] - lag)

    def design(g):
        z = np.zeros_like(g)
        # small rotation of the camera (cx, cy, cz) = A @ g moves a point at (u, v) by
        # du = -fx*cy + v*cz, dv = fx*cx - u*cz
        return np.vstack([np.hstack([z, -fx * g, v[:, None] * g]), np.hstack([fx * g, z, -u[:, None] * g])])

    def fit(x):
        keep = np.ones(len(y), bool)
        for _ in range(4):
            a = np.linalg.lstsq(x[keep], y[keep], rcond=None)[0]
            e = np.abs(y - x @ a)
            keep = e < max(2.0, np.percentile(e, 85))
        return a, keep

    def corr(p, keep):
        return float(np.dot(p[keep], y[keep]) / np.sqrt(np.dot(p[keep], p[keep]) * np.dot(y[keep], y[keep])))

    mounts = []
    for ax, ay in itertools.permutations(range(3), 2):
        for sx, sy in itertools.product((1, -1), repeat=2):
            ex, ey = np.eye(3)[ax] * sx, np.eye(3)[ay] * sy
            mounts.append(np.array([ex, ey, np.cross(ex, ey)]))
    best = None
    for lag in range(-60, 61, 2):
        x = design(rot(lag))
        for m in mounts:
            p = x @ m.ravel()
            k = np.dot(p, y) / np.dot(p, p)
            if k <= 0:
                continue
            err = np.median(np.abs(y - k * p))
            if best is None or err < best[0]:
                best = (err, lag, m, p)
    _, lag, rmat, p = best
    keep = np.abs(y - np.dot(p, y) / np.dot(p, p) * p) < max(2.0, np.percentile(np.abs(y), 95))
    scale = float(np.dot(p[keep], y[keep]) / np.dot(p[keep], p[keep]))
    c_rot = corr(p, keep)
    mount_str = ",".join(f"{n}={'+' if row[np.argmax(np.abs(row))] > 0 else '-'}{AXES[np.argmax(np.abs(row))]}"
                         for n, row in zip("xyz", rmat))
    a_free, keep_free = fit(design(rot(lag)))
    c_free = corr(design(rot(lag)) @ a_free, keep_free)

    g_rec = gyro[(tg > 0) & (tg < ts[-1]), 1:4] * 0.061
    cam_rate = np.abs(g_rec @ rmat.T).mean(0)
    old = json.loads(MOUNT_FILE.read_text()) if MOUNT_FILE.exists() else None

    print(f"LED shifts {len(rows)} (inliers {keep.mean():.0%}), image motion rms {np.sqrt(np.mean(y ** 2)):.1f} px/frame")
    print(f"mean camera turn rate x/y/z {cam_rate.round(1)} deg/s  (x=up/down, y=left/right, z=around lens)")
    print(f"mount {mount_str}: corr {c_rot:.3f}, scale {scale:.4g}, latency {lag} ms")
    rms = lambda q: np.sqrt(np.mean(q[keep] ** 2))
    print(f"  image motion {rms(y):.1f} px/frame -> after gyro compensation {rms(y - scale * p):.1f}")
    print(f"  (free 3x3 fit corr {c_free:.3f}; a big gap means the camera also moved sideways or LEDs were close)")
    if old:
        print(f"current fc_mount.json: {old.get('mount')} scale {old.get('gyro_scale')}")

    if args.save:
        if c_rot < args.min_corr:
            raise SystemExit(f"not saved: corr {c_rot:.3f} < {args.min_corr}")
        MOUNT_FILE.write_text(json.dumps({
            "mount": mount_str, "latency_ms": float(lag),
            "gyro_scale": scale, "corr": round(c_rot, 3), "hfov": args.hfov, "source": str(d)}, indent=1))
        print(f"saved to {MOUNT_FILE}")


if __name__ == "__main__":
    main()
