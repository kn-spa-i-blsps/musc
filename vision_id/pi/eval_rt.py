"""
Score the C++ receiver on station recordings (raw.avi, ts.npy, gyro.npy), one process per clip.

    python pi/eval_rt.py recordings/pi_tosia_20261207/*/ [--cfg '{"kf_accel": 0.003}'] [--video OUT_DIR]

Needs the ledrx module: make -C rt_kh python.

The FC calibration is read from fc_mount.json next to the clips (or in --cal).
Per clip: share of all frames with the drone ID, first ID time, share after the first ID, other IDs.
"""

import argparse
import importlib
import json
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from overlay import draw

MOUNTS = {"roll": 0, "pitch": 1, "yaw": 2}


def mount_matrix(text: str) -> np.ndarray:
    m = np.zeros((3, 3))
    for part in text.split(","):
        cam, fc = part.split("=")
        m["xyz".index(cam.strip()), MOUNTS[fc.strip().lstrip("+-")]] = -1.0 if fc.strip().startswith("-") else 1.0
    return m


def cam_rotations(d: Path, ts: np.ndarray, cal: dict):
    g = np.load(d / "gyro.npy")
    tg = g[:, 0]
    cum = np.vstack([np.zeros(3), np.cumsum(0.5 * (g[1:, 1:4] + g[:-1, 1:4]) * np.diff(tg)[:, None], 0)])
    cum *= np.pi / 180 / 1000 * cal["gyro_scale"]
    c = np.stack([np.interp(ts - cal["latency_ms"], tg, cum[:, k]) for k in range(3)], 1)
    return [None] + [list(map(float, r)) for r in (c[1:] - c[:-1]) @ mount_matrix(cal["mount"]).T]


def brightness(frame):
    b, g, r = cv2.split(frame)
    m = cv2.max(cv2.max(b, g), r)
    return cv2.merge([np.zeros_like(m), m, m])


def score(args) -> dict:
    d, rt, cal_path, gyro, feature, true_id, cfg, video_dir = args
    sys.path.insert(0, rt)
    ledrx = importlib.import_module("ledrx")
    d = Path(d)
    ts = np.load(d / "ts.npy").astype(float)
    ts -= ts[0]
    rots = cam_rotations(d, ts, json.loads(Path(cal_path).read_text())) if gyro else None
    c = ledrx.Config()
    for k, v in cfg.items():
        setattr(c, k, v)
    rx = ledrx.Receiver(c)
    cap = cv2.VideoCapture(str(d / "raw.avi"), cv2.CAP_OPENCV_MJPEG)
    ids, ff = [], None
    for i, t in enumerate(ts):
        ok, frame = cap.read()
        if not ok:
            break
        f = brightness(frame) if feature == "brightness" else frame
        drones = rx.process(f, float(t), rots[i] if rots else None)
        ids.append({x.drone_id for x in drones if x.drone_id is not None})
        if video_dir:
            img = draw(frame, rx, drones, t)
            if ff is None:
                ff = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                       "-s", f"{img.shape[1]}x{img.shape[0]}", "-r", "60", "-i", "-",
                                       "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-c:v", "libx264", "-crf", "23",
                                       "-pix_fmt", "yuv420p", str(Path(video_dir) / f"{d.name}.mp4")],
                                      stdin=subprocess.PIPE)
            ff.stdin.write(img.tobytes())
    if ff:
        ff.stdin.close()
        ff.wait()
    cnt = Counter(x for s in ids for x in s)
    hit = np.array([true_id in s for s in ids])
    first = int(np.argmax(hit)) if hit.any() else None
    return {"clip": d.name, "frames": len(ids), "pct": 100 * hit.mean(),
            "first_s": ts[first] / 1000 if first is not None else None,
            "pct_after": 100 * hit[first:].mean() if first is not None else 0.0,
            "other": {k: v for k, v in cnt.items() if k != true_id}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clips", nargs="+")
    ap.add_argument("--rt", default=str(Path(__file__).resolve().parents[1] / "rt_kh" / "build"))
    ap.add_argument("--cal", help="fc_mount.json (default: next to each clip)")
    ap.add_argument("--no-gyro", action="store_true")
    ap.add_argument("--feature", choices=["brightness", "nonblue"], default="brightness")
    ap.add_argument("--id", type=int, default=5)
    ap.add_argument("--video", metavar="DIR", help="also write <clip>.mp4 with the decoder overlay here")
    ap.add_argument("--cfg", default="{}", help='ledrx.Config fields as JSON, e.g. \'{"snap_px": 8}\'')
    a = ap.parse_args()
    clips = [Path(c) for c in a.clips if (Path(c) / "raw.avi").exists() and (Path(c) / "gyro.npy").exists()]
    if a.video:
        Path(a.video).mkdir(parents=True, exist_ok=True)
    jobs = [(str(c), a.rt, a.cal or str(c.parent / "fc_mount.json"), not a.no_gyro, a.feature, a.id, json.loads(a.cfg), a.video)
            for c in clips]
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(score, jobs))
    for r in res:
        first = f"{r['first_s']:5.2f} s" if r["first_s"] is not None else "   -   "
        other = f"  other IDs {r['other']}" if r["other"] else ""
        print(f"{r['clip']:28s} {r['pct']:5.1f}%  first {first}  after first {r['pct_after']:5.1f}%{other}")
    print(f"{'MEAN':28s} {np.mean([r['pct'] for r in res]):5.1f}%")


if __name__ == "__main__":
    main()
