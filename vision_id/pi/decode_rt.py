"""
Decode a station recording with the C++ receiver (~/vision_id_rt), with and without the FC gyro.
The LED signal is the pixel brightness (FEATURE below), not the receiver's built-in max(R,G)-B.

    python3 decode_rt.py ~/recordings/07_fc_calib

Gyro rotation per frame comes from gyro.npy and ~/vision_id_rt/fc_mount.json (fc_calib.py --save).
Writes the same files as decode_rec.py (result.json, overlay.mjpg + overlay_idx.npy from the FC run,
progress.json); result.json also holds "bez_fc" with the run without gyro, for comparison.
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

RT = Path.home() / "vision_id_rt"
sys.path.insert(0, str(RT / "build"))
sys.path.insert(0, str(RT))
import ledrx  # noqa: E402
from fc_check import parse_mount  # noqa: E402
from overlay import draw  # noqa: E402

# "jasnosc": LED signal = max(R,G,B) (far LEDs look almost white); "nie-niebieskie": max(R,G)-B
FEATURE = "jasnosc"


def cam_rotations(d: Path, ts: np.ndarray):
    """Camera rotation since the previous frame (camera axes, rad), or None without FC data."""
    cal_file = RT / "fc_mount.json"
    if not (d / "gyro.npy").exists() or not cal_file.exists():
        return None, None
    cal = json.loads(cal_file.read_text())
    g = np.load(d / "gyro.npy")
    if len(g) < 10:
        return None, None
    tg = g[:, 0]
    cum = np.vstack([np.zeros(3), np.cumsum(0.5 * (g[1:, 1:4] + g[:-1, 1:4]) * np.diff(tg)[:, None], 0)])
    cum *= np.pi / 180 / 1000 * cal["gyro_scale"]
    c = np.stack([np.interp(ts - cal["latency_ms"], tg, cum[:, k]) for k in range(3)], 1)
    rot = (c[1:] - c[:-1]) @ np.array(parse_mount(cal["mount"])).reshape(3, 3).T
    return [None] + [list(map(float, r)) for r in rot], cal


def as_feature(frame):
    """The C++ receiver computes max(R,G)-B; with B=0 and R=G=max(R,G,B) that is the brightness."""
    if FEATURE != "jasnosc":
        return frame
    b, g, r = cv2.split(frame)
    m = cv2.max(cv2.max(b, g), r)
    return cv2.merge([np.zeros_like(m), m, m])


def run(d: Path, ts: np.ndarray, rots, progress):
    """One pass over the video: receiver with FC rotation (+ overlay) and, with FC data, one without."""
    rx = ledrx.Receiver(20.0)
    rx_no_fc = ledrx.Receiver(20.0) if rots else None
    cap = cv2.VideoCapture(str(d / "raw.avi"), cv2.CAP_OPENCV_MJPEG)
    ids, ids_no_fc, idx = [], [], []
    out = open(d / "overlay.mjpg", "wb")
    for i, t in enumerate(ts):
        ok, frame = cap.read()
        if not ok:
            break
        feat = as_feature(frame)
        drones = rx.process(feat, float(t), rots[i] if rots else None)
        ids.append({dr.drone_id for dr in drones if dr.drone_id is not None})
        if rx_no_fc:
            ids_no_fc.append({dr.drone_id for dr in rx_no_fc.process(feat, float(t), None) if dr.drone_id is not None})
        if i % 2 == 0:
            jpg = cv2.imencode(".jpg", draw(frame, rx, drones, t), [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes()
            idx.append((out.tell(), float(t)))
            out.write(jpg)
        if i % 30 == 0:
            progress(i)
    out.close()
    np.save(d / "overlay_idx.npy", np.array(idx))
    return ids, ids_no_fc


def summary(ids, ts, true_id):
    cnt = Counter(x for s in ids for x in s)
    main = true_id if true_id is not None else (cnt.most_common(1)[0][0] if cnt else None)
    hit = np.array([main in s for s in ids]) if main is not None else np.zeros(len(ids), bool)
    first = int(np.argmax(hit)) if hit.any() else None
    after = len(hit) - first if first is not None else 0
    per_sec = {}
    for t, h in zip(ts, hit):
        ps = per_sec.setdefault(str(int(t // 1000)), {"klatek": 0, "z_id": 0})
        ps["klatek"] += 1
        ps["z_id"] += int(h)
    return {
        "nadajnik_id": main,
        "pierwsze_id_s": None if first is None else round(float(ts[first]) / 1000, 2),
        "klatki_z_id_po_pierwszym": [int(hit[first:].sum()) if first is not None else 0, after],
        "procent": round(100 * float(hit[first:].mean()), 1) if first is not None else None,
        "falszywe_id": {str(k): v for k, v in cnt.items() if k != main},
        "sekundy": per_sec,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    d = Path(ap.parse_args().dir)
    info = json.loads((d / "info.json").read_text()) if (d / "info.json").exists() else {}
    m = re.search(r"ID=(\d+)", info.get("arduino") or "")
    true_id = int(m.group(1)) if m else None
    ts = np.load(d / "ts.npy").astype(float)
    ts -= ts[0]
    n = len(ts)
    rots, cal = cam_rotations(d, ts)

    def progress(i):
        (d / "progress.json").write_text(json.dumps({"klatka": i, "z": n}))

    ids, ids_no_fc = run(d, ts, rots, progress)
    res = summary(ids, ts, true_id)
    res["klatek"] = n
    if rots:
        no_fc = summary(ids_no_fc, ts, true_id)
        res["bez_fc"] = {k: no_fc[k] for k in ("pierwsze_id_s", "procent", "klatki_z_id_po_pierwszym")}
        res["ustawienia"] = f"C++ z FC ({cal['mount']}, opóźnienie {cal['latency_ms']:g} ms), cecha {FEATURE}"
    else:
        res["ustawienia"] = f"C++ bez FC (brak gyro.npy), cecha {FEATURE}"
    (d / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    (d / "progress.json").write_text(json.dumps({"klatka": n, "z": n}))
    (d / "wynik.mp4").unlink(missing_ok=True)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
