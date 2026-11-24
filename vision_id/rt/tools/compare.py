"""Run the Python detector (pi_niebo, flow and motion compensation off) on a recording and
compare it frame by frame with a ledrx_rec --dump file.

    python3 rt/tools/compare.py REC_DIR CPP_FRAMES.jsonl [--chip-hz 20] [--py-dump py.jsonl]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from detector import PRESETS, LedIdReceiver, ReceiverConfig  # noqa: E402

STATION = {"flow": False, "motion_comp": False}


def run_python(rec: Path, chip_hz: float):
    cfg = ReceiverConfig(chip_hz=chip_hz)
    for k, v in {**PRESETS["pi_niebo"], **STATION}.items():
        setattr(cfg, k, v)
    rx = LedIdReceiver(cfg)
    cap = cv2.VideoCapture(str(rec / "raw.avi"), cv2.CAP_OPENCV_MJPEG)  # libjpeg, same pixels as ledrx_rec
    ts = np.load(rec / "ts.npy")
    frames, spent = [], 0.0
    for i, t in enumerate(ts):
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        drones = rx.process(frame, float(t - ts[0]))
        spent += time.perf_counter() - t0
        frames.append({"i": i, "tracks": len(rx.tracks),
                       "drones": [[d.drone_id, d.x, d.y, d.confirmed] for d in drones],
                       "tr": [[t.tid, t.x, t.y, -1 if t.drone_id is None else t.drone_id] for t in rx.tracks]})
    return frames, spent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rec")
    ap.add_argument("cpp")
    ap.add_argument("--chip-hz", type=float, default=20.0)
    ap.add_argument("--py-dump")
    args = ap.parse_args()
    py, spent = run_python(Path(args.rec), args.chip_hz)
    if args.py_dump:
        Path(args.py_dump).write_text("".join(json.dumps(f) + "\n" for f in py))
    cpp = [json.loads(line) for line in Path(args.cpp).read_text().splitlines()]

    n = min(len(py), len(cpp))
    same_ids = same_tracks = 0
    max_dxy = 0.0
    first_diff = None
    for a, b in zip(py[:n], cpp[:n]):
        ida = {(d[0], bool(d[3])) for d in a["drones"]}
        idb = {(d[0], bool(d[3])) for d in b["drones"]}
        same_ids += ida == idb
        ta = {t[0]: t for t in a["tr"]}
        tb = {t[0]: t for t in b["tr"]}
        if set(ta) == set(tb) and all(ta[k][3] == tb[k][3] for k in ta):
            same_tracks += 1
            for k in ta:
                max_dxy = max(max_dxy, abs(ta[k][1] - tb[k][1]), abs(ta[k][2] - tb[k][2]))
        elif first_diff is None:
            first_diff = (a["i"], sorted(ta.values()), sorted(tb.values()))
    print(f"python: {n / spent:.1f} fps ({1000 * spent / n:.2f} ms/frame)")
    print(f"frames: {n}, same drone IDs: {same_ids}, same tracks and track IDs: {same_tracks}, "
          f"max track position diff: {max_dxy:.2e} px")
    if first_diff:
        print("first track difference at frame", first_diff[0], "\n  python:", first_diff[1], "\n  c++:   ", first_diff[2])


if __name__ == "__main__":
    main()
