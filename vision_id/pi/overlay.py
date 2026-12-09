"""Decoder overlay for one frame: tracks, constellations and drones of a ledrx.Receiver."""

import cv2
import numpy as np

OUT_W = 666
GAMMA = np.array([min(255, int(255 * (i / 255) ** 0.45)) for i in range(256)], np.uint8)
GROUP_COLORS = [(255, 128, 0), (255, 0, 255), (0, 128, 255), (128, 255, 0), (255, 255, 0)]


def draw(frame, rx, drones, t_ms):
    s = OUT_W / frame.shape[1]
    img = cv2.LUT(cv2.resize(frame, (OUT_W, int(frame.shape[0] * s)), interpolation=cv2.INTER_AREA), GAMMA)
    tracks = rx.tracks()
    for t in tracks:
        if t["drone_id"] is None and t["contrast"] < 6:
            continue
        color = (0, 200, 255) if t["drone_id"] is None else (0, 220, 0) if t["id_confirmed"] else (0, 160, 160)
        cv2.circle(img, (int(t["x"] * s), int(t["y"] * s)), int(max(5, 2 * t["radius"] * s)), color, 1)
    pos = {t["tid"]: (int(t["x"] * s), int(t["y"] * s)) for t in tracks}
    for g in rx.constellations():
        col = GROUP_COLORS[g["gid"] % len(GROUP_COLORS)]
        pts = [pos[k] for k in g["track_ids"] if k in pos]
        for a in range(len(pts)):
            for b in range(a + 1, len(pts)):
                cv2.line(img, pts[a], pts[b], col, 1)
    for dr in drones:
        c = (int(dr.x * s), int(dr.y * s))
        r = int(max(16, dr.spread_px * s / 2 + 12))
        color = (0, 255, 0) if dr.confirmed else (0, 200, 200)
        cv2.circle(img, c, r, color, 2)
        cv2.putText(img, f"DRONE {dr.drone_id}" + ("" if dr.confirmed else "?"), (c[0] - r, c[1] + r + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    cv2.putText(img, f"t = {t_ms / 1000:5.2f} s", (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1)
    return img
