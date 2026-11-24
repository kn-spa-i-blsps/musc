# rt: real-time LED ID receiver in C++

A C++ port of `detector.LedIdReceiver` + `protocol.TemplateDecoder` with the settings the Pi
station uses (`--preset pi_niebo`, optical flow and motion compensation off). It produces the
same tracks and IDs as the Python code frame by frame; see `tools/compare.py`.

On a Raspberry Pi 5 with the IMX477 at 1332x990, 60 fps:

| | per frame | load at 60 fps |
|---|---|---|
| Python `detector.py` | 25-34 ms | does not keep up (~30-40 fps max) |
| C++ detector | 3.5 ms | 21% of one core |
| `live.py`: camera + Python + C++ detector | | 31% of one core (~8% of the CPU) |
| JPEG decoding of recordings (`ledrx_rec` only) | 4.6 ms | 30% of one core |

Nearly all of the detector time is spent in the full-image passes (colour map, frame
difference, blur, blink energy). They run as a single NEON pass over rows. Tracking and code
matching take well under 0.1 ms.

## Build (on the Pi)

```bash
sudo apt install build-essential libturbojpeg0-dev pybind11-dev python3-dev
make            # build/ledrx_rec
make python     # build/ledrx.cpython-*.so for live.py
```

It builds on macOS too (`brew install jpeg-turbo`, `make CXX=clang++`).

## Use

Decode a station recording (`raw.avi` + `ts.npy` + `info.json`). Results go to
`result_rt.json`. Add `--pace` to feed frames at their recorded times, the way a camera would:

```bash
build/ledrx_rec ~/recordings/03_ruch --pace
```

Live from the camera (stop `station.py` first, since only one program can open the camera):

```bash
python3 live.py --seconds 30
```

Every session is saved to `~/recordings/live_<time>/`. It holds the last `--keep` seconds of raw
video in the station format, so `ledrx_rec` can replay it, plus `log.jsonl` with each frame's
result.

From Python:

```python
import ledrx
rx = ledrx.Receiver(chip_hz=20)
drones = rx.process(bgr_frame, ts_ms)   # HxWx3 uint8, padded rows are fine
```

## Checking against Python

```bash
build/ledrx_rec REC --dump cpp.jsonl
python3 tools/compare.py REC cpp.jsonl
```

`compare.py` reads the video with `cv2.CAP_OPENCV_MJPEG` (libjpeg, the same as `ledrx_rec`).
The default ffmpeg backend decodes MJPEG with different chroma upsampling, up to 36 levels
apart on small coloured LEDs, which is enough to move a track onto the neighbouring LED.

`tools/make_sim_rec.py` writes a synthetic 1332x990 @ 60 fps recording for testing without the camera.

## Not ported

Optical flow, phase-correlation motion compensation, `core_lock`, `envelope` decoding,
resizing (`proc_width` smaller than the frame), colours other than `nonblue`, and the
`roi` argument. None of them are used by the station settings.
