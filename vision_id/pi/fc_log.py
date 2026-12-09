"""
Flight controller logger (Betaflight/INAV over MSP on USB).

Polls MSP_RAW_IMU as fast as the FC answers (~90 Hz over USB) and MSP_ATTITUDE every 10th
sample. Every sample is stamped with CLOCK_MONOTONIC in ms, the clock of the camera's
SensorTimestamp, at the middle between request and reply. Values are stored raw (int16 as the
FC sends them) so the mounting, scale and latency can be fitted later offline.
"""

import glob
import struct
import threading
import time
from collections import deque

import numpy as np
import serial

MSP_FC_VARIANT = 2
MSP_RAW_IMU = 102
MSP_ATTITUDE = 108


def now_ms() -> float:
    return time.clock_gettime(time.CLOCK_MONOTONIC) * 1000.0


def find_port() -> str | None:
    ports = sorted(glob.glob("/dev/serial/by-id/*Betaflight*") + glob.glob("/dev/serial/by-id/*INAV*"))
    ports += sorted(glob.glob("/dev/ttyACM*"))
    return ports[0] if ports else None


def msp_frame(cmd: int) -> bytes:
    return bytes([ord("$"), ord("M"), ord("<"), 0, cmd, cmd])  # size 0: checksum = 0 ^ cmd


class FcLog:
    def __init__(self, port: str, keep_s: float = 60.0):
        self.port = port
        self.variant = ""
        self.samples = 0
        self.errors = 0
        self.reconnects = 0
        self._imu = deque(maxlen=int(keep_s * 200))   # (t_ms, gx, gy, gz, ax, ay, az)
        self._att = deque(maxlen=int(keep_s * 30))    # (t_ms, roll_deg, pitch_deg, yaw_deg)
        self._lock = threading.Lock()
        self._buf = b""
        self._ser = None
        self._started = now_ms()
        self._open()
        reply = self._request(MSP_FC_VARIANT)
        self.variant = reply[:4].decode(errors="replace") if reply else "?"
        threading.Thread(target=self._run, daemon=True).start()

    def _open(self) -> None:
        if self._ser:
            try:
                self._ser.close()
            except Exception:
                pass
        self._ser = serial.Serial(self.port, 115200, timeout=0.005)
        self._buf = b""

    def _request(self, cmd: int, timeout_s: float = 0.1) -> bytes | None:
        self._ser.write(msp_frame(cmd))
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            self._buf += self._ser.read(256)
            while True:
                i = self._buf.find(b"$M")
                if i < 0 or len(self._buf) < i + 6:
                    break
                size, rcmd = self._buf[i + 3], self._buf[i + 4]
                end_i = i + 6 + size
                if len(self._buf) < end_i:
                    break
                payload = self._buf[i + 5:end_i - 1]
                chk = 0
                for b in self._buf[i + 3:end_i - 1]:
                    chk ^= b
                ok = self._buf[i + 2] == ord(">") and chk == self._buf[end_i - 1]
                self._buf = self._buf[end_i:]
                if ok and rcmd == cmd:
                    return payload
            if len(self._buf) > 512:
                self._buf = self._buf[-64:]
        return None

    def _run(self) -> None:
        k = 0
        while True:
            try:
                t0 = now_ms()
                raw = self._request(MSP_RAW_IMU)
                t1 = now_ms()
                if raw is None or len(raw) < 12:
                    self.errors += 1
                    continue
                ax, ay, az, gx, gy, gz = struct.unpack_from("<6h", raw)
                with self._lock:
                    self._imu.append((0.5 * (t0 + t1), gx, gy, gz, ax, ay, az))
                self.samples += 1
                k += 1
                if k % 10 == 0:
                    t0 = now_ms()
                    att = self._request(MSP_ATTITUDE)
                    if att and len(att) >= 6:
                        r, p, y = struct.unpack_from("<3h", att)
                        with self._lock:
                            self._att.append((0.5 * (t0 + now_ms()), r / 10.0, p / 10.0, float(y)))
            except (serial.SerialException, OSError):
                # USB reset: the /dev/serial/by-id path follows the new device node
                self.errors += 1
                time.sleep(0.5)
                try:
                    self._open()
                    self.reconnects += 1
                except (serial.SerialException, OSError):
                    pass

    def rate_hz(self, window_ms: float = 2000.0) -> float:
        with self._lock:
            t = [s[0] for s in self._imu]
        if len(t) < 2:
            return 0.0
        recent = [x for x in t if x >= t[-1] - window_ms]
        return (len(recent) - 1) / max((recent[-1] - recent[0]) / 1000.0, 1e-3)

    def between(self, t0_ms: float, t1_ms: float):
        with self._lock:
            imu = np.array([s for s in self._imu if t0_ms <= s[0] <= t1_ms], np.float64).reshape(-1, 7)
            att = np.array([s for s in self._att if t0_ms <= s[0] <= t1_ms], np.float64).reshape(-1, 4)
        return imu, att


def open_fc() -> tuple["FcLog | None", str]:
    port = find_port()
    if not port:
        return None, "brak FC (nie ma /dev/ttyACM*)"
    try:
        fc = FcLog(port)
        return fc, f"FC {fc.variant}"
    except Exception as e:
        return None, f"brak FC ({e})"
