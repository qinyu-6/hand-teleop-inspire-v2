"""Lightweight TCP JSON client and retarget mapper for Inspire Hand via Realman RM65 (port 8080)."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Iterable
from unittest.mock import patch

import numpy as np

# Match teleop_real.py 12-DOF retarget output layout:
# index(0:2), middle(2:4), pinky(4:6), ring(6:8), thumb(8:12)
# Channel order for Inspire Hand 6-DOF array:
# [pinky, ring, middle, index, thumb_pitch, thumb_yaw]
INSPIRE_CHANNEL_NAMES = ("pinky", "ring", "middle", "index", "thumb_pitch", "thumb_yaw")
INSPIRE_CHANNEL_INDICES = (4, 6, 2, 0, 9, 8)
INSPIRE_CHANNEL_MAX_RAD = (1.47, 1.47, 1.47, 1.47, 0.6, 1.308)


def retarget_qpos_to_hand_angles(
    qpos: np.ndarray,
    open_is_1000: bool = True,
    thumb_yaw_open_is_1000: bool | None = None,
    min_angle: int = 70,
    max_angle: int = 1000,
) -> list[int]:
    """Map 12-DOF Inspire retarget qpos (rad) to 6-channel RM65 hand_angle integers (0..1000).

    In MuJoCo / AnyDexRetarget, 0 rad is fully extended (open) and max_rad is fully flexed.
    By default (`open_is_1000=True`), 0 rad maps to `max_angle` (1000=open) and max_rad maps
    to `min_angle` (default 70, avoiding hard mechanical bottom-out at 0).
    Pass `open_is_1000=False` if your RM65 firmware treats 0 as open and 1000 as closed.
    """
    arr = np.asarray(qpos, dtype=np.float64)
    if arr.shape[0] < 10 or not np.all(np.isfinite(arr)):
        raise ValueError("Invalid Inspire retarget qpos: expected >=10 finite values")

    lo = int(np.clip(min_angle, 0, 999))
    hi = int(np.clip(max_angle, lo + 1, 1000))
    span = float(hi - lo)

    yaw_inv = open_is_1000 if thumb_yaw_open_is_1000 is None else thumb_yaw_open_is_1000
    inverts = (open_is_1000, open_is_1000, open_is_1000, open_is_1000, open_is_1000, yaw_inv)

    angles: list[int] = []
    for idx, max_rad, inv in zip(INSPIRE_CHANNEL_INDICES, INSPIRE_CHANNEL_MAX_RAD, inverts):
        norm = float(np.clip(arr[idx] / max_rad, 0.0, 1.0))
        if inv:
            val = lo + (1.0 - norm) * span
        else:
            val = (1000 - hi) + norm * span
        angles.append(int(np.clip(round(val), 0, 1000)))
    return angles


class RM65HandClient:
    """Zero-dependency TCP JSON client for Realman RM65 controller hand commands (port 8080)."""

    def __init__(self, ip: str = "192.168.1.18", port: int = 8080, timeout: float = 2.0) -> None:
        self.ip = ip
        self.port = int(port)
        self.timeout = float(timeout)
        self._sock: socket.socket | None = None
        self._rx_buf = bytearray()

    def connect(self) -> None:
        if self._sock is not None:
            return
        sock = socket.create_connection((self.ip, self.port), timeout=self.timeout)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(self.timeout)
        self._sock = sock
        self._rx_buf.clear()

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.close()
            finally:
                self._sock = None
                self._rx_buf.clear()

    def __enter__(self) -> "RM65HandClient":
        self.connect()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def send_command(self, payload: dict, wait_reply: bool = True) -> dict | None:
        """Send one newline-terminated JSON command and optionally read one JSON line reply."""
        if self._sock is None:
            raise RuntimeError("RM65HandClient is not connected")
        raw = (json.dumps(payload, separators=(",", ":")) + "\r\n").encode("utf-8")
        self._sock.sendall(raw)
        if not wait_reply:
            return None

        while True:
            nl_idx = self._rx_buf.find(b"\n")
            if nl_idx != -1:
                line = bytes(self._rx_buf[: nl_idx + 1]).decode("utf-8", errors="replace").strip()
                del self._rx_buf[: nl_idx + 1]
                if not line:
                    continue
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    return {"raw": line}
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError("RM65 controller closed TCP connection")
            self._rx_buf.extend(chunk)

    def get_arm_software_version(self) -> dict | None:
        return self.send_command({"command": "get_arm_software_version"})

    def get_current_arm_state(self) -> dict | None:
        return self.send_command({"command": "get_current_arm_state"})

    def get_tool_voltage(self) -> dict | None:
        return self.send_command({"command": "get_tool_voltage"})

    def get_hand_state(self) -> dict | None:
        return self.send_command({"command": "get_hand_state"})

    def get_rm_plus_state_info(self) -> dict | None:
        return self.send_command({"command": "get_rm_plus_state_info"})

    def set_hand_speed(self, speed: int = 500) -> dict | None:
        speed_clamped = int(np.clip(speed, 1, 1000))
        return self.send_command({"command": "set_hand_speed", "hand_speed": speed_clamped})

    def set_hand_force(self, force: int = 400) -> dict | None:
        force_clamped = int(np.clip(force, 1, 1000))
        return self.send_command({"command": "set_hand_force", "hand_force": force_clamped})

    def set_hand_angle(
        self,
        angles: Iterable[int],
        block: bool = False,
        wait_reply: bool = True,
    ) -> dict | None:
        vals = self._validate_angles(angles)
        return self.send_command(
            {"command": "set_hand_angle", "hand_angle": vals, "block": bool(block)},
            wait_reply=wait_reply,
        )

    def hand_follow_angle(
        self,
        angles: Iterable[int],
        wait_reply: bool = True,
    ) -> dict | None:
        vals = self._validate_angles(angles)
        return self.send_command(
            {"command": "hand_follow_angle", "hand_angle": vals},
            wait_reply=wait_reply,
        )

    @staticmethod
    def _validate_angles(angles: Iterable[int]) -> list[int]:
        vals = [int(v) for v in angles]
        if len(vals) != 6:
            raise ValueError(f"Expected 6 hand_angle values, got {len(vals)}")
        for v in vals:
            if v != -1 and not (0 <= v <= 1000):
                raise ValueError(f"hand_angle value out of range (-1 or 0..1000): {v}")
        return vals


class RealHandAngleFilter:
    """Low-latency velocity-adaptive EMA + per-channel hysteresis filter for real hand angles (0..1000)."""

    def __init__(
        self,
        k_min: float = 0.30,
        k_max: float = 0.78,
        deadband: int = 14,
        rev_deadband: int = 26,
        min_angle: int = 70,
        max_angle: int = 1000,
    ) -> None:
        self.k_min = float(k_min)
        self.k_max = float(k_max)
        self.deadband = int(deadband)
        self.rev_deadband = int(rev_deadband)
        self.min_angle = int(min_angle)
        self.max_angle = int(max_angle)
        self._ema: np.ndarray | None = None
        self._last_dir = np.zeros(6, dtype=np.int32)

    def update_ema(self, raw_angles: Iterable[int]) -> list[int]:
        """Update velocity-adaptive EMA at camera frame rate so large deliberate moves track fast."""
        x = np.asarray(list(raw_angles), dtype=np.float64)
        if x.shape != (6,):
            raise ValueError(f"Expected 6 hand_angle values, got {x.shape}")
        if self._ema is None:
            self._ema = x.copy()
        else:
            diff = x - self._ema
            adiff = np.abs(diff)
            t = np.clip((adiff - 15.0) / (120.0 - 15.0), 0.0, 1.0)
            k = self.k_min + (self.k_max - self.k_min) * t
            self._ema = self._ema + k * diff
        clamped = np.clip(np.round(self._ema), self.min_angle, self.max_angle)
        return [int(v) for v in clamped]

    def quantize_step(self, filtered_angles: list[int], last_sent: list[int] | None) -> list[int] | None:
        """Apply per-channel deadband & reversal hysteresis against `last_sent`.

        Returns a new 6-channel list only when at least one channel changes enough to send,
        preventing an active finger from re-transmitting micro-jitter on stationary fingers.
        """
        if last_sent is None:
            return list(filtered_angles)

        out = list(last_sent)
        changed = False
        for i in range(6):
            cand = int(filtered_angles[i])
            prev = int(last_sent[i])
            delta = cand - prev
            into_end = (cand <= self.min_angle + 10 and delta < 0) or (
                cand >= self.max_angle - 10 and delta > 0
            )
            req = 1 if into_end else (self.rev_deadband if delta * int(self._last_dir[i]) < 0 else self.deadband)
            if abs(delta) >= req:
                out[i] = cand
                self._last_dir[i] = 1 if delta > 0 else -1
                changed = True
        return out if changed else None


class AsyncHandSender:
    """Background sender thread that smooths and forwards only the latest hand_angle target."""

    def __init__(
        self,
        client: RM65HandClient,
        rate_hz: float = 15.0,
        deadband: int = 14,
        use_follow: bool = False,
        log_path: str | Path | None = None,
        smooth: bool = True,
        rev_deadband: int = 26,
        min_angle: int = 70,
        max_angle: int = 1000,
    ) -> None:
        self._client = client
        self._period = 1.0 / max(rate_hz, 1.0)
        self._deadband = int(deadband)
        self._use_follow = bool(use_follow)
        self._smooth = bool(smooth)
        self._filter = RealHandAngleFilter(
            deadband=deadband,
            rev_deadband=rev_deadband,
            min_angle=min_angle,
            max_angle=max_angle,
        )
        self._lock = threading.Lock()
        self._pending: list[int] | None = None
        self._last_sent: list[int] | None = None
        self._stop_evt = threading.Event()
        self._thread = threading.Thread(target=self._run, name="rm65-hand-sender", daemon=True)
        self._last_err_t = 0.0
        self._log_fp = None
        if log_path is not None:
            p = Path(log_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            self._log_fp = p.open("a", encoding="utf-8", buffering=1)

    def log_event(self, event: str, data: object) -> None:
        if self._log_fp is None:
            return
        try:
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            self._log_fp.write(f"[{ts}] {event}: {json.dumps(data, ensure_ascii=False)}\n")
        except Exception:
            pass

    def start(self) -> None:
        self._thread.start()

    def submit(self, angles: list[int]) -> None:
        with self._lock:
            self._pending = self._filter.update_ema(angles) if self._smooth else list(angles)

    def stop(self) -> None:
        self._stop_evt.set()
        self._thread.join(timeout=1.0)
        if self._log_fp is not None:
            try:
                self._log_fp.close()
            finally:
                self._log_fp = None

    def _run(self) -> None:
        while not self._stop_evt.is_set():
            t0 = time.time()
            cand = None
            with self._lock:
                if self._pending is not None:
                    cand = self._pending
                    self._pending = None

            target = None
            if cand is not None:
                if self._smooth:
                    target = self._filter.quantize_step(cand, self._last_sent)
                elif self._last_sent is None or any(
                    abs(a - b) >= self._deadband for a, b in zip(cand, self._last_sent)
                ):
                    target = cand

            if target is not None:
                try:
                    if self._use_follow:
                        reply = self._client.hand_follow_angle(target, wait_reply=True)
                    else:
                        reply = self._client.set_hand_angle(target, block=False, wait_reply=True)
                    self._last_sent = target
                    self.log_event("hand_angle", {"cmd": target, "reply": reply})
                except Exception as exc:
                    self.log_event("send_err", {"cmd": target, "error": str(exc)})
                    if time.time() - self._last_err_t > 1.0:
                        print(f"[RM65 Warn] send failed: {exc}")
                        self._last_err_t = time.time()

            rem = self._period - (time.time() - t0)
            if rem > 0:
                self._stop_evt.wait(rem)


class _DummyDepthFrame:
    def __init__(self, height: int = 480, width: int = 640) -> None:
        self.height = height
        self.width = width
        self._buf = np.zeros((height, width), dtype=np.uint16).tobytes()

    def get_buffer_as_uint16(self) -> bytes:
        return self._buf


class _DummyDepthStream:
    def __init__(self) -> None:
        self._frame = _DummyDepthFrame()

    def start(self) -> None:
        pass

    def read_frame(self) -> _DummyDepthFrame:
        return self._frame

    def stop(self) -> None:
        pass


class _DummyOpenniDev:
    def create_depth_stream(self) -> _DummyDepthStream:
        return _DummyDepthStream()

    def is_image_registration_mode_supported(self, _mode) -> bool:
        return False

    def set_image_registration_mode(self, _mode) -> None:
        pass


class _DummyOpenNI2:
    IMAGE_REGISTRATION_DEPTH_TO_COLOR = 1

    class Device:
        @staticmethod
        def open_any() -> _DummyOpenniDev:
            return _DummyOpenniDev()

    @staticmethod
    def initialize(_path: str) -> None:
        pass

    @staticmethod
    def unload() -> None:
        pass


def _probe_openni2_ready(redist_path: str, timeout_s: float = 2.5) -> tuple[bool, str]:
    """Probe OpenNI2 Device.open_any() in a child process so C-level USB hangs cannot wedge callers."""
    probe_code = (
        "import sys; from openni import openni2; "
        "openni2.initialize(sys.argv[1]); dev = openni2.Device.open_any(); openni2.unload()"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", probe_code, str(redist_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode == 0:
            return True, ""
        msg = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()
        return False, msg.splitlines()[-1] if msg else f"exit {proc.returncode}"
    except subprocess.TimeoutExpired:
        return False, f"OpenNI2 Device.open_any() timed out after {timeout_s:.1f}s"
    except Exception as exc:
        return False, str(exc)


def create_camera_adapter(cia_module, use_depth: bool = True, camera_id: int | None = None, fallback_rgb: bool = True):
    """Create CameraInputAdapter, with optional RGB-only mode or automatic OpenNI2 fallback."""
    kwargs = {} if camera_id is None else {"camera_id": camera_id}
    if not use_depth:
        with patch.object(cia_module, "openni2", _DummyOpenNI2):
            return cia_module.CameraInputAdapter(**kwargs)
    if fallback_rgb:
        ok, reason = _probe_openni2_ready(getattr(cia_module, "REDIST_PATH", ""), timeout_s=2.5)
        if not ok:
            print(f"[Camera Warn] OpenNI2 depth unavailable ({reason}); falling back to RGB-only mode.")
            with patch.object(cia_module, "openni2", _DummyOpenNI2):
                return cia_module.CameraInputAdapter(**kwargs)
    try:
        return cia_module.CameraInputAdapter(**kwargs)
    except Exception as exc:
        if not fallback_rgb:
            raise
        print(f"[Camera Warn] OpenNI2 depth unavailable ({exc}); falling back to RGB-only mode.")
        with patch.object(cia_module, "openni2", _DummyOpenNI2):
            return cia_module.CameraInputAdapter(**kwargs)
