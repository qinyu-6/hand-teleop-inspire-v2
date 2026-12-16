"""Lightweight TCP JSON client and retarget mapper for Inspire Hand via Realman RM65 (port 8080)."""

from __future__ import annotations

import json
import socket
from typing import Iterable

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
) -> list[int]:
    """Map 12-DOF Inspire retarget qpos (rad) to 6-channel RM65 hand_angle integers (0..1000).

    In MuJoCo / AnyDexRetarget, 0 rad is fully extended (open) and max_rad is fully flexed.
    By default (`open_is_1000=True`), 0 rad maps to 1000 (open) and max_rad maps to 0 (closed),
    matching Inspire native protocol and `example/teleop_real.py`.
    Pass `open_is_1000=False` if your RM65 firmware treats 0 as open and 1000 as closed.
    """
    arr = np.asarray(qpos, dtype=np.float64)
    if arr.shape[0] < 10 or not np.all(np.isfinite(arr)):
        raise ValueError("Invalid Inspire retarget qpos: expected >=10 finite values")

    yaw_inv = open_is_1000 if thumb_yaw_open_is_1000 is None else thumb_yaw_open_is_1000
    inverts = (open_is_1000, open_is_1000, open_is_1000, open_is_1000, open_is_1000, yaw_inv)

    angles: list[int] = []
    for idx, max_rad, inv in zip(INSPIRE_CHANNEL_INDICES, INSPIRE_CHANNEL_MAX_RAD, inverts):
        norm = float(np.clip(arr[idx] / max_rad, 0.0, 1.0))
        if inv:
            norm = 1.0 - norm
        angles.append(int(np.clip(round(norm * 1000.0), 0, 1000)))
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
