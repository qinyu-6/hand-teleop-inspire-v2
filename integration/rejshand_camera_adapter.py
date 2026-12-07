#!/usr/bin/env python3
"""Full-frame camera adapter: MediaPipe hand-box detector + ReJSHand 3D inference (`vr_teleop` env)."""

from __future__ import annotations

import socket
import struct
import time

import cv2
import mediapipe as mp
import numpy as np

# 21-keypoint skeleton edges shared by MediaPipe and FreiHAND/ReJSHand ordering.
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
)


def _recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    """Receive exactly `nbytes` from a TCP socket."""
    chunks = []
    remaining = nbytes
    while remaining > 0:
        chunk = sock.recv(remaining)
        if not chunk:
            raise ConnectionError("ReJSHand inference server disconnected")
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _crop_square_with_pad(
    frame: np.ndarray, cx: float, cy: float, side: float, out_size: int = 224
) -> tuple[np.ndarray, float, float, float]:
    """Extract a square ROI `(cx, cy, side)` via warpAffine with black padding and resize to `out_size`."""
    side = max(float(side), 64.0)
    x0 = cx - side / 2.0
    y0 = cy - side / 2.0
    scale = out_size / side
    mat = np.array(
        [[scale, 0.0, -x0 * scale], [0.0, scale, -y0 * scale]],
        dtype=np.float32,
    )
    crop = cv2.warpAffine(frame, mat, (out_size, out_size), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    return crop, x0, y0, side


class RejshandCameraAdapter:
    """Camera adapter matching `CameraInputAdapter` using full-frame hand detection + ReJSHand."""

    def __init__(
        self,
        camera_id: int = 2,
        host: str = "127.0.0.1",
        port: int = 5588,
        crop_enlarge: float = 1.35,
        show_debug_view: bool = True,
        ema_alpha: float = 0.5,
    ) -> None:
        self._cap = cv2.VideoCapture(camera_id, cv2.CAP_V4L2)
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        if not self._cap.isOpened():
            raise RuntimeError(f"Failed to open camera device {camera_id}")

        self._sock = socket.create_connection((host, port), timeout=5.0)
        self._crop_enlarge = crop_enlarge
        self._show_debug_view = show_debug_view
        self._ema_alpha = ema_alpha

        # Lightweight MediaPipe detector used strictly for hand presence + bounding box.
        self._mp_hands = mp.solutions.hands
        self._detector = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            model_complexity=0,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        self._latest_landmarks_21x3: np.ndarray | None = None
        self._latest_uv_full: np.ndarray | None = None
        self._latest_wrist_pos_m = np.zeros(3, dtype=np.float64)
        self._frame_count = 0
        self._last_fps_time = time.time()

    def _detect_hand_square(self, bgr_frame: np.ndarray) -> tuple[float, float, float] | None:
        """Return `(cx, cy, side)` in pixel coordinates if a hand is present, else None."""
        h, w = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        res = self._detector.process(rgb)
        if not res.multi_hand_landmarks:
            return None

        pts = np.array([[p.x * w, p.y * h] for p in res.multi_hand_landmarks[0].landmark], dtype=np.float32)
        min_xy = pts.min(axis=0)
        max_xy = pts.max(axis=0)
        cx, cy = (min_xy + max_xy) / 2.0
        box_w, box_h = max_xy - min_xy
        side = max(box_w, box_h) * self._crop_enlarge
        return float(cx), float(cy), float(side)

    def poll(self) -> bool:
        """Capture full frame; if hand detected, crop ROI -> ReJSHand -> update 3D joints."""
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return False

        vis = frame.copy() if self._show_debug_view else None
        box = self._detect_hand_square(frame)
        if box is None:
            self._latest_landmarks_21x3 = None
            self._latest_uv_full = None
            if vis is not None:
                cv2.putText(vis, "NO HAND", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                cv2.imshow("ReJSHand Camera Input (Full Frame)", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    raise KeyboardInterrupt
            return False

        cx, cy, side = box
        crop_224, x0, y0, side = _crop_square_with_pad(frame, cx, cy, side, out_size=224)

        enc_ok, buf = cv2.imencode(".jpg", crop_224, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        if not enc_ok:
            return False

        payload = buf.tobytes()
        self._sock.sendall(struct.pack("!I", len(payload)) + payload)

        # Response is 21*2 float32 (uv) + 21*3 float32 (joints) = 420 bytes.
        raw_resp = _recv_exact(self._sock, (21 * 2 + 21 * 3) * 4)
        uv_norm = np.frombuffer(raw_resp[: 21 * 2 * 4], dtype=np.float32).reshape(21, 2).copy()
        joints = np.frombuffer(raw_resp[21 * 2 * 4 :], dtype=np.float32).reshape(21, 3).astype(np.float64)

        # Map crop-normalized uv [0, 1] back to full 640x480 image pixel coordinates.
        uv_full = np.empty_like(uv_norm)
        uv_full[:, 0] = x0 + uv_norm[:, 0] * side
        uv_full[:, 1] = y0 + uv_norm[:, 1] * side
        self._latest_uv_full = uv_full

        # Center wrist at origin and smooth 3D joints for Inspire Hand retargeting.
        joints = joints - joints[0:1, :]
        if self._latest_landmarks_21x3 is None:
            self._latest_landmarks_21x3 = joints
        else:
            a = self._ema_alpha
            self._latest_landmarks_21x3 = a * joints + (1.0 - a) * self._latest_landmarks_21x3

        self._frame_count += 1
        now = time.time()
        if now - self._last_fps_time > 1.0:
            print(f"[ReJSHand Camera FPS] {self._frame_count}")
            self._frame_count = 0
            self._last_fps_time = now

        if vis is not None:
            bx0, by0, bx1, by1 = int(x0), int(y0), int(x0 + side), int(y0 + side)
            cv2.rectangle(vis, (bx0, by0), (bx1, by1), (255, 180, 0), 2)
            pts = uv_full.astype(int)
            for i, j in HAND_CONNECTIONS:
                cv2.line(vis, tuple(pts[i]), tuple(pts[j]), (0, 255, 255), 2)
            for idx, (px, py) in enumerate(pts):
                color = (0, 0, 255) if idx in (4, 8, 12, 16, 20) else (0, 255, 0)
                cv2.circle(vis, (int(px), int(py)), 4, color, -1)
            cv2.putText(vis, "ReJSHand Active", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("ReJSHand Camera Input (Full Frame)", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt

        return True

    def get_wrist_pose(self, side: str = "right"):
        """Return neutral wrist pose (arm stays stationary in hand-only teleop)."""
        return self._latest_wrist_pos_m.copy(), np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def get_landmarks_mediapipe(self, side: str = "right") -> np.ndarray | None:
        """Return (21, 3) 3D hand joints from ReJSHand in MediaPipe/FreiHAND joint order."""
        return self._latest_landmarks_21x3

    def get_finger_states(self, side: str = "right") -> dict[str, int]:
        """Placeholder for diagnostic compatibility."""
        return {}

    def stop(self) -> None:
        """Release camera, detector, socket, and OpenCV windows."""
        self._cap.release()
        self._detector.close()
        self._sock.close()
        cv2.destroyAllWindows()
