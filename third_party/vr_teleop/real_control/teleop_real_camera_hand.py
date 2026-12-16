#!/usr/bin/env python3
"""Real-time camera right-hand teleop -> mirrored real left Inspire Hand via RM65 Ethernet (port 8080).

Features:
- Uses `v0.2.13` CameraInputAdapter + HandRetargeter("right") + apply_extension_guard unchanged.
- Skips OpenNI2 USB depth initialization by default (`--use-depth` to enable) so hand-only control
  never hangs on Astra Pro OpenNI2 USB locks/timeouts.
- Sends `set_hand_angle` (`block=False`) from a background daemon thread (latest-value overwrite)
  so TCP I/O never stalls the camera window or optional MuJoCo left-hand preview (`--sim`).
  (Pass `--use-follow` only if your RM65 has custom firmware supporting `hand_follow_angle`.)
- Keeps RM65 arm completely stationary.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

_REAL_DIR = Path(__file__).resolve().parent
_VR_TELEOP_DIR = _REAL_DIR.parent
_ANYDEX_DIR = _VR_TELEOP_DIR / "third_party" / "AnyDexRetarget"
_CAMERA_DIR = _VR_TELEOP_DIR / "camera_input"
_SCENE_DIR = _VR_TELEOP_DIR / "example" / "scene"

for _p in (_REAL_DIR, _VR_TELEOP_DIR, _ANYDEX_DIR, _CAMERA_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import camera_input_adapter as cia  # noqa: E402
from rm65_hand_client import (  # noqa: E402
    INSPIRE_CHANNEL_NAMES,
    RM65HandClient,
    retarget_qpos_to_hand_angles,
)
from util.hand_retarget import (  # noqa: E402
    HandRetargeter,
    apply_extension_guard,
    default_mediapipe_inspire_config_path,
)

# Matches HandRetargeter 12-DOF output order (see example/teleop_sim_camera.py).
_FINGER_QPOS_SLICES = {
    "index": (0, 1),
    "middle": (2, 3),
    "pinky": (4, 5),
    "ring": (6, 7),
    "thumb": (8, 9, 10, 11),
}
_LEFT_HAND_QPOS_MAPPING = [8, 9, 10, 11, 0, 1, 2, 3, 6, 7, 4, 5]
_HOME_ARM_QPOS = np.array([0.0, -0.522, -1.81, 0.0099, 0.782, 0.0], dtype=np.float64)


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


def _create_camera_adapter(use_depth: bool, camera_id: int) -> cia.CameraInputAdapter:
    """Create CameraInputAdapter; skip OpenNI2 USB depth unless explicitly requested."""
    if use_depth:
        return cia.CameraInputAdapter(camera_id=camera_id)
    with patch.object(cia, "openni2", _DummyOpenNI2):
        return cia.CameraInputAdapter(camera_id=camera_id)


class _AsyncHandSender:
    """Background sender thread that forwards only the latest hand_angle target."""

    def __init__(
        self,
        client: RM65HandClient,
        rate_hz: float,
        deadband: int,
        use_follow: bool = True,
    ) -> None:
        self._client = client
        self._period = 1.0 / max(rate_hz, 1.0)
        self._deadband = int(deadband)
        self._use_follow = bool(use_follow)
        self._lock = threading.Lock()
        self._pending: list[int] | None = None
        self._last_sent: list[int] | None = None
        self._stop_evt = threading.Event()
        self._thread = threading.Thread(target=self._run, name="rm65-hand-sender", daemon=True)
        self._last_err_t = 0.0

    def start(self) -> None:
        self._thread.start()

    def submit(self, angles: list[int]) -> None:
        with self._lock:
            self._pending = list(angles)

    def stop(self) -> None:
        self._stop_evt.set()
        self._thread.join(timeout=1.0)

    def _run(self) -> None:
        while not self._stop_evt.is_set():
            t0 = time.time()
            target = None
            with self._lock:
                if self._pending is not None:
                    target = self._pending
                    self._pending = None

            if target is not None and (
                self._last_sent is None
                or any(abs(a - b) >= self._deadband for a, b in zip(target, self._last_sent))
            ):
                try:
                    if self._use_follow:
                        self._client.hand_follow_angle(target, wait_reply=True)
                    else:
                        self._client.set_hand_angle(target, block=False, wait_reply=True)
                    self._last_sent = target
                except Exception as exc:
                    if time.time() - self._last_err_t > 1.0:
                        print(f"[RM65 Warn] send failed: {exc}")
                        self._last_err_t = time.time()

            dt = time.time() - t0
            rem = self._period - dt
            if rem > 0:
                self._stop_evt.wait(rem)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Right-hand camera teleop -> mirrored real left Inspire Hand via RM65 TCP 8080"
    )
    parser.add_argument("--rm65-ip", default="192.168.1.18", help="RM65 controller IP")
    parser.add_argument("--rm65-port", type=int, default=8080, help="RM65 JSON TCP port")
    parser.add_argument("--camera-id", type=int, default=cia.COLOR_DEVICE, help="OpenCV V4L2 camera index")
    parser.add_argument("--use-depth", action="store_true", help="Enable OpenNI2 USB depth stream (not needed for hand)")
    parser.add_argument("--hand-config", default=None, help="Optional retarget YAML path")
    parser.add_argument("--rate-hz", type=float, default=12.0, help="Max hand command send rate (Hz)")
    parser.add_argument("--deadband", type=int, default=15, help="Min angle delta (0..1000) to trigger send")
    parser.add_argument("--speed", type=int, default=800, help="Inspire hand speed (1..1000)")
    parser.add_argument("--force", type=int, default=400, help="Inspire hand force (1..1000)")
    parser.add_argument("--use-follow", action="store_true", help="Use hand_follow_angle (requires custom RM65 firmware)")
    parser.add_argument(
        "--zero-is-open",
        action="store_true",
        help="Use 0=open and 1000=closed instead of default 1000=open and 0=closed",
    )
    parser.add_argument(
        "--sim",
        action="store_true",
        help="Also open mirrored left-hand MuJoCo preview window alongside hardware control",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run vision + retarget (+ optional --sim) without connecting to RM65 hardware",
    )
    args = parser.parse_args()

    cfg_path = args.hand_config or str(default_mediapipe_inspire_config_path())
    retargeter = HandRetargeter(cfg_path, "right")

    client: RM65HandClient | None = None
    sender: _AsyncHandSender | None = None
    open_val = 0 if args.zero_is_open else 1000
    open_is_1000 = not args.zero_is_open

    if not args.dry_run:
        client = RM65HandClient(args.rm65_ip, args.rm65_port, timeout=2.0)
        client.connect()
        ver = client.get_arm_software_version()
        volt = client.get_tool_voltage()
        print(f"[RM65] Connected {args.rm65_ip}:{args.rm65_port} version={ver} tool_voltage={volt}")
        client.set_hand_speed(args.speed)
        client.set_hand_force(args.force)
        print(f"[RM65] Opening left Inspire hand -> {[open_val] * 6}")
        client.set_hand_angle([open_val] * 6, block=True)
        sender = _AsyncHandSender(
            client=client,
            rate_hz=args.rate_hz,
            deadband=args.deadband,
            use_follow=args.use_follow,
        )
        sender.start()
    else:
        print("[DryRun] Hardware connection disabled; commands will only be printed.")

    camera_input = _create_camera_adapter(args.use_depth, args.camera_id)

    vis_ctx = None
    mj_model = None
    mj_data = None
    if args.sim:
        import mujoco
        from mujoco import viewer

        scene_xml = (_SCENE_DIR / "scene_rm65_inspire_left.xml").resolve()
        mj_model = mujoco.MjModel.from_xml_path(str(scene_xml))
        mj_data = mujoco.MjData(mj_model)
        mj_data.qpos[: len(_HOME_ARM_QPOS)] = _HOME_ARM_QPOS
        mj_data.ctrl[: len(_HOME_ARM_QPOS)] = _HOME_ARM_QPOS
        mujoco.mj_forward(mj_model, mj_data)
        vis_ctx = viewer.launch_passive(mj_model, mj_data)
        vis = vis_ctx.__enter__()
        vis.cam.azimuth = 140.0
        vis.cam.elevation = -25.0
        vis.cam.distance = 1.5
        vis.cam.lookat[:] = [0.0, 0.0, 0.5]
        print(f"[Sim] Mirrored left-hand preview enabled ({scene_xml.name})")
    else:
        vis = None

    last_log_t = 0.0
    latest_angles: list[int] | None = None
    latest_qpos: np.ndarray | None = None

    print("[Ready] Show right hand to camera (open palm ~2s to calibrate). Press 'q' in Camera window or Ctrl+C to quit.")
    print(f"[Channels] {INSPIRE_CHANNEL_NAMES} (open_is_1000={open_is_1000}, use_depth={args.use_depth})")

    try:
        while vis is None or vis.is_running():
            now = time.time()
            if camera_input.poll() and retargeter.available:
                pts = camera_input.get_landmarks_mediapipe("right")
                if pts is not None:
                    result = retargeter.retarget_mediapipe(pts)
                    if result is not None and np.all(np.isfinite(result)):
                        latest_qpos = apply_extension_guard(
                            result,
                            camera_input.get_finger_extension_alphas("right"),
                            _FINGER_QPOS_SLICES,
                        )
                        latest_angles = retarget_qpos_to_hand_angles(
                            latest_qpos,
                            open_is_1000=open_is_1000,
                        )
                        if sender is not None:
                            sender.submit(latest_angles)
                        if (now - last_log_t) >= 1.0:
                            print(f"[HandAngles] {latest_angles}")
                            last_log_t = now

            if mj_model is not None and mj_data is not None and vis is not None:
                import mujoco

                if latest_qpos is not None:
                    mapped = latest_qpos[_LEFT_HAND_QPOS_MAPPING]
                    mj_data.ctrl[6:18] = mapped[:12]
                for _ in range(4):
                    mujoco.mj_step(mj_model, mj_data)
                vis.sync()
    except KeyboardInterrupt:
        print("\n[Exit] Stopping teleop...")
    finally:
        if sender is not None:
            sender.stop()
        if client is not None:
            try:
                client.set_hand_angle([open_val] * 6, block=False, wait_reply=True)
            except Exception as exc:
                print(f"[Warn] Failed to reset hand on exit: {exc}")
            client.close()
        camera_input.stop()
        if vis_ctx is not None:
            vis_ctx.__exit__(None, None, None)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
