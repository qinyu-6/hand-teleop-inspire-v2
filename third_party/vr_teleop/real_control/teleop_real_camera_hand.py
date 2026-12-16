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
import time
from pathlib import Path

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
    AsyncHandSender,
    RM65HandClient,
    create_camera_adapter,
    retarget_qpos_to_hand_angles,
)
from util.hand_retarget import (  # noqa: E402
    AdaptiveQposFilter,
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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Right-hand camera teleop -> mirrored real left Inspire Hand via RM65 TCP 8080"
    )
    parser.add_argument("--rm65-ip", default="192.168.1.18", help="RM65 controller IP")
    parser.add_argument("--rm65-port", type=int, default=8080, help="RM65 JSON TCP port")
    parser.add_argument("--camera-id", type=int, default=None, help="Optional V4L2 camera index (default: auto-detect Astra Pro)")
    parser.add_argument("--use-depth", action="store_true", help="Enable OpenNI2 USB depth stream (not needed for hand)")
    parser.add_argument("--hand-config", default=None, help="Optional retarget YAML path")
    parser.add_argument("--rate-hz", type=float, default=15.0, help="Max hand command send rate (Hz)")
    parser.add_argument("--deadband", type=int, default=14, help="Min per-channel angle delta (0..1000) to trigger send")
    parser.add_argument("--speed", type=int, default=500, help="Inspire hand speed (1..1000)")
    parser.add_argument("--force", type=int, default=350, help="Inspire hand force (1..1000)")
    parser.add_argument("--min-angle", type=int, default=70, help="Safety floor for closed angle (0..900, avoid 0 bottom-out)")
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
    sender: AsyncHandSender | None = None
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
        hand_log = _REAL_DIR / "logs" / f"hand_cmd_{time.strftime('%Y%m%d_%H%M%S')}.log"
        sender = AsyncHandSender(
            client=client,
            rate_hz=args.rate_hz,
            deadband=args.deadband,
            use_follow=args.use_follow,
            log_path=hand_log,
            smooth=True,
            min_angle=args.min_angle if open_is_1000 else 0,
            max_angle=1000 if open_is_1000 else (1000 - args.min_angle),
        )
        sender.log_event("init", {
            "speed": args.speed,
            "force": args.force,
            "min_angle": args.min_angle,
            "open_val": open_val,
        })
        sender.start()
        print(f"[Safety] min_angle={args.min_angle} speed={args.speed} force={args.force} log={hand_log}")
    else:
        print("[DryRun] Hardware connection disabled; commands will only be printed.")

    camera_input = create_camera_adapter(cia, use_depth=args.use_depth, camera_id=args.camera_id, fallback_rgb=False)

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
    qpos_filter = AdaptiveQposFilter()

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
                        guarded = apply_extension_guard(
                            result,
                            camera_input.get_finger_extension_alphas("right"),
                            _FINGER_QPOS_SLICES,
                        )
                        latest_qpos = qpos_filter.next(guarded)
                        latest_angles = retarget_qpos_to_hand_angles(
                            latest_qpos,
                            open_is_1000=open_is_1000,
                            min_angle=args.min_angle,
                        )
                        if sender is not None:
                            sender.submit(latest_angles)
                        if (now - last_log_t) >= 1.0:
                            st = camera_input.get_finger_states("right")
                            al = camera_input.get_finger_extension_alphas("right")
                            st_t = (st["thumb"], st["index"], st["middle"], st["ring"], st["pinky"])
                            al_t = tuple(round(al[k], 2) for k in ("thumb", "index", "middle", "ring", "pinky"))
                            print(f"[HandDiag] st={st_t} al={al_t} hand_angle={latest_angles}")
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
                client.set_hand_angle([open_val] * 6, block=True, wait_reply=True)
            except Exception as exc:
                print(f"[Warn] Failed to reset hand on exit: {exc}")
            client.close()
        camera_input.stop()
        if vis_ctx is not None:
            vis_ctx.__exit__(None, None, None)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
