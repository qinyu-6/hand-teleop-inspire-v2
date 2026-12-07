#!/usr/bin/env python3
"""Teleoperate MuJoCo RM65 + Inspire Hand using ReJSHand 3D hand predictions (runs in `vr_teleop`)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import mujoco
import numpy as np
from mujoco import viewer

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_VR_TELEOP_DIR = _PROJECT_ROOT / "third_party" / "vr_teleop"
_ANYDEX_DIR = _VR_TELEOP_DIR / "third_party" / "AnyDexRetarget"
_INTEGRATION_DIR = _PROJECT_ROOT / "integration"

for _p in (_VR_TELEOP_DIR, _ANYDEX_DIR, _INTEGRATION_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from rejshand_camera_adapter import RejshandCameraAdapter  # noqa: E402
from util.hand_retarget import HandRetargeter, default_inspire_config_path  # noqa: E402

_SCENE_XML = _VR_TELEOP_DIR / "example" / "scene" / "scene_rm65_inspire.xml"
_HOME_QPOS = np.array([0.0, -0.522, -1.81, 0.0099, 0.782, 0.0], dtype=np.float64)
_HAND_QPOS_MAPPING = [8, 9, 10, 11, 0, 1, 2, 3, 6, 7, 4, 5]
_NUM_ARM_ACTUATORS = 6
_NUM_HAND_ACTUATORS = 12


def run_teleop(camera_id: int, host: str, port: int, ema_alpha: float, no_debug_view: bool) -> None:
    """Run MuJoCo Inspire Hand simulation driven by ReJSHand camera predictions."""
    model = mujoco.MjModel.from_xml_path(str(_SCENE_XML.resolve()))
    data = mujoco.MjData(model)
    data.qpos[: len(_HOME_QPOS)] = _HOME_QPOS
    mujoco.mj_forward(model, data)

    hand_retargeter = HandRetargeter(str(default_inspire_config_path()), "right")
    if not hand_retargeter.available:
        raise RuntimeError("HandRetargeter failed to load Inspire Hand config.")

    camera_input = RejshandCameraAdapter(
        camera_id=camera_id,
        host=host,
        port=port,
        show_debug_view=not no_debug_view,
        ema_alpha=ema_alpha,
    )

    latest_hand_qpos: np.ndarray | None = None
    try:
        with viewer.launch_passive(model, data) as vis:
            vis.cam.azimuth = 140.0
            vis.cam.elevation = -25.0
            vis.cam.distance = 1.5
            vis.cam.lookat[:] = [0.0, 0.0, 0.5]

            while vis.is_running():
                if camera_input.poll():
                    pts = camera_input.get_landmarks_mediapipe("right")
                    if pts is not None:
                        result = hand_retargeter.retarget_mediapipe(pts)
                        if result is not None:
                            latest_hand_qpos = result

                if latest_hand_qpos is not None:
                    mapped = latest_hand_qpos[_HAND_QPOS_MAPPING]
                    data.ctrl[_NUM_ARM_ACTUATORS : _NUM_ARM_ACTUATORS + _NUM_HAND_ACTUATORS] = (
                        mapped[:_NUM_HAND_ACTUATORS]
                    )

                mujoco.mj_step(model, data)
                vis.sync()
                time.sleep(model.opt.timestep)
    finally:
        camera_input.stop()


def main() -> int:
    parser = argparse.ArgumentParser(description="MuJoCo Inspire Hand teleop via ReJSHand")
    parser.add_argument("--camera-id", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5588)
    parser.add_argument("--ema-alpha", type=float, default=0.5)
    parser.add_argument("--no-debug-view", action="store_true")
    args = parser.parse_args()

    run_teleop(args.camera_id, args.host, args.port, args.ema_alpha, args.no_debug_view)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
