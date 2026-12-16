"""Teleoperate a simulated Realman RM65 + Inspire Hand via webcam hand tracking (MuJoCo)."""
from __future__ import annotations
import sys
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "third_party" / "AnyDexRetarget"))
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "camera_input"))
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "real_control"))

import argparse
import json
import math
import os
import shutil
import time
from pathlib import Path
from unittest.mock import patch

if "--headless-monitor" in sys.argv:
    os.environ.setdefault("MUJOCO_GL", "egl")

import cv2
import mujoco
import numpy as np
from mujoco import viewer
from util.ik import solve_pose_ik
from util.quaternion import matrix_to_quaternion
from util.wrist_tracker import WristTracker
from util.hand_retarget import (
    AdaptiveQposFilter,
    HandRetargeter,
    apply_extension_guard,
    default_mediapipe_inspire_config_path,
)

import camera_input_adapter as cia
from rm65_hand_client import (
    INSPIRE_CHANNEL_NAMES,
    AsyncHandSender,
    RM65HandClient,
    create_camera_adapter,
    retarget_qpos_to_hand_angles,
)

_SCENE_DIR = Path(__file__).resolve().parent / "scene"

# HandRetargeter 12 维 qpos 顺序（源自 URDF dof_joint_names）：
# index(0:2), middle(2:4), pinky(4:6), ring(6:8), thumb(8:12)。
FINGER_QPOS_SLICES = {
    "index":  (0, 1),
    "middle": (2, 3),
    "pinky":  (4, 5),
    "ring":   (6, 7),
    "thumb":  (8, 9, 10, 11),
}

CURLED_QPOS_TH = 0.2   # 若某指对应段全部 < 此值，视为“输出仍伸直”

def _make_rm65_inspire_config(scene_name: str, hand_side: str) -> dict:
    """Build single-arm RM65 + Inspire Hand simulation config for right or left hand."""
    return {
        "scene_xml": str(_SCENE_DIR / scene_name),
        "hand_side": hand_side,
        "site_name": "rm65_ee_site",
        "base_body_name": "base_link",
        "home_qpos": np.array([0.0, -0.522, -1.81, 0.0099, 0.782, 0.0], dtype=np.float64),
        "position_scale": 1.5,
        "num_arm_actuators": 6,
        "num_hand_actuators": 12,
        "hand_qpos_mapping": [8, 9, 10, 11, 0, 1, 2, 3, 6, 7, 4, 5],
    }


ROBOT_CONFIGS = {
    "rm65_inspire": _make_rm65_inspire_config("scene_rm65_inspire.xml", "right"),
    "rm65_inspire_left": _make_rm65_inspire_config("scene_rm65_inspire_left.xml", "left"),
}

def _render_monitor_pair(
    vis_cam: np.ndarray,
    sim_rgb: np.ndarray,
    frame_idx: int,
    qpos: np.ndarray | None,
    contradictions: list[str],
) -> np.ndarray:
    """Combine camera debug view and MuJoCo Inspire Hand render side-by-side."""
    sim_bgr = cv2.cvtColor(sim_rgb, cv2.COLOR_RGB2BGR)
    h = vis_cam.shape[0]
    sim_resized = cv2.resize(sim_bgr, (h, h), interpolation=cv2.INTER_LINEAR)
    cv2.putText(sim_resized, f"MuJoCo Inspire Hand (f={frame_idx})", (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    if qpos is not None:
        cv2.putText(sim_resized, f"I:{np.round(qpos[0:2],2)} M:{np.round(qpos[2:4],2)}", (10, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(sim_resized, f"P:{np.round(qpos[4:6],2)} R:{np.round(qpos[6:8],2)}", (10, 72),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        cv2.putText(sim_resized, f"T:{np.round(qpos[8:12],2)}", (10, 92),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    if contradictions:
        cv2.putText(sim_resized, f"GATE: {','.join(contradictions)}", (10, h - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    return np.hstack([vis_cam, sim_resized])


def _run_headless_monitor(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    config: dict,
    camera_input: CameraInputAdapter,
    hand_retargeter: HandRetargeter,
    tracker: WristTracker,
    args: argparse.Namespace,
) -> None:
    """Run teleop_sim_camera headlessly on live camera and save Camera+MuJoCo snapshots."""
    out_dir = Path(args.monitor_dir).expanduser().resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cam = mujoco.MjvCamera()
    palm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "palm")
    cam.lookat[:] = data.xpos[palm_id] + np.array([0.05, 0.0, 0.0]) if palm_id != -1 else [0.54, 0.01, 0.32]
    cam.distance = 0.32
    cam.azimuth = 140.0
    cam.elevation = -25.0
    renderer = mujoco.Renderer(model, height=480, width=480)

    num_arm_actuators = config["num_arm_actuators"]
    num_hand_actuators = config["num_hand_actuators"]
    mapping = config.get("hand_qpos_mapping")
    latest_hand_qpos = None
    qpos_filter = AdaptiveQposFilter()
    captured_vis: dict[str, np.ndarray | None] = {"frame": None}

    def _fake_imshow(_win: str, img: np.ndarray) -> None:
        captured_vis["frame"] = img.copy()

    t_start = time.time()
    frame_idx = 0
    valid_frames = 0
    tiles: list[np.ndarray] = []
    gate_events: list[dict] = []

    with (
        patch.object(cv2, "imshow", side_effect=_fake_imshow),
        patch.object(cv2, "waitKey", return_value=-1),
    ):
        while time.time() - t_start < args.seconds:
            captured_vis["frame"] = None
            ok = camera_input.poll()
            contradictions: list[str] = []

            if ok:
                valid_frames += 1
                wrist = camera_input.get_wrist_pose("right")
                if wrist is not None:
                    tracker.update(*wrist)
                if hand_retargeter.available:
                    pts = camera_input.get_landmarks_mediapipe("right")
                    if pts is not None:
                        result = hand_retargeter.retarget_mediapipe(pts)
                        if result is not None:
                            guarded = apply_extension_guard(
                                result, camera_input.get_finger_extension_alphas(), FINGER_QPOS_SLICES
                            )
                            latest_hand_qpos = qpos_filter.next(guarded)
                            states = camera_input.get_finger_states()
                            for name, sl in FINGER_QPOS_SLICES.items():
                                if states.get(name, 1) == 0:
                                    seg = np.array(latest_hand_qpos[list(sl)])
                                    if np.all(seg < CURLED_QPOS_TH):
                                        contradictions.append(name)

            if latest_hand_qpos is not None:
                mapped = latest_hand_qpos[mapping] if mapping else latest_hand_qpos
                data.ctrl[num_arm_actuators : num_arm_actuators + num_hand_actuators] = (
                    mapped[:num_hand_actuators]
                )

            for _ in range(10):
                mujoco.mj_step(model, data)

            if contradictions:
                gate_events.append({"frame": frame_idx, "fingers": contradictions})

            if captured_vis["frame"] is not None and (frame_idx % args.sample_every == 0 or contradictions):
                if palm_id != -1:
                    cam.lookat[:] = data.xpos[palm_id] + np.array([0.05, 0.0, 0.0])
                renderer.update_scene(data, camera=cam)
                sim_rgb = renderer.render()
                pair = _render_monitor_pair(captured_vis["frame"], sim_rgb, frame_idx, latest_hand_qpos, contradictions)
                cv2.imwrite(str(out_dir / f"frame_{frame_idx:05d}.png"), pair)
                if len(tiles) < 12:
                    tiles.append(cv2.resize(pair, (560, 240), interpolation=cv2.INTER_AREA))

            frame_idx += 1

    if tiles:
        cols = 3
        rows = math.ceil(len(tiles) / cols)
        sheet = np.zeros((rows * 240, cols * 560, 3), dtype=np.uint8)
        for idx, tile in enumerate(tiles):
            r, c = divmod(idx, cols)
            sheet[r * 240 : (r + 1) * 240, c * 560 : (c + 1) * 560] = tile
        cv2.imwrite(str(out_dir / "contact_sheet.png"), sheet)

    summary = {
        "total_frames": frame_idx,
        "valid_hand_frames": valid_frames,
        "gate_contradictions": len(gate_events),
        "out_dir": str(out_dir),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[HeadlessMonitor] {json.dumps(summary)}")


def _run_single_arm(config: dict, args: argparse.Namespace) -> None:
    model = mujoco.MjModel.from_xml_path(str(Path(config["scene_xml"]).resolve()))
    data = mujoco.MjData(model)
    ik_data = mujoco.MjData(model)

    home_qpos = config["home_qpos"]
    data.qpos[:len(home_qpos)] = home_qpos
    data.ctrl[:len(home_qpos)] = home_qpos
    mujoco.mj_forward(model, data)

    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, config["site_name"])
    if site_id == -1: raise ValueError(f"Site '{config['site_name']}' not found.")
    
    initial_site_pos = data.site_xpos[site_id].copy()
    initial_site_quat = matrix_to_quaternion(data.site_xmat[site_id].reshape(3, 3).copy())
    base_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, config["base_body_name"])
    base_xmat = data.xmat[base_body_id].reshape(3, 3).copy() if base_body_id != -1 else None

    inspire_cfg = args.hand_config or str(default_mediapipe_inspire_config_path())
    hand_retargeter = HandRetargeter(inspire_cfg, "right")

    use_depth = args.use_depth if args.rm65_ip else (not args.no_depth)
    camera_input = create_camera_adapter(cia, use_depth=use_depth, camera_id=args.camera_id, fallback_rgb=True)
    hand_side = config.get("hand_side", "right")
    print(f"  Input: Camera (right-hand tracking, use_depth={use_depth}) -> RM65 + Inspire ({hand_side} hand sim)")

    rm65_client: RM65HandClient | None = None
    hand_sender: AsyncHandSender | None = None
    open_is_1000 = not args.zero_is_open
    open_val = 1000 if open_is_1000 else 0
    if args.rm65_ip:
        rm65_client = RM65HandClient(args.rm65_ip, args.rm65_port, timeout=2.0)
        rm65_client.connect()
        ver = rm65_client.get_arm_software_version()
        volt = rm65_client.get_tool_voltage()
        print(
            f"  Real Hand: {args.rm65_ip}:{args.rm65_port} version={ver} tool_voltage={volt} "
            f"channels={INSPIRE_CHANNEL_NAMES} (open_is_1000={open_is_1000})"
        )
        rm65_client.set_hand_speed(args.hand_speed)
        rm65_client.set_hand_force(args.hand_force)
        rm65_client.set_hand_angle([open_val] * 6, block=True)
        hand_log = Path(__file__).resolve().parent.parent / "real_control" / "logs" / f"hand_cmd_{time.strftime('%Y%m%d_%H%M%S')}.log"
        hand_sender = AsyncHandSender(
            rm65_client,
            rate_hz=args.hand_rate_hz,
            deadband=args.hand_deadband,
            use_follow=False,
            log_path=hand_log,
            smooth=True,
            min_angle=args.hand_min_angle if open_is_1000 else 0,
            max_angle=1000 if open_is_1000 else (1000 - args.hand_min_angle),
        )
        hand_sender.log_event("init", {
            "speed": args.hand_speed,
            "force": args.hand_force,
            "min_angle": args.hand_min_angle,
            "open_val": open_val,
        })
        hand_sender.start()
        print(f"  Real Hand safety: min_angle={args.hand_min_angle} speed={args.hand_speed} force={args.hand_force} log={hand_log}")
    
    tracker = WristTracker(
        initial_site_pos, initial_site_quat,
        position_scale=config["position_scale"], 
        ema_alpha=0.5,
        negate_rot_xy=False, 
        base_xmat=base_xmat,
    )

    latest_hand_qpos = None
    qpos_filter = AdaptiveQposFilter()
    q_sol = data.qpos[:model.nq].copy()
    num_arm_actuators = config["num_arm_actuators"]
    num_hand_actuators = config["num_hand_actuators"]

    try:
        if args.headless_monitor:
            _run_headless_monitor(model, data, config, camera_input, hand_retargeter, tracker, args)
            return
        with viewer.launch_passive(model, data) as vis:
            vis.cam.azimuth = 140.0
            vis.cam.elevation = -25.0
            vis.cam.distance = 1.5
            vis.cam.lookat[:] = [0.0, 0.0, 0.5]

            while vis.is_running():
                loop_start = time.time()

                if camera_input.poll():
                    wrist = camera_input.get_wrist_pose("right")
                    if wrist is not None:
                        robot_position, robot_quaternion = wrist
                        tracker.update(robot_position, robot_quaternion)

                    if hand_retargeter.available:
                        pts = camera_input.get_landmarks_mediapipe("right")
                        if pts is not None:
                            result = hand_retargeter.retarget_mediapipe(pts)
                            if result is not None and np.all(np.isfinite(result)):
                                guarded = apply_extension_guard(
                                    result, camera_input.get_finger_extension_alphas(), FINGER_QPOS_SLICES
                                )
                                latest_hand_qpos = qpos_filter.next(guarded)
                                if hand_sender is not None:
                                    hand_sender.submit(
                                        retarget_qpos_to_hand_angles(
                                            latest_hand_qpos,
                                            open_is_1000=open_is_1000,
                                            min_angle=args.hand_min_angle,
                                        )
                                    )

                                # ---- QposDiag：约每 2 秒一次 ----
                                if int(time.time() * 10) % 20 == 0:
                                    states = camera_input.get_finger_states()
                                    print(f"[QposDiag] qpos={np.round(latest_hand_qpos, 3)} states={states}")

                                # ---- GateDiag：检测说蜷、输出却伸直，打印矛盾 ----
                                states = camera_input.get_finger_states()
                                for name, sl in FINGER_QPOS_SLICES.items():
                                    if states.get(name, 1) == 0:  # 检测说蜷
                                        seg = np.array(latest_hand_qpos[list(sl)])
                                        if np.all(seg < CURLED_QPOS_TH):
                                            print(f"[GateDiag] {name}: st=0 but qpos={np.round(seg,3)} (output straight)")

                # =========================================================
                # 机械臂不动，只动灵巧手
                # =========================================================

                if latest_hand_qpos is not None:
                    mapping = config.get("hand_qpos_mapping")
                    mapped = latest_hand_qpos[mapping] if mapping else latest_hand_qpos
                    data.ctrl[num_arm_actuators : num_arm_actuators + num_hand_actuators] = (
                        mapped[:num_hand_actuators]
                    )

                mujoco.mj_step(model, data)
                vis.sync()
                time.sleep(model.opt.timestep)
    finally:
        if hand_sender is not None:
            hand_sender.stop()
        if rm65_client is not None:
            try:
                rm65_client.set_hand_angle([open_val] * 6, block=True, wait_reply=True)
            except Exception as exc:
                print(f"  [RM65 Warn] failed to reset hand on exit: {exc}")
            rm65_client.close()
        camera_input.stop()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", default="rm65_inspire", choices=sorted(ROBOT_CONFIGS.keys()))
    parser.add_argument(
        "--hand-side",
        choices=["right", "left"],
        default=None,
        help="Simulated Inspire hand side ('left' mirrors right-hand camera input cleanly)",
    )
    parser.add_argument("--position-scale", type=float, default=1.5)
    parser.add_argument("--hand-config", default=None)
    parser.add_argument("--headless-monitor", action="store_true")
    parser.add_argument("--seconds", type=float, default=8.0)
    parser.add_argument("--sample-every", type=int, default=8)
    parser.add_argument(
        "--monitor-dir",
        default=str(_Path(__file__).resolve().parent.parent.parent.parent / "outputs" / "live_monitor"),
    )
    parser.add_argument("--camera-id", type=int, default=None, help="Optional V4L2 camera index (default: auto-detect Astra Pro)")
    parser.add_argument("--no-depth", action="store_true", help="Skip OpenNI2 USB depth stream (RGB-only hand mode)")
    parser.add_argument("--use-depth", action="store_true", help="Force OpenNI2 USB depth probe even when --rm65-ip is set")
    parser.add_argument("--rm65-ip", default=None, help="Optional RM65 controller IP to mirror hand control onto real Inspire Hand")
    parser.add_argument("--rm65-port", type=int, default=8080, help="RM65 JSON TCP port")
    parser.add_argument("--hand-rate-hz", type=float, default=15.0, help="Max real hand command rate (Hz)")
    parser.add_argument("--hand-deadband", type=int, default=14, help="Min per-channel angle delta (0..1000) to trigger real hand send")
    parser.add_argument("--hand-speed", type=int, default=500, help="Real Inspire hand speed (1..1000)")
    parser.add_argument("--hand-force", type=int, default=350, help="Real Inspire hand force (1..1000)")
    parser.add_argument("--hand-min-angle", type=int, default=70, help="Safety floor for closed angle (0..900, avoid 0 bottom-out)")
    parser.add_argument("--zero-is-open", action="store_true", help="Use 0=open, 1000=closed instead of 1000=open, 0=closed")
    args = parser.parse_args()
    robot_name = args.robot
    if args.hand_side == "left" and robot_name == "rm65_inspire":
        robot_name = "rm65_inspire_left"
    elif args.hand_side == "right" and robot_name == "rm65_inspire_left":
        robot_name = "rm65_inspire"
    config = ROBOT_CONFIGS[robot_name]
    _run_single_arm(config, args)

if __name__ == "__main__":
    main()