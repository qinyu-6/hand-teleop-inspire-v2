#!/usr/bin/env python3
"""Run live MuJoCo teleop while recording raw camera/depth and exporting side-by-side sim video on exit."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

import mujoco
import numpy as np
from mujoco import viewer

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_VR_TELEOP_DIR = _PROJECT_ROOT / "third_party" / "vr_teleop"
_ANYDEX_DIR = _VR_TELEOP_DIR / "third_party" / "AnyDexRetarget"
_CAMERA_DIR = _VR_TELEOP_DIR / "camera_input"

for _p in (_VR_TELEOP_DIR, _ANYDEX_DIR, _CAMERA_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from camera_input_adapter import CameraInputAdapter  # noqa: E402
from util.hand_retarget import (  # noqa: E402
    HandRetargeter,
    apply_extension_guard,
    default_mediapipe_inspire_config_path,
)

_SCENE_XML = _VR_TELEOP_DIR / "example" / "scene" / "scene_rm65_inspire.xml"
_HOME_QPOS = np.array([0.0, -0.522, -1.81, 0.0099, 0.782, 0.0], dtype=np.float64)
_HAND_QPOS_MAPPING = [8, 9, 10, 11, 0, 1, 2, 3, 6, 7, 4, 5]
_NUM_ARM_ACTUATORS = 6
_NUM_HAND_ACTUATORS = 12
_FINGER_QPOS_SLICES = {
    "index": (0, 1),
    "middle": (2, 3),
    "pinky": (4, 5),
    "ring": (6, 7),
    "thumb": (8, 9, 10, 11),
}


class _TapDepthFrame:
    """Pass-through depth frame wrapper capturing uint16 array."""

    def __init__(self, frame) -> None:
        self._frame = frame
        self.height = frame.height
        self.width = frame.width
        buf = np.frombuffer(frame.get_buffer_as_uint16(), dtype=np.uint16)
        self.array = buf.reshape((self.height, self.width)).copy()

    def get_buffer_as_uint16(self):
        return self._frame.get_buffer_as_uint16()


class _TapDepthStream:
    """Intercepts depth_stream.read_frame() without modifying CameraInputAdapter."""

    def __init__(self, stream, state: dict) -> None:
        self._stream = stream
        self._state = state

    def read_frame(self):
        tapped = _TapDepthFrame(self._stream.read_frame())
        self._state["last_depth"] = tapped.array
        return tapped

    def stop(self):
        return self._stream.stop()


class _TapCap:
    """Intercepts cap.read() to buffer raw BGR + matching depth + relative timestamp."""

    def __init__(self, cap, state: dict) -> None:
        self._cap = cap
        self._state = state

    def read(self):
        ret, frame = self._cap.read()
        if ret and frame is not None:
            self._state["pending_color"] = frame.copy()
            self._state["pending_ts"] = time.time() - self._state["t0"]
        else:
            self._state["pending_color"] = None
        return ret, frame

    def release(self):
        return self._cap.release()


def _commit_buffered_frame(state: dict) -> int | None:
    """Pair pending color frame with latest depth read in the same poll() call."""
    color = state.pop("pending_color", None)
    if color is None:
        return None
    depth = state.pop("last_depth", None)
    if depth is None:
        depth = np.full(color.shape[:2], 800, dtype=np.uint16)
    ts = state.pop("pending_ts", time.time() - state["t0"])
    frames = state["frames"]
    frames.append((ts, color, depth))
    return len(frames) - 1


def _save_and_render(clip_dir: Path, eval_dir: Path, state: dict, sample_every: int) -> None:
    """Flush recorded frames to disk and render offline Camera+MuJoCo side-by-side MP4."""
    frames = list(state["frames"])
    if not frames:
        print("[RecordLive] No frames captured; skipping save.")
        return

    if clip_dir.exists():
        shutil.rmtree(clip_dir)
    clip_dir.mkdir(parents=True, exist_ok=True)

    timestamps = []
    for idx, (ts, color, depth) in enumerate(frames):
        import cv2

        cv2.imwrite(str(clip_dir / f"color_{idx:05d}.png"), color)
        np.save(str(clip_dir / f"depth_{idx:05d}.npy"), depth)
        timestamps.append(float(ts))

    meta = {
        "num_frames": len(frames),
        "duration_s": float(timestamps[-1] - timestamps[0]) if len(timestamps) > 1 else 0.0,
        "timestamps": timestamps,
        "live_trace": state["live_trace"],
    }
    (clip_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[RecordLive] Saved {len(frames)} raw frames ({meta['duration_s']:.2f}s) -> {clip_dir}")

    env = os.environ.copy()
    env["MUJOCO_GL"] = "egl"
    cmd = [
        sys.executable,
        str(_PROJECT_ROOT / "scripts" / "eval_vr_teleop_clip.py"),
        "--clip-dir",
        str(clip_dir),
        "--out-dir",
        str(eval_dir),
        "--sample-every",
        str(sample_every),
        "--save-video",
    ]
    print(f"[RecordLive] Rendering Camera+MuJoCo side-by-side video -> {eval_dir / 'side_by_side.mp4'}")
    subprocess.run(cmd, env=env, check=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Live teleop + raw/sim recorder")
    parser.add_argument("--clip-dir", type=Path, default=_PROJECT_ROOT / "outputs" / "live_rec_clip")
    parser.add_argument("--eval-dir", type=Path, default=_PROJECT_ROOT / "outputs" / "live_rec_eval")
    parser.add_argument("--max-frames", type=int, default=1500, help="Rolling buffer size (~50s at 30fps)")
    parser.add_argument("--seconds", type=float, default=0.0, help="Optional auto-stop seconds (0 = until 'q')")
    parser.add_argument("--sample-every", type=int, default=10)
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(_SCENE_XML.resolve()))
    data = mujoco.MjData(model)
    data.qpos[: len(_HOME_QPOS)] = _HOME_QPOS
    data.ctrl[: len(_HOME_QPOS)] = _HOME_QPOS
    mujoco.mj_forward(model, data)

    retargeter = HandRetargeter(str(default_mediapipe_inspire_config_path()), "right")
    camera_input = CameraInputAdapter()

    tap_state = {
        "t0": time.time(),
        "frames": deque(maxlen=max(100, args.max_frames)),
        "live_trace": [],
    }
    camera_input._cap = _TapCap(camera_input._cap, tap_state)
    camera_input._depth_stream = _TapDepthStream(camera_input._depth_stream, tap_state)

    latest_hand_qpos = None
    t_start = time.time()

    try:
        with viewer.launch_passive(model, data) as vis:
            vis.cam.azimuth = 140.0
            vis.cam.elevation = -25.0
            vis.cam.distance = 1.5
            vis.cam.lookat[:] = [0.0, 0.0, 0.5]

            while vis.is_running():
                if args.seconds > 0.0 and (time.time() - t_start) >= args.seconds:
                    break
                ok = camera_input.poll()
                buf_idx = _commit_buffered_frame(tap_state)

                if ok and retargeter.available:
                    pts = camera_input.get_landmarks_mediapipe("right")
                    if pts is not None:
                        result = retargeter.retarget_mediapipe(pts)
                        if result is not None:
                            latest_hand_qpos = apply_extension_guard(
                                result,
                                camera_input.get_finger_extension_alphas("right"),
                                _FINGER_QPOS_SLICES,
                            )
                            if buf_idx is not None:
                                tap_state["live_trace"].append({
                                    "buf_idx": buf_idx,
                                    "states": camera_input.get_finger_states("right"),
                                    "qpos": np.round(latest_hand_qpos, 3).tolist(),
                                })

                if latest_hand_qpos is not None:
                    mapped = latest_hand_qpos[_HAND_QPOS_MAPPING]
                    data.ctrl[_NUM_ARM_ACTUATORS : _NUM_ARM_ACTUATORS + _NUM_HAND_ACTUATORS] = (
                        mapped[:_NUM_HAND_ACTUATORS]
                    )

                mujoco.mj_step(model, data)
                vis.sync()
                time.sleep(model.opt.timestep)
    except KeyboardInterrupt:
        pass
    finally:
        camera_input.stop()

    _save_and_render(
        clip_dir=args.clip_dir.expanduser().resolve(),
        eval_dir=args.eval_dir.expanduser().resolve(),
        state=tap_state,
        sample_every=args.sample_every,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
