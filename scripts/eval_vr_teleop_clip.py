#!/usr/bin/env python3
"""Offline evaluator for vr_teleop: replays recorded frames and renders MuJoCo Inspire Hand."""

from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import csv
import json
import math
import shutil
import sys
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import mediapipe as mp
import mujoco
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_VR_TELEOP_DIR = _PROJECT_ROOT / "third_party" / "vr_teleop"
_ANYDEX_DIR = _VR_TELEOP_DIR / "third_party" / "AnyDexRetarget"
_CAMERA_DIR = _VR_TELEOP_DIR / "camera_input"

for _p in (_VR_TELEOP_DIR, _ANYDEX_DIR, _CAMERA_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import camera_input_adapter as cia  # noqa: E402
from util.hand_retarget import (  # noqa: E402
    AdaptiveQposFilter,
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
_CURLED_QPOS_TH = 0.2


class _FakeDepthFrame:
    """Minimal OpenNI2 VideoFrame stand-in backed by a uint16 depth numpy array."""

    def __init__(self, depth_u16: np.ndarray) -> None:
        self._buf = np.ascontiguousarray(depth_u16, dtype=np.uint16)
        self.height, self.width = self._buf.shape

    def get_buffer_as_uint16(self) -> bytes:
        return self._buf.tobytes()


class _FakeDepthStream:
    """Minimal OpenNI2 stream stand-in."""

    def __init__(self, depths: list[np.ndarray]) -> None:
        self._depths = depths
        self.idx = 0

    def read_frame(self) -> _FakeDepthFrame:
        frame = self._depths[min(self.idx, len(self._depths) - 1)]
        return _FakeDepthFrame(frame)


class _FakeCap:
    """Minimal cv2.VideoCapture stand-in."""

    def __init__(self, colors: list[np.ndarray], depth_stream: _FakeDepthStream) -> None:
        self._colors = colors
        self._depth_stream = depth_stream
        self.idx = 0

    def read(self):
        if self.idx >= len(self._colors):
            return False, None
        self._depth_stream.idx = self.idx
        frame = self._colors[self.idx]
        self.idx += 1
        return True, frame.copy()

    def release(self) -> None:
        pass


def _build_offline_adapter(colors: list[np.ndarray], depths: list[np.ndarray]) -> cia.CameraInputAdapter:
    """Construct `CameraInputAdapter` wired to recorded frames without opening hardware."""
    adapter = cia.CameraInputAdapter.__new__(cia.CameraInputAdapter)
    adapter._depth_stream = _FakeDepthStream(depths)
    adapter._cap = _FakeCap(colors, adapter._depth_stream)
    adapter._mp_hands = mp.solutions.hands
    adapter._hands = adapter._mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.7,
    )
    adapter._mp_draw = mp.solutions.drawing_utils
    adapter._z_history = cia.deque(maxlen=cia.Z_HISTORY_LEN)
    adapter._pending_vals = cia.deque(maxlen=cia.UNLOCK_FRAMES)
    adapter._last_smoothed_z = 0.0
    adapter._anchor_z_mm = 0.0
    adapter._anchor_hand_size = 0.0
    adapter._latest_landmarks_21x3 = None
    adapter._latest_wrist_pos_m = None
    adapter._latest_pinch = None
    adapter._initial_depth = None
    adapter._initial_wrist_x = None
    adapter._initial_wrist_y = None
    adapter._warmup_frames = cia.CameraInputAdapter.__init__.__defaults__[0] if False else 30
    adapter._warmup_count = 0
    adapter._calib_start_time = None
    adapter._calib_lengths = []
    adapter._calib_bends = []
    adapter._base_lengths = None
    adapter._base_bends = None
    adapter._world_scale = 1.0
    adapter._world_ema = None
    adapter._base_chain_segs = None
    adapter._frame_count = 0
    adapter._last_fps_time = time.time()
    adapter._latest_index_flexion = 0.0
    adapter._len_ema = {n: None for n in cia.FINGER_CHAINS}
    adapter._bend_ema = {n: None for n in cia.FINGER_CHAINS}
    adapter._len_state = {n: 1 for n in cia.FINGER_CHAINS}
    adapter._ext_alphas = {n: None for n in cia.FINGER_CHAINS}
    adapter._out_len_state = dict(adapter._len_state)
    adapter._out_ext_alphas = {n: 0.0 for n in cia.FINGER_CHAINS}
    adapter._smooth_out_alphas = None
    adapter._single4_latch = False
    adapter._s4_lp_ema = None
    adapter._s4_frac_ema = None
    return adapter


def _load_clip(clip_dir: Path) -> tuple[list[np.ndarray], list[np.ndarray], list[float]]:
    """Load recorded color PNGs, depth NPYs, and timestamps."""
    color_paths = sorted(clip_dir.glob("color_*.png"))
    if not color_paths:
        raise FileNotFoundError(f"No color_*.png frames found in {clip_dir}")

    colors: list[np.ndarray] = []
    depths: list[np.ndarray] = []
    for cp in color_paths:
        img = cv2.imread(str(cp))
        if img is None:
            continue
        dp = cp.with_name(cp.name.replace("color_", "depth_").replace(".png", ".npy"))
        depth = np.load(str(dp)) if dp.exists() else np.full(img.shape[:2], 800, dtype=np.uint16)
        colors.append(img)
        depths.append(depth.astype(np.uint16))

    meta_path = clip_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        timestamps = list(meta.get("timestamps", []))
    else:
        timestamps = [i / 30.0 for i in range(len(colors))]
    if len(timestamps) < len(colors):
        timestamps = [i / 30.0 for i in range(len(colors))]
    return colors, depths, timestamps


def _render_side_by_side(
    vis_cam: np.ndarray,
    sim_rgb: np.ndarray,
    frame_idx: int,
    qpos: np.ndarray | None,
    contradictions: list[str],
) -> np.ndarray:
    """Create a side-by-side image of camera debug view and MuJoCo Inspire Hand render."""
    sim_bgr = cv2.cvtColor(sim_rgb, cv2.COLOR_RGB2BGR)
    h = vis_cam.shape[0]
    sim_resized = cv2.resize(sim_bgr, (h, h), interpolation=cv2.INTER_LINEAR)

    cv2.putText(sim_resized, f"MuJoCo Inspire Hand (frame {frame_idx})", (10, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    if qpos is not None:
        line1 = f"I:{np.round(qpos[0:2],2)} M:{np.round(qpos[2:4],2)}"
        line2 = f"P:{np.round(qpos[4:6],2)} R:{np.round(qpos[6:8],2)}"
        line3 = f"T:{np.round(qpos[8:12],2)}"
        for row, txt in enumerate((line1, line2, line3)):
            cv2.putText(sim_resized, txt, (10, 52 + row * 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
    if contradictions:
        cv2.putText(sim_resized, f"GATE_MISMATCH: {','.join(contradictions)}", (10, h - 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

    return np.hstack([vis_cam, sim_resized])


def _make_contact_sheet(images: list[np.ndarray], cols: int = 3) -> np.ndarray | None:
    """Tile keyframe comparison images into a compact grid."""
    if not images:
        return None
    thumb_h, thumb_w = 240, 560
    thumbs = [cv2.resize(img, (thumb_w, thumb_h), interpolation=cv2.INTER_AREA) for img in images]
    rows = math.ceil(len(thumbs) / cols)
    canvas = np.zeros((rows * thumb_h, cols * thumb_w, 3), dtype=np.uint8)
    for idx, tile in enumerate(thumbs):
        r, c = divmod(idx, cols)
        canvas[r * thumb_h : (r + 1) * thumb_h, c * thumb_w : (c + 1) * thumb_w] = tile
    return canvas


def evaluate_clip(
    clip_dir: Path,
    out_dir: Path,
    config_path: Path | None,
    sample_every: int,
    save_video: bool = False,
) -> None:
    """Replay recorded clip through CameraInputAdapter + HandRetargeter + MuJoCo Renderer."""
    colors, depths, timestamps = _load_clip(clip_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = mujoco.MjModel.from_xml_path(str(_SCENE_XML.resolve()))
    data = mujoco.MjData(model)
    data.qpos[: len(_HOME_QPOS)] = _HOME_QPOS
    data.ctrl[: len(_HOME_QPOS)] = _HOME_QPOS
    mujoco.mj_forward(model, data)

    palm_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "palm")
    cam = mujoco.MjvCamera()
    cam.lookat[:] = data.xpos[palm_id] + np.array([0.05, 0.0, 0.0]) if palm_id != -1 else [0.45, 0.0, 0.28]
    cam.distance = 0.32
    cam.azimuth = 140.0
    cam.elevation = -25.0
    renderer = mujoco.Renderer(model, height=480, width=480)

    cfg = str(config_path) if config_path else str(default_mediapipe_inspire_config_path())
    retargeter = HandRetargeter(cfg, "right")
    adapter = _build_offline_adapter(colors, depths)

    captured_vis: dict[str, np.ndarray | None] = {"frame": None}

    def _fake_imshow(_win: str, img: np.ndarray) -> None:
        captured_vis["frame"] = img.copy()

    # Deterministic virtual clock using recorded timestamps so calibration behaves realistically.
    clock = {"now": 1000.0}
    base_t = timestamps[0] if timestamps else 0.0

    def _fake_time() -> float:
        return clock["now"]

    rows: list[dict] = []
    qpos_history: list[np.ndarray] = []
    gate_events: list[dict] = []
    keyframe_images: list[np.ndarray] = []
    latest_qpos: np.ndarray | None = None
    qpos_filter = AdaptiveQposFilter()
    video_writer: cv2.VideoWriter | None = None
    if save_video and colors:
        h_cam, w_cam = colors[0].shape[:2]
        fps = (
            max(5.0, min(60.0, (len(timestamps) - 1) / max(timestamps[-1] - base_t, 1e-3)))
            if len(timestamps) > 1
            else 25.0
        )
        video_writer = cv2.VideoWriter(
            str(out_dir / "side_by_side.mp4"),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (w_cam + h_cam, h_cam),
        )

    with (
        patch.object(cv2, "imshow", side_effect=_fake_imshow),
        patch.object(cv2, "waitKey", return_value=-1),
        patch.object(cia.time, "time", side_effect=_fake_time),
    ):
        for idx in range(len(colors)):
            clock["now"] = 1000.0 + (timestamps[idx] - base_t)
            captured_vis["frame"] = None
            ok = adapter.poll()
            vis_cam = captured_vis["frame"] if captured_vis["frame"] is not None else colors[idx].copy()

            contradictions: list[str] = []
            states: dict[str, int] = {}
            emas: dict[str, float | None] = {}

            if ok:
                pts = adapter.get_landmarks_mediapipe("right")
                if pts is not None:
                    res = retargeter.retarget_mediapipe(pts)
                    if res is not None:
                        res = apply_extension_guard(
                            res, adapter.get_finger_extension_alphas("right"), _FINGER_QPOS_SLICES
                        )
                        res = qpos_filter.next(res)
                        latest_qpos = res
                        qpos_history.append(res.copy())
                        states = adapter.get_finger_states("right")
                        emas = dict(adapter._len_ema)
                        for name, sl in _FINGER_QPOS_SLICES.items():
                            if states.get(name, 1) == 0 and np.all(res[list(sl)] < _CURLED_QPOS_TH):
                                contradictions.append(name)

            if latest_qpos is not None:
                mapped = latest_qpos[_HAND_QPOS_MAPPING]
                data.ctrl[_NUM_ARM_ACTUATORS : _NUM_ARM_ACTUATORS + _NUM_HAND_ACTUATORS] = (
                    mapped[:_NUM_HAND_ACTUATORS]
                )
            for _ in range(10):
                mujoco.mj_step(model, data)

            if contradictions:
                gate_events.append({"frame": idx, "fingers": contradictions, "qpos": np.round(latest_qpos, 3).tolist()})

            save_this = (idx % sample_every == 0) or bool(contradictions)
            if save_this or video_writer is not None:
                if palm_id != -1:
                    cam.lookat[:] = data.xpos[palm_id] + np.array([0.05, 0.0, 0.0])
                renderer.update_scene(data, camera=cam)
                sim_rgb = renderer.render()
                combined = _render_side_by_side(vis_cam, sim_rgb, idx, latest_qpos, contradictions)
                if video_writer is not None:
                    video_writer.write(combined)
                if save_this:
                    cv2.imwrite(str(out_dir / f"keyframe_{idx:05d}.png"), combined)
                    if len(keyframe_images) < 12:
                        keyframe_images.append(combined)

            rows.append({
                "frame": idx,
                "ok": int(ok),
                "states": json.dumps(states),
                "emas": json.dumps({k: None if v is None else round(float(v), 3) for k, v in emas.items()}),
                "contradictions": ";".join(contradictions),
                "qpos": "" if latest_qpos is None else json.dumps(np.round(latest_qpos, 4).tolist()),
            })

    adapter._hands.close()
    if video_writer is not None:
        video_writer.release()

    with (out_dir / "frames.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["frame", "ok", "states", "emas", "contradictions", "qpos"])
        writer.writeheader()
        writer.writerows(rows)

    sheet = _make_contact_sheet(keyframe_images)
    if sheet is not None:
        cv2.imwrite(str(out_dir / "contact_sheet.png"), sheet)

    q_arr = np.array(qpos_history) if qpos_history else np.zeros((0, 12))
    per_finger = {}
    if len(q_arr) > 0:
        for name, sl in _FINGER_QPOS_SLICES.items():
            seg = q_arr[:, list(sl)]
            per_finger[name] = {
                "min": np.round(seg.min(axis=0), 3).tolist(),
                "max": np.round(seg.max(axis=0), 3).tolist(),
                "mean": np.round(seg.mean(axis=0), 3).tolist(),
            }

    summary = {
        "clip_dir": str(clip_dir),
        "total_frames": len(colors),
        "valid_hand_frames": int(sum(r["ok"] for r in rows)),
        "gate_contradiction_count": len(gate_events),
        "gate_contradiction_samples": gate_events[:10],
        "per_finger_qpos_stats": per_finger,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def main() -> int:
    parser = argparse.ArgumentParser(description="Offline evaluation of vr_teleop clip with MuJoCo rendering")
    parser.add_argument("--clip-dir", type=Path, default=_PROJECT_ROOT / "outputs" / "recorded_clip")
    parser.add_argument("--out-dir", type=Path, default=_PROJECT_ROOT / "outputs" / "eval_vis")
    parser.add_argument("--hand-config", type=Path, default=None)
    parser.add_argument("--sample-every", type=int, default=20)
    parser.add_argument("--save-video", action="store_true", help="Also write side_by_side.mp4")
    args = parser.parse_args()

    evaluate_clip(
        clip_dir=args.clip_dir.expanduser().resolve(),
        out_dir=args.out_dir.expanduser().resolve(),
        config_path=args.hand_config.expanduser().resolve() if args.hand_config else None,
        sample_every=args.sample_every,
        save_video=args.save_video,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
