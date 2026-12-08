#!/usr/bin/env python3
"""Record color + optional OpenNI2 depth clip for reproducible vr_teleop tuning (`vr_teleop` env)."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_REDIST = (
    _PROJECT_ROOT
    / "third_party"
    / "vr_teleop"
    / "camera_input"
    / "OpenNI-Linux-x64-2.3"
    / "Redist"
)


def _init_openni(redist_path: Path):
    """Initialize OpenNI2 depth stream if available; return `(openni2_mod, dev, stream)` or `(None, None, None)`."""
    try:
        from openni import openni2

        openni2.initialize(str(redist_path))
        dev = openni2.Device.open_any()
        stream = dev.create_depth_stream()
        stream.start()
        if dev.is_image_registration_mode_supported(openni2.IMAGE_REGISTRATION_DEPTH_TO_COLOR):
            dev.set_image_registration_mode(openni2.IMAGE_REGISTRATION_DEPTH_TO_COLOR)
        print(f"[Record] OpenNI2 depth stream active ({redist_path})")
        return openni2, dev, stream
    except Exception as exc:
        print(f"[Record] OpenNI2 unavailable ({exc}); falling back to synthetic 800mm depth.")
        return None, None, None


def record_clip(
    out_dir: Path,
    camera_id: int,
    seconds: float,
    delay_seconds: float,
    auto_start: bool,
    use_depth: bool,
    redist_path: Path,
) -> None:
    """Capture color + depth frames into `out_dir`."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    openni2_mod, dev, depth_stream = _init_openni(redist_path) if use_depth else (None, None, None)

    cap = cv2.VideoCapture(camera_id, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera device {camera_id}")

    recording = auto_start
    counting_down = False
    countdown_start = 0.0
    rec_start = time.time() if auto_start else 0.0
    frame_idx = 0
    timestamps: list[float] = []

    try:
        while True:
            ok, color = cap.read()
            if not ok or color is None:
                continue

            if depth_stream is not None:
                dframe = depth_stream.read_frame()
                depth = np.frombuffer(dframe.get_buffer_as_uint16(), dtype=np.uint16).reshape(
                    (dframe.height, dframe.width)
                ).copy()
            else:
                depth = np.full(color.shape[:2], 800, dtype=np.uint16)

            vis = color.copy()
            now = time.time()

            if counting_down:
                rem = delay_seconds - (now - countdown_start)
                if rem <= 0.0:
                    counting_down = False
                    recording = True
                    rec_start = now
                else:
                    sec_int = int(np.ceil(rem))
                    cv2.putText(
                        vis,
                        f"GET READY: {rem:.1f}s (Place hand in center)",
                        (12, 32),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 165, 255),
                        2,
                    )
                    h, w = vis.shape[:2]
                    cv2.putText(
                        vis,
                        str(sec_int),
                        (w // 2 - 28, h // 2 + 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        3.0,
                        (0, 165, 255),
                        6,
                    )

            if not recording and not counting_down:
                cv2.putText(
                    vis,
                    f"Ready: SPACE=Start ({delay_seconds:.0f}s countdown)  Q=Quit",
                    (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                )
            elif recording:
                elapsed = now - rec_start
                cv2.imwrite(str(out_dir / f"color_{frame_idx:05d}.png"), color)
                np.save(str(out_dir / f"depth_{frame_idx:05d}.npy"), depth)
                timestamps.append(elapsed)
                frame_idx += 1

                cv2.circle(vis, (24, 28), 8, (0, 0, 255), -1)
                cv2.putText(
                    vis,
                    f"REC {elapsed:.1f}s / {seconds:.1f}s (frames={frame_idx})",
                    (42, 34),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 0, 255),
                    2,
                )
                if elapsed >= seconds:
                    break

            cv2.imshow("Record Hand Clip", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                if not recording and not counting_down:
                    if delay_seconds > 0.0:
                        counting_down = True
                        countdown_start = time.time()
                    else:
                        recording = True
                        rec_start = time.time()
                elif recording:
                    break
    finally:
        cap.release()
        if depth_stream is not None:
            depth_stream.stop()
        if openni2_mod is not None:
            openni2_mod.unload()
        cv2.destroyAllWindows()

    meta = {
        "camera_id": camera_id,
        "num_frames": frame_idx,
        "has_real_depth": depth_stream is not None,
        "duration_s": timestamps[-1] if timestamps else 0.0,
        "timestamps": timestamps,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[Record] Saved {frame_idx} frames ({meta['duration_s']:.2f}s) to {out_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Record hand clip for vr_teleop offline evaluation")
    parser.add_argument("--camera-id", type=int, default=2)
    parser.add_argument("--seconds", type=float, default=12.0)
    parser.add_argument("--delay", type=float, default=5.0, help="Countdown seconds after pressing SPACE")
    parser.add_argument("--auto-start", action="store_true")
    parser.add_argument("--no-depth", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=_PROJECT_ROOT / "outputs" / "recorded_clip")
    args = parser.parse_args()

    record_clip(
        out_dir=args.out_dir.expanduser().resolve(),
        camera_id=args.camera_id,
        seconds=args.seconds,
        delay_seconds=max(0.0, args.delay),
        auto_start=args.auto_start,
        use_depth=not args.no_depth,
        redist_path=_DEFAULT_REDIST,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
