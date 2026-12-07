#!/usr/bin/env python3
"""Local TCP inference server for ReJSHand (runs in the `rejshand_train` environment)."""

from __future__ import annotations

import argparse
import os
import socket
import struct
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

_REJSHAND_DIR = Path(__file__).resolve().parent.parent / "third_party" / "ReJSHand"
if str(_REJSHAND_DIR) not in sys.path:
    sys.path.insert(0, str(_REJSHAND_DIR))
os.chdir(_REJSHAND_DIR)

from cfg import _CONFIG  # noqa: E402
from hand_net import HandNet  # noqa: E402


def _recv_exact(conn: socket.socket, nbytes: int) -> bytes | None:
    """Receive exactly `nbytes` from a TCP socket, or return None on EOF."""
    chunks = []
    remaining = nbytes
    while remaining > 0:
        chunk = conn.recv(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def load_model(ckpt_path: Path, device: str = "cuda") -> HandNet:
    """Load trained HandNet weights for evaluation/inference."""
    # Ensure relative MANO paths (`models/MANO_*_C.pkl`) resolve inside ReJSHand.
    os.chdir(_REJSHAND_DIR)
    model = HandNet(_CONFIG, pretrained=False)
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"] if "state_dict" in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model


@torch.no_grad()
def infer_bgr_image(model: HandNet, bgr_img: np.ndarray, device: str = "cuda") -> tuple[np.ndarray, np.ndarray]:
    """Run ReJSHand on a BGR image and return `(uv_norm (21, 2), joints_3d (21, 3))`."""
    resized = cv2.resize(bgr_img, (224, 224), interpolation=cv2.INTER_LINEAR)
    chw = np.transpose(resized, (2, 0, 1))[None].astype(np.float32)
    tensor = torch.from_numpy(chw).to(device)
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
        out = model(tensor)
    uv = out["uv"].reshape(21, 2).float().cpu().numpy()
    joints = out["joints"].reshape(21, 3).float().cpu().numpy()
    return uv.astype(np.float32), joints.astype(np.float32)


def serve(ckpt_path: Path, host: str, port: int, device: str) -> None:
    """Serve ReJSHand inference over TCP: receives JPEG/raw BGR bytes, returns uv + joints."""
    model = load_model(ckpt_path, device=device)
    print(f"[ReJSHandServer] Loaded {ckpt_path} on {device}, listening on {host}:{port}")

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((host, port))
        srv.listen(1)
        while True:
            conn, addr = srv.accept()
            print(f"[ReJSHandServer] Client connected: {addr}")
            with conn:
                while True:
                    header = _recv_exact(conn, 4)
                    if header is None:
                        break
                    (payload_len,) = struct.unpack("!I", header)
                    payload = _recv_exact(conn, payload_len)
                    if payload is None:
                        break
                    arr = np.frombuffer(payload, dtype=np.uint8)
                    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if bgr is None:
                        uv = np.zeros((21, 2), dtype=np.float32)
                        joints = np.zeros((21, 3), dtype=np.float32)
                    else:
                        uv, joints = infer_bgr_image(model, bgr, device=device)
                    conn.sendall(uv.tobytes() + joints.tobytes())
            print("[ReJSHandServer] Client disconnected")


def main() -> int:
    parser = argparse.ArgumentParser(description="ReJSHand TCP inference server")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=_REJSHAND_DIR / "train_log" / "models_fastvit_ma36" / "latest",
        help="Path to ReJSHand checkpoint",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5588)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    serve(args.ckpt.expanduser().resolve(), args.host, args.port, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
