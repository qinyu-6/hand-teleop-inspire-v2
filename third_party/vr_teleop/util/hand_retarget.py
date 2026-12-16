"""Hand retargeting: Quest 3 landmarks -> dexterous hand joint angles."""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Unity LH (x right, y up, z forward) -> RH (x front, y left, z up)
_UNITY_TO_RH = np.array(
    [[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    dtype=float,
)


def landmarks_to_mediapipe(raw_landmarks: list[float]) -> np.ndarray:
    """Convert 63 raw floats (Unity LH) to (21, 3) array in RH frame."""
    arr = np.array(raw_landmarks, dtype=np.float64).reshape(21, 3)
    return (_UNITY_TO_RH @ arr.T).T


def default_hand_config_path() -> Path:
    """Return default path to quest3_wuji_hand.yaml retarget config."""
    return (
        Path(__file__).resolve().parent.parent
        / "third_party"
        / "AnyDexRetarget"
        / "example"
        / "config"
        / "adaptive"
        / "quest3"
        / "quest3_wuji_hand.yaml"
    )


def default_inspire_config_path() -> Path:
    """Return default path to avp_inspire_hand.yaml retarget config."""
    return (
        Path(__file__).resolve().parent.parent
        / "third_party"
        / "AnyDexRetarget"
        / "example"
        / "config"
        / "adaptive"
        / "avp"
        / "avp_inspire_hand.yaml"
    )


def default_mediapipe_inspire_config_path() -> Path:
    """Return default path to MediaPipe Inspire Hand retarget config."""
    return (
        Path(__file__).resolve().parent.parent
        / "config"
        / "mediapipe"
        / "mediapipe_inspire_hand.yaml"
    )


def default_pico4_config_path(hand_type: str = "wuji", side: str = "right") -> Path:
    """Return default Pico4 retarget config for supported dexterous hands."""
    if hand_type == "linker_l20":
        config_name = "pico4_linker_l20_left.yaml" if side == "left" else "pico4_linker_l20.yaml"
        return (
            Path(__file__).resolve().parent.parent
            / "third_party"
            / "AnyDexRetarget"
            / "example"
            / "config"
            / "adaptive"
            / "pico4"
            / config_name
        )
    config_name = {
        "wuji": "pico4_wuji_hand.yaml",
        "inspire": "pico4_inspire_hand.yaml",
    }.get(hand_type)
    if config_name is None:
        raise ValueError(f"No default Pico4 retarget config for hand type: {hand_type}")
    return (
        Path(__file__).resolve().parent.parent
        / "config"
        / "pico4"
        / config_name
    )


def default_linker_l20_config_path(input_source: str = "quest3", side: str = "right") -> Path:
    """Return default linker_l20 retarget config for a given input source."""
    source_map = {
        "quest3": "quest3_linker_l20.yaml",
        "avp": "avp_linker_l20.yaml",
        "mediapipe": "mediapipe_linker_l20.yaml",
        "pico4": "pico4_linker_l20_left.yaml" if side == "left" else "pico4_linker_l20.yaml",
    }
    folder = input_source if input_source in source_map else "quest3"
    config_name = source_map.get(input_source, "quest3_linker_l20.yaml")
    return (
        Path(__file__).resolve().parent.parent
        / "third_party"
        / "AnyDexRetarget"
        / "example"
        / "config"
        / "adaptive"
        / folder
        / config_name
    )


class HandRetargeter:
    """Wraps AnyDexRetarget: Quest 3 landmarks -> joint angles."""

    def __init__(self, config_path: str | Path | None = None, side: str = "right"):
        from anydexretarget import Retargeter

        if config_path is None:
            default_cfg = default_hand_config_path()
            if default_cfg.exists():
                config_path = str(default_cfg)
            else:
                print(f"Warning: default hand config not found at {default_cfg}")
                print("Hand retargeting will be disabled. Use --hand-config to specify.")
                self._retargeter = None
                return
        self._retargeter = Retargeter.from_yaml(str(config_path), side)
        print(f"Retargeter loaded from {config_path}")

    @property
    def available(self) -> bool:
        return self._retargeter is not None

    def retarget(self, raw_landmarks: list[float]) -> np.ndarray | None:
        """63 floats (Unity LH) -> joint angles, or None if invalid."""
        if self._retargeter is None:
            return None
        mediapipe_pts = landmarks_to_mediapipe(raw_landmarks)
        return self.retarget_mediapipe(mediapipe_pts)

    def retarget_mediapipe(self, mediapipe_pts: np.ndarray) -> np.ndarray | None:
        """(21, 3) MediaPipe landmarks -> joint angles, or None if invalid."""
        if self._retargeter is None:
            return None
        if np.allclose(mediapipe_pts, 0):
            return None
        return self._retargeter.retarget(mediapipe_pts)


def apply_extension_guard(
    qpos: np.ndarray,
    ext_alphas: dict[str, float] | None,
    finger_slices: dict[str, tuple[int, ...]],
) -> np.ndarray:
    """Attenuate residual flexion on fingers verified straight relative to open-palm baseline."""
    if not ext_alphas:
        return qpos
    out = np.array(qpos, dtype=np.float32, copy=True)
    for name, sl in finger_slices.items():
        alpha = float(np.clip(ext_alphas.get(name, 0.0), 0.0, 1.0))
        if alpha <= 0.0:
            continue
        idx = list(sl)
        seg = out[idx] * (1.0 - alpha)
        if alpha > 0.5:
            seg = np.maximum(seg, 0.0)
        out[idx] = seg
    return out


class AdaptiveQposFilter:
    """Velocity-adaptive low-pass + deadband + slew-rate filter for smooth hand qpos."""

    def __init__(
        self,
        k_min: float = 0.20,
        k_max: float = 0.58,
        deadband: float = 0.012,
        max_step: float = 0.35,
        thumb_yaw_k_max: float = 0.28,
    ) -> None:
        self.k_min = k_min
        self.k_max = k_max
        self.deadband = deadband
        self.max_step = max_step
        self.thumb_yaw_k_max = thumb_yaw_k_max
        self._prev: np.ndarray | None = None

    def reset(self) -> None:
        """Clear filter history (e.g. after extended tracking loss)."""
        self._prev = None

    def next(self, target: np.ndarray) -> np.ndarray:
        """Filter target 12-DOF hand qpos with deadband and adaptive step response."""
        tgt = np.asarray(target, dtype=np.float32)
        if self._prev is None or self._prev.shape != tgt.shape:
            self._prev = tgt.copy()
            return self._prev.copy()
        diff = tgt - self._prev
        adiff = np.abs(diff)
        t = np.clip((adiff - 0.015) / (0.20 - 0.015), 0.0, 1.0)
        k = self.k_min + (self.k_max - self.k_min) * t
        if k.size > 8:
            k[8] = min(float(k[8]), self.thumb_yaw_k_max)
        step = np.where(adiff < self.deadband, 0.0, k * diff)
        if self.max_step > 0.0:
            step = np.clip(step, -self.max_step, self.max_step)
        self._prev = self._prev + step
        return self._prev.copy()
