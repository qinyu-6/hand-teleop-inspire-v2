#!/usr/bin/env python3
"""Convert official MANO_LEFT.pkl / MANO_RIGHT.pkl into pure-NumPy *_C.pkl files for ReJSHand."""

from __future__ import annotations

import argparse
import pickle
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np


REQUIRED_KEYS = (
    "hands_components",
    "f",
    "J_regressor",
    "kintree_table",
    "J",
    "hands_coeffs",
    "weights",
    "posedirs",
    "hands_mean",
    "v_template",
    "shapedirs",
)

DEFAULT_OUT_DIR = Path("/home/ljl/project/hand_teleop_rejshand/third_party/ReJSHand/models")


class _DummyChumpy:
    """Minimal stand-in for chumpy objects during unpickling."""

    def __setstate__(self, state: Any) -> None:
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self._state = state


def _install_chumpy_stub() -> None:
    """Register lightweight chumpy stub modules if chumpy is unavailable or broken."""
    for mod_name in (
        "chumpy",
        "chumpy.ch",
        "chumpy.reordering",
        "chumpy.ch_ops",
        "chumpy.utils",
    ):
        if mod_name not in sys.modules:
            mod = types.ModuleType(mod_name)
            mod.Ch = _DummyChumpy
            mod.Select = _DummyChumpy
            sys.modules[mod_name] = mod


class _ManoUnpickler(pickle.Unpickler):
    """Unpickler that maps chumpy classes to _DummyChumpy without executing chumpy."""

    def find_class(self, module: str, name: str) -> Any:
        if module.startswith("chumpy"):
            return _DummyChumpy
        return super().find_class(module, name)


def _to_numpy(val: Any) -> np.ndarray:
    """Convert chumpy / scipy.sparse / list / array values into a pure numpy.ndarray."""
    if isinstance(val, _DummyChumpy):
        for attr in ("x", "_x", "r", "a"):
            if hasattr(val, attr):
                return _to_numpy(getattr(val, attr))
        raise ValueError(f"Cannot extract array from chumpy object: keys={list(val.__dict__.keys())}")

    if hasattr(val, "toarray"):
        return np.asarray(val.toarray())

    if hasattr(val, "r") and not isinstance(val, np.ndarray):
        return np.asarray(val.r)

    return np.asarray(val)


def convert_file(src_pkl: Path, dst_pkl: Path) -> None:
    """Convert one official MANO .pkl file to a pure-NumPy *_C.pkl file."""
    _install_chumpy_stub()
    with src_pkl.open("rb") as f:
        raw_data = _ManoUnpickler(f, encoding="latin1").load()

    missing = [k for k in REQUIRED_KEYS if k not in raw_data]
    if missing:
        raise KeyError(f"{src_pkl} is missing required MANO keys: {missing}")

    clean_data: dict[str, np.ndarray] = {}
    for key in REQUIRED_KEYS:
        arr = _to_numpy(raw_data[key])
        if key in ("f", "kintree_table"):
            arr = arr.astype(np.int32)
        else:
            arr = arr.astype(np.float32)
        clean_data[key] = arr

    dst_pkl.parent.mkdir(parents=True, exist_ok=True)
    with dst_pkl.open("wb") as f:
        pickle.dump(clean_data, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"[OK] Saved {dst_pkl} ({len(clean_data)} keys)")
    for k, v in clean_data.items():
        print(f"  - {k}: shape={v.shape}, dtype={v.dtype}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert MANO_LEFT.pkl / MANO_RIGHT.pkl to pure-NumPy *_C.pkl for ReJSHand."
    )
    parser.add_argument(
        "--mano-dir",
        type=Path,
        required=True,
        help="Directory containing MANO_LEFT.pkl and MANO_RIGHT.pkl",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Output directory (default: third_party/ReJSHand/models)",
    )
    args = parser.parse_args()

    mano_dir = args.mano_dir.expanduser().resolve()
    out_dir = args.out_dir.expanduser().resolve()

    for side in ("LEFT", "RIGHT"):
        src = mano_dir / f"MANO_{side}.pkl"
        dst = out_dir / f"MANO_{side}_C.pkl"
        if not src.is_file():
            print(f"[MISSING] {src}")
            return 1
        convert_file(src, dst)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
