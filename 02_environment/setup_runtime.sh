#!/usr/bin/env bash
# Deploy minimal runtime assets from 03_runtime_assets/ into .gitignore'd locations
# so that both the current release branch and any older checked-out Git tag/commit can run.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VR_ROOT="$REPO_ROOT/third_party/vr_teleop"
ASSETS="$REPO_ROOT/03_runtime_assets"

if [ ! -d "$ASSETS" ]; then
  echo "Error: $ASSETS not found. Run this script while checked out on master (release branch)." >&2
  exit 1
fi

echo "[1/4] Deploying OpenNI2 Redist -> third_party/vr_teleop/camera_input/OpenNI-Linux-x64-2.3/Redist"
mkdir -p "$VR_ROOT/camera_input/OpenNI-Linux-x64-2.3"
rm -rf "$VR_ROOT/camera_input/OpenNI-Linux-x64-2.3/Redist"
cp -a "$ASSETS/OpenNI-Linux-x64-2.3/Redist" "$VR_ROOT/camera_input/OpenNI-Linux-x64-2.3/"

echo "[2/4] Deploying AnyDexRetarget & inspire_hand -> third_party/vr_teleop/third_party/AnyDexRetarget"
mkdir -p "$VR_ROOT/third_party"
rm -rf "$VR_ROOT/third_party/AnyDexRetarget"
cp -a "$ASSETS/AnyDexRetarget" "$VR_ROOT/third_party/"

echo "[3/4] Deploying RM65-6F meshes -> third_party/vr_teleop/third_party/rm_models/RM65/urdf/RM65-6F/meshes"
mkdir -p "$VR_ROOT/third_party/rm_models/RM65/urdf/RM65-6F"
rm -rf "$VR_ROOT/third_party/rm_models/RM65/urdf/RM65-6F/meshes"
cp -a "$ASSETS/rm_models/RM65/urdf/RM65-6F/meshes" "$VR_ROOT/third_party/rm_models/RM65/urdf/RM65-6F/"

echo "[4/4] Deploying MuJoCo scene XMLs & left-hand STLs -> third_party/vr_teleop/example/scene"
mkdir -p "$VR_ROOT/example/scene"
cp "$ASSETS/scene/scene_rm65_inspire.xml" \
   "$ASSETS/scene/scene_rm65_inspire_dual.xml" \
   "$ASSETS/scene/scene_rm65.xml" \
   "$VR_ROOT/example/scene/"
rm -rf "$VR_ROOT/example/scene/rm65_inspire_dual_assets"
cp -a "$ASSETS/scene/rm65_inspire_dual_assets" "$VR_ROOT/example/scene/"

ASSETS_ONLY=0
if [ "${1:-}" = "--assets-only" ]; then
  ASSETS_ONLY=1
fi

if [ "$ASSETS_ONLY" -eq 0 ]; then
  if command -v pip >/dev/null 2>&1; then
    echo "[Pip] Installing editable AnyDexRetarget (no-deps)..."
    pip install --no-deps -e "$VR_ROOT/third_party/AnyDexRetarget"
  else
    echo "[Tip] Activate conda env vr_teleop and run: pip install --no-deps -e ./third_party/vr_teleop/third_party/AnyDexRetarget"
  fi
fi

echo ""
echo "Setup complete! Runtime assets are placed in .gitignore'd directories,"
echo "so running 'git checkout <tag-or-commit>' will preserve them across v0..v0.2.20."
