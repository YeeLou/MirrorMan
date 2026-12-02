#!/bin/bash
# Link the MirrorMan deployment weights package into this checkout:
#   scripts/link_weights.sh /path/to/mirrorman-deploy
# creates assets/models -> <pkg>/assets/models (policies), assets/vision -> <pkg>/assets/vision (VIMO checkpoint, YOLO11s,
# SMPL data) and third_party/tram/data/smpl -> <pkg>/assets/vision/smpl (read by TRAM's VIMO code).
set -e
PKG=$(cd "${1:?usage: scripts/link_weights.sh /path/to/mirrorman-deploy}" && pwd)
cd "$(dirname "$0")/.."
[ -f "$PKG/SHA256SUMS" ] || { echo "not a weights package: $PKG"; exit 1; }
ln -sfn "$PKG/assets/models" assets/models
ln -sfn "$PKG/assets/vision" assets/vision
mkdir -p third_party/tram/data
ln -sfn "$PKG/assets/vision/smpl" third_party/tram/data/smpl
echo "linked $PKG"; (cd "$PKG" && sha256sum -c --quiet SHA256SUMS && echo "checksums ok")
