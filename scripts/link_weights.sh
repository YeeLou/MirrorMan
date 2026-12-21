#!/bin/bash
# Link a standalone mirrorman_weights bundle (vision weights + optional policy weights) into this checkout:
#   scripts/link_weights.sh /path/to/mirrorman_weights [--verify]
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "usage: scripts/link_weights.sh /path/to/mirrorman_weights [--verify]" >&2
    exit 1
fi

PKG=$(cd "$1" && pwd)
VERIFY="${2:-}"

cd "$(dirname "$0")/.."
[ -d "$PKG/assets/vision" ] || { echo "error: missing $PKG/assets/vision" >&2; exit 1; }

if [ "$VERIFY" = "--verify" ] && [ -f "$PKG/SHA256SUMS" ]; then
    echo "verifying checksums in $PKG/SHA256SUMS ..."
    (cd "$PKG" && sha256sum -c --quiet SHA256SUMS)
    echo "checksums verified OK"
fi

if [ ! -e assets/models ] && [ -d "$PKG/assets/models" ]; then
    ln -sfn "$PKG/assets/models" assets/models
fi

ln -sfn "$PKG/assets/vision" assets/vision
mkdir -p third_party/tram/data
ln -sfn "$PKG/assets/vision/smpl" third_party/tram/data/smpl

echo "linked MirrorMan vision & SMPL weights from $PKG"
