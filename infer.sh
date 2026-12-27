#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
examples="${FASTSAM3D_EXAMPLES:-$root/notebook/images}"
sample="$examples/shutterstock_stylish_kidsroom_1640806567"
exec python "$root/notebook/infer.py" --image_path "$sample/image.png" --enable_acceleration "$@"
