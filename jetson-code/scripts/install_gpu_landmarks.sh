#!/usr/bin/env bash
# Run inside the existing Jetson app container. Optional argument: lite, full or heavy.
set -euo pipefail
cd "$(dirname "$0")/.."
variant="${1:-lite}"
case "$variant" in
    lite) pose_hash=59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a ;;
    full) pose_hash=5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1 ;;
    heavy) pose_hash=64437af838a65d18e5ba7a0d39b465540069bc8aae8308de3e318aad31fcbc7b ;;
    *) echo "Choose lite, full or heavy" >&2; exit 2 ;;
esac
if [[ "$(uname -sm)" != "Linux aarch64" ]]; then
    echo "Run inside the Linux ARM64 Jetson container." >&2
    exit 1
fi
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python
python3 -c 'import sys, av, cv2, mediapipe, tensorflow; assert sys.version_info[:2] == (3,10) and mediapipe.__version__ == "0.10.18", "Expected the prepared Jetson Python environment"'
prefix=/opt/asl-mp-tasks
python3 -m venv --system-site-packages "$prefix"
py="$prefix/bin/python"
"$py" -m pip --isolated install --index-url https://pypi.org/simple \
    --only-binary=:all: --no-deps -r requirements-gpu.txt
"$py" -c 'import av, cv2, mediapipe, numpy, tensorflow; assert mediapipe.__version__ == "1.4.0" and tensorflow.__version__ == "2.15.1" and numpy.__version__ == "1.26.4", "Check container Python package versions"'

mkdir -p "$prefix/models"
tmpfile=$(mktemp "$prefix/models/download.XXXXXX")
trap 'rm -f "$tmpfile"' EXIT
fetch_model() {
    local family=$1 name=$2 hash=$3
    local path="$prefix/models/$name.task"
    if [[ -f "$path" ]] && echo "$hash  $path" | sha256sum --check --status; then
        return
    fi
    curl -fSL --retry 3 "https://storage.googleapis.com/mediapipe-models/$family/$name/float16/1/$name.task" -o "$tmpfile"
    echo "$hash  $tmpfile" | sha256sum --check
    chmod 644 "$tmpfile"
    mv "$tmpfile" "$path"
}
fetch_model hand_landmarker hand_landmarker fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1
fetch_model pose_landmarker "pose_landmarker_$variant" "$pose_hash"
case "$variant" in
    lite) complexity=0 ;;
    full) complexity=1 ;;
    heavy) complexity=2 ;;
esac
"$py" tasks_detector.py tasks-gpu --pose-complexity "$complexity"
