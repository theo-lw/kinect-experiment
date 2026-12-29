#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "==> Installing libfreenect via Homebrew (if needed)..."
if ! brew list libfreenect >/dev/null 2>&1; then
  brew install libfreenect
fi

echo "==> Setting up Python virtual environment..."
python3 -m venv .venv
.venv/bin/pip install -r server/requirements.txt

echo "==> Downloading MediaPipe Pose Landmarker models..."
mkdir -p models
if [ ! -f models/pose_landmarker_lite.task ]; then
  curl -fL -o models/pose_landmarker_lite.task \
    https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task
fi
if [ ! -f models/pose_landmarker_full.task ]; then
  curl -fL -o models/pose_landmarker_full.task \
    https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
fi

echo "==> Building WebGPU/WebGL frontend..."
(cd frontend && npm install && npm run build)

echo "==> Setup complete! Run ./run.sh and open http://localhost:8000"
