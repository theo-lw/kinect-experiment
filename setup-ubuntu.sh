#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ -n "${SUDO_USER:-}" ]; then
  echo "Error: Do not run this script with sudo. Run ./setup-ubuntu.sh as your regular user; it will prompt for sudo when needed." >&2
  exit 1
fi

if ! command -v apt-get >/dev/null 2>&1; then
  echo "Error: apt-get not found. This script is intended for Ubuntu/Debian systems." >&2
  exit 1
fi

SUDO=""
if [ "${EUID:-$(id -u)}" -ne 0 ]; then
  SUDO="sudo"
fi

echo "==> Installing system dependencies via apt..."
$SUDO apt-get update
$SUDO apt-get install -y \
  libfreenect-dev \
  libusb-1.0-0 \
  python3 \
  python3-venv \
  python3-pip \
  curl \
  ca-certificates \
  libgl1 \
  libegl1 \
  libgles2
$SUDO ldconfig

echo "==> Checking Node.js and npm..."
if ! command -v node >/dev/null 2>&1 || ! command -v npm >/dev/null 2>&1; then
  echo "==> Installing nodejs and npm via apt..."
  $SUDO apt-get install -y nodejs npm
fi

NODE_MAJOR="$(node -p 'process.versions.node.split(".")[0]')"
if [ "$NODE_MAJOR" -lt 18 ]; then
  echo "Error: Node.js 18+ is required to build the frontend (found $(node -v))." >&2
  echo "Install Node.js 18+ via nvm (https://github.com/nvm-sh/nvm) or NodeSource, then re-run ./setup-ubuntu.sh." >&2
  exit 1
fi

echo "==> Configuring udev rules for Xbox 360 Kinect USB access..."
$SUDO tee /etc/udev/rules.d/51-kinect.rules >/dev/null <<'EOF'
# Xbox 360 Kinect (Model 1414) & Kinect for Windows (Model 1473)
SUBSYSTEM=="usb", ATTR{idVendor}=="045e", ATTR{idProduct}=="02b0", MODE="0660", GROUP="plugdev", TAG+="uaccess"
SUBSYSTEM=="usb", ATTR{idVendor}=="045e", ATTR{idProduct}=="02ad", MODE="0660", GROUP="plugdev", TAG+="uaccess"
SUBSYSTEM=="usb", ATTR{idVendor}=="045e", ATTR{idProduct}=="02ae", MODE="0660", GROUP="plugdev", TAG+="uaccess"
SUBSYSTEM=="usb", ATTR{idVendor}=="045e", ATTR{idProduct}=="02bb", MODE="0660", GROUP="plugdev", TAG+="uaccess"
SUBSYSTEM=="usb", ATTR{idVendor}=="045e", ATTR{idProduct}=="02be", MODE="0660", GROUP="plugdev", TAG+="uaccess"
SUBSYSTEM=="usb", ATTR{idVendor}=="045e", ATTR{idProduct}=="02bf", MODE="0660", GROUP="plugdev", TAG+="uaccess"
SUBSYSTEM=="usb", ATTR{idVendor}=="045e", ATTR{idProduct}=="02c2", MODE="0660", GROUP="plugdev", TAG+="uaccess"
EOF

ADDED_PLUGDEV=0
CURRENT_USER="${USER:-$(id -un)}"
if [ "${EUID:-$(id -u)}" -ne 0 ] && getent group plugdev >/dev/null 2>&1; then
  if ! id -nG "$CURRENT_USER" | grep -qw plugdev; then
    echo "==> Adding $CURRENT_USER to the plugdev group..."
    $SUDO usermod -aG plugdev "$CURRENT_USER"
    ADDED_PLUGDEV=1
  fi
fi

if command -v udevadm >/dev/null 2>&1; then
  $SUDO udevadm control --reload-rules || true
  $SUDO udevadm trigger || true
fi

echo "==> Blacklisting gspca_kinect kernel module (prevents libfreenect USB conflict)..."
$SUDO tee /etc/modprobe.d/blacklist-kinect.conf >/dev/null <<'EOF'
# Prevent the Linux V4L2 gspca_kinect driver from claiming the Kinect camera before libfreenect
blacklist gspca_kinect
EOF

if lsmod 2>/dev/null | grep -q '^gspca_kinect'; then
  $SUDO modprobe -r gspca_kinect || true
fi

echo "==> Setting up Python virtual environment..."
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r server/requirements.txt

echo "==> Verifying native libfreenect libraries..."
.venv/bin/python - <<'PY'
import ctypes.util
import sys

missing = [lib for lib in ("freenect", "freenect_sync", "usb-1.0") if not ctypes.util.find_library(lib)]
if missing:
    print(f"Error: Could not locate native libraries via ldconfig: {', '.join(missing)}", file=sys.stderr)
    sys.exit(1)
PY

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

echo ""
echo "==> Ubuntu setup complete!"
echo "    - If the Kinect was already plugged in, unplug and replug its USB cable so the new udev rules apply."
if [ "$ADDED_PLUGDEV" -eq 1 ]; then
  echo "    - You were added to the 'plugdev' group (local desktop sessions work immediately via uaccess; SSH sessions may require re-login)."
fi
echo "    - Start the server with ./run-ubuntu.sh and open http://localhost:8000"
