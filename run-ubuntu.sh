#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -x .venv/bin/uvicorn ]; then
  echo "Error: Virtual environment not found. Run ./setup-ubuntu.sh first." >&2
  exit 1
fi

if [ ! -f frontend/dist/index.html ]; then
  echo "Warning: frontend/dist not found. Run ./setup-ubuntu.sh (or 'cd frontend && npm run build') to build the UI." >&2
fi

LDCONFIG_BIN="$(command -v ldconfig || echo /sbin/ldconfig)"
if [ -x "$LDCONFIG_BIN" ]; then
  if ! "$LDCONFIG_BIN" -p 2>/dev/null | grep -q 'libfreenect_sync\.so'; then
    echo "Error: libfreenect_sync shared library not found. Run ./setup-ubuntu.sh (or 'sudo apt-get install -y libfreenect-dev && sudo ldconfig')." >&2
    exit 1
  fi
fi

if lsmod 2>/dev/null | grep -q '^gspca_kinect'; then
  echo "Warning: Kernel module 'gspca_kinect' is loaded and may block libfreenect from claiming the Kinect." >&2
  echo "         Unload it with: sudo modprobe -r gspca_kinect" >&2
fi

# Warn if a Kinect camera is connected but the current user lacks USB read/write access
for vendor_file in /sys/bus/usb/devices/*/idVendor; do
  [ -f "$vendor_file" ] || continue
  if [ "$(cat "$vendor_file" 2>/dev/null || true)" = "045e" ]; then
    dev_dir="$(dirname "$vendor_file")"
    product_id="$(cat "$dev_dir/idProduct" 2>/dev/null || true)"
    if [ "$product_id" = "02ae" ] || [ "$product_id" = "02bf" ]; then
      busnum="$(cat "$dev_dir/busnum" 2>/dev/null || true)"
      devnum="$(cat "$dev_dir/devnum" 2>/dev/null || true)"
      if [ -n "$busnum" ] && [ -n "$devnum" ]; then
        dev_node="$(printf '/dev/bus/usb/%03d/%03d' "$((10#$busnum))" "$((10#$devnum))")"
        if [ -e "$dev_node" ] && { [ ! -r "$dev_node" ] || [ ! -w "$dev_node" ]; }; then
          echo "Warning: Kinect camera detected at $dev_node without read/write permission." >&2
          echo "         Unplug and replug the Kinect (or run ./setup-ubuntu.sh to install udev rules)." >&2
        fi
      fi
    fi
  fi
done

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"

exec .venv/bin/uvicorn server.src.api.app:app --host "$HOST" --port "$PORT"
