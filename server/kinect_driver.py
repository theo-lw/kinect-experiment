"""
Xbox 360 Kinect driver wrapper using OpenKinect libfreenect_sync via ctypes.
Defaults to 100% Active-IR Depth-Only streaming (FREENECT_DEPTH_MM) for full
pitch-black dark-room tracking, lowest USB bandwidth, and lowest gaming latency.
RGB stream is pulled dynamically on demand only when RGB mode/preview is active.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import math
import os
import queue
import threading
import time
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

# libfreenect enum constants
FREENECT_VIDEO_RGB = 0
FREENECT_DEPTH_REGISTERED = 4
FREENECT_DEPTH_MM = 5

LED_OFF = 0
LED_GREEN = 1
LED_RED = 2
LED_YELLOW = 3
LED_BLINK_GREEN = 4
LED_BLINK_RED_YELLOW = 6

WIDTH = 640
HEIGHT = 480


@dataclass
class CameraIntrinsics:
    fx: float = 575.82
    fy: float = 575.82
    cx: float = 320.0
    cy: float = 240.0


@dataclass
class KinectFrame:
    depth_mm: np.ndarray            # (480, 640) uint16 depth in millimeters
    rgb: Optional[np.ndarray]       # (480, 640, 3) uint8 RGB (None in pure IR Dark-Room mode)
    registered: bool                # True if depth_mm is aligned to RGB, False if native IR depth
    timestamp: float
    frame_id: int
    tilt_deg: float
    accel: Tuple[float, float, float]
    pitch_rad: float
    roll_rad: float
    led: int


def _load_library(name: str, candidates: list[str]) -> ctypes.CDLL:
    for path in candidates:
        if os.path.exists(path):
            return ctypes.CDLL(path)
    found = ctypes.util.find_library(name)
    if found:
        return ctypes.CDLL(found)
    raise RuntimeError(f"Could not find native library '{name}'. Install via: brew install libfreenect")


def reset_kinect_usb_camera() -> bool:
    """Cleanly resets the Xbox NUI Camera (045e:02ae) USB interface via libusb if needed."""
    try:
        libusb = _load_library(
            "usb-1.0",
            ["/opt/homebrew/lib/libusb-1.0.dylib", "/usr/local/lib/libusb-1.0.dylib"],
        )
        libusb.libusb_get_device_list.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p)),
        ]
        libusb.libusb_get_device_list.restype = ctypes.c_ssize_t
        libusb.libusb_get_device_descriptor.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        libusb.libusb_open.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        libusb.libusb_reset_device.argtypes = [ctypes.c_void_p]
        libusb.libusb_close.argtypes = [ctypes.c_void_p]
        libusb.libusb_free_device_list.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_int]
        libusb.libusb_exit.argtypes = [ctypes.c_void_p]

        class Desc(ctypes.Structure):
            _fields_ = [
                ("bLength", ctypes.c_uint8),
                ("bDescriptorType", ctypes.c_uint8),
                ("bcdUSB", ctypes.c_uint16),
                ("bDeviceClass", ctypes.c_uint8),
                ("bDeviceSubClass", ctypes.c_uint8),
                ("bDeviceProtocol", ctypes.c_uint8),
                ("bMaxPacketSize0", ctypes.c_uint8),
                ("idVendor", ctypes.c_uint16),
                ("idProduct", ctypes.c_uint16),
                ("bcdDevice", ctypes.c_uint16),
                ("iManufacturer", ctypes.c_uint8),
                ("iProduct", ctypes.c_uint8),
                ("iSerialNumber", ctypes.c_uint8),
                ("bNumConfigurations", ctypes.c_uint8),
            ]

        ctx = ctypes.c_void_p()
        if libusb.libusb_init(ctypes.byref(ctx)) != 0:
            return False
        devs = ctypes.POINTER(ctypes.c_void_p)()
        cnt = libusb.libusb_get_device_list(ctx, ctypes.byref(devs))
        reset_ok = False
        for i in range(max(0, cnt)):
            d = Desc()
            if libusb.libusb_get_device_descriptor(devs[i], ctypes.byref(d)) == 0:
                if d.idVendor == 0x045E and d.idProduct in (0x02AE, 0x02BF):
                    handle = ctypes.c_void_p()
                    if libusb.libusb_open(devs[i], ctypes.byref(handle)) == 0:
                        reset_ok = libusb.libusb_reset_device(handle) == 0
                        libusb.libusb_close(handle)
        if cnt >= 0:
            libusb.libusb_free_device_list(devs, 1)
        libusb.libusb_exit(ctx)
        if reset_ok:
            time.sleep(0.25)
        return reset_ok
    except Exception:
        return False


class KinectDriver:
    def __init__(self, device_index: int = 0) -> None:
        self.device_index = device_index
        self._sync = _load_library(
            "freenect_sync",
            ["/opt/homebrew/lib/libfreenect_sync.dylib", "/usr/local/lib/libfreenect_sync.dylib"],
        )
        self._core = _load_library(
            "freenect",
            ["/opt/homebrew/lib/libfreenect.dylib", "/usr/local/lib/libfreenect.dylib"],
        )
        self._configure_signatures()

        self.intrinsics = CameraIntrinsics()
        self.connected = False
        self.last_error: Optional[str] = None
        self.fps: float = 0.0
        self.rgb_enabled: bool = False  # False by default = pure 100% IR Dark-Room mode!

        self._lock = threading.Lock()
        self._latest_frame: Optional[KinectFrame] = None
        self._frame_event = threading.Event()
        self._stop_event = threading.Event()
        self._cmd_queue: queue.Queue[Tuple[str, int]] = queue.Queue()
        self._thread: Optional[threading.Thread] = None

        self._tilt_deg: float = 0.0
        self._accel: Tuple[float, float, float] = (0.0, 9.81, 0.0)
        self._pitch_rad: float = 0.0
        self._roll_rad: float = 0.0
        self._led: int = LED_GREEN

    def _configure_signatures(self) -> None:
        self._sync.freenect_sync_get_video.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._sync.freenect_sync_get_video.restype = ctypes.c_int

        self._sync.freenect_sync_get_depth.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._sync.freenect_sync_get_depth.restype = ctypes.c_int

        self._sync.freenect_sync_set_tilt_degs.argtypes = [ctypes.c_int, ctypes.c_int]
        self._sync.freenect_sync_set_tilt_degs.restype = ctypes.c_int

        self._sync.freenect_sync_set_led.argtypes = [ctypes.c_int, ctypes.c_int]
        self._sync.freenect_sync_set_led.restype = ctypes.c_int

        self._sync.freenect_sync_get_tilt_state.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
        ]
        self._sync.freenect_sync_get_tilt_state.restype = ctypes.c_int

        self._sync.freenect_sync_camera_to_world.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
        ]
        self._sync.freenect_sync_camera_to_world.restype = ctypes.c_int

        self._sync.freenect_sync_stop.argtypes = []
        self._sync.freenect_sync_stop.restype = None

        self._core.freenect_get_mks_accel.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        self._core.freenect_get_mks_accel.restype = None

        self._core.freenect_get_tilt_degs.argtypes = [ctypes.c_void_p]
        self._core.freenect_get_tilt_degs.restype = ctypes.c_double

    def _calibrate_intrinsics(self) -> None:
        try:
            wz = 1000
            wx0, wy0 = ctypes.c_double(), ctypes.c_double()
            wx1, wy1 = ctypes.c_double(), ctypes.c_double()
            wx2, wy2 = ctypes.c_double(), ctypes.c_double()
            r0 = self._sync.freenect_sync_camera_to_world(320, 240, wz, ctypes.byref(wx0), ctypes.byref(wy0), self.device_index)
            r1 = self._sync.freenect_sync_camera_to_world(420, 240, wz, ctypes.byref(wx1), ctypes.byref(wy1), self.device_index)
            r2 = self._sync.freenect_sync_camera_to_world(320, 340, wz, ctypes.byref(wx2), ctypes.byref(wy2), self.device_index)
            if r0 == 0 and r1 == 0 and r2 == 0:
                dx = (wx1.value - wx0.value) / 100.0
                dy = (wy2.value - wy0.value) / 100.0
                if abs(dx) > 1e-4 and abs(dy) > 1e-4:
                    fx = abs(wz / dx)
                    fy = abs(wz / dy)
                    cx = 320.0 - wx0.value / dx
                    cy = 240.0 - wy0.value / dy
                    if 400.0 < fx < 800.0 and 400.0 < fy < 800.0:
                        self.intrinsics = CameraIntrinsics(fx=fx, fy=fy, cx=cx, cy=cy)
        except Exception:
            pass

    def _poll_tilt_and_accel(self) -> None:
        state_ptr = ctypes.c_void_p()
        rc = self._sync.freenect_sync_get_tilt_state(ctypes.byref(state_ptr), self.device_index)
        if rc != 0 or not state_ptr.value:
            return

        ax, ay, az = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        self._core.freenect_get_mks_accel(state_ptr, ctypes.byref(ax), ctypes.byref(ay), ctypes.byref(az))
        deg = float(self._core.freenect_get_tilt_degs(state_ptr))

        x_val, y_val, z_val = float(ax.value), float(ay.value), float(az.value)
        self._accel = (x_val, y_val, z_val)
        if -60.0 <= deg <= 60.0:
            self._tilt_deg = deg

        g_norm = math.sqrt(x_val * x_val + y_val * y_val + z_val * z_val)
        if g_norm > 2.0:
            pitch = math.atan2(z_val, math.copysign(max(abs(y_val), 1e-3), y_val))
            roll = math.atan2(-x_val, math.copysign(max(abs(y_val), 1e-3), y_val))
            pitch = max(-0.78, min(0.78, pitch))
            roll = max(-0.78, min(0.78, roll))
            alpha = 0.28
            self._pitch_rad = (1.0 - alpha) * self._pitch_rad + alpha * pitch
            self._roll_rad = (1.0 - alpha) * self._roll_rad + alpha * roll

    def set_rgb_enabled(self, enabled: bool) -> None:
        self.rgb_enabled = bool(enabled)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        # Ensure clean USB state before starting libfreenect_sync isochronous transfers
        reset_kinect_usb_camera()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._capture_loop, name="kinect-capture", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        try:
            self._sync.freenect_sync_stop()
        except Exception:
            pass
        self.connected = False

    def set_tilt(self, angle_deg: int) -> None:
        clamped = max(-27, min(27, int(angle_deg)))
        self._cmd_queue.put(("tilt", clamped))

    def set_led(self, led_code: int) -> None:
        if led_code in (LED_OFF, LED_GREEN, LED_RED, LED_YELLOW, LED_BLINK_GREEN, LED_BLINK_RED_YELLOW):
            self._cmd_queue.put(("led", int(led_code)))

    def get_latest_frame(self, timeout: float = 0.05) -> Optional[KinectFrame]:
        self._frame_event.wait(timeout=timeout)
        with self._lock:
            return self._latest_frame

    def _drain_commands(self) -> None:
        while not self._cmd_queue.empty():
            try:
                cmd, val = self._cmd_queue.get_nowait()
            except queue.Empty:
                break
            try:
                if cmd == "tilt":
                    self._sync.freenect_sync_set_tilt_degs(val, self.device_index)
                elif cmd == "led":
                    rc = self._sync.freenect_sync_set_led(val, self.device_index)
                    if rc == 0:
                        self._led = val
            except Exception:
                pass

    def _capture_loop(self) -> None:
        vid_ptr = ctypes.c_void_p()
        vid_ts = ctypes.c_uint32()
        dep_ptr = ctypes.c_void_p()
        dep_ts = ctypes.c_uint32()

        frame_id = 0
        calibrated = False
        last_tilt_poll = 0.0
        fps_t0 = time.monotonic()
        fps_frames = 0

        self._cmd_queue.put(("led", LED_GREEN))

        while not self._stop_event.is_set():
            self._drain_commands()

            want_rgb = self.rgb_enabled
            depth_fmt = FREENECT_DEPTH_REGISTERED if want_rgb else FREENECT_DEPTH_MM

            rd = self._sync.freenect_sync_get_depth(
                ctypes.byref(dep_ptr),
                ctypes.byref(dep_ts),
                self.device_index,
                depth_fmt,
            )

            if rd != 0 or not dep_ptr.value:
                self.connected = False
                self.last_error = f"Kinect IR depth read failed (rc={rd})"
                time.sleep(0.2)
                continue

            dep_buf = (ctypes.c_uint16 * (WIDTH * HEIGHT)).from_address(dep_ptr.value)
            depth_mm = np.ctypeslib.as_array(dep_buf).reshape((HEIGHT, WIDTH)).copy()

            rgb: Optional[np.ndarray] = None
            if want_rgb:
                rv = self._sync.freenect_sync_get_video(
                    ctypes.byref(vid_ptr),
                    ctypes.byref(vid_ts),
                    self.device_index,
                    FREENECT_VIDEO_RGB,
                )
                if rv == 0 and vid_ptr.value:
                    rgb_buf = (ctypes.c_uint8 * (WIDTH * HEIGHT * 3)).from_address(vid_ptr.value)
                    rgb = np.ctypeslib.as_array(rgb_buf).reshape((HEIGHT, WIDTH, 3)).copy()

            if not calibrated:
                self._calibrate_intrinsics()
                calibrated = True

            now = time.monotonic()
            if now - last_tilt_poll >= 0.2:
                self._poll_tilt_and_accel()
                last_tilt_poll = now

            frame_id += 1
            fps_frames += 1
            dt = now - fps_t0
            if dt >= 0.5:
                self.fps = fps_frames / dt
                fps_t0 = now
                fps_frames = 0

            self.connected = True
            self.last_error = None

            frame = KinectFrame(
                depth_mm=depth_mm,
                rgb=rgb,
                registered=want_rgb,
                timestamp=time.time(),
                frame_id=frame_id,
                tilt_deg=self._tilt_deg,
                accel=self._accel,
                pitch_rad=self._pitch_rad,
                roll_rad=self._roll_rad,
                led=self._led,
            )
            with self._lock:
                self._latest_frame = frame
            self._frame_event.set()
            self._frame_event.clear()
