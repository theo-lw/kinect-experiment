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

FRAME_WIDTH = 640
FRAME_HEIGHT = 480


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
    acceleration_mps2: Tuple[float, float, float]
    pitch_rad: float
    roll_rad: float
    led_code: int


def _load_library(library_name: str, candidate_paths: list[str]) -> ctypes.CDLL:
    for library_path in candidate_paths:
        if os.path.exists(library_path):
            return ctypes.CDLL(library_path)
    system_library_path = ctypes.util.find_library(library_name)
    if system_library_path:
        return ctypes.CDLL(system_library_path)
    raise RuntimeError(f"Could not find native library '{library_name}'. Install via: brew install libfreenect")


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

        class UsbDeviceDescriptor(ctypes.Structure):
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

        usb_context = ctypes.c_void_p()
        if libusb.libusb_init(ctypes.byref(usb_context)) != 0:
            return False
        device_list = ctypes.POINTER(ctypes.c_void_p)()
        device_count = libusb.libusb_get_device_list(usb_context, ctypes.byref(device_list))
        reset_succeeded = False
        for device_idx in range(max(0, device_count)):
            descriptor = UsbDeviceDescriptor()
            if libusb.libusb_get_device_descriptor(device_list[device_idx], ctypes.byref(descriptor)) == 0:
                if descriptor.idVendor == 0x045E and descriptor.idProduct in (0x02AE, 0x02BF):
                    device_handle = ctypes.c_void_p()
                    if libusb.libusb_open(device_list[device_idx], ctypes.byref(device_handle)) == 0:
                        reset_succeeded = libusb.libusb_reset_device(device_handle) == 0
                        libusb.libusb_close(device_handle)
        if device_count >= 0:
            libusb.libusb_free_device_list(device_list, 1)
        libusb.libusb_exit(usb_context)
        if reset_succeeded:
            time.sleep(0.25)
        return reset_succeeded
    except Exception:
        return False


class KinectDriver:
    def __init__(self, device_index: int = 0) -> None:
        self.device_index = device_index
        self._freenect_sync = _load_library(
            "freenect_sync",
            ["/opt/homebrew/lib/libfreenect_sync.dylib", "/usr/local/lib/libfreenect_sync.dylib"],
        )
        self._freenect_core = _load_library(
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
        self._command_queue: queue.Queue[Tuple[str, int]] = queue.Queue()
        self._capture_thread: Optional[threading.Thread] = None

        self._tilt_deg: float = 0.0
        self._acceleration_mps2: Tuple[float, float, float] = (0.0, 9.81, 0.0)
        self._pitch_rad: float = 0.0
        self._roll_rad: float = 0.0
        self._led_code: int = LED_GREEN

    def _configure_signatures(self) -> None:
        self._freenect_sync.freenect_sync_get_video.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._freenect_sync.freenect_sync_get_video.restype = ctypes.c_int

        self._freenect_sync.freenect_sync_get_depth.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int,
            ctypes.c_int,
        ]
        self._freenect_sync.freenect_sync_get_depth.restype = ctypes.c_int

        self._freenect_sync.freenect_sync_set_tilt_degs.argtypes = [ctypes.c_int, ctypes.c_int]
        self._freenect_sync.freenect_sync_set_tilt_degs.restype = ctypes.c_int

        self._freenect_sync.freenect_sync_set_led.argtypes = [ctypes.c_int, ctypes.c_int]
        self._freenect_sync.freenect_sync_set_led.restype = ctypes.c_int

        self._freenect_sync.freenect_sync_get_tilt_state.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_int,
        ]
        self._freenect_sync.freenect_sync_get_tilt_state.restype = ctypes.c_int

        self._freenect_sync.freenect_sync_camera_to_world.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int,
        ]
        self._freenect_sync.freenect_sync_camera_to_world.restype = ctypes.c_int

        self._freenect_sync.freenect_sync_stop.argtypes = []
        self._freenect_sync.freenect_sync_stop.restype = None

        self._freenect_core.freenect_get_mks_accel.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        self._freenect_core.freenect_get_mks_accel.restype = None

        self._freenect_core.freenect_get_tilt_degs.argtypes = [ctypes.c_void_p]
        self._freenect_core.freenect_get_tilt_degs.restype = ctypes.c_double

    def _calibrate_intrinsics(self) -> None:
        try:
            reference_depth_mm = 1000
            world_x_center, world_y_center = ctypes.c_double(), ctypes.c_double()
            world_x_right, world_y_right = ctypes.c_double(), ctypes.c_double()
            world_x_bottom, world_y_bottom = ctypes.c_double(), ctypes.c_double()
            status_center = self._freenect_sync.freenect_sync_camera_to_world(
                320, 240, reference_depth_mm, ctypes.byref(world_x_center), ctypes.byref(world_y_center), self.device_index
            )
            status_right = self._freenect_sync.freenect_sync_camera_to_world(
                420, 240, reference_depth_mm, ctypes.byref(world_x_right), ctypes.byref(world_y_right), self.device_index
            )
            status_bottom = self._freenect_sync.freenect_sync_camera_to_world(
                320, 340, reference_depth_mm, ctypes.byref(world_x_bottom), ctypes.byref(world_y_bottom), self.device_index
            )
            if status_center == 0 and status_right == 0 and status_bottom == 0:
                mm_per_pixel_x = (world_x_right.value - world_x_center.value) / 100.0
                mm_per_pixel_y = (world_y_bottom.value - world_y_center.value) / 100.0
                if abs(mm_per_pixel_x) > 1e-4 and abs(mm_per_pixel_y) > 1e-4:
                    focal_x = abs(reference_depth_mm / mm_per_pixel_x)
                    focal_y = abs(reference_depth_mm / mm_per_pixel_y)
                    principal_x = 320.0 - world_x_center.value / mm_per_pixel_x
                    principal_y = 240.0 - world_y_center.value / mm_per_pixel_y
                    if 400.0 < focal_x < 800.0 and 400.0 < focal_y < 800.0:
                        self.intrinsics = CameraIntrinsics(
                            fx=focal_x, fy=focal_y, cx=principal_x, cy=principal_y
                        )
        except Exception:
            pass

    def _poll_tilt_and_accel(self) -> None:
        tilt_state_ptr = ctypes.c_void_p()
        status_code = self._freenect_sync.freenect_sync_get_tilt_state(ctypes.byref(tilt_state_ptr), self.device_index)
        if status_code != 0 or not tilt_state_ptr.value:
            return

        accel_x_c, accel_y_c, accel_z_c = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
        self._freenect_core.freenect_get_mks_accel(
            tilt_state_ptr, ctypes.byref(accel_x_c), ctypes.byref(accel_y_c), ctypes.byref(accel_z_c)
        )
        tilt_degrees = float(self._freenect_core.freenect_get_tilt_degs(tilt_state_ptr))

        accel_x, accel_y, accel_z = float(accel_x_c.value), float(accel_y_c.value), float(accel_z_c.value)
        self._acceleration_mps2 = (accel_x, accel_y, accel_z)
        if -60.0 <= tilt_degrees <= 60.0:
            self._tilt_deg = tilt_degrees

        gravity_magnitude = math.sqrt(accel_x * accel_x + accel_y * accel_y + accel_z * accel_z)
        if gravity_magnitude > 2.0:
            pitch = math.atan2(accel_z, math.copysign(max(abs(accel_y), 1e-3), accel_y))
            roll = math.atan2(-accel_x, math.copysign(max(abs(accel_y), 1e-3), accel_y))
            pitch = max(-0.78, min(0.78, pitch))
            roll = max(-0.78, min(0.78, roll))
            smoothing_factor = 0.28
            self._pitch_rad = (1.0 - smoothing_factor) * self._pitch_rad + smoothing_factor * pitch
            self._roll_rad = (1.0 - smoothing_factor) * self._roll_rad + smoothing_factor * roll

    def set_rgb_enabled(self, enabled: bool) -> None:
        self.rgb_enabled = bool(enabled)

    def start(self) -> None:
        if self._capture_thread and self._capture_thread.is_alive():
            return
        # Ensure clean USB state before starting libfreenect_sync isochronous transfers
        reset_kinect_usb_camera()
        self._stop_event.clear()
        self._capture_thread = threading.Thread(target=self._capture_loop, name="kinect-capture", daemon=True)
        self._capture_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._capture_thread and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=3.0)
        try:
            self._freenect_sync.freenect_sync_stop()
        except Exception:
            pass
        self.connected = False

    def set_tilt(self, angle_deg: int) -> None:
        clamped_angle_deg = max(-27, min(27, int(angle_deg)))
        self._command_queue.put(("tilt", clamped_angle_deg))

    def set_led(self, led_code: int) -> None:
        if led_code in (LED_OFF, LED_GREEN, LED_RED, LED_YELLOW, LED_BLINK_GREEN, LED_BLINK_RED_YELLOW):
            self._command_queue.put(("led", int(led_code)))

    def get_latest_frame(self, timeout: float = 0.05) -> Optional[KinectFrame]:
        self._frame_event.wait(timeout=timeout)
        with self._lock:
            return self._latest_frame

    def _drain_commands(self) -> None:
        while not self._command_queue.empty():
            try:
                command, value = self._command_queue.get_nowait()
            except queue.Empty:
                break
            try:
                if command == "tilt":
                    self._freenect_sync.freenect_sync_set_tilt_degs(value, self.device_index)
                elif command == "led":
                    status_code = self._freenect_sync.freenect_sync_set_led(value, self.device_index)
                    if status_code == 0:
                        self._led_code = value
            except Exception:
                pass

    def _capture_loop(self) -> None:
        video_ptr = ctypes.c_void_p()
        video_timestamp = ctypes.c_uint32()
        depth_ptr = ctypes.c_void_p()
        depth_timestamp = ctypes.c_uint32()

        frame_id = 0
        calibrated = False
        last_tilt_poll = 0.0
        fps_window_start = time.monotonic()
        fps_frame_count = 0

        self._command_queue.put(("led", LED_GREEN))

        while not self._stop_event.is_set():
            self._drain_commands()

            capture_rgb = self.rgb_enabled
            depth_format = FREENECT_DEPTH_REGISTERED if capture_rgb else FREENECT_DEPTH_MM

            depth_status = self._freenect_sync.freenect_sync_get_depth(
                ctypes.byref(depth_ptr),
                ctypes.byref(depth_timestamp),
                self.device_index,
                depth_format,
            )

            if depth_status != 0 or not depth_ptr.value:
                self.connected = False
                self.last_error = f"Kinect IR depth read failed (rc={depth_status})"
                time.sleep(0.2)
                continue

            depth_buffer = (ctypes.c_uint16 * (FRAME_WIDTH * FRAME_HEIGHT)).from_address(depth_ptr.value)
            depth_mm = np.ctypeslib.as_array(depth_buffer).reshape((FRAME_HEIGHT, FRAME_WIDTH)).copy()

            rgb: Optional[np.ndarray] = None
            if capture_rgb:
                video_status = self._freenect_sync.freenect_sync_get_video(
                    ctypes.byref(video_ptr),
                    ctypes.byref(video_timestamp),
                    self.device_index,
                    FREENECT_VIDEO_RGB,
                )
                if video_status == 0 and video_ptr.value:
                    rgb_buffer = (ctypes.c_uint8 * (FRAME_WIDTH * FRAME_HEIGHT * 3)).from_address(video_ptr.value)
                    rgb = np.ctypeslib.as_array(rgb_buffer).reshape((FRAME_HEIGHT, FRAME_WIDTH, 3)).copy()

            if not calibrated:
                self._calibrate_intrinsics()
                calibrated = True

            now = time.monotonic()
            if now - last_tilt_poll >= 0.2:
                self._poll_tilt_and_accel()
                last_tilt_poll = now

            frame_id += 1
            fps_frame_count += 1
            elapsed_sec = now - fps_window_start
            if elapsed_sec >= 0.5:
                self.fps = fps_frame_count / elapsed_sec
                fps_window_start = now
                fps_frame_count = 0

            self.connected = True
            self.last_error = None

            frame = KinectFrame(
                depth_mm=depth_mm,
                rgb=rgb,
                registered=capture_rgb,
                timestamp=time.time(),
                frame_id=frame_id,
                tilt_deg=self._tilt_deg,
                acceleration_mps2=self._acceleration_mps2,
                pitch_rad=self._pitch_rad,
                roll_rad=self._roll_rad,
                led_code=self._led_code,
            )
            with self._lock:
                self._latest_frame = frame
            self._frame_event.set()
            self._frame_event.clear()
