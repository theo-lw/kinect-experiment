"""
Xbox 360 Kinect driver wrapper using OpenKinect libfreenect_sync via ctypes.
Defaults to 100% Active-IR Depth-Only streaming (FREENECT_DEPTH_MM) for full
pitch-black dark-room tracking, lowest USB bandwidth, and lowest gaming latency.
RGB stream is pulled dynamically on demand only when RGB mode/preview is active.
"""

from __future__ import annotations

import ctypes
import math
import queue
import threading
import time
from typing import Optional, Tuple

import numpy as np

from .constants import (
    CALIBRATION_CENTER_X,
    CALIBRATION_CENTER_Y,
    CALIBRATION_MAX_FOCAL_PX,
    CALIBRATION_MIN_FOCAL_PX,
    CALIBRATION_MIN_MM_PER_PIXEL,
    CALIBRATION_OFFSET_PX,
    CALIBRATION_REFERENCE_DEPTH_MM,
    CAPTURE_THREAD_JOIN_TIMEOUT_SEC,
    CAPTURE_THREAD_NAME,
    DEFAULT_ACCELERATION_MPS2,
    DEFAULT_DEVICE_INDEX,
    DEFAULT_FRAME_TIMEOUT_SEC,
    DEFAULT_LED_CODE,
    DEPTH_READ_RETRY_SLEEP_SEC,
    FPS_WINDOW_SEC,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    FREENECT_CORE_CANDIDATE_PATHS,
    FREENECT_CORE_LIB_NAME,
    FREENECT_DEPTH_MM,
    FREENECT_DEPTH_REGISTERED,
    FREENECT_SYNC_CANDIDATE_PATHS,
    FREENECT_SYNC_LIB_NAME,
    FREENECT_VIDEO_RGB,
    LED_GREEN,
    MAX_MOTOR_TILT_DEG,
    MAX_ORIENTATION_ANGLE_RAD,
    MAX_VALID_TILT_READING_DEG,
    MIN_ACCEL_Y_EPSILON,
    MIN_GRAVITY_MAGNITUDE_MPS2,
    MIN_MOTOR_TILT_DEG,
    MIN_VALID_TILT_READING_DEG,
    ORIENTATION_SMOOTHING_FACTOR,
    RGB_CHANNELS,
    TILT_POLL_INTERVAL_SEC,
    VALID_LED_CODES,
)
from .models import CameraIntrinsics, KinectFrame
from .utils import _load_library, reset_kinect_usb_camera


class KinectDriver:
    """Thread-safe ctypes wrapper around OpenKinect ``libfreenect_sync`` for Xbox 360 Kinect.

    Captures active-IR depth frames on a dedicated background thread, optionally pulls
    registered RGB frames on demand, calibrates depth camera intrinsics, polls IMU
    tilt/accelerometer telemetry, and processes queued motor tilt and LED commands.
    """

    def __init__(self, device_index: int = DEFAULT_DEVICE_INDEX) -> None:
        """Load native libfreenect libraries and initialize driver synchronization state.

        Args:
            device_index: Zero-based index of the Kinect sensor to open.
        """
        self.device_index = device_index
        self._freenect_sync = _load_library(FREENECT_SYNC_LIB_NAME, FREENECT_SYNC_CANDIDATE_PATHS)
        self._freenect_core = _load_library(FREENECT_CORE_LIB_NAME, FREENECT_CORE_CANDIDATE_PATHS)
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
        self._acceleration_mps2: Tuple[float, float, float] = DEFAULT_ACCELERATION_MPS2
        self._pitch_rad: float = 0.0
        self._roll_rad: float = 0.0
        self._led_code: int = DEFAULT_LED_CODE

    def _configure_signatures(self) -> None:
        """Declare ctypes ``argtypes`` and ``restype`` signatures for libfreenect C functions."""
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
        """Estimate depth camera focal lengths and principal point via ``freenect_sync_camera_to_world``.

        Samples three reference pixels at a known depth, derives ``(fx, fy, cx, cy)``,
        and updates ``self.intrinsics`` if the computed focal lengths fall within sanity bounds.
        """
        try:
            world_x_center, world_y_center = ctypes.c_double(), ctypes.c_double()
            world_x_right, world_y_right = ctypes.c_double(), ctypes.c_double()
            world_x_bottom, world_y_bottom = ctypes.c_double(), ctypes.c_double()
            status_center = self._freenect_sync.freenect_sync_camera_to_world(
                CALIBRATION_CENTER_X,
                CALIBRATION_CENTER_Y,
                CALIBRATION_REFERENCE_DEPTH_MM,
                ctypes.byref(world_x_center),
                ctypes.byref(world_y_center),
                self.device_index,
            )
            status_right = self._freenect_sync.freenect_sync_camera_to_world(
                CALIBRATION_CENTER_X + CALIBRATION_OFFSET_PX,
                CALIBRATION_CENTER_Y,
                CALIBRATION_REFERENCE_DEPTH_MM,
                ctypes.byref(world_x_right),
                ctypes.byref(world_y_right),
                self.device_index,
            )
            status_bottom = self._freenect_sync.freenect_sync_camera_to_world(
                CALIBRATION_CENTER_X,
                CALIBRATION_CENTER_Y + CALIBRATION_OFFSET_PX,
                CALIBRATION_REFERENCE_DEPTH_MM,
                ctypes.byref(world_x_bottom),
                ctypes.byref(world_y_bottom),
                self.device_index,
            )
            if status_center == 0 and status_right == 0 and status_bottom == 0:
                mm_per_pixel_x = (world_x_right.value - world_x_center.value) / float(CALIBRATION_OFFSET_PX)
                mm_per_pixel_y = (world_y_bottom.value - world_y_center.value) / float(CALIBRATION_OFFSET_PX)
                if (
                    abs(mm_per_pixel_x) > CALIBRATION_MIN_MM_PER_PIXEL
                    and abs(mm_per_pixel_y) > CALIBRATION_MIN_MM_PER_PIXEL
                ):
                    focal_x = abs(CALIBRATION_REFERENCE_DEPTH_MM / mm_per_pixel_x)
                    focal_y = abs(CALIBRATION_REFERENCE_DEPTH_MM / mm_per_pixel_y)
                    principal_x = float(CALIBRATION_CENTER_X) - world_x_center.value / mm_per_pixel_x
                    principal_y = float(CALIBRATION_CENTER_Y) - world_y_center.value / mm_per_pixel_y
                    if (
                        CALIBRATION_MIN_FOCAL_PX < focal_x < CALIBRATION_MAX_FOCAL_PX
                        and CALIBRATION_MIN_FOCAL_PX < focal_y < CALIBRATION_MAX_FOCAL_PX
                    ):
                        self.intrinsics = CameraIntrinsics(
                            fx=focal_x, fy=focal_y, cx=principal_x, cy=principal_y
                        )
        except Exception:
            pass

    def _poll_tilt_and_accel(self) -> None:
        """Poll Kinect tilt state and 3-axis accelerometer, updating smoothed pitch and roll."""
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
        if MIN_VALID_TILT_READING_DEG <= tilt_degrees <= MAX_VALID_TILT_READING_DEG:
            self._tilt_deg = tilt_degrees

        gravity_magnitude = math.sqrt(accel_x * accel_x + accel_y * accel_y + accel_z * accel_z)
        if gravity_magnitude > MIN_GRAVITY_MAGNITUDE_MPS2:
            clamped_accel_y = math.copysign(max(abs(accel_y), MIN_ACCEL_Y_EPSILON), accel_y)
            pitch = math.atan2(accel_z, clamped_accel_y)
            roll = math.atan2(-accel_x, clamped_accel_y)
            pitch = max(-MAX_ORIENTATION_ANGLE_RAD, min(MAX_ORIENTATION_ANGLE_RAD, pitch))
            roll = max(-MAX_ORIENTATION_ANGLE_RAD, min(MAX_ORIENTATION_ANGLE_RAD, roll))
            self._pitch_rad = (
                (1.0 - ORIENTATION_SMOOTHING_FACTOR) * self._pitch_rad
                + ORIENTATION_SMOOTHING_FACTOR * pitch
            )
            self._roll_rad = (
                (1.0 - ORIENTATION_SMOOTHING_FACTOR) * self._roll_rad
                + ORIENTATION_SMOOTHING_FACTOR * roll
            )

    def set_rgb_enabled(self, enabled: bool) -> None:
        """Toggle on-demand RGB video streaming and depth-to-RGB registration.

        Args:
            enabled: ``True`` to capture RGB alongside registered depth; ``False`` for IR depth only.
        """
        self.rgb_enabled = bool(enabled)

    def start(self) -> None:
        """Reset the Kinect USB camera interface and launch the background capture thread."""
        if self._capture_thread and self._capture_thread.is_alive():
            return
        # Ensure clean USB state before starting libfreenect_sync isochronous transfers
        reset_kinect_usb_camera()
        self._stop_event.clear()
        self._capture_thread = threading.Thread(
            target=self._capture_loop,
            name=CAPTURE_THREAD_NAME,
            daemon=True,
        )
        self._capture_thread.start()

    def stop(self) -> None:
        """Signal the capture thread to stop, wait for it to exit, and close libfreenect_sync."""
        self._stop_event.set()
        if self._capture_thread and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=CAPTURE_THREAD_JOIN_TIMEOUT_SEC)
        try:
            self._freenect_sync.freenect_sync_stop()
        except Exception:
            pass
        self.connected = False

    def set_tilt(self, angle_deg: int) -> None:
        """Queue a motor tilt command clamped to the Kinect hardware angle limits.

        Args:
            angle_deg: Target tilt angle in degrees (clamped to ``[MIN_MOTOR_TILT_DEG, MAX_MOTOR_TILT_DEG]``).
        """
        clamped_angle_deg = max(MIN_MOTOR_TILT_DEG, min(MAX_MOTOR_TILT_DEG, int(angle_deg)))
        self._command_queue.put(("tilt", clamped_angle_deg))

    def set_led(self, led_code: int) -> None:
        """Queue an LED state update if ``led_code`` is a supported libfreenect LED constant.

        Args:
            led_code: libfreenect LED code (e.g., ``LED_GREEN``, ``LED_RED``, ``LED_OFF``).
        """
        if led_code in VALID_LED_CODES:
            self._command_queue.put(("led", int(led_code)))

    def get_latest_frame(self, timeout: float = DEFAULT_FRAME_TIMEOUT_SEC) -> Optional[KinectFrame]:
        """Wait for a new frame up to ``timeout`` seconds and return the latest captured frame.

        Args:
            timeout: Maximum duration in seconds to block waiting for the next frame event.

        Returns:
            Most recent ``KinectFrame``, or ``None`` if no frame has been captured yet.
        """
        self._frame_event.wait(timeout=timeout)
        with self._lock:
            return self._latest_frame

    def _drain_commands(self) -> None:
        """Execute all pending motor tilt and LED commands on the capture thread."""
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
        """Continuously acquire depth/RGB frames, poll IMU telemetry, and publish ``KinectFrame`` instances."""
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
                time.sleep(DEPTH_READ_RETRY_SLEEP_SEC)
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
                    rgb_buffer = (ctypes.c_uint8 * (FRAME_WIDTH * FRAME_HEIGHT * RGB_CHANNELS)).from_address(
                        video_ptr.value
                    )
                    rgb = np.ctypeslib.as_array(rgb_buffer).reshape((FRAME_HEIGHT, FRAME_WIDTH, RGB_CHANNELS)).copy()

            if not calibrated:
                self._calibrate_intrinsics()
                calibrated = True

            now = time.monotonic()
            if now - last_tilt_poll >= TILT_POLL_INTERVAL_SEC:
                self._poll_tilt_and_accel()
                last_tilt_poll = now

            frame_id += 1
            fps_frame_count += 1
            elapsed_sec = now - fps_window_start
            if elapsed_sec >= FPS_WINDOW_SEC:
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
