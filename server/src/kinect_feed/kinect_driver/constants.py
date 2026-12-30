"""
Constants for the Xbox 360 Kinect driver, libfreenect bindings, USB reset,
default camera intrinsics, calibration bounds, and capture loop timing.
"""

from __future__ import annotations

from typing import Tuple

# libfreenect stream format enum constants
FREENECT_VIDEO_RGB = 0
FREENECT_DEPTH_REGISTERED = 4
FREENECT_DEPTH_MM = 5

# libfreenect LED state enum constants
LED_OFF = 0
LED_GREEN = 1
LED_RED = 2
LED_YELLOW = 3
LED_BLINK_GREEN = 4
LED_BLINK_RED_YELLOW = 6
VALID_LED_CODES: Tuple[int, ...] = (
    LED_OFF,
    LED_GREEN,
    LED_RED,
    LED_YELLOW,
    LED_BLINK_GREEN,
    LED_BLINK_RED_YELLOW,
)

# Sensor frame dimensions and channels
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
RGB_CHANNELS = 3

# Default Kinect depth camera intrinsics
DEFAULT_INTRINSICS_FX = 575.82
DEFAULT_INTRINSICS_FY = 575.82
DEFAULT_INTRINSICS_CX = 320.0
DEFAULT_INTRINSICS_CY = 240.0

# Native shared library names and candidate search paths
LIBUSB_NAME = "usb-1.0"
LIBUSB_CANDIDATE_PATHS: Tuple[str, ...] = (
    "/opt/homebrew/lib/libusb-1.0.dylib",
    "/usr/local/lib/libusb-1.0.dylib",
)

FREENECT_SYNC_LIB_NAME = "freenect_sync"
FREENECT_SYNC_CANDIDATE_PATHS: Tuple[str, ...] = (
    "/opt/homebrew/lib/libfreenect_sync.dylib",
    "/usr/local/lib/libfreenect_sync.dylib",
)

FREENECT_CORE_LIB_NAME = "freenect"
FREENECT_CORE_CANDIDATE_PATHS: Tuple[str, ...] = (
    "/opt/homebrew/lib/libfreenect.dylib",
    "/usr/local/lib/libfreenect.dylib",
)

# Xbox NUI Camera USB identifiers and reset timing
KINECT_USB_VENDOR_ID = 0x045E
KINECT_USB_CAMERA_PRODUCT_IDS: Tuple[int, ...] = (0x02AE, 0x02BF)
USB_RESET_SETTLE_SEC = 0.25

# Driver defaults and threading configuration
DEFAULT_DEVICE_INDEX = 0
DEFAULT_ACCELERATION_MPS2: Tuple[float, float, float] = (0.0, 9.81, 0.0)
DEFAULT_LED_CODE = LED_GREEN
CAPTURE_THREAD_NAME = "kinect-capture"
CAPTURE_THREAD_JOIN_TIMEOUT_SEC = 3.0
DEFAULT_FRAME_TIMEOUT_SEC = 0.05

# Intrinsics calibration parameters and sanity bounds
CALIBRATION_REFERENCE_DEPTH_MM = 1000
CALIBRATION_CENTER_X = 320
CALIBRATION_CENTER_Y = 240
CALIBRATION_OFFSET_PX = 100
CALIBRATION_MIN_MM_PER_PIXEL = 1e-4
CALIBRATION_MIN_FOCAL_PX = 400.0
CALIBRATION_MAX_FOCAL_PX = 800.0

# Motor tilt limits and IMU orientation filtering
MIN_MOTOR_TILT_DEG = -27
MAX_MOTOR_TILT_DEG = 27
MIN_VALID_TILT_READING_DEG = -60.0
MAX_VALID_TILT_READING_DEG = 60.0
MIN_GRAVITY_MAGNITUDE_MPS2 = 2.0
MIN_ACCEL_Y_EPSILON = 1e-3
MAX_ORIENTATION_ANGLE_RAD = 0.78
ORIENTATION_SMOOTHING_FACTOR = 0.28

# Capture loop timing intervals
DEPTH_READ_RETRY_SLEEP_SEC = 0.2
TILT_POLL_INTERVAL_SEC = 0.2
FPS_WINDOW_SEC = 0.5
