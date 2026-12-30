"""
Captured Kinect depth/RGB frame and IMU telemetry data model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class KinectFrame:
    """Single captured Kinect sensor frame paired with IMU orientation and hardware state.

    Attributes:
        depth_mm: ``(480, 640)`` ``uint16`` depth map in millimeters.
        rgb: Optional ``(480, 640, 3)`` ``uint8`` RGB image, or ``None`` in IR-only mode.
        registered: ``True`` if ``depth_mm`` is registered to the RGB camera frame.
        timestamp: Wall-clock Unix timestamp (seconds) when the frame was captured.
        frame_id: Monotonically increasing sequential frame counter.
        tilt_deg: Reported motor tilt angle in degrees.
        acceleration_mps2: Raw 3-axis accelerometer reading ``(ax, ay, az)`` in m/s^2.
        pitch_rad: Smoothed camera pitch angle in radians derived from gravity.
        roll_rad: Smoothed camera roll angle in radians derived from gravity.
        led_code: Most recently applied libfreenect LED status code.
    """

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
