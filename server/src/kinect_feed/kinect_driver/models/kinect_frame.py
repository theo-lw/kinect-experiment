"""
Captured Kinect depth/RGB frame and IMU telemetry data model.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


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
