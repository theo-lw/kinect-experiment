"""
Camera intrinsics data model for the Kinect depth sensor.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..constants import (
    DEFAULT_INTRINSICS_CX,
    DEFAULT_INTRINSICS_CY,
    DEFAULT_INTRINSICS_FX,
    DEFAULT_INTRINSICS_FY,
)


@dataclass
class CameraIntrinsics:
    """Pinhole camera intrinsic parameters for the Kinect depth sensor.

    Attributes:
        fx: Horizontal focal length in pixels.
        fy: Vertical focal length in pixels.
        cx: Horizontal principal point coordinate in pixels.
        cy: Vertical principal point coordinate in pixels.
    """

    fx: float = DEFAULT_INTRINSICS_FX
    fy: float = DEFAULT_INTRINSICS_FY
    cx: float = DEFAULT_INTRINSICS_CX
    cy: float = DEFAULT_INTRINSICS_CY
