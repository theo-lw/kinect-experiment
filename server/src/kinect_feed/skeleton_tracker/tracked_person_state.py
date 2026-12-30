"""
Per-person tracking state holding identity, centroid history, and per-joint 3D filters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

from .adaptive_low_pass_filter import AdaptiveLowPassFilter
from .constants import (
    FILTER_DEFAULT_MIN_CUTOFF_HZ,
    FILTER_DEFAULT_SPEED_COEFF,
    FILTER_Z_MIN_CUTOFF_HZ,
    FILTER_Z_SPEED_COEFF,
    NUM_LANDMARKS,
)


@dataclass
class TrackedPersonState:
    """Persistent multi-frame tracking state and smoothing filters for one detected person.

    Attributes:
        track_id: Stable numeric identifier assigned to the tracked person.
        color_index: Palette slot index used to colorize this person's skeleton.
        last_seen_time: Monotonic timestamp (seconds) of the most recent matched frame.
        last_centroid: Last observed 3D torso centroid ``(x, y, z)`` in meters.
        joint_filters: Per-landmark ``(x, y, z)`` ``AdaptiveLowPassFilter`` triplets.
    """

    track_id: int
    color_index: int
    last_seen_time: float
    last_centroid: np.ndarray
    joint_filters: List[Tuple[AdaptiveLowPassFilter, AdaptiveLowPassFilter, AdaptiveLowPassFilter]] = field(
        default_factory=list
    )

    def __post_init__(self) -> None:
        """Populate default per-joint ``(x, y, z)`` 1-Euro filters when not supplied."""
        if not self.joint_filters:
            # High speed_coefficient = ultra-snappy gaming response when punching/dodging!
            self.joint_filters = [
                (
                    AdaptiveLowPassFilter(FILTER_DEFAULT_MIN_CUTOFF_HZ, FILTER_DEFAULT_SPEED_COEFF),
                    AdaptiveLowPassFilter(FILTER_DEFAULT_MIN_CUTOFF_HZ, FILTER_DEFAULT_SPEED_COEFF),
                    AdaptiveLowPassFilter(FILTER_Z_MIN_CUTOFF_HZ, FILTER_Z_SPEED_COEFF),
                )
                for _ in range(NUM_LANDMARKS)
            ]
