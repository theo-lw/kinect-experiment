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
    track_id: int
    color_index: int
    last_seen_time: float
    last_centroid: np.ndarray
    joint_filters: List[Tuple[AdaptiveLowPassFilter, AdaptiveLowPassFilter, AdaptiveLowPassFilter]] = field(
        default_factory=list
    )

    def __post_init__(self) -> None:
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
