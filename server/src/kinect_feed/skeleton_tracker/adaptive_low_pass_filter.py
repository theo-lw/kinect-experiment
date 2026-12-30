"""
Speed-adaptive One-Euro low-pass filter for low-latency 3D skeleton joint smoothing.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

from .constants import (
    FILTER_DEFAULT_DERIVATIVE_CUTOFF_HZ,
    FILTER_DEFAULT_MIN_CUTOFF_HZ,
    FILTER_DEFAULT_SPEED_COEFF,
    FILTER_MAX_DT_SEC,
    FILTER_MIN_DT_SEC,
    FILTER_MIN_SMOOTHING_DT_SEC,
)


class AdaptiveLowPassFilter:
    """Speed-adaptive low-pass filter (1-Euro algorithm): crisp zero-lag fast motion + rock-steady stillness."""

    def __init__(
        self,
        min_cutoff_hz: float = FILTER_DEFAULT_MIN_CUTOFF_HZ,
        speed_coefficient: float = FILTER_DEFAULT_SPEED_COEFF,
        derivative_cutoff_hz: float = FILTER_DEFAULT_DERIVATIVE_CUTOFF_HZ,
    ) -> None:
        self.min_cutoff_hz = min_cutoff_hz
        self.speed_coefficient = speed_coefficient
        self.derivative_cutoff_hz = derivative_cutoff_hz
        self._prev_value: Optional[float] = None
        self._prev_velocity: float = 0.0
        self._prev_timestamp: Optional[float] = None

    @staticmethod
    def _smoothing_factor(cutoff_hz: float, dt_sec: float) -> float:
        time_constant = 1.0 / (2.0 * math.pi * cutoff_hz)
        return 1.0 / (1.0 + time_constant / max(dt_sec, FILTER_MIN_SMOOTHING_DT_SEC))

    def filter(self, value: float, timestamp: float) -> Tuple[float, float]:
        if self._prev_value is None or self._prev_timestamp is None:
            self._prev_value = value
            self._prev_velocity = 0.0
            self._prev_timestamp = timestamp
            return value, 0.0

        dt_sec = max(FILTER_MIN_DT_SEC, min(FILTER_MAX_DT_SEC, timestamp - self._prev_timestamp))
        raw_velocity = (value - self._prev_value) / dt_sec
        derivative_alpha = self._smoothing_factor(self.derivative_cutoff_hz, dt_sec)
        smoothed_velocity = derivative_alpha * raw_velocity + (1.0 - derivative_alpha) * self._prev_velocity

        adaptive_cutoff_hz = self.min_cutoff_hz + self.speed_coefficient * abs(smoothed_velocity)
        value_alpha = self._smoothing_factor(adaptive_cutoff_hz, dt_sec)
        smoothed_value = value_alpha * value + (1.0 - value_alpha) * self._prev_value

        self._prev_value = smoothed_value
        self._prev_velocity = smoothed_velocity
        self._prev_timestamp = timestamp
        return smoothed_value, smoothed_velocity
