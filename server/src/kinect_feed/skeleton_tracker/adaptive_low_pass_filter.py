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
        """Initialize the 1-Euro filter parameters and internal state.

        Args:
            min_cutoff_hz: Baseline low-pass cutoff frequency (Hz) used when stationary.
            speed_coefficient: Slope controlling how quickly cutoff rises with speed.
            derivative_cutoff_hz: Cutoff frequency (Hz) used to smooth the signal derivative.
        """
        self.min_cutoff_hz = min_cutoff_hz
        self.speed_coefficient = speed_coefficient
        self.derivative_cutoff_hz = derivative_cutoff_hz
        self._prev_value: Optional[float] = None
        self._prev_velocity: float = 0.0
        self._prev_timestamp: Optional[float] = None

    @staticmethod
    def _smoothing_factor(cutoff_hz: float, dt_sec: float) -> float:
        """Compute the exponential smoothing factor alpha for a given cutoff and timestep.

        Args:
            cutoff_hz: Desired low-pass cutoff frequency in Hz.
            dt_sec: Elapsed time since the previous sample in seconds.

        Returns:
            Smoothing weight ``alpha`` in ``(0, 1]``.
        """
        time_constant = 1.0 / (2.0 * math.pi * cutoff_hz)
        return 1.0 / (1.0 + time_constant / max(dt_sec, FILTER_MIN_SMOOTHING_DT_SEC))

    def filter(self, value: float, timestamp: float) -> Tuple[float, float]:
        """Filter an incoming scalar measurement and estimate its smoothed velocity.

        Args:
            value: Raw scalar sample (e.g., a joint coordinate in meters).
            timestamp: Monotonic sample timestamp in seconds.

        Returns:
            Tuple of ``(smoothed_value, smoothed_velocity)`` in units and units/second.
        """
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
