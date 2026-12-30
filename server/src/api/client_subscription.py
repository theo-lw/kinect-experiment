"""
Per-client WebSocket stream subscription state and throttling timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import WebSocket


@dataclass
class ClientSubscription:
    websocket: WebSocket
    point_cloud: bool = True
    cloud_stride: int = 4
    cloud_needs_rgb: bool = False
    preview_mode: str = "relief"  # "relief" (dark-room IR!) | "depth" | "rgb" | "off"
    last_point_cloud_sent_at: float = 0.0
    last_preview_sent_at: float = 0.0
