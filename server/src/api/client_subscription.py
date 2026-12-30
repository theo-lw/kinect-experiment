"""
Per-client WebSocket stream subscription state and throttling timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import WebSocket


@dataclass
class ClientSubscription:
    """Streaming preferences and rate-limiting state for a connected WebSocket client.

    Attributes:
        websocket: Active FastAPI WebSocket connection for the client.
        point_cloud: Whether binary 3D point cloud packets should be sent.
        cloud_stride: Pixel subsampling stride applied when building point clouds.
        cloud_needs_rgb: Whether the client wants RGB colors on point cloud vertices.
        preview_mode: Preview stream mode (``"relief"``, ``"depth"``, ``"rgb"``, or ``"off"``).
        last_point_cloud_sent_at: Monotonic timestamp of the last point cloud packet sent.
        last_preview_sent_at: Monotonic timestamp of the last JPEG preview packet sent.
    """

    websocket: WebSocket
    point_cloud: bool = True
    cloud_stride: int = 4
    cloud_needs_rgb: bool = False
    preview_mode: str = "relief"  # "relief" (dark-room IR!) | "depth" | "rgb" | "off"
    last_point_cloud_sent_at: float = 0.0
    last_preview_sent_at: float = 0.0
