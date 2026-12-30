"""
Central streaming hub coordinating the Kinect driver, skeleton tracker, and WebSocket broadcast loop.
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from fastapi import WebSocket

from ..kinect_feed.kinect_driver import KinectDriver
from ..kinect_feed.skeleton_tracker import KinectSkeletonTracker
from .client_subscription import ClientSubscription


class StreamHub:
    """Central hub coordinating Kinect capture, 3D skeleton tracking, and client broadcasting.

    Manages the lifecycle of ``KinectDriver`` and ``KinectSkeletonTracker``, tracks
    active WebSocket subscriptions, dynamically toggles RGB capture based on demand,
    and fans out JSON telemetry, binary point clouds, and JPEG previews to clients.
    """

    def __init__(
        self,
        lite_model_path: Path,
        full_model_path: Path,
        device_index: int = 0,
        max_poses: int = 4,
    ) -> None:
        """Initialize the driver, skeleton tracker, and client registry.

        Args:
            lite_model_path: Path to the fast/lite MediaPipe pose landmarker model.
            full_model_path: Path to the full-accuracy MediaPipe pose landmarker model.
            device_index: Zero-based Kinect hardware device index.
            max_poses: Maximum number of simultaneous skeletons to track.
        """
        self.driver = KinectDriver(device_index=device_index)
        self.tracker = KinectSkeletonTracker(lite_model_path, full_model_path, max_poses=max_poses)
        self.clients: Dict[int, ClientSubscription] = {}
        self.latest_skeletons: List[dict] = []
        self.pipeline_fps: float = 0.0
        self.inference_ms: float = 0.0
        self._broadcast_task: Optional[asyncio.Task] = None
        self._running = False

    def sync_rgb_demand(self) -> None:
        """Enable or disable Kinect RGB streaming based on current tracking and client demand.

        Keeps the Kinect in IR-depth-only mode unless ``rgb_depth`` tracking is selected
        or at least one connected client requests an RGB preview or RGB-colored point cloud.
        """
        # Only pull RGB from USB if tracking mode is rgb_depth OR a client wants RGB preview/point-cloud!
        requires_rgb = self.tracker.tracking_mode == "rgb_depth" or any(
            (client.preview_mode == "rgb") or (client.point_cloud and client.cloud_needs_rgb)
            for client in self.clients.values()
        )
        self.driver.set_rgb_enabled(requires_rgb)

    def add_client(self, websocket: WebSocket) -> Tuple[int, ClientSubscription]:
        """Register a newly connected WebSocket client and sync RGB demand.

        Args:
            websocket: Accepted FastAPI WebSocket connection.

        Returns:
            Tuple of ``(client_id, subscription)`` for the registered client.
        """
        subscription = ClientSubscription(websocket=websocket)
        client_id = id(websocket)
        self.clients[client_id] = subscription
        self.sync_rgb_demand()
        return client_id, subscription

    def remove_client(self, client_id: int) -> None:
        """Unregister a WebSocket client by ID and refresh RGB demand.

        Args:
            client_id: Unique identifier returned by ``add_client``.
        """
        self.clients.pop(client_id, None)
        self.sync_rgb_demand()

    async def start(self) -> None:
        """Start Kinect hardware capture and spawn the async broadcast loop task."""
        self.driver.start()
        self._running = True
        self._broadcast_task = asyncio.create_task(self._broadcast_loop())

    async def stop(self) -> None:
        """Stop the broadcast loop, shut down the Kinect driver, and close the tracker."""
        self._running = False
        if self._broadcast_task:
            self._broadcast_task.cancel()
            try:
                await self._broadcast_task
            except asyncio.CancelledError:
                pass
        self.driver.stop()
        self.tracker.close()

    async def _broadcast_loop(self) -> None:
        """Continuously fetch Kinect frames, run pose tracking, and stream data to clients.

        Runs blocking capture, inference, point-cloud packing, and JPEG encoding in the
        default executor, caches per-stride point clouds and per-mode previews across
        clients within each frame, and prunes disconnected clients on send failures.
        """
        event_loop = asyncio.get_running_loop()
        last_frame_id = -1
        fps_window_start = time.monotonic()
        fps_frame_count = 0

        while self._running:
            frame = await event_loop.run_in_executor(None, self.driver.get_latest_frame, 0.05)
            if frame is None or frame.frame_id == last_frame_id:
                await asyncio.sleep(0.002)
                continue
            last_frame_id = frame.frame_id

            inference_start = time.monotonic()
            skeletons = await event_loop.run_in_executor(
                None, self.tracker.track, frame, self.driver.intrinsics
            )
            self.inference_ms = (time.monotonic() - inference_start) * 1000.0
            self.latest_skeletons = skeletons

            fps_frame_count += 1
            now = time.monotonic()
            if now - fps_window_start >= 0.5:
                self.pipeline_fps = fps_frame_count / (now - fps_window_start)
                fps_window_start = now
                fps_frame_count = 0

            if not self.clients:
                continue

            payload_json = json.dumps({
                "type": "frame",
                "ts": frame.timestamp,
                "frame_id": frame.frame_id,
                "kinect_fps": round(self.driver.fps, 1),
                "pipeline_fps": round(self.pipeline_fps, 1),
                "inference_ms": round(self.inference_ms, 1),
                "connected": self.driver.connected,
                "tracking_mode": self.tracker.tracking_mode,
                "model_quality": self.tracker.model_quality,
                "bg_locked": self.tracker.background_locked,
                "rgb_active": self.driver.rgb_enabled,
                "tilt_deg": round(frame.tilt_deg, 1),
                "accel": [round(axis_val, 2) for axis_val in frame.acceleration_mps2],
                "pitch_rad": round(frame.pitch_rad, 4),
                "roll_rad": round(frame.roll_rad, 4),
                "led": frame.led_code,
                "skeletons": skeletons,
            })

            cloud_cache: Dict[int, bytes] = {}
            preview_cache: Dict[str, Optional[bytes]] = {}
            disconnected_client_ids: List[int] = []

            for client_id, subscription in list(self.clients.items()):
                try:
                    await subscription.websocket.send_text(payload_json)

                    if subscription.point_cloud and (now - subscription.last_point_cloud_sent_at) >= 0.032:
                        stride = subscription.cloud_stride
                        if stride not in cloud_cache:
                            cloud_cache[stride] = await event_loop.run_in_executor(
                                None,
                                self.tracker.build_point_cloud_packet,
                                frame,
                                self.driver.intrinsics,
                                stride,
                                True,
                            )
                        await subscription.websocket.send_bytes(cloud_cache[stride])
                        subscription.last_point_cloud_sent_at = now

                    if subscription.preview_mode != "off" and (now - subscription.last_preview_sent_at) >= 0.066:
                        mode = subscription.preview_mode
                        if mode not in preview_cache:
                            preview_cache[mode] = await event_loop.run_in_executor(
                                None,
                                self.tracker.build_preview_packet,
                                frame,
                                mode,
                                skeletons,
                            )
                        preview_packet = preview_cache[mode]
                        if preview_packet is not None:
                            await subscription.websocket.send_bytes(preview_packet)
                            subscription.last_preview_sent_at = now
                except Exception:
                    disconnected_client_ids.append(client_id)

            if disconnected_client_ids:
                for client_id in disconnected_client_ids:
                    self.clients.pop(client_id, None)
                self.sync_rgb_demand()
