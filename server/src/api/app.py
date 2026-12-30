"""
FastAPI + WebSocket server streaming low-latency Xbox 360 Kinect Dark-Room IR Depth
3D skeletons, 3D depth point clouds, and hardware controls to the WebGPU/WebGL frontend.
"""

from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..kinect_feed.kinect_driver import KinectDriver, LED_GREEN
from ..kinect_feed.tracker import KinectSkeletonTracker, SKELETON_CONNECTIONS

ROOT_DIR = Path(__file__).resolve().parents[3]
LITE_MODEL_PATH = ROOT_DIR / "models" / "pose_landmarker_lite.task"
FULL_MODEL_PATH = ROOT_DIR / "models" / "pose_landmarker_full.task"
DIST_DIR = ROOT_DIR / "frontend" / "dist"


@dataclass
class ClientSubscription:
    websocket: WebSocket
    point_cloud: bool = True
    cloud_stride: int = 4
    cloud_needs_rgb: bool = False
    preview_mode: str = "relief"  # "relief" (dark-room IR!) | "depth" | "rgb" | "off"
    last_point_cloud_sent_at: float = 0.0
    last_preview_sent_at: float = 0.0


class StreamHub:
    def __init__(self) -> None:
        self.driver = KinectDriver(device_index=0)
        self.tracker = KinectSkeletonTracker(LITE_MODEL_PATH, FULL_MODEL_PATH, max_poses=4)
        self.clients: Dict[int, ClientSubscription] = {}
        self.latest_skeletons: List[dict] = []
        self.pipeline_fps: float = 0.0
        self.inference_ms: float = 0.0
        self._broadcast_task: Optional[asyncio.Task] = None
        self._running = False

    def _sync_rgb_demand(self) -> None:
        # Only pull RGB from USB if tracking mode is rgb_depth OR a client wants RGB preview/point-cloud!
        requires_rgb = self.tracker.tracking_mode == "rgb_depth" or any(
            (client.preview_mode == "rgb") or (client.point_cloud and client.cloud_needs_rgb)
            for client in self.clients.values()
        )
        self.driver.set_rgb_enabled(requires_rgb)

    async def start(self) -> None:
        self.driver.start()
        self._running = True
        self._broadcast_task = asyncio.create_task(self._broadcast_loop())

    async def stop(self) -> None:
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
                self._sync_rgb_demand()


hub = StreamHub()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    await hub.start()
    try:
        yield
    finally:
        await hub.stop()


app = FastAPI(title="Kinect 360 Dark-Room WebGPU Skeleton Studio", lifespan=lifespan)


class TiltRequest(BaseModel):
    angle: int


class LedRequest(BaseModel):
    led: int


@app.get("/api/status")
async def api_status():
    return JSONResponse({
        "connected": hub.driver.connected,
        "error": hub.driver.last_error,
        "tracking_mode": hub.tracker.tracking_mode,
        "model_quality": hub.tracker.model_quality,
        "bg_locked": hub.tracker.background_locked,
        "rgb_active": hub.driver.rgb_enabled,
        "kinect_fps": round(hub.driver.fps, 1),
        "pipeline_fps": round(hub.pipeline_fps, 1),
        "inference_ms": round(hub.inference_ms, 1),
        "skeleton_count": len(hub.latest_skeletons),
        "clients": len(hub.clients),
        "intrinsics": {
            "fx": round(hub.driver.intrinsics.fx, 2),
            "fy": round(hub.driver.intrinsics.fy, 2),
            "cx": round(hub.driver.intrinsics.cx, 2),
            "cy": round(hub.driver.intrinsics.cy, 2),
        },
        "connections": SKELETON_CONNECTIONS,
    })


@app.post("/api/tilt")
async def api_tilt(request: TiltRequest):
    hub.driver.set_tilt(request.angle)
    return {"ok": True, "angle": max(-27, min(27, request.angle))}


@app.post("/api/led")
async def api_led(request: LedRequest):
    hub.driver.set_led(request.led)
    return {"ok": True, "led": request.led}


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    subscription = ClientSubscription(websocket=websocket)
    client_id = id(websocket)
    hub.clients[client_id] = subscription
    hub._sync_rgb_demand()

    await websocket.send_text(json.dumps({
        "type": "hello",
        "connections": SKELETON_CONNECTIONS,
        "tracking_mode": hub.tracker.tracking_mode,
        "model_quality": hub.tracker.model_quality,
        "bg_locked": hub.tracker.background_locked,
        "intrinsics": {
            "fx": hub.driver.intrinsics.fx,
            "fy": hub.driver.intrinsics.fy,
            "cx": hub.driver.intrinsics.cx,
            "cy": hub.driver.intrinsics.cy,
        },
    }))

    try:
        while True:
            raw_message = await websocket.receive_text()
            message = json.loads(raw_message)
            command = message.get("cmd")
            if command == "set_tilt":
                hub.driver.set_tilt(int(message.get("angle", 0)))
            elif command == "set_led":
                hub.driver.set_led(int(message.get("led", LED_GREEN)))
            elif command == "lock_bg":
                hub.tracker.start_background_capture()
            elif command == "clear_bg":
                hub.tracker.clear_background()
            elif command == "set_tracking_mode":
                mode = message.get("mode")
                if mode in ("ir_depth", "rgb_depth"):
                    hub.tracker.tracking_mode = mode
                    hub._sync_rgb_demand()
            elif command == "set_model_quality":
                quality = message.get("quality")
                if quality in ("lite", "full"):
                    hub.tracker.set_model_quality(quality)
            elif command == "config":
                if "point_cloud" in message:
                    subscription.point_cloud = bool(message["point_cloud"])
                if "cloud_stride" in message:
                    subscription.cloud_stride = max(2, min(8, int(message["cloud_stride"])))
                if "cloud_needs_rgb" in message:
                    subscription.cloud_needs_rgb = bool(message["cloud_needs_rgb"])
                if "preview_mode" in message and message["preview_mode"] in ("off", "relief", "depth", "rgb"):
                    subscription.preview_mode = message["preview_mode"]
                hub._sync_rgb_demand()
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        hub.clients.pop(client_id, None)
        hub._sync_rgb_demand()


if DIST_DIR.exists():
    assets_dir = DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        requested_file = DIST_DIR / full_path
        if full_path and requested_file.is_file():
            return FileResponse(str(requested_file))
        return FileResponse(str(DIST_DIR / "index.html"))
