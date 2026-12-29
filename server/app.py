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

from .kinect_driver import KinectDriver, LED_GREEN
from .tracker import KinectSkeletonTracker, SKELETON_CONNECTIONS

ROOT_DIR = Path(__file__).resolve().parent.parent
LITE_MODEL_PATH = ROOT_DIR / "models" / "pose_landmarker_lite.task"
FULL_MODEL_PATH = ROOT_DIR / "models" / "pose_landmarker_full.task"
DIST_DIR = ROOT_DIR / "frontend" / "dist"


@dataclass
class ClientSubscription:
    ws: WebSocket
    point_cloud: bool = True
    cloud_stride: int = 4
    cloud_needs_rgb: bool = False
    preview_mode: str = "relief"  # "relief" (dark-room IR!) | "depth" | "rgb" | "off"
    last_cloud_sent: float = 0.0
    last_preview_sent: float = 0.0


class StreamHub:
    def __init__(self) -> None:
        self.driver = KinectDriver(device_index=0)
        self.tracker = KinectSkeletonTracker(LITE_MODEL_PATH, FULL_MODEL_PATH, max_poses=4)
        self.clients: Dict[int, ClientSubscription] = {}
        self.latest_skeletons: List[dict] = []
        self.pipeline_fps: float = 0.0
        self.inference_ms: float = 0.0
        self._task: Optional[asyncio.Task] = None
        self._running = False

    def _sync_rgb_demand(self) -> None:
        # Only pull RGB from USB if tracking mode is rgb_depth OR a client wants RGB preview/point-cloud!
        need_rgb = self.tracker.tracking_mode == "rgb_depth" or any(
            (c.preview_mode == "rgb") or (c.point_cloud and c.cloud_needs_rgb)
            for c in self.clients.values()
        )
        self.driver.set_rgb_enabled(need_rgb)

    async def start(self) -> None:
        self.driver.start()
        self._running = True
        self._task = asyncio.create_task(self._broadcast_loop())

    async def stop(self) -> None:
        self._running = False
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
        self.driver.stop()
        self.tracker.close()

    async def _broadcast_loop(self) -> None:
        loop = asyncio.get_running_loop()
        last_frame_id = -1
        fps_t0 = time.monotonic()
        fps_count = 0

        while self._running:
            frame = await loop.run_in_executor(None, self.driver.get_latest_frame, 0.05)
            if frame is None or frame.frame_id == last_frame_id:
                await asyncio.sleep(0.002)
                continue
            last_frame_id = frame.frame_id

            t0 = time.monotonic()
            skeletons = await loop.run_in_executor(
                None, self.tracker.track, frame, self.driver.intrinsics
            )
            self.inference_ms = (time.monotonic() - t0) * 1000.0
            self.latest_skeletons = skeletons

            fps_count += 1
            now = time.monotonic()
            if now - fps_t0 >= 0.5:
                self.pipeline_fps = fps_count / (now - fps_t0)
                fps_t0 = now
                fps_count = 0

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
                "bg_locked": self.tracker.bg_locked,
                "rgb_active": self.driver.rgb_enabled,
                "tilt_deg": round(frame.tilt_deg, 1),
                "accel": [round(a, 2) for a in frame.accel],
                "pitch_rad": round(frame.pitch_rad, 4),
                "roll_rad": round(frame.roll_rad, 4),
                "led": frame.led,
                "skeletons": skeletons,
            })

            cloud_cache: Dict[int, bytes] = {}
            preview_cache: Dict[str, Optional[bytes]] = {}
            dead_clients: List[int] = []

            for cid, sub in list(self.clients.items()):
                try:
                    await sub.ws.send_text(payload_json)

                    if sub.point_cloud and (now - sub.last_cloud_sent) >= 0.032:
                        stride = sub.cloud_stride
                        if stride not in cloud_cache:
                            cloud_cache[stride] = await loop.run_in_executor(
                                None,
                                self.tracker.build_point_cloud_packet,
                                frame,
                                self.driver.intrinsics,
                                stride,
                                True,
                            )
                        await sub.ws.send_bytes(cloud_cache[stride])
                        sub.last_cloud_sent = now

                    if sub.preview_mode != "off" and (now - sub.last_preview_sent) >= 0.066:
                        mode = sub.preview_mode
                        if mode not in preview_cache:
                            preview_cache[mode] = await loop.run_in_executor(
                                None,
                                self.tracker.build_preview_packet,
                                frame,
                                mode,
                                skeletons,
                            )
                        pkt = preview_cache[mode]
                        if pkt is not None:
                            await sub.ws.send_bytes(pkt)
                            sub.last_preview_sent = now
                except Exception:
                    dead_clients.append(cid)

            if dead_clients:
                for cid in dead_clients:
                    self.clients.pop(cid, None)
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
        "bg_locked": hub.tracker.bg_locked,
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
async def api_tilt(req: TiltRequest):
    hub.driver.set_tilt(req.angle)
    return {"ok": True, "angle": max(-27, min(27, req.angle))}


@app.post("/api/led")
async def api_led(req: LedRequest):
    hub.driver.set_led(req.led)
    return {"ok": True, "led": req.led}


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await ws.accept()
    sub = ClientSubscription(ws=ws)
    cid = id(ws)
    hub.clients[cid] = sub
    hub._sync_rgb_demand()

    await ws.send_text(json.dumps({
        "type": "hello",
        "connections": SKELETON_CONNECTIONS,
        "tracking_mode": hub.tracker.tracking_mode,
        "model_quality": hub.tracker.model_quality,
        "bg_locked": hub.tracker.bg_locked,
        "intrinsics": {
            "fx": hub.driver.intrinsics.fx,
            "fy": hub.driver.intrinsics.fy,
            "cx": hub.driver.intrinsics.cx,
            "cy": hub.driver.intrinsics.cy,
        },
    }))

    try:
        while True:
            raw = await ws.receive_text()
            msg = json.loads(raw)
            cmd = msg.get("cmd")
            if cmd == "set_tilt":
                hub.driver.set_tilt(int(msg.get("angle", 0)))
            elif cmd == "set_led":
                hub.driver.set_led(int(msg.get("led", LED_GREEN)))
            elif cmd == "lock_bg":
                hub.tracker.start_background_capture()
            elif cmd == "clear_bg":
                hub.tracker.clear_background()
            elif cmd == "set_tracking_mode":
                mode = msg.get("mode")
                if mode in ("ir_depth", "rgb_depth"):
                    hub.tracker.tracking_mode = mode
                    hub._sync_rgb_demand()
            elif cmd == "set_model_quality":
                q = msg.get("quality")
                if q in ("lite", "full"):
                    hub.tracker.set_model_quality(q)
            elif cmd == "config":
                if "point_cloud" in msg:
                    sub.point_cloud = bool(msg["point_cloud"])
                if "cloud_stride" in msg:
                    sub.cloud_stride = max(2, min(8, int(msg["cloud_stride"])))
                if "cloud_needs_rgb" in msg:
                    sub.cloud_needs_rgb = bool(msg["cloud_needs_rgb"])
                if "preview_mode" in msg and msg["preview_mode"] in ("off", "relief", "depth", "rgb"):
                    sub.preview_mode = msg["preview_mode"]
                hub._sync_rgb_demand()
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        hub.clients.pop(cid, None)
        hub._sync_rgb_demand()


if DIST_DIR.exists():
    assets_dir = DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        candidate = DIST_DIR / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(DIST_DIR / "index.html"))
