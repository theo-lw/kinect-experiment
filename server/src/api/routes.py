"""
HTTP and WebSocket API route handlers for Kinect status, hardware controls, and live streaming.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from ..kinect_feed.kinect_driver import LED_GREEN
from ..kinect_feed.skeleton_tracker import SKELETON_CONNECTIONS

if TYPE_CHECKING:
    from .stream_hub import StreamHub


class TiltRequest(BaseModel):
    """Request payload for setting the Kinect motor tilt angle.

    Attributes:
        angle: Desired tilt angle in degrees (clamped to ``[-27, 27]``).
    """

    angle: int


class LedRequest(BaseModel):
    """Request payload for changing the Kinect status LED state.

    Attributes:
        led: libfreenect LED status code.
    """

    led: int


def create_router(hub: StreamHub) -> APIRouter:
    """Create the FastAPI router bound to the given streaming hub.

    Args:
        hub: Central ``StreamHub`` coordinating hardware capture, tracking, and clients.

    Returns:
        Configured ``APIRouter`` exposing REST hardware endpoints and the ``/ws`` stream.
    """
    router = APIRouter()

    @router.get("/api/status")
    async def api_status():
        """Return current Kinect connection, tracker, performance, and calibration status."""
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

    @router.post("/api/tilt")
    async def api_tilt(request: TiltRequest):
        """Queue a Kinect tilt motor adjustment and return the clamped target angle."""
        hub.driver.set_tilt(request.angle)
        return {"ok": True, "angle": max(-27, min(27, request.angle))}

    @router.post("/api/led")
    async def api_led(request: LedRequest):
        """Queue a Kinect status LED update and acknowledge the requested LED code."""
        hub.driver.set_led(request.led)
        return {"ok": True, "led": request.led}

    @router.websocket("/ws")
    async def websocket_endpoint(websocket: WebSocket):
        """Handle a client WebSocket session for live telemetry and control commands.

        Registers the client with the ``StreamHub``, sends an initial ``hello``
        handshake containing skeleton topology and intrinsics, processes incoming
        JSON control/configuration commands until disconnect, and unregisters on exit.
        """
        await websocket.accept()
        client_id, subscription = hub.add_client(websocket)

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
                        hub.sync_rgb_demand()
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
                    hub.sync_rgb_demand()
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            hub.remove_client(client_id)

    return router
