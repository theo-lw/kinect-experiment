"""
FastAPI + WebSocket server streaming low-latency Xbox 360 Kinect Dark-Room IR Depth
3D skeletons, 3D depth point clouds, and hardware controls to the WebGPU/WebGL frontend.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .routes import create_router
from .stream_hub import StreamHub

ROOT_DIR = Path(__file__).resolve().parents[3]
LITE_MODEL_PATH = ROOT_DIR / "models" / "pose_landmarker_lite.task"
FULL_MODEL_PATH = ROOT_DIR / "models" / "pose_landmarker_full.task"
DIST_DIR = ROOT_DIR / "frontend" / "dist"

hub = StreamHub(LITE_MODEL_PATH, FULL_MODEL_PATH)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Manage FastAPI application startup and shutdown for the stream hub.

    Starts the Kinect capture and WebSocket broadcast loop on startup and
    ensures both are cleanly stopped when the server shuts down.
    """
    await hub.start()
    try:
        yield
    finally:
        await hub.stop()


app = FastAPI(title="Kinect 360 Dark-Room WebGPU Skeleton Studio", lifespan=lifespan)
app.include_router(create_router(hub))


if DIST_DIR.exists():
    assets_dir = DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        """Serve built frontend static files with an SPA fallback to index.html.

        Args:
            full_path: Request path relative to the frontend distribution directory.

        Returns:
            FileResponse for the matched asset, or ``index.html`` for client-side routes.
        """
        requested_file = DIST_DIR / full_path
        if full_path and requested_file.is_file():
            return FileResponse(str(requested_file))
        return FileResponse(str(DIST_DIR / "index.html"))
