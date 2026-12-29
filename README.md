# Xbox 360 Kinect — Dark-Room WebGPU Gaming Skeleton Studio

Real-time, low-latency 3D multi-person skeleton tracking and volumetric depth point cloud visualizer for the **Xbox 360 Kinect (Model 1414)** on Apple Silicon macOS.

## Features
- **100% Active-IR Dark-Room Tracking (Default):** Streams native 640×480 16-bit depth (`FREENECT_DEPTH_MM`) from the Kinect's 830nm infrared dot projector at 30 Hz — works in pitch-black darkness with zero RGB webcam usage unless toggled.
- **Gaming-Grade Low Latency (~12 ms):** Fast (<3 ms) hole-filled bilateral 3D IR depth-relief renderer, lightweight MediaPipe PoseLandmarker (~8 ms), gaming-tuned One-Euro smoothing, 3D limb velocity tracking, and 60–120 Hz client-side interpolation + clamped velocity prediction.
- **Full Kinect Hardware Control:** Motorized tilt (`-27°` to `+27°`), live 3-axis IMU accelerometer floor auto-leveling, physical LED control, and one-click **Lock Room BG** 3D background subtraction.
- **WebGPU + WGSL Compute (Automatic WebGL 2 Fallback):** Built on Three.js `WebGPURenderer` + TSL shaders, featuring Bloom post-processing, GPU-instanced 3D IR point clouds (`Depth Plasma`, `Hologram LiDAR`, `True RGB`), velocity-reactive glowing bones, motion trails, and a 4,096-particle WebGPU compute shader swarm.

## Quick Start (macOS)
```bash
chmod +x setup.sh run.sh
./setup.sh
./run.sh
```
Then open **http://localhost:8000** in Chrome, Edge, or Safari.
