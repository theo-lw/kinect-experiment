import './style.css';
import * as THREE from 'three/webgpu';
import {
  pass,
  positionWorld,
  color,
  float,
  vec2,
  abs,
  fract,
  min,
  length,
  smoothstep,
  mix,
  time,
} from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

import { KinectPointCloud } from './pointCloudRenderer';
import { SkeletonRigManager, SKELETON_PALETTES } from './skeletonRenderer';
import { WebGPUKineticParticles } from './computeParticles';
import type {
  CameraPresetName,
  ClientCommand,
  CloudColorMode,
  ModelQuality,
  PreviewMode,
  ServerMessage,
  SkeletonData,
  TrackingMode,
} from './types';

function getRequiredElement<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) {
    throw new Error(`Missing required DOM element: #${id}`);
  }
  return el as T;
}

// --- DOM Elements ---
const viewport = getRequiredElement<HTMLDivElement>('viewport');
const statusDot = getRequiredElement<HTMLSpanElement>('status-dot');
const statusText = getRequiredElement<HTMLDivElement>('status-text');
const rendererBadge = getRequiredElement<HTMLSpanElement>('renderer-badge');
const fpsBadge = getRequiredElement<HTMLSpanElement>('fps-badge');
const latencyBadge = getRequiredElement<HTMLSpanElement>('latency-badge');
const skelBadge = getRequiredElement<HTMLSpanElement>('skel-badge');
const velBadge = getRequiredElement<HTMLSpanElement>('vel-badge');
const skeletonListEl = getRequiredElement<HTMLElement>('skeleton-list');
const emptyHintEl = getRequiredElement<HTMLDivElement>('empty-hint');
const imuReadout = getRequiredElement<HTMLDivElement>('imu-readout');
const pipImg = getRequiredElement<HTMLImageElement>('pip-img');
const pipFrame = getRequiredElement<HTMLDivElement>('pip-frame');

const optCloud = getRequiredElement<HTMLInputElement>('opt-cloud');
const optPtsize = getRequiredElement<HTMLInputElement>('opt-ptsize');
const valPtsize = getRequiredElement<HTMLElement>('val-ptsize');
const optSwarm = getRequiredElement<HTMLInputElement>('opt-swarm');
const optTrails = getRequiredElement<HTMLInputElement>('opt-trails');
const optBloom = getRequiredElement<HTMLInputElement>('opt-bloom');
const optMirror = getRequiredElement<HTMLInputElement>('opt-mirror');
const optAutolevel = getRequiredElement<HTMLInputElement>('opt-autolevel');
const optFrustum = getRequiredElement<HTMLInputElement>('opt-frustum');
const optTilt = getRequiredElement<HTMLInputElement>('opt-tilt');
const valTilt = getRequiredElement<HTMLElement>('val-tilt');
const btnLockBg = getRequiredElement<HTMLButtonElement>('btn-lock-bg');
const btnClearBg = getRequiredElement<HTMLButtonElement>('btn-clear-bg');
const controlDock = getRequiredElement<HTMLElement>('control-dock');
const toggleDockBtn = getRequiredElement<HTMLButtonElement>('toggle-dock-btn');

// --- Scene & WebGPU Renderer (automatic WebGL 2 fallback if WebGPU unavailable) ---
const scene = new THREE.Scene();
scene.background = new THREE.Color(0x04070e);
scene.fog = new THREE.FogExp2(0x04070e, 0.085);

const camera = new THREE.PerspectiveCamera(
  52,
  window.innerWidth / window.innerHeight,
  0.05,
  40
);
camera.position.set(2.3, 1.45, -1.2);

const renderer = new THREE.WebGPURenderer({
  antialias: true,
  powerPreference: 'high-performance',
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.12;
viewport.appendChild(renderer.domElement);

await renderer.init();

const isWebGPU = Boolean(
  renderer.backend && 'isWebGPUBackend' in renderer.backend && renderer.backend.isWebGPUBackend
);
if (isWebGPU) {
  let adapterLabel = 'WEBGPU · WGSL COMPUTE';
  try {
    const adapter = await navigator.gpu?.requestAdapter();
    const info = adapter?.info;
    const gpuName = info?.description || info?.architecture || info?.vendor;
    if (gpuName) {
      adapterLabel = `WEBGPU · ${gpuName.toUpperCase().slice(0, 18)}`;
    }
  } catch {
    // Ignore adapter info lookup failures
  }
  rendererBadge.textContent = adapterLabel;
  rendererBadge.title = 'Native WebGPU renderer + WGSL Compute Shader particle simulation';
} else {
  rendererBadge.textContent = 'WEBGL 2 + TSL';
  rendererBadge.title = 'Browser lacks WebGPU; running Three.js TSL WebGL 2 backend';
  optSwarm.checked = false;
  optSwarm.disabled = true;
}

// --- Post-Processing Bloom via Three.js TSL ---
let postProcessing: THREE.PostProcessing | null = null;
let bloomEnabled = true;
try {
  postProcessing = new THREE.PostProcessing(renderer);
  const scenePass = pass(scene, camera);
  const scenePassColor = scenePass.getTextureNode('output');
  const bloomPass = bloom(scenePassColor, 0.42, 0.35, 0.72);
  postProcessing.outputNode = scenePassColor.add(bloomPass);
} catch (err) {
  console.warn('Post-processing bloom fallback:', err);
  postProcessing = null;
  bloomEnabled = false;
  optBloom.checked = false;
}

// --- Orbit Controls ---
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.07;
controls.target.set(0, 0.1, 2.0);
controls.minDistance = 0.6;
controls.maxDistance = 12.0;
controls.update();

// --- Lighting ---
scene.add(new THREE.AmbientLight(0x4a6fa5, 0.75));
const keyLight = new THREE.DirectionalLight(0x88e6ff, 1.8);
keyLight.position.set(2.5, 4.5, -1.5);
scene.add(keyLight);
const rimLight = new THREE.DirectionalLight(0xff52d9, 1.1);
rimLight.position.set(-3.0, 2.5, 4.5);
scene.add(rimLight);

// --- Custom TSL Volumetric Cyber-Grid Floor ---
const floorY = -1.05;
const floorGeo = new THREE.PlaneGeometry(18, 18);
floorGeo.rotateX(-Math.PI / 2);

const floorMat = new THREE.MeshBasicNodeMaterial({
  transparent: true,
  depthWrite: false,
});

const worldXZ = vec2(positionWorld.x, positionWorld.z);
const gridCoord = abs(fract(worldXZ.mul(2.0).sub(0.5)).sub(0.5));
const lineMinor = float(1.0).sub(smoothstep(0.012, 0.032, min(gridCoord.x, gridCoord.y)));

const majorCoord = abs(fract(worldXZ.mul(0.5).sub(0.5)).sub(0.5));
const lineMajor = float(1.0).sub(smoothstep(0.008, 0.022, min(majorCoord.x, majorCoord.y)));

const distFromKinect = length(worldXZ);
const ringPattern = abs(fract(distFromKinect.sub(0.5)).sub(0.5));
const rings = float(1.0).sub(smoothstep(0.008, 0.024, ringPattern));

const pulseRadius = fract(time.mul(0.2)).mul(6.5);
const radarWave = float(1.0).sub(smoothstep(0.0, 0.35, abs(distFromKinect.sub(pulseRadius))));

const radialFade = float(1.0).sub(smoothstep(2.2, 8.5, distFromKinect));
const gridMix = mix(
  color(0x0b1a2e),
  color(0x28d6ff),
  lineMinor.mul(0.28).add(lineMajor.mul(0.55)).add(rings.mul(0.65)).add(radarWave.mul(0.32))
);
floorMat.colorNode = gridMix;
floorMat.opacityNode = lineMinor
  .mul(0.22)
  .add(lineMajor.mul(0.42))
  .add(rings.mul(0.45))
  .add(radarWave.mul(0.18))
  .add(0.04)
  .mul(radialFade);

const floorMesh = new THREE.Mesh(floorGeo, floorMat);
floorMesh.position.y = floorY;
scene.add(floorMesh);

// --- Stylized 3D Xbox 360 Kinect Sensor Model + FOV Frustum ---
const sensorGroup = new THREE.Group();
scene.add(sensorGroup);

function buildKinectModel(): { group: THREE.Group; ledMat: THREE.MeshBasicNodeMaterial } {
  const g = new THREE.Group();
  const bodyMat = new THREE.MeshStandardNodeMaterial({
    color: 0x161c28,
    roughness: 0.35,
    metalness: 0.65,
  });
  const bar = new THREE.Mesh(new THREE.BoxGeometry(0.28, 0.042, 0.062), bodyMat);
  const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.015, 0.018, 0.03, 12), bodyMat);
  neck.position.set(0, -0.032, 0);
  const base = new THREE.Mesh(new THREE.BoxGeometry(0.11, 0.014, 0.08), bodyMat);
  base.position.set(0, -0.05, 0);

  // IR Projector (glowing magenta-red 830nm), RGB lens, IR Depth sensor
  const irEmitterMat = new THREE.MeshBasicNodeMaterial({ color: 0xff3b7f });
  const lensMat = new THREE.MeshBasicNodeMaterial({ color: 0x22d8ff });
  const irEmitter = new THREE.Mesh(new THREE.CircleGeometry(0.011, 20), irEmitterMat);
  irEmitter.position.set(-0.075, 0, 0.032);
  g.add(irEmitter);
  for (const lx of [0.0, 0.055]) {
    const lens = new THREE.Mesh(new THREE.CircleGeometry(0.011, 20), lensMat);
    lens.position.set(lx, 0, 0.032);
    g.add(lens);
  }

  const ledMat = new THREE.MeshBasicNodeMaterial({ color: 0x2cff82 });
  const led = new THREE.Mesh(new THREE.SphereGeometry(0.006, 12, 12), ledMat);
  led.position.set(0.11, 0.008, 0.032);
  g.add(bar, neck, base, led);
  return { group: g, ledMat };
}

const kinectModel = buildKinectModel();
sensorGroup.add(kinectModel.group);

function buildFovFrustum(): THREE.LineSegments {
  const zFar = 4.0;
  const halfW = Math.tan(THREE.MathUtils.degToRad(57 / 2)) * zFar;
  const halfH = Math.tan(THREE.MathUtils.degToRad(43 / 2)) * zFar;

  const corners = [
    new THREE.Vector3(-halfW, halfH, zFar),
    new THREE.Vector3(halfW, halfH, zFar),
    new THREE.Vector3(halfW, -halfH, zFar),
    new THREE.Vector3(-halfW, -halfH, zFar),
  ];
  const origin = new THREE.Vector3(0, 0, 0);
  const pts = [
    origin, corners[0],
    origin, corners[1],
    origin, corners[2],
    origin, corners[3],
    corners[0], corners[1],
    corners[1], corners[2],
    corners[2], corners[3],
    corners[3], corners[0],
  ];
  const geo = new THREE.BufferGeometry().setFromPoints(pts);
  const mat = new THREE.LineBasicNodeMaterial({
    color: 0x26b8ff,
    transparent: true,
    opacity: 0.22,
  });
  return new THREE.LineSegments(geo, mat);
}

const fovFrustum = buildFovFrustum();
sensorGroup.add(fovFrustum);

// --- Live Data Stage Group ---
const stageRoot = new THREE.Group();
scene.add(stageRoot);

const imuGroup = new THREE.Group();
stageRoot.add(imuGroup);

const pointCloud = new KinectPointCloud();
const skeletonManager = new SkeletonRigManager();
const computeParticles = new WebGPUKineticParticles(renderer);

imuGroup.add(pointCloud.mesh);
imuGroup.add(skeletonManager.group);
if (computeParticles.mesh) {
  imuGroup.add(computeParticles.mesh);
}

// Default mirror stage ON (natural gaming/motion orientation)
stageRoot.scale.x = -1;
pipImg.classList.add('mirrored');

// --- Camera Presets ---
interface CameraPreset {
  readonly pos: readonly [number, number, number];
  readonly target: readonly [number, number, number];
}

const CAMERA_PRESETS: Record<CameraPresetName, CameraPreset> = {
  orbit: { pos: [2.3, 1.45, -1.2], target: [0, 0.1, 2.0] },
  front: { pos: [0.0, 0.35, -1.4], target: [0, 0.0, 2.0] },
  side: { pos: [3.6, 0.45, 2.0], target: [0, 0.0, 2.0] },
  top: { pos: [0.0, 5.2, 1.95], target: [0, 0.0, 2.0] },
  pov: { pos: [0.0, 0.05, 0.05], target: [0, 0.0, 2.2] },
};

interface CameraAnimation {
  startPos: THREE.Vector3;
  endPos: THREE.Vector3;
  startTarget: THREE.Vector3;
  endTarget: THREE.Vector3;
  t: number;
}

let camAnim: CameraAnimation | null = null;
function setCameraPreset(name: CameraPresetName): void {
  const preset = CAMERA_PRESETS[name];
  if (!preset) return;
  camAnim = {
    startPos: camera.position.clone(),
    endPos: new THREE.Vector3(...preset.pos),
    startTarget: controls.target.clone(),
    endTarget: new THREE.Vector3(...preset.target),
    t: 0,
  };
}

// --- WebSocket Connection & Telemetry ---
let ws: WebSocket | null = null;
let latestPitch = 0;
let latestRoll = 0;
let latestSkeletons: SkeletonData[] = [];
let tiltSliderDragging = false;
let lastPipUrl: string | null = null;
let currentPreviewMode: PreviewMode = 'relief';
let currentCloudMode: CloudColorMode = 1; // 1 = Depth Plasma (dark-room default!)

const LED_HEX_MAP: Record<number, number> = {
  0: 0x222834,
  1: 0x2cff82,
  2: 0xff3b52,
  3: 0xffcf33,
  4: 0x2cff82,
  6: 0xff6b33,
};

function sendCmd(obj: ClientCommand): void {
  if (ws && ws.readyState === WebSocket.OPEN) {
    ws.send(JSON.stringify(obj));
  }
}

function updateSkeletonLegend(skeletons: SkeletonData[]): void {
  skeletonListEl.querySelectorAll('.skel-card').forEach((el) => el.remove());

  if (!skeletons || skeletons.length === 0) {
    emptyHintEl.style.display = 'block';
    return;
  }
  emptyHintEl.style.display = 'none';

  for (const sk of skeletons) {
    const pal = SKELETON_PALETTES[sk.color_idx % SKELETON_PALETTES.length];
    const card = document.createElement('div');
    card.className = 'skel-card';
    const dist = sk.torso ? `${sk.torso[2].toFixed(2)}m` : '--';
    const lockPct = Math.round((sk.depth_lock_ratio || 0) * 100);
    const spd = (sk.peak_speed || 0).toFixed(1);
    card.innerHTML = `
      <span class="skel-name">
        <span class="skel-swatch" style="background:${pal.hex};box-shadow:0 0 8px ${pal.hex}"></span>
        P${sk.id}
      </span>
      <span class="skel-meta">${dist} · IR ${lockPct}% · ${spd}m/s</span>
    `;
    skeletonListEl.appendChild(card);
  }
}

function connectWebSocket(): void {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  const url = `${proto}//${window.location.host}/ws`;
  const socket = new WebSocket(url);
  socket.binaryType = 'arraybuffer';
  ws = socket;

  socket.onopen = () => {
    statusDot.classList.add('online');
    statusText.textContent = 'WebSocket linked · awaiting IR depth frames';
    sendCmd({
      cmd: 'config',
      point_cloud: optCloud.checked,
      cloud_stride: 4,
      cloud_needs_rgb: currentCloudMode === 0,
      preview_mode: currentPreviewMode,
    });
  };

  socket.onclose = () => {
    statusDot.classList.remove('online');
    statusText.textContent = 'Reconnecting to Kinect server...';
    setTimeout(connectWebSocket, 1000);
  };

  socket.onerror = () => socket.close();

  socket.onmessage = (ev: MessageEvent<string | ArrayBuffer>) => {
    if (typeof ev.data === 'string') {
      const msg = JSON.parse(ev.data) as ServerMessage;
      if (msg.type === 'frame') {
        statusDot.classList.toggle('online', Boolean(msg.connected));
        const modeTag = msg.tracking_mode === 'ir_depth' ? '830nm IR DEPTH (DARK-ROOM)' : 'RGB + DEPTH';
        const bgTag = msg.bg_locked ? ' · BG LOCKED' : '';
        statusText.textContent = msg.connected
          ? `${modeTag}${bgTag} · ${msg.kinect_fps}Hz`
          : 'Waiting for Kinect sensor...';

        latencyBadge.textContent = `TRACK ${msg.inference_ms}ms`;

        const skels = msg.skeletons || [];
        latestSkeletons = skels;
        skelBadge.textContent = `${skels.length} ${skels.length === 1 ? 'BODY' : 'BODIES'}`;

        const maxVel = skels.reduce((m, s) => Math.max(m, s.peak_speed || 0), 0);
        velBadge.textContent = `${maxVel.toFixed(1)} m/s`;

        btnLockBg.classList.toggle('active', Boolean(msg.bg_locked));

        latestPitch = msg.pitch_rad || 0;
        latestRoll = msg.roll_rad || 0;

        if (!tiltSliderDragging && typeof msg.tilt_deg === 'number') {
          const rounded = Math.round(msg.tilt_deg);
          optTilt.value = String(Math.max(-27, Math.min(27, rounded)));
          valTilt.textContent = `${msg.tilt_deg.toFixed(1)}°`;
        }

        if (Array.isArray(msg.accel)) {
          imuReadout.textContent = `IMU: [${msg.accel.map((v) => v.toFixed(1)).join(', ')}] m/s²`;
        }

        const ledHex = LED_HEX_MAP[msg.led] ?? 0x2cff82;
        kinectModel.ledMat.color.setHex(ledHex);

        skeletonManager.ingest(skels);
        updateSkeletonLegend(skels);
      }
      return;
    }

    const buf = ev.data;
    if (buf.byteLength < 8) return;
    const magic = String.fromCharCode(...new Uint8Array(buf, 0, 4));

    if (magic === 'KPC1') {
      pointCloud.updateFromPacket(buf);
    } else if (magic === 'KJPG') {
      const view = new DataView(buf);
      const len = view.getUint32(4, true);
      const jpgBlob = new Blob([new Uint8Array(buf, 8, len)], { type: 'image/jpeg' });
      const nextUrl = URL.createObjectURL(jpgBlob);
      pipImg.src = nextUrl;
      if (lastPipUrl) URL.revokeObjectURL(lastPipUrl);
      lastPipUrl = nextUrl;
    }
  };
}

connectWebSocket();

// --- UI Bindings ---
toggleDockBtn.addEventListener('click', () => {
  const collapsed = controlDock.classList.toggle('collapsed');
  toggleDockBtn.textContent = collapsed ? '+' : '−';
});

document.querySelectorAll<HTMLButtonElement>('[data-track-mode]').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-track-mode]').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    const mode = btn.dataset.trackMode as TrackingMode | undefined;
    if (mode) sendCmd({ cmd: 'set_tracking_mode', mode });
  });
});

document.querySelectorAll<HTMLButtonElement>('[data-quality]').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-quality]').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    const quality = btn.dataset.quality as ModelQuality | undefined;
    if (quality) sendCmd({ cmd: 'set_model_quality', quality });
  });
});

btnLockBg.addEventListener('click', () => sendCmd({ cmd: 'lock_bg' }));
btnClearBg.addEventListener('click', () => sendCmd({ cmd: 'clear_bg' }));

document.querySelectorAll<HTMLButtonElement>('[data-cam]').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-cam]').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    const preset = btn.dataset.cam as CameraPresetName | undefined;
    if (preset) setCameraPreset(preset);
  });
});

optCloud.addEventListener('change', () => {
  pointCloud.setVisible(optCloud.checked);
  sendCmd({
    cmd: 'config',
    point_cloud: optCloud.checked,
    cloud_needs_rgb: currentCloudMode === 0,
  });
});

document.querySelectorAll<HTMLButtonElement>('[data-cloud-mode]').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-cloud-mode]').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    currentCloudMode = Number(btn.dataset.cloudMode) as CloudColorMode;
    pointCloud.setColorMode(currentCloudMode);
    sendCmd({ cmd: 'config', cloud_needs_rgb: currentCloudMode === 0 });
  });
});

optPtsize.addEventListener('input', () => {
  const v = Number(optPtsize.value);
  valPtsize.textContent = `${(v * 100).toFixed(1)} cm`;
  pointCloud.setPointSize(v);
});

optSwarm.addEventListener('change', () => {
  computeParticles.setVisible(optSwarm.checked);
});

optTrails.addEventListener('change', () => {
  skeletonManager.setShowTrails(optTrails.checked);
});

optBloom.addEventListener('change', () => {
  bloomEnabled = optBloom.checked && postProcessing !== null;
});

optMirror.addEventListener('change', () => {
  const mirrored = optMirror.checked;
  stageRoot.scale.x = mirrored ? -1 : 1;
  pipImg.classList.toggle('mirrored', mirrored);
});

optFrustum.addEventListener('change', () => {
  fovFrustum.visible = optFrustum.checked;
});

optTilt.addEventListener('pointerdown', () => {
  tiltSliderDragging = true;
});
optTilt.addEventListener('input', () => {
  valTilt.textContent = `${optTilt.value}°`;
});
optTilt.addEventListener('change', () => {
  tiltSliderDragging = false;
  sendCmd({ cmd: 'set_tilt', angle: Number(optTilt.value) });
});
window.addEventListener('pointerup', () => {
  tiltSliderDragging = false;
});

document.querySelectorAll<HTMLButtonElement>('[data-led]').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-led]').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    sendCmd({ cmd: 'set_led', led: Number(btn.dataset.led) });
  });
});

document.querySelectorAll<HTMLButtonElement>('[data-pip]').forEach((btn) => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('[data-pip]').forEach((b) => b.classList.remove('active'));
    btn.classList.add('active');
    const mode = btn.dataset.pip as PreviewMode | undefined;
    if (!mode) return;
    currentPreviewMode = mode;
    pipFrame.classList.toggle('hidden', currentPreviewMode === 'off');
    sendCmd({ cmd: 'config', preview_mode: currentPreviewMode });
  });
});

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// --- High-Refresh (60-120Hz) Gaming Render Loop ---
let renderFrames = 0;
let renderFpsT0 = performance.now();
let prevFrameMs = performance.now();

function animate(): void {
  const now = performance.now();
  const dt = Math.min(0.05, (now - prevFrameMs) * 0.001);
  prevFrameMs = now;

  if (camAnim) {
    camAnim.t = Math.min(1, camAnim.t + 0.065);
    const e = 1 - Math.pow(1 - camAnim.t, 3);
    camera.position.lerpVectors(camAnim.startPos, camAnim.endPos, e);
    controls.target.lerpVectors(camAnim.startTarget, camAnim.endTarget, e);
    if (camAnim.t >= 1) camAnim = null;
  }

  const targetPitch = optAutolevel.checked ? -latestPitch : 0;
  const targetRoll = optAutolevel.checked ? latestRoll : 0;
  imuGroup.rotation.x += (targetPitch - imuGroup.rotation.x) * 0.12;
  imuGroup.rotation.z += (targetRoll - imuGroup.rotation.z) * 0.12;
  sensorGroup.rotation.x = -imuGroup.rotation.x;

  // 120Hz gaming interpolation + velocity prediction on all skeletons
  skeletonManager.step(dt);

  // Run WebGPU Compute Shader kinetic particle simulation directly on GPU
  computeParticles.update(dt, latestSkeletons);

  controls.update();

  if (bloomEnabled && postProcessing) {
    postProcessing.render();
  } else {
    renderer.render(scene, camera);
  }

  renderFrames++;
  if (now - renderFpsT0 >= 500) {
    const fps = Math.round((renderFrames * 1000) / (now - renderFpsT0));
    fpsBadge.textContent = `${fps} FPS`;
    renderFrames = 0;
    renderFpsT0 = now;
  }
}

renderer.setAnimationLoop(animate);
