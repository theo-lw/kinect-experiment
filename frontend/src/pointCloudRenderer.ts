import * as THREE from 'three/webgpu';
import {
  instancedBufferAttribute,
  uniform,
  uv,
  vec3,
  float,
  smoothstep,
  mix,
  length,
  clamp,
  sin,
  time,
} from 'three/tsl';

import type { CloudColorMode } from './types';

const MAX_POINTS = 28000;

/**
 * GPU-instanced live Kinect 3D IR Depth Point Cloud rendered via
 * Three.js WebGPU SpriteNodeMaterial + InstancedBufferGeometry.
 * Defaults to Depth Plasma (mode 1) for 100% dark-room operation!
 */
export class KinectPointCloud {
  readonly positions: Float32Array;
  readonly colors: Float32Array;
  readonly posAttr: THREE.InstancedBufferAttribute;
  readonly colAttr: THREE.InstancedBufferAttribute;
  readonly uPointSize: ReturnType<typeof uniform<number>>;
  readonly uColorMode: ReturnType<typeof uniform<number>>;
  readonly uOpacity: ReturnType<typeof uniform<number>>;
  readonly mesh: THREE.Mesh<THREE.InstancedBufferGeometry, THREE.SpriteNodeMaterial>;
  readonly geometry: THREE.InstancedBufferGeometry;
  readonly material: THREE.SpriteNodeMaterial;
  pointCount: number;

  constructor() {
    this.positions = new Float32Array(MAX_POINTS * 3);
    this.colors = new Float32Array(MAX_POINTS * 3);

    this.posAttr = new THREE.InstancedBufferAttribute(this.positions, 3);
    this.colAttr = new THREE.InstancedBufferAttribute(this.colors, 3);
    this.posAttr.setUsage(THREE.DynamicDrawUsage);
    this.colAttr.setUsage(THREE.DynamicDrawUsage);

    const basePlane = new THREE.PlaneGeometry(1, 1);
    const geometry = new THREE.InstancedBufferGeometry();
    geometry.index = basePlane.index;
    geometry.attributes.position = basePlane.attributes.position;
    geometry.attributes.uv = basePlane.attributes.uv;
    geometry.setAttribute('aInstancePos', this.posAttr);
    geometry.setAttribute('aInstanceCol', this.colAttr);
    geometry.instanceCount = 0;

    this.uPointSize = uniform(0.018);
    this.uColorMode = uniform(1); // 0 = True RGB, 1 = Depth Plasma (default dark-room!), 2 = Hologram LiDAR
    this.uOpacity = uniform(0.86);

    const instPos = instancedBufferAttribute(this.posAttr);
    const instCol = instancedBufferAttribute(this.colAttr);

    const depthNorm = clamp(instPos.z.sub(0.4).div(3.6), 0.0, 1.0);

    // Cybernetic Depth Plasma ramp (near cyan -> electric indigo -> magenta -> amber)
    const cNear = vec3(0.15, 0.96, 1.0);
    const cMid1 = vec3(0.24, 0.42, 1.0);
    const cMid2 = vec3(0.95, 0.22, 0.85);
    const cFar = vec3(1.0, 0.65, 0.2);

    const plasmaA = mix(cNear, cMid1, smoothstep(0.0, 0.35, depthNorm));
    const plasmaB = mix(plasmaA, cMid2, smoothstep(0.35, 0.72, depthNorm));
    const depthColor = mix(plasmaB, cFar, smoothstep(0.72, 1.0, depthNorm));

    // Hologram LiDAR scanline mode
    const scanWave = sin(instPos.y.mul(14.0).sub(time.mul(4.5))).mul(0.5).add(0.5);
    const holoColor = mix(
      vec3(0.04, 0.55, 0.85),
      vec3(0.45, 0.98, 1.0),
      scanWave.mul(0.75).add(0.25)
    );

    const isDepth = smoothstep(0.5, 1.0, this.uColorMode).mul(
      float(1.0).sub(smoothstep(1.5, 2.0, this.uColorMode))
    );
    const isHolo = smoothstep(1.5, 2.0, this.uColorMode);

    const rgbToDepth = mix(instCol, depthColor, isDepth);
    const finalColor = mix(rgbToDepth, holoColor, isHolo);

    const distFromCenter = length(uv().sub(0.5)).mul(2.0);
    const circleMask = float(1.0).sub(smoothstep(0.55, 1.0, distFromCenter));

    const material = new THREE.SpriteNodeMaterial({
      transparent: true,
      depthWrite: true,
      sizeAttenuation: true,
    });
    material.positionNode = instPos;
    material.scaleNode = this.uPointSize;
    material.colorNode = finalColor;
    material.opacityNode = circleMask.mul(this.uOpacity);
    material.alphaTest = 0.08;

    this.mesh = new THREE.Mesh(geometry, material);
    this.mesh.frustumCulled = false;
    this.geometry = geometry;
    this.material = material;
    this.pointCount = 0;
  }

  updateFromPacket(buffer: ArrayBuffer): void {
    const view = new DataView(buffer);
    const count = Math.min(view.getUint32(4, true), MAX_POINTS);
    this.pointCount = count;

    if (count === 0) {
      this.geometry.instanceCount = 0;
      return;
    }

    const posOffset = 16;
    const ptsByteLen = count * 3 * 2;
    const pad = ptsByteLen % 4 === 0 ? 0 : 2;
    const rgbOffset = posOffset + ptsByteLen + pad;

    const ptsMm = new Int16Array(buffer, posOffset, count * 3);
    const rgbBytes = new Uint8Array(buffer, rgbOffset, count * 3);

    const dstPos = this.positions;
    const dstCol = this.colors;
    const n3 = count * 3;
    const inv1000 = 0.001;
    const inv255 = 1.0 / 255.0;

    for (let i = 0; i < n3; i++) {
      dstPos[i] = ptsMm[i] * inv1000;
      dstCol[i] = rgbBytes[i] * inv255;
    }

    this.posAttr.needsUpdate = true;
    this.colAttr.needsUpdate = true;
    this.geometry.instanceCount = count;
  }

  setColorMode(mode: CloudColorMode): void {
    this.uColorMode.value = mode;
  }

  setPointSize(sizeMeters: number): void {
    this.uPointSize.value = sizeMeters;
  }

  setVisible(visible: boolean): void {
    this.mesh.visible = visible;
  }
}
