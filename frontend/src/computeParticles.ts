import * as THREE from 'three/webgpu';
import {
  Fn,
  If,
  instancedArray,
  instanceIndex,
  hash,
  uniform,
  vec3,
  float,
  int,
  length,
  normalize,
  clamp,
  mix,
  smoothstep,
  uv,
  cross,
} from 'three/tsl';

import type { SkeletonData } from './types';

const PARTICLE_COUNT = 4096;

/**
 * Pure WebGPU Compute Shader (WGSL) kinetic particle swarm!
 * Simulates 4,096 volumetric energy particles directly on the GPU, attracted to
 * the live tracked Kinect 3D skeleton's hands, torso, and head, reacting in real time
 * to limb swing velocity with zero CPU readback.
 */
export class WebGPUKineticParticles {
  readonly renderer: THREE.WebGPURenderer;
  enabled: boolean;
  active: boolean;
  mesh: THREE.Mesh<THREE.InstancedBufferGeometry, THREE.SpriteNodeMaterial> | null;

  readonly positions?: ReturnType<typeof instancedArray>;
  readonly velocities?: ReturnType<typeof instancedArray>;
  private uDt?: ReturnType<typeof uniform<number>>;
  private uActive?: ReturnType<typeof uniform<number>>;
  private uEnergy?: ReturnType<typeof uniform<number>>;
  private uTarget0?: ReturnType<typeof uniform<THREE.Vector3>>;
  private uTarget1?: ReturnType<typeof uniform<THREE.Vector3>>;
  private uTarget2?: ReturnType<typeof uniform<THREE.Vector3>>;
  private uTarget3?: ReturnType<typeof uniform<THREE.Vector3>>;
  private initCompute?: THREE.ComputeNode;
  private updateCompute?: THREE.ComputeNode;

  constructor(renderer: THREE.WebGPURenderer) {
    this.renderer = renderer;
    this.enabled = Boolean(
      renderer.backend && 'isWebGPUBackend' in renderer.backend && renderer.backend.isWebGPUBackend
    );
    this.active = this.enabled;
    this.mesh = null;

    if (!this.enabled) {
      return;
    }

    const positions = instancedArray(PARTICLE_COUNT, 'vec3');
    const velocities = instancedArray(PARTICLE_COUNT, 'vec3');
    this.positions = positions;
    this.velocities = velocities;

    const uDt = uniform(0.016);
    const uActive = uniform(0.0);
    const uEnergy = uniform(0.0);
    const uTarget0 = uniform(new THREE.Vector3(0, 0.2, 2.0)); // Left hand
    const uTarget1 = uniform(new THREE.Vector3(0, 0.2, 2.0)); // Right hand
    const uTarget2 = uniform(new THREE.Vector3(0, 0.1, 2.0)); // Torso
    const uTarget3 = uniform(new THREE.Vector3(0, 0.6, 2.0)); // Head
    this.uDt = uDt;
    this.uActive = uActive;
    this.uEnergy = uEnergy;
    this.uTarget0 = uTarget0;
    this.uTarget1 = uTarget1;
    this.uTarget2 = uTarget2;
    this.uTarget3 = uTarget3;

    // Initialize particles in a calm volumetric nebula in front of the Kinect
    this.initCompute = Fn(() => {
      const idx = instanceIndex;
      const rx = hash(idx.add(11)).sub(0.5).mul(2.4);
      const ry = hash(idx.add(73)).sub(0.5).mul(1.8);
      const rz = hash(idx.add(197)).mul(2.6).add(0.9);
      positions.element(idx).assign(vec3(rx, ry, rz));
      velocities.element(idx).assign(vec3(0, 0, 0));
    })().compute(PARTICLE_COUNT);

    // Per-frame WebGPU Compute Shader: orbital attraction + velocity burst around live joints
    this.updateCompute = Fn(() => {
      const idx = instanceIndex;
      const pos = positions.element(idx);
      const vel = velocities.element(idx);

      // Assign each particle deterministically to one of the 4 body anchors (LHand, RHand, Torso, Head)
      const bucket = int(idx).mod(4);
      const target = vec3(uTarget2).toVar();
      If(bucket.equal(0), () => {
        target.assign(uTarget0);
      });
      If(bucket.equal(1), () => {
        target.assign(uTarget1);
      });
      If(bucket.equal(3), () => {
        target.assign(uTarget3);
      });

      const toTarget = target.sub(pos);
      const dist = length(toTarget).add(0.04);
      const dir = normalize(toTarget);

      // Swirl tangent vector around vertical axis
      const swirl = normalize(cross(dir, vec3(0.0, 1.0, 0.0)).add(vec3(0.001, 0.0, 0.001)));

      // When a skeleton is tracked, pull tightly & burst with limb velocity; otherwise gently drift
      const pullStrength = mix(float(0.35), float(3.8).add(uEnergy.mul(2.2)), uActive);
      const swirlStrength = mix(float(0.18), float(1.4).add(uEnergy.mul(1.5)), uActive);

      // Repel slightly inside very close core radius so particles form a luminous sheath around limbs
      const coreRepel = smoothstep(0.16, 0.02, dist).mul(4.5).mul(uActive);
      const accel = dir
        .mul(pullStrength.sub(coreRepel))
        .add(swirl.mul(swirlStrength));

      const dt = clamp(uDt, 0.001, 0.033);
      const nextVel = vel.add(accel.mul(dt)).mul(float(0.94));
      const nextPos = pos.add(nextVel.mul(dt));

      vel.assign(nextVel);
      pos.assign(nextPos);
    })().compute(PARTICLE_COUNT);

    // Render directly from the GPU storage buffer via SpriteNodeMaterial (zero CPU readback!)
    const basePlane = new THREE.PlaneGeometry(1, 1);
    const geo = new THREE.InstancedBufferGeometry();
    geo.index = basePlane.index;
    geo.attributes.position = basePlane.attributes.position;
    geo.attributes.uv = basePlane.attributes.uv;
    geo.instanceCount = PARTICLE_COUNT;

    const speedNorm = clamp(length(velocities.toAttribute()).mul(0.55), 0.0, 1.0);
    const cCalm = vec3(0.12, 0.78, 1.0);
    const cHot = vec3(1.0, 0.32, 0.92);
    const cWhite = vec3(1.0, 0.95, 1.0);
    const colA = mix(cCalm, cHot, speedNorm);
    const colFinal = mix(colA, cWhite, smoothstep(0.65, 1.0, speedNorm));

    const dCenter = length(uv().sub(0.5)).mul(2.0);
    const glow = float(1.0).sub(smoothstep(0.0, 1.0, dCenter));

    const mat = new THREE.SpriteNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      sizeAttenuation: true,
    });
    mat.positionNode = positions.toAttribute();
    mat.scaleNode = mix(float(0.014), float(0.034), speedNorm);
    mat.colorNode = colFinal.mul(1.8);
    mat.opacityNode = glow.mul(glow).mul(mix(float(0.22), float(0.85), uActive));

    this.mesh = new THREE.Mesh(geo, mat);
    this.mesh.frustumCulled = false;

    try {
      this.renderer.compute(this.initCompute);
    } catch (err) {
      console.warn('WebGPU compute init skipped:', err);
      this.enabled = false;
      this.active = false;
      this.mesh.visible = false;
    }
  }

  update(dt: number, skeletons: SkeletonData[]): void {
    if (
      !this.enabled ||
      !this.mesh ||
      !this.uDt ||
      !this.uActive ||
      !this.uEnergy ||
      !this.uTarget0 ||
      !this.uTarget1 ||
      !this.uTarget2 ||
      !this.uTarget3 ||
      !this.updateCompute
    ) {
      return;
    }
    this.mesh.visible = this.active;
    if (!this.active) return;

    this.uDt.value = dt;

    if (skeletons && skeletons.length > 0) {
      const sk = skeletons[0];
      const j = sk.joints;
      if (j && j.length >= 33) {
        this.uTarget0.value.set(j[15][0], j[15][1], j[15][2]); // Left wrist
        this.uTarget1.value.set(j[16][0], j[16][1], j[16][2]); // Right wrist
        this.uTarget2.value.set(sk.torso[0], sk.torso[1], sk.torso[2]);
        this.uTarget3.value.set(j[0][0], j[0][1], j[0][2]);    // Head
        this.uEnergy.value = Math.min(3.0, (sk.peak_speed || 0) * 0.6);
        this.uActive.value += (1.0 - this.uActive.value) * 0.15;
      }
    } else {
      this.uEnergy.value *= 0.9;
      this.uActive.value += (0.0 - this.uActive.value) * 0.08;
    }

    try {
      this.renderer.compute(this.updateCompute);
    } catch (err) {
      console.warn('WebGPU compute step disabled:', err);
      this.enabled = false;
      this.active = false;
      this.mesh.visible = false;
    }
  }

  setVisible(v: boolean): void {
    this.active = Boolean(v) && this.enabled;
    if (this.mesh) this.mesh.visible = this.active;
  }
}
