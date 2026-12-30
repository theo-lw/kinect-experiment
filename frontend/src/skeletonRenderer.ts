import * as THREE from 'three/webgpu';
import {
  color,
  float,
  uniform,
  normalView,
  positionViewDirection,
  dot,
  pow,
  abs,
  sin,
  time,
  uv,
  mix,
} from 'three/tsl';

import type { BoneConnection, SkeletonData } from './types';

export interface SkeletonPalette {
  readonly name: string;
  readonly hex: string;
  readonly primary: number;
  readonly accent: number;
}

export const SKELETON_PALETTES: readonly SkeletonPalette[] = [
  { name: 'Cyan', hex: '#2ef2ff', primary: 0x2ef2ff, accent: 0x82b4ff },
  { name: 'Magenta', hex: '#ff42d8', primary: 0xff42d8, accent: 0xff92f0 },
  { name: 'Emerald', hex: '#38ff9c', primary: 0x38ff9c, accent: 0xa6ffd4 },
  { name: 'Amber', hex: '#ffb838', primary: 0xffb838, accent: 0xffe08a },
];

export const DEFAULT_CONNECTIONS: readonly BoneConnection[] = [
  [0, 1], [1, 2], [2, 3], [3, 7],
  [0, 4], [4, 5], [5, 6], [6, 8],
  [9, 10],
  [11, 12], [11, 23], [12, 24], [23, 24],
  [11, 13], [13, 15], [15, 17], [15, 19], [15, 21], [17, 19],
  [12, 14], [14, 16], [16, 18], [16, 20], [16, 22], [18, 20],
  [23, 25], [25, 27], [27, 29], [27, 31], [29, 31],
  [24, 26], [26, 28], [28, 30], [28, 32], [30, 32],
];

const MAJOR_JOINTS = new Set<number>([0, 11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]);
const FACE_JOINTS = new Set<number>([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
const TRAIL_JOINTS: readonly number[] = [15, 16, 27, 28];
const TRAIL_LENGTH = 28;

const UP_VEC = new THREE.Vector3(0, 1, 0);
const TMP_A = new THREE.Vector3();
const TMP_DIR = new THREE.Vector3();
const TMP_MID = new THREE.Vector3();
const TMP_QUAT = new THREE.Quaternion();
const TMP_RIGHT = new THREE.Vector3();
const TMP_FWD = new THREE.Vector3();
const TMP_UP = new THREE.Vector3();
const TMP_MAT4 = new THREE.Matrix4();

interface JointMeta {
  vis: number;
  locked: number;
}

interface JointTrail {
  jointIdx: number;
  positions: Float32Array;
  posAttr: THREE.BufferAttribute;
  history: number[];
  geo: THREE.BufferGeometry;
  line: THREE.Line;
}

function createBoneMaterial(
  primaryHex: number,
  accentHex: number,
  uEnergy: ReturnType<typeof uniform<number>>
): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    roughness: 0.2,
    metalness: 0.35,
    transparent: true,
    opacity: 0.95,
  });

  const cPrimary = color(primaryHex);
  const cAccent = color(accentHex);
  const cHot = color(0xffffff);

  const ndotv = abs(dot(normalView, positionViewDirection));
  const fresnel = pow(float(1.0).sub(ndotv), 2.1);
  const pulse = sin(uv().y.mul(8.0).sub(time.mul(6.0))).mul(0.5).add(0.5);

  mat.colorNode = mix(cPrimary.mul(0.45), cAccent, fresnel);
  const baseGlow = mix(cPrimary, cAccent, fresnel);
  mat.emissiveNode = mix(baseGlow, cHot, uEnergy.mul(0.45))
    .mul(float(1.2).add(fresnel.mul(1.65)).add(pulse.mul(0.35)).add(uEnergy.mul(1.2)));
  return mat;
}

function createJointMaterial(primaryHex: number): THREE.MeshStandardNodeMaterial {
  const mat = new THREE.MeshStandardNodeMaterial({
    roughness: 0.14,
    metalness: 0.2,
  });

  const cPrimary = color(primaryHex);
  const cCore = color(0xffffff);
  const ndotv = abs(dot(normalView, positionViewDirection));
  const fresnel = pow(float(1.0).sub(ndotv), 1.8);

  mat.colorNode = mix(cCore, cPrimary, fresnel);
  mat.emissiveNode = mix(cCore.mul(1.35), cPrimary.mul(2.2), fresnel);
  return mat;
}

function createHaloMaterial(primaryHex: number): THREE.MeshBasicNodeMaterial {
  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    side: THREE.DoubleSide,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
  });
  const cPrimary = color(primaryHex);
  const wave = sin(time.mul(3.5)).mul(0.2).add(0.8);
  mat.colorNode = cPrimary.mul(1.7);
  mat.opacityNode = wave.mul(0.55);
  return mat;
}

class SingleSkeletonRig {
  readonly palette: SkeletonPalette;
  readonly connections: readonly BoneConnection[];
  readonly group: THREE.Group;
  readonly uEnergy: ReturnType<typeof uniform<number>>;
  readonly boneMat: THREE.MeshStandardNodeMaterial;
  readonly jointMat: THREE.MeshStandardNodeMaterial;
  readonly inferredJointMat: THREE.MeshStandardNodeMaterial;
  readonly currPos: THREE.Vector3[];
  readonly targetPos: THREE.Vector3[];
  readonly targetVel: THREE.Vector3[];
  readonly jointMeta: JointMeta[];
  initialized: boolean;
  lastUpdateMs: number;
  readonly latestTorso: THREE.Vector3;
  latestMinY: number;
  peakSpeed: number;
  readonly joints: THREE.Mesh[];
  readonly bones: THREE.Mesh[];
  readonly headRig: THREE.Group;
  readonly floorHalo: THREE.Group;
  readonly trails: JointTrail[];

  constructor(palette: SkeletonPalette, connections: readonly BoneConnection[]) {
    this.palette = palette;
    this.connections = connections;
    this.group = new THREE.Group();
    this.group.visible = false;

    this.uEnergy = uniform(0.0);

    const boneGeo = new THREE.CylinderGeometry(0.015, 0.022, 1.0, 12, 1, false);
    const jointGeo = new THREE.IcosahedronGeometry(1.0, 2);

    this.boneMat = createBoneMaterial(palette.primary, palette.accent, this.uEnergy);
    this.jointMat = createJointMaterial(palette.primary);
    this.inferredJointMat = createJointMaterial(0x7c8aa6);

    // 120Hz smooth interpolated state for each of the 33 joints
    this.currPos = Array.from({ length: 33 }, () => new THREE.Vector3());
    this.targetPos = Array.from({ length: 33 }, () => new THREE.Vector3());
    this.targetVel = Array.from({ length: 33 }, () => new THREE.Vector3());
    this.jointMeta = Array.from({ length: 33 }, () => ({ vis: 0, locked: 0 }));
    this.initialized = false;
    this.lastUpdateMs = 0;
    this.latestTorso = new THREE.Vector3();
    this.latestMinY = -1.0;
    this.peakSpeed = 0;

    this.joints = [];
    for (let i = 0; i < 33; i++) {
      const m = new THREE.Mesh(jointGeo, this.jointMat);
      m.visible = false;
      this.group.add(m);
      this.joints.push(m);
    }

    this.bones = [];
    for (let i = 0; i < connections.length; i++) {
      const m = new THREE.Mesh(boneGeo, this.boneMat);
      m.visible = false;
      this.group.add(m);
      this.bones.push(m);
    }

    // Cybernetic Head Visor
    const headGroup = new THREE.Group();
    const headRing = new THREE.Mesh(
      new THREE.TorusGeometry(0.115, 0.008, 12, 32),
      this.boneMat
    );
    headRing.rotation.x = Math.PI * 0.5;
    const visorArc = new THREE.Mesh(
      new THREE.TorusGeometry(0.125, 0.012, 10, 24, Math.PI * 0.65),
      this.jointMat
    );
    visorArc.rotation.x = Math.PI * 0.5;
    visorArc.rotation.z = -Math.PI * 0.825;
    headGroup.add(headRing, visorArc);
    headGroup.visible = false;
    this.headRig = headGroup;
    this.group.add(headGroup);

    // Floor tracking halo
    const haloMat = createHaloMaterial(palette.primary);
    this.floorHalo = new THREE.Group();
    const outerRing = new THREE.Mesh(new THREE.RingGeometry(0.32, 0.36, 48), haloMat);
    outerRing.rotation.x = -Math.PI / 2;
    const innerRing = new THREE.Mesh(new THREE.RingGeometry(0.16, 0.178, 36), haloMat);
    innerRing.rotation.x = -Math.PI / 2;
    this.floorHalo.add(outerRing, innerRing);
    this.group.add(this.floorHalo);

    // Motion trails
    this.trails = TRAIL_JOINTS.map((jointIdx) => {
      const positions = new Float32Array(TRAIL_LENGTH * 3);
      const posAttr = new THREE.BufferAttribute(positions, 3);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', posAttr);
      geo.setDrawRange(0, 0);
      const mat = new THREE.LineBasicNodeMaterial({
        color: palette.primary,
        transparent: true,
        opacity: 0.78,
        blending: THREE.AdditiveBlending,
        depthWrite: false,
      });
      const line = new THREE.Line(geo, mat);
      line.frustumCulled = false;
      this.group.add(line);
      return { jointIdx, positions, posAttr, history: [], geo, line };
    });
  }

  clearTrails(): void {
    for (const tr of this.trails) {
      tr.history.length = 0;
      tr.geo.setDrawRange(0, 0);
    }
  }

  ingestSensorFrame(skelData: SkeletonData): void {
    const joints = skelData.joints;
    if (!joints || joints.length < 33) return;

    this.group.visible = true;
    this.lastUpdateMs = performance.now();
    this.peakSpeed = skelData.peak_speed || 0;
    if (skelData.torso) {
      this.latestTorso.set(skelData.torso[0], skelData.torso[1], skelData.torso[2]);
    }
    this.latestMinY = typeof skelData.min_y === 'number' ? skelData.min_y : -1.0;

    for (let i = 0; i < 33; i++) {
      const j = joints[i];
      this.targetPos[i].set(j[0], j[1], j[2]);
      this.targetVel[i].set(j[7] || 0, j[8] || 0, j[9] || 0);
      this.jointMeta[i].vis = j[3];
      this.jointMeta[i].locked = j[4];
      if (!this.initialized) {
        this.currPos[i].set(j[0], j[1], j[2]);
      }
    }
    this.initialized = true;
  }

  /**
   * Runs every display frame (60-120Hz) for ultra-fluid gaming interpolation + micro-prediction!
   */
  step(dt: number, showTrails: boolean): void {
    if (!this.group.visible || !this.initialized) return;

    // Clamped velocity lead (up to 14ms) compensates for sensor/transport latency without overshoot
    const ageSec = Math.min(0.014, (performance.now() - this.lastUpdateMs) * 0.001);
    const lerpFactor = 1.0 - Math.exp(-36.0 * Math.min(dt, 0.05));

    // Smooth velocity-reactive bone glow energy
    const targetEnergy = Math.min(1.0, Math.max(0.0, (this.peakSpeed - 0.6) / 2.8));
    this.uEnergy.value += (targetEnergy - this.uEnergy.value) * Math.min(1.0, dt * 14.0);

    // 1. Update 33 interpolated joints
    for (let i = 0; i < 33; i++) {
      const meta = this.jointMeta[i];
      const mesh = this.joints[i];
      if (meta.vis < 0.25) {
        mesh.visible = false;
        continue;
      }

      TMP_A.copy(this.targetPos[i]).addScaledVector(this.targetVel[i], ageSec);
      this.currPos[i].lerp(TMP_A, lerpFactor);

      mesh.visible = true;
      mesh.position.copy(this.currPos[i]);
      mesh.material = meta.locked ? this.jointMat : this.inferredJointMat;

      let r = 0.022;
      if (MAJOR_JOINTS.has(i)) r = 0.032;
      else if (FACE_JOINTS.has(i)) r = 0.011;
      if (i === 0) r = 0.024;
      mesh.scale.setScalar(r);
    }

    // 2. Update oriented tapered bones
    for (let i = 0; i < this.connections.length; i++) {
      const [a, b] = this.connections[i];
      const mesh = this.bones[i];

      if (this.jointMeta[a].vis < 0.28 || this.jointMeta[b].vis < 0.28) {
        mesh.visible = false;
        continue;
      }

      const pa = this.currPos[a];
      const pb = this.currPos[b];
      TMP_DIR.subVectors(pb, pa);
      const len = TMP_DIR.length();

      if (len < 0.005 || len > 1.35) {
        mesh.visible = false;
        continue;
      }

      TMP_MID.addVectors(pa, pb).multiplyScalar(0.5);
      mesh.position.copy(TMP_MID);
      TMP_DIR.divideScalar(len);
      TMP_QUAT.setFromUnitVectors(UP_VEC, TMP_DIR);
      mesh.quaternion.copy(TMP_QUAT);

      let thickness = 1.0;
      if (FACE_JOINTS.has(a) || FACE_JOINTS.has(b) || a === 0 || b === 0) {
        thickness = 0.35;
      } else if (a >= 15 && b >= 15 && a <= 22 && b <= 22) {
        thickness = 0.45;
      } else if ((a === 11 || a === 12) && (b === 12 || b === 23 || b === 24)) {
        thickness = 1.35;
      }
      mesh.scale.set(thickness, len, thickness);
      mesh.visible = true;
    }

    // 3. Head visor orientation
    if (this.jointMeta[0].vis > 0.35 && this.jointMeta[7].vis > 0.28 && this.jointMeta[8].vis > 0.28) {
      const earL = this.currPos[7];
      const earR = this.currPos[8];
      const nose = this.currPos[0];
      TMP_MID.addVectors(earL, earR).multiplyScalar(0.5);
      TMP_RIGHT.subVectors(earL, earR).normalize();
      TMP_FWD.subVectors(nose, TMP_MID).normalize();
      TMP_UP.crossVectors(TMP_FWD, TMP_RIGHT).normalize();
      TMP_FWD.crossVectors(TMP_RIGHT, TMP_UP).normalize();

      TMP_MAT4.makeBasis(TMP_RIGHT, TMP_UP, TMP_FWD);
      this.headRig.position.copy(TMP_MID);
      this.headRig.quaternion.setFromRotationMatrix(TMP_MAT4);
      this.headRig.visible = true;
    } else {
      this.headRig.visible = false;
    }

    // 4. Floor halo
    this.floorHalo.position.set(this.latestTorso.x, this.latestMinY - 0.03, this.latestTorso.z);
    this.floorHalo.visible = true;

    // 5. Smooth 120Hz motion trails
    for (const tr of this.trails) {
      tr.line.visible = showTrails;
      if (!showTrails) {
        tr.history.length = 0;
        tr.geo.setDrawRange(0, 0);
        continue;
      }
      if (this.jointMeta[tr.jointIdx].vis > 0.4) {
        const p = this.currPos[tr.jointIdx];
        tr.history.push(p.x, p.y, p.z);
        if (tr.history.length > TRAIL_LENGTH * 3) {
          tr.history.splice(0, 3);
        }
        const n = tr.history.length;
        for (let k = 0; k < n; k++) {
          tr.positions[k] = tr.history[k];
        }
        tr.posAttr.needsUpdate = true;
        tr.geo.setDrawRange(0, n / 3);
      }
    }
  }

  hide(): void {
    if (this.group.visible) {
      this.group.visible = false;
      this.initialized = false;
      this.clearTrails();
    }
  }
}

export class SkeletonRigManager {
  readonly group: THREE.Group;
  readonly rigs: SingleSkeletonRig[];
  showTrails: boolean;

  constructor(connections: readonly BoneConnection[] = DEFAULT_CONNECTIONS) {
    this.group = new THREE.Group();
    this.rigs = SKELETON_PALETTES.map((pal) => {
      const rig = new SingleSkeletonRig(pal, connections);
      this.group.add(rig.group);
      return rig;
    });
    this.showTrails = true;
  }

  ingest(skeletons: SkeletonData[]): void {
    const activeSlots = new Set<number>();
    for (const skel of skeletons) {
      const slot = skel.color_idx % this.rigs.length;
      if (activeSlots.has(slot)) continue;
      activeSlots.add(slot);
      this.rigs[slot].ingestSensorFrame(skel);
    }

    for (let i = 0; i < this.rigs.length; i++) {
      if (!activeSlots.has(i)) {
        this.rigs[i].hide();
      }
    }
  }

  step(dt: number): void {
    for (const rig of this.rigs) {
      rig.step(dt, this.showTrails);
    }
  }

  setShowTrails(enabled: boolean): void {
    this.showTrails = enabled;
    if (!enabled) {
      for (const rig of this.rigs) rig.clearTrails();
    }
  }
}
