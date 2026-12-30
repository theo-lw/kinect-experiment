export type TrackingMode = 'ir_depth' | 'rgb_depth';
export type ModelQuality = 'lite' | 'full';
export type PreviewMode = 'relief' | 'depth' | 'rgb' | 'off';
export type CameraPresetName = 'orbit' | 'front' | 'side' | 'top' | 'pov';
export type CloudColorMode = 0 | 1 | 2;

/**
 * [x, y, z, visibility, isDepthLocked, normX, normY, velX, velY, velZ]
 */
export type JointTuple = [
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
  number,
];

export type BoneConnection = readonly [number, number];

export interface SkeletonData {
  id: number;
  color_idx: number;
  depth_lock_ratio: number;
  peak_speed: number;
  torso: [number, number, number];
  min_y: number;
  joints: JointTuple[];
}

export interface CameraIntrinsics {
  fx: number;
  fy: number;
  cx: number;
  cy: number;
}

export interface ServerHelloMessage {
  type: 'hello';
  connections: BoneConnection[];
  tracking_mode: TrackingMode;
  model_quality: ModelQuality;
  bg_locked: boolean;
  intrinsics: CameraIntrinsics;
}

export interface ServerFrameMessage {
  type: 'frame';
  ts: number;
  frame_id: number;
  kinect_fps: number;
  pipeline_fps: number;
  inference_ms: number;
  connected: boolean;
  tracking_mode: TrackingMode;
  model_quality: ModelQuality;
  bg_locked: boolean;
  rgb_active: boolean;
  tilt_deg: number;
  accel: [number, number, number];
  pitch_rad: number;
  roll_rad: number;
  led: number;
  skeletons: SkeletonData[];
}

export type ServerMessage = ServerHelloMessage | ServerFrameMessage;

export type ClientCommand =
  | {
      cmd: 'config';
      point_cloud?: boolean;
      cloud_stride?: number;
      cloud_needs_rgb?: boolean;
      preview_mode?: PreviewMode;
    }
  | { cmd: 'set_tilt'; angle: number }
  | { cmd: 'set_led'; led: number }
  | { cmd: 'lock_bg' }
  | { cmd: 'clear_bg' }
  | { cmd: 'set_tracking_mode'; mode: TrackingMode }
  | { cmd: 'set_model_quality'; quality: ModelQuality };
