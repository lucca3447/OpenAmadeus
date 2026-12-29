import type { CameraFraming } from '../../types/amadeus';
import { clampRange, type TouchZone } from './types.ts';

export interface Vec3Like {
  x: number;
  y: number;
  z: number;
}

export interface VrmBoneLandmarks {
  head?: Vec3Like | null;
  neck?: Vec3Like | null;
  upperChest?: Vec3Like | null;
  chest?: Vec3Like | null;
  hips?: Vec3Like | null;
  leftShoulder?: Vec3Like | null;
  rightShoulder?: Vec3Like | null;
  leftHand?: Vec3Like | null;
  rightHand?: Vec3Like | null;
}

export interface VrmCameraPose {
  targetY: number;
  cameraY: number;
  distance: number;
  fov: number;
}

export interface VrmFpsPolicyInput {
  isHidden: boolean;
  isSpeaking: boolean;
  isListening: boolean;
  isProcessing: boolean;
  isPointerActive: boolean;
  hasTouchReaction: boolean;
  idleSec: number;
  isFloating?: boolean;
}

const HAIR_MESH_RE = /hair|bang|ponytail|ahoge|kami|strand/i;
const HAND_MESH_RE = /hand|finger|glove|wrist|palm|thumb/i;
const FACE_MESH_RE = /face|eye|brow|mouth|lip|cheek|lash|nose/i;
const HEAD_MESH_RE = /head|ear|hat|ribbon|clip/i;

function dist3(a: Vec3Like, b: Vec3Like): number {
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = a.z - b.z;
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

/**
 * Classifies a 3D Three.js Raycaster hit point + mesh name into one of the 7 canonical TouchZones
 * (`head`, `hair`, `face`, `cheek`, `shoulder`, `body`, `hand`) using humanoid bone world landmarks.
 */
export function classifyVrmTouchZone(
  hitPoint: Vec3Like,
  meshName: string,
  landmarks: VrmBoneLandmarks,
): TouchZone {
  const name = (meshName || '').trim();

  // 1. Explicit high-confidence mesh hints for hair & hands
  if (HAIR_MESH_RE.test(name)) return 'hair';
  if (HAND_MESH_RE.test(name)) return 'hand';

  // 2. Hand proximity (covers models with unified body meshes)
  if (landmarks.leftHand && dist3(hitPoint, landmarks.leftHand) <= 0.14) return 'hand';
  if (landmarks.rightHand && dist3(hitPoint, landmarks.rightHand) <= 0.14) return 'hand';

  // 3. Head / Hair / Face / Cheek region around humanoid head bone
  if (landmarks.head) {
    const dx = hitPoint.x - landmarks.head.x;
    const dy = hitPoint.y - landmarks.head.y;
    const dz = hitPoint.z - landmarks.head.z;
    const horizDist = Math.sqrt(dx * dx + dz * dz);

    if (dy >= -0.09 && dy <= 0.24 && horizDist <= 0.22) {
      // Upper crown or back of head -> hair or head
      if (dy > 0.11) return 'hair';
      if (dz < -0.03) return 'hair';
      if (dy > 0.065) return 'head';

      // Front face zone (VRM normalized to face +Z)
      if (Math.abs(dx) >= 0.032 && dy <= 0.025 && dy >= -0.065) {
        return 'cheek';
      }
      return 'face';
    }
  }

  // 4. Shoulder proximity
  if (landmarks.leftShoulder && dist3(hitPoint, landmarks.leftShoulder) <= 0.16) return 'shoulder';
  if (landmarks.rightShoulder && dist3(hitPoint, landmarks.rightShoulder) <= 0.16) return 'shoulder';

  const chestRef = landmarks.upperChest ?? landmarks.chest ?? landmarks.neck;
  if (chestRef && Math.abs(hitPoint.y - chestRef.y) <= 0.11 && Math.abs(hitPoint.x - chestRef.x) >= 0.11) {
    return 'shoulder';
  }

  // 5. Fallback mesh hints when bones are missing
  if (FACE_MESH_RE.test(name)) return 'face';
  if (HEAD_MESH_RE.test(name)) return 'head';

  return 'body';
}

export const VRM_CAMERA_FOV_DEG = 30;

/**
 * Computes 3D PerspectiveCamera framing from the loaded VRM's humanoid bone heights
 * using fixed 30 deg FOV and `distance = shotExtent / (2 * tan(fov / 2))`
 * so both tall and petite avatars frame cleanly in `closeup`, `medium`, and `full`
 * without perspective distortion shifts across camera modes.
 */
export function computeVrmCameraFraming(
  framing: CameraFraming,
  landmarks: VrmBoneLandmarks,
  isFloating = false,
): VrmCameraPose {
  const headY = landmarks.head?.y ?? 1.46;
  const chestY = landmarks.upperChest?.y ?? landmarks.chest?.y ?? headY * 0.82;
  const hipsY = landmarks.hips?.y ?? headY * 0.56;
  const scale = clampRange(headY / 1.46, 0.55, 1.5);
  const floatDistBias = isFloating ? 0.92 : 1.0;
  const halfFovRad = (VRM_CAMERA_FOV_DEG * Math.PI) / 360;
  const denom = 2 * Math.tan(halfFovRad);

  if (framing === 'closeup') {
    const shotExtent = 0.48 * scale;
    return {
      targetY: headY + 0.06 * scale,
      cameraY: headY + 0.065 * scale,
      distance: (shotExtent / denom) * floatDistBias,
      fov: VRM_CAMERA_FOV_DEG,
    };
  }
  if (framing === 'full') {
    const shotExtent = 1.48 * scale;
    return {
      targetY: hipsY + 0.16 * scale,
      cameraY: hipsY + 0.20 * scale,
      distance: (shotExtent / denom) * floatDistBias,
      fov: VRM_CAMERA_FOV_DEG,
    };
  }
  // Default: medium (waist-up / American shot with comfortable headroom below top pills)
  const shotExtent = 0.82 * scale;
  return {
    targetY: (headY + chestY) * 0.5 + 0.05 * scale,
    cameraY: (headY + chestY) * 0.5 + 0.07 * scale,
    distance: (shotExtent / denom) * floatDistBias,
    fov: VRM_CAMERA_FOV_DEG,
  };
}

/**
 * Determines target render FPS for the VRM stage:
 * - 0 FPS when document is hidden (pauses rAF completely)
 * - 60 FPS during active speech, listening, processing, pointer motion, or touch reaction
 * - 24 FPS when quiet/idle for >= 4s to minimize CPU/GPU load
 */
export function computeVrmTargetFps(input: VrmFpsPolicyInput): number {
  if (input.isHidden) return 0;
  if (
    input.isSpeaking ||
    input.isListening ||
    input.isProcessing ||
    input.isPointerActive ||
    input.hasTouchReaction ||
    input.idleSec < 4.0
  ) {
    return 60;
  }
  return 24;
}

/** Minimum interval (ms) between hover Raycaster checks in Floating Companion mode. */
export const FLOATING_HOVER_RAYCAST_THROTTLE_MS = 40;
