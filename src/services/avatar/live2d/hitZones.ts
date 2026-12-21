import type { TouchZone } from '../types.ts';
import type { Live2DHitRegion } from './types.ts';

export const SILHOUETTE_REGION_NAME = '__silhouette__';

const HAIR_RE = /hair|bang|ahoge|ponytail|kami|strand|twin|braid/i;
const CHEEK_RE = /cheek|hoho|blush|hoppe/i;
const FACE_RE = /face|eye|brow|mouth|lip|nose|kao|me|kuchi/i;
const HEAD_RE = /head|atama|crown|ear|hat|ribbon|clip|forehead/i;
const SHOULDER_RE = /shoulder|kata|collar|neck|kubi/i;
const HAND_RE = /hand|finger|arm|wrist|palm|te|ude|glove|sleeve/i;
const BODY_RE = /body|torso|chest|bust|waist|skirt|coat|jacket|tie|karada|mune/i;

/**
 * Maps a native Live2D `.model3.json` HitArea Name / ArtMesh Id (EN/JP/community variants)
 * into one of the 7 canonical OpenAmadeus TouchZones (`head`, `hair`, `face`, `cheek`, `shoulder`, `body`, `hand`).
 */
export function mapHitAreaNameToTouchZone(rawName: string): TouchZone | null {
  const name = (rawName || '').trim();
  if (!name || name === SILHOUETTE_REGION_NAME) return null;
  if (HAIR_RE.test(name)) return 'hair';
  if (CHEEK_RE.test(name)) return 'cheek';
  if (FACE_RE.test(name)) return 'face';
  if (HEAD_RE.test(name)) return 'head';
  if (SHOULDER_RE.test(name)) return 'shoulder';
  if (HAND_RE.test(name)) return 'hand';
  if (BODY_RE.test(name)) return 'body';
  return 'body';
}

function pointInRegion(normX: number, normY: number, r: Live2DHitRegion): boolean {
  return normX >= r.x0 && normX <= r.x1 && normY >= r.y0 && normY <= r.y1;
}

/**
 * Synchronous hit-test for Floating Companion click-through (zero `gl.readPixels()`).
 * Returns `true` if `(clientX, clientY)` lands on any visible HitArea or silhouette box.
 */
export function hitTestLive2DRegions(
  clientX: number,
  clientY: number,
  rect: { left: number; top: number; width: number; height: number },
  regions: readonly Live2DHitRegion[],
): boolean {
  if (rect.width <= 0 || rect.height <= 0 || regions.length === 0) return false;
  const normX = (clientX - rect.left) / rect.width;
  const normY = (clientY - rect.top) / rect.height;
  if (normX < 0 || normX > 1 || normY < 0 || normY > 1) return false;

  for (let i = 0; i < regions.length; i++) {
    if (pointInRegion(normX, normY, regions[i])) {
      return true;
    }
  }
  return false;
}

/**
 * Resolves a normalized canvas point `[0, 1] x [0, 1]` to one of the 7 canonical `TouchZone`s:
 * 1. Prefers the smallest matching native `.model3.json` HitArea (most specific region wins).
 * 2. Falls back to anatomical proportion mapping within the overall silhouette box if no named HitArea matched.
 */
export function classifyLive2DPointToTouchZone(
  normX: number,
  normY: number,
  regions: readonly Live2DHitRegion[],
): TouchZone | null {
  if (normX < 0 || normX > 1 || normY < 0 || normY > 1 || regions.length === 0) {
    return null;
  }

  let bestZone: TouchZone | null = null;
  let bestArea = Infinity;
  let silhouette: Live2DHitRegion | null = null;

  for (let i = 0; i < regions.length; i++) {
    const r = regions[i];
    if (r.name === SILHOUETTE_REGION_NAME) {
      silhouette = r;
      continue;
    }
    if (!pointInRegion(normX, normY, r)) continue;
    const zone = r.zone ?? mapHitAreaNameToTouchZone(r.name);
    if (!zone) continue;
    const area = Math.max(1e-6, (r.x1 - r.x0) * (r.y1 - r.y0));
    if (area < bestArea) {
      bestArea = area;
      bestZone = zone;
    }
  }

  if (bestZone) return bestZone;

  // Anatomical fallback inside overall visible silhouette bounds (for models with minimal HitAreas)
  if (!silhouette || !pointInRegion(normX, normY, silhouette)) {
    return null;
  }
  const w = Math.max(1e-4, silhouette.x1 - silhouette.x0);
  const h = Math.max(1e-4, silhouette.y1 - silhouette.y0);
  const relX = (normX - silhouette.x0) / w; // 0 = left edge, 0.5 = center, 1 = right edge
  const relY = (normY - silhouette.y0) / h; // 0 = top of hair, 1 = bottom of model
  const absCenterX = Math.abs(relX - 0.5);

  if (relY < 0.14) return 'hair';
  if (relY < 0.23) return absCenterX > 0.22 ? 'hair' : 'head';
  if (relY < 0.36) {
    if (absCenterX > 0.24) return 'hair';
    return absCenterX > 0.08 && relY > 0.27 ? 'cheek' : 'face';
  }
  if (relY < 0.48) {
    return absCenterX > 0.16 ? 'shoulder' : 'body';
  }
  if (relY < 0.78 && absCenterX > 0.28) {
    return 'hand';
  }
  return 'body';
}
