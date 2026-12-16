/** Pure downscaled grayscale luma-grid frame differencing (zero dependencies). */

export const DIFF_GRID_WIDTH = 32;
export const DIFF_GRID_HEIGHT = 18;
export const SCREEN_DIFF_THRESHOLD = 0.035;
export const CAMERA_DIFF_THRESHOLD = 0.10;
export const COMPANION_SCREEN_MEAN_THRESHOLD = 0.025;
export const COMPANION_CELL_DELTA_THRESHOLD = 0.06;
export const COMPANION_CHANGED_RATIO_THRESHOLD = 0.14;
export const SCROLL_MOTION_RATIO_THRESHOLD = 0.22;

export interface FrameChangeMetrics {
  meanDelta: number;
  changedRatio: number;
}

/**
 * Computes a normalized [0..1] 32x18 luma grid from an RGBA pixel buffer.
 */
export function computeLumaGrid(
  rgba: Uint8ClampedArray,
  width: number,
  height: number,
  gridW: number = DIFF_GRID_WIDTH,
  gridH: number = DIFF_GRID_HEIGHT
): Float32Array {
  const out = new Float32Array(gridW * gridH);
  if (width <= 0 || height <= 0 || rgba.length < width * height * 4) {
    return out;
  }

  for (let gy = 0; gy < gridH; gy++) {
    const sy = Math.min(height - 1, Math.floor(((gy + 0.5) * height) / gridH));
    for (let gx = 0; gx < gridW; gx++) {
      const sx = Math.min(width - 1, Math.floor(((gx + 0.5) * width) / gridW));
      const idx = (sy * width + sx) * 4;
      const r = rgba[idx];
      const g = rgba[idx + 1];
      const b = rgba[idx + 2];
      // ITU-R BT.601 luma normalized to [0..1]
      out[gy * gridW + gx] = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
    }
  }
  return out;
}

/**
 * Mean absolute difference [0..1] between two luma grids. Returns 1.0 when no baseline exists.
 */
export function computeFrameDelta(
  prev: Float32Array | null | undefined,
  next: Float32Array | null | undefined
): number {
  if (!next || next.length === 0) return 0;
  if (!prev || prev.length !== next.length) return 1;

  let sum = 0;
  for (let i = 0; i < next.length; i++) {
    sum += Math.abs(next[i] - prev[i]);
  }
  return sum / next.length;
}

export function computeFrameChange(
  prev: Float32Array | null | undefined,
  next: Float32Array | null | undefined,
  cellThreshold: number = COMPANION_CELL_DELTA_THRESHOLD
): FrameChangeMetrics {
  if (!next || next.length === 0) return { meanDelta: 0, changedRatio: 0 };
  if (!prev || prev.length !== next.length) return { meanDelta: 1, changedRatio: 1 };

  let sum = 0;
  let changed = 0;
  for (let i = 0; i < next.length; i++) {
    const diff = Math.abs(next[i] - prev[i]);
    sum += diff;
    if (diff >= cellThreshold) changed += 1;
  }
  return {
    meanDelta: sum / next.length,
    changedRatio: changed / next.length,
  };
}

export function hasSignificantChange(
  delta: number,
  source: 'screen' | 'camera'
): boolean {
  const threshold = source === 'camera' ? CAMERA_DIFF_THRESHOLD : SCREEN_DIFF_THRESHOLD;
  return delta >= threshold;
}

export function hasProactiveScreenChange(
  prev: Float32Array | null | undefined,
  next: Float32Array | null | undefined,
  style: 'companion' | 'focus',
  sameWindowAsLastComment: boolean
): boolean {
  const { meanDelta, changedRatio } = computeFrameChange(prev, next);
  if (style === 'companion') {
    // Dark-mode feeds (Reddit/X/Discord) often change only the center column when scrolling to a new post.
    return meanDelta >= COMPANION_SCREEN_MEAN_THRESHOLD || changedRatio >= COMPANION_CHANGED_RATIO_THRESHOLD;
  }
  return sameWindowAsLastComment ? meanDelta >= 0.085 : hasSignificantChange(meanDelta, 'screen');
}

export function isScreenActivelyScrolling(
  prevSample: Float32Array | null | undefined,
  nextSample: Float32Array | null | undefined
): boolean {
  if (!prevSample || !nextSample || prevSample.length !== nextSample.length) return false;
  const { changedRatio } = computeFrameChange(prevSample, nextSample);
  return changedRatio >= SCROLL_MOTION_RATIO_THRESHOLD;
}
