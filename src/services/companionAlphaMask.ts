/**
 * 128x128 offscreen alpha hit-test mask for transparent Electron Floating Companion windows.
 * Pure geometry and sampling helpers have zero DOM dependencies so Node tests can verify them directly.
 */
export const ALPHA_MASK_SIZE = 128;
export const DEFAULT_ALPHA_THRESHOLD = 24;
const MAX_CACHE_ENTRIES = 32;

export interface ContainRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

export function computeObjectContainRect(
  boxWidth: number,
  boxHeight: number,
  naturalWidth: number,
  naturalHeight: number,
): ContainRect {
  if (boxWidth <= 0 || boxHeight <= 0 || naturalWidth <= 0 || naturalHeight <= 0) {
    return { x: 0, y: 0, width: 0, height: 0 };
  }
  const scale = Math.min(boxWidth / naturalWidth, boxHeight / naturalHeight);
  const width = naturalWidth * scale;
  const height = naturalHeight * scale;
  return {
    x: (boxWidth - width) / 2,
    y: (boxHeight - height) / 2,
    width,
    height,
  };
}

export function sampleAlphaMask(
  mask: Uint8Array,
  normX: number,
  normY: number,
  threshold = DEFAULT_ALPHA_THRESHOLD,
  size = ALPHA_MASK_SIZE,
): boolean {
  if (normX < 0 || normX > 1 || normY < 0 || normY > 1 || size <= 0) return false;
  if (mask.length < size * size) return false;
  const cx = Math.min(size - 1, Math.max(0, Math.floor(normX * size)));
  const cy = Math.min(size - 1, Math.max(0, Math.floor(normY * size)));

  // Check center + immediate 4-neighbors so anti-aliased sprite edges remain comfortably clickable
  const offsets: ReadonlyArray<readonly [number, number]> = [
    [0, 0],
    [-1, 0],
    [1, 0],
    [0, -1],
    [0, 1],
  ];
  for (const [dx, dy] of offsets) {
    const x = cx + dx;
    const y = cy + dy;
    if (x < 0 || x >= size || y < 0 || y >= size) continue;
    if (mask[y * size + x] >= threshold) return true;
  }
  return false;
}

let sharedCanvas: HTMLCanvasElement | null = null;
let sharedCtx: CanvasRenderingContext2D | null = null;

function getMaskContext(): CanvasRenderingContext2D | null {
  if (typeof document === 'undefined') return null;
  if (!sharedCanvas) {
    sharedCanvas = document.createElement('canvas');
    sharedCanvas.width = ALPHA_MASK_SIZE;
    sharedCanvas.height = ALPHA_MASK_SIZE;
    sharedCtx = sharedCanvas.getContext('2d', { willReadFrequently: true });
  }
  return sharedCtx;
}

export function extractAlphaMaskFromImage(
  img: HTMLImageElement,
  cacheKey: string,
  cache: Map<string, Uint8Array>,
): Uint8Array | null {
  if (!img.complete || img.naturalWidth <= 0 || img.naturalHeight <= 0) return null;
  const existing = cache.get(cacheKey);
  if (existing) {
    // Refresh LRU order
    cache.delete(cacheKey);
    cache.set(cacheKey, existing);
    return existing;
  }

  const ctx = getMaskContext();
  if (!ctx) return null;
  try {
    ctx.clearRect(0, 0, ALPHA_MASK_SIZE, ALPHA_MASK_SIZE);
    ctx.drawImage(img, 0, 0, ALPHA_MASK_SIZE, ALPHA_MASK_SIZE);
    const { data } = ctx.getImageData(0, 0, ALPHA_MASK_SIZE, ALPHA_MASK_SIZE);
    const mask = new Uint8Array(ALPHA_MASK_SIZE * ALPHA_MASK_SIZE);
    for (let i = 0; i < mask.length; i++) {
      mask[i] = data[i * 4 + 3];
    }
    cache.set(cacheKey, mask);
    while (cache.size > MAX_CACHE_ENTRIES) {
      const oldest = cache.keys().next().value;
      if (oldest !== undefined) cache.delete(oldest);
      else break;
    }
    return mask;
  } catch {
    // Cross-origin tainted canvas fallback: caller treats bounding box as opaque
    return null;
  }
}
