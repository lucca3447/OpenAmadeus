import type { SandboxToParentMessage } from './types.ts';

/**
 * Strict Content-Security-Policy for the isolated Live2D iframe:
 * - No network access (`connect-src 'none'`), blocking loopback backend & external requests.
 * - `wasm-unsafe-eval` enables Cubism Core WASM instantiation without enabling JS `eval()`.
 * - `blob:` allows loading the parent-transferred verified runtime JS via a revoked Blob URL
 *   and decoding textures via `createImageBitmap(Blob)`.
 */
export const LIVE2D_SANDBOX_CSP =
  "default-src 'none'; script-src 'unsafe-inline' 'wasm-unsafe-eval' blob:; img-src blob: data:; connect-src 'none'; style-src 'unsafe-inline'; worker-src 'none'; child-src 'none'; form-action 'none';";

/** Generates a 128-bit hex session token used to authenticate parent <-> sandbox postMessage envelopes. */
export function generateLive2DSessionToken(): string {
  const bytes = new Uint8Array(16);
  if (typeof globalThis.crypto?.getRandomValues === 'function') {
    globalThis.crypto.getRandomValues(bytes);
  } else {
    for (let i = 0; i < bytes.length; i++) {
      bytes[i] = Math.floor(Math.random() * 256);
    }
  }
  let hex = '';
  for (let i = 0; i < bytes.length; i++) {
    hex += bytes[i].toString(16).padStart(2, '0');
  }
  return hex;
}

/** Builds the self-contained `srcDoc` HTML for `<iframe sandbox="allow-scripts">` (no `allow-same-origin`). */
export function buildLive2DSandboxHtml(sandboxScriptCode: string, sessionToken: string): string {
  // Escape closing script tags defensively so injected JS can never break out of <script>
  const safeScript = sandboxScriptCode.replace(/<\/script/gi, '<\\/script');
  const safeToken = JSON.stringify(sessionToken);
  return `<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="color-scheme" content="dark" />
  <meta http-equiv="Content-Security-Policy" content="${LIVE2D_SANDBOX_CSP}" />
  <style>
    :root, html, body {
      color-scheme: dark;
      margin: 0;
      padding: 0;
      width: 100%;
      height: 100%;
      overflow: hidden;
      background: transparent !important;
      background-color: transparent !important;
      user-select: none;
    }
    canvas {
      display: block;
      width: 100%;
      height: 100%;
      background: transparent !important;
      background-color: transparent !important;
    }
  </style>
</head>
<body>
  <canvas id="l2d"></canvas>
  <script>window.__AMADEUS_L2D_TOKEN__ = ${safeToken};</script>
  <script>${safeScript}</script>
</body>
</html>`;
}

/** Validates an incoming MessageEvent from the sandboxed Live2D iframe. */
export function parseSandboxMessage(
  event: { source: unknown; origin: string; data: unknown },
  expectedWindow: unknown,
  expectedToken: string,
): SandboxToParentMessage | null {
  if (!expectedWindow || event.source !== expectedWindow) return null;
  // Sandboxed iframes without `allow-same-origin` always have opaque origin `"null"`
  if (event.origin !== 'null') return null;
  const data = event.data;
  if (!data || typeof data !== 'object') return null;
  const record = data as Record<string, unknown>;
  if (record.sessionToken !== expectedToken) return null;
  const type = record.type;
  if (type === 'sandboxBooted') {
    return { type: 'sandboxBooted', sessionToken: expectedToken };
  }
  if (type === 'ready' && record.meta && typeof record.meta === 'object' && Array.isArray(record.hitRegions)) {
    return data as SandboxToParentMessage;
  }
  if (type === 'hitRegions' && Array.isArray(record.hitRegions)) {
    return data as SandboxToParentMessage;
  }
  if (type === 'error' && typeof record.message === 'string') {
    const stack =
      typeof record.stack === 'string' && record.stack.length > 0
        ? record.stack.slice(0, 1500)
        : undefined;
    return stack
      ? { type: 'error', sessionToken: expectedToken, message: record.message, stack }
      : { type: 'error', sessionToken: expectedToken, message: record.message };
  }
  return null;
}

/** Computes lowercase SHA-256 hex digest of an ArrayBuffer using Web Crypto (client-side defense-in-depth). */
export async function computeSha256Hex(buffer: ArrayBuffer): Promise<string> {
  const digest = await globalThis.crypto.subtle.digest('SHA-256', buffer);
  const bytes = new Uint8Array(digest);
  let hex = '';
  for (let i = 0; i < bytes.length; i++) {
    hex += bytes[i].toString(16).padStart(2, '0');
  }
  return hex;
}

const VARIANT_SEP_RE = /[-_\s/]/;

/**
 * Formats a compact display label for a Live2D `.model3.json` variant by stripping any shared
 * word-bounded prefix across sibling entries (e.g. `Kurisu-08-Undertone-Open` -> `Open`),
 * falling back safely to the full entry name if stripping leaves an empty string.
 */
export function formatLive2DVariantLabel(
  entryName: string,
  allEntryNames: readonly string[],
): string {
  const trimmed = entryName.trim();
  if (!trimmed) return 'Default';
  const siblings = allEntryNames.map((n) => n.trim()).filter(Boolean);
  if (siblings.length < 2) return trimmed;

  let prefix = siblings[0];
  for (let i = 1; i < siblings.length && prefix.length > 0; i++) {
    const other = siblings[i];
    let j = 0;
    const limit = Math.min(prefix.length, other.length);
    while (j < limit && prefix[j] === other[j]) j++;
    prefix = prefix.slice(0, j);
  }

  if (prefix.length > 0) {
    const endsWithSep = VARIANT_SEP_RE.test(prefix[prefix.length - 1]);
    const cleanBoundary =
      endsWithSep ||
      siblings.every((n) => n.length === prefix.length || VARIANT_SEP_RE.test(n[prefix.length]));
    if (!cleanBoundary) {
      let cut = prefix.length - 1;
      while (cut >= 0 && !VARIANT_SEP_RE.test(prefix[cut])) cut--;
      prefix = cut >= 0 ? prefix.slice(0, cut + 1) : '';
    }
  }

  if (!prefix) return trimmed;
  const rest = trimmed.slice(prefix.length).replace(/^[-_\s/]+/, '').trim();
  return rest || trimmed;
}
