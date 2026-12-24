/**
 * Deterministic single-owner arbitration for screen and webcam capture (ADR-10, v0.8.5).
 *
 * Invariants:
 * - On Windows Electron desktop with healthy native sidecar capture, the Python sidecar is the
 *   SOLE owner of screen capture (`sidecar_native`). Browser `getDisplayMedia` is never used in parallel.
 * - When the opt-in Canal B local camera telemetry pack is installed and preferred, the Python
 *   sidecar is the SOLE owner of the webcam (`sidecar_local`). Browser `getUserMedia` is never opened
 *   simultaneously, avoiding Windows exclusive-access (`NotReadableError`) conflicts.
 * - Web Dev and non-Windows platforms cleanly fall back to `browser_fallback`.
 */

export type ScreenCaptureOwner = 'sidecar_native' | 'browser_fallback';
export type CameraCaptureOwner = 'sidecar_local' | 'browser_fallback';

export interface NativeCaptureCapabilities {
  supported: boolean;
  owner?: ScreenCaptureOwner;
  backend?: string;
  uiaAvailable?: boolean;
  winrtOcrAvailable?: boolean;
  rapidOcrAvailable?: boolean;
  cameraWorkerAvailable?: boolean;
}

export interface CaptureOwnershipResolution {
  screenOwner: ScreenCaptureOwner;
  cameraOwner: CameraCaptureOwner;
}

export function resolveCaptureOwnership(params: {
  isWindowsElectron: boolean;
  nativeCapture?: NativeCaptureCapabilities | null;
  preferLocalCameraTelemetry?: boolean;
}): CaptureOwnershipResolution {
  const { isWindowsElectron, nativeCapture, preferLocalCameraTelemetry = true } = params;

  const screenOwner: ScreenCaptureOwner =
    isWindowsElectron && Boolean(nativeCapture?.supported)
      ? 'sidecar_native'
      : 'browser_fallback';

  const cameraOwner: CameraCaptureOwner =
    isWindowsElectron && preferLocalCameraTelemetry && Boolean(nativeCapture?.cameraWorkerAvailable)
      ? 'sidecar_local'
      : 'browser_fallback';

  return { screenOwner, cameraOwner };
}

export function resolveCoPilotBrowserCapture(params: {
  screenActive: boolean;
  cameraActive: boolean;
  screenOwner: ScreenCaptureOwner;
  cameraOwner: CameraCaptureOwner;
  proactiveIncludeCamera: boolean;
}): {
  captureBrowserScreen: boolean;
  captureBrowserCamera: boolean;
  hasBrowserFeed: boolean;
} {
  const captureBrowserScreen = params.screenActive && params.screenOwner === 'browser_fallback';
  const captureBrowserCamera =
    params.proactiveIncludeCamera && params.cameraActive && params.cameraOwner === 'browser_fallback';
  return {
    captureBrowserScreen,
    captureBrowserCamera,
    hasBrowserFeed: captureBrowserScreen || captureBrowserCamera,
  };
}

export function isWindowsElectronRuntime(): boolean {
  if (typeof window === 'undefined') return false;
  const api = (window as unknown as { electronAPI?: { platform?: string } }).electronAPI;
  return api?.platform === 'win32';
}
