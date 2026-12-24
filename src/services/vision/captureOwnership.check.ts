import assert from 'node:assert/strict';
import { resolveCaptureOwnership } from './captureOwnership.ts';

// 1. Windows Electron + nativeCapture.supported => sidecar_native sole screen owner
{
  const res = resolveCaptureOwnership({
    isWindowsElectron: true,
    nativeCapture: { supported: true, cameraWorkerAvailable: false },
  });
  assert.equal(res.screenOwner, 'sidecar_native');
  assert.equal(res.cameraOwner, 'browser_fallback');
}

// 2. Windows Electron + Canal B installed => sidecar_local sole webcam owner (no parallel getUserMedia)
{
  const res = resolveCaptureOwnership({
    isWindowsElectron: true,
    nativeCapture: { supported: true, cameraWorkerAvailable: true },
    preferLocalCameraTelemetry: true,
  });
  assert.equal(res.screenOwner, 'sidecar_native');
  assert.equal(res.cameraOwner, 'sidecar_local');
}

// 3. Web Dev (non-Electron) => browser_fallback for both channels
{
  const res = resolveCaptureOwnership({
    isWindowsElectron: false,
    nativeCapture: { supported: true, cameraWorkerAvailable: true },
  });
  assert.equal(res.screenOwner, 'browser_fallback');
  assert.equal(res.cameraOwner, 'browser_fallback');
}

// 4. User explicitly opts out of local camera telemetry => browser_fallback camera only
{
  const res = resolveCaptureOwnership({
    isWindowsElectron: true,
    nativeCapture: { supported: true, cameraWorkerAvailable: true },
    preferLocalCameraTelemetry: false,
  });
  assert.equal(res.screenOwner, 'sidecar_native');
  assert.equal(res.cameraOwner, 'browser_fallback');
}

console.log('captureOwnership.check.ts: ALL PASSED');
