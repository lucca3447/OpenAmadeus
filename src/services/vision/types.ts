export type VisionSourceKind = 'screen' | 'camera' | 'file' | 'clipboard';
export type VisionEngineMode = 'auto' | 'local' | 'dedicated_cloud';
export type VisionCaptureMode = 'live' | 'on_demand';
export type VisionQualityPreset = 'eco' | 'balanced' | 'hd';
export type VisionProactiveMode = 'off' | 'silent' | 'voice';
export type VisionProactiveStyle = 'companion' | 'focus';
export type VisionCloudProvider = 'gemini' | 'groq' | 'openrouter';

export interface VisionSettings {
  engineMode: VisionEngineMode;
  localBaseUrl: string;
  localModel: string;
  dedicatedCloudKey: string;
  captureMode: VisionCaptureMode;
  qualityPreset: VisionQualityPreset;
  confirmSnapshotPreview: boolean;
  redactSecrets: boolean;
  activeWindowContextEnabled: boolean;
  proactiveMode: VisionProactiveMode;
  proactiveStyle: VisionProactiveStyle;
  proactiveIntervalSec: number;
  proactiveCooldownSec: number;
  proactiveMaxPerHour: number;
  proactiveIncludeCamera: boolean;
  cloudConsentProviders: Partial<Record<VisionCloudProvider, boolean>>;
}

export const VISION_PROACTIVE_STYLE_PRESETS: Record<
  VisionProactiveStyle,
  { proactiveIntervalSec: number; proactiveCooldownSec: number; proactiveMaxPerHour: number }
> = {
  companion: {
    proactiveIntervalSec: 4,
    proactiveCooldownSec: 15,
    proactiveMaxPerHour: 80,
  },
  focus: {
    proactiveIntervalSec: 30,
    proactiveCooldownSec: 90,
    proactiveMaxPerHour: 20,
  },
};

export const DEFAULT_VISION_SETTINGS: VisionSettings = {
  engineMode: 'auto',
  localBaseUrl: 'http://127.0.0.1:11434/v1',
  localModel: '',
  dedicatedCloudKey: '',
  captureMode: 'live',
  qualityPreset: 'balanced',
  confirmSnapshotPreview: true,
  redactSecrets: true,
  activeWindowContextEnabled: false,
  proactiveMode: 'off',
  proactiveStyle: 'companion',
  ...VISION_PROACTIVE_STYLE_PRESETS.companion,
  proactiveIncludeCamera: false,
  cloudConsentProviders: {},
};

export interface QualitySpec {
  maxWidth: number;
  quality: number;
}

export const VISION_QUALITY_PRESETS: Record<
  VisionQualityPreset,
  { screen: QualitySpec; camera: QualitySpec; file: QualitySpec }
> = {
  eco: {
    screen: { maxWidth: 768, quality: 0.72 },
    camera: { maxWidth: 384, quality: 0.68 },
    file: { maxWidth: 960, quality: 0.75 },
  },
  balanced: {
    screen: { maxWidth: 1024, quality: 0.78 },
    camera: { maxWidth: 480, quality: 0.70 },
    file: { maxWidth: 1280, quality: 0.80 },
  },
  hd: {
    screen: { maxWidth: 1280, quality: 0.82 },
    camera: { maxWidth: 512, quality: 0.74 },
    file: { maxWidth: 1440, quality: 0.84 },
  },
};

/** Rough Gemini/VLM token estimate for UI transparency badges (258 tok per 768x768 tile). */
export function estimateImageTokens(width: number, height: number): number {
  if (width <= 0 || height <= 0) return 258;
  const tilesX = Math.max(1, Math.ceil(width / 768));
  const tilesY = Math.max(1, Math.ceil(height / 768));
  return tilesX * tilesY * 258;
}

export interface CapturedFrame {
  id: string;
  dataUrl: string;
  mimeType: 'image/jpeg' | 'image/png' | 'image/webp';
  source: VisionSourceKind;
  width: number;
  height: number;
  byteEstimate: number;
  estimatedTokens: number;
  label?: string;
  capturedAt: number;
}

export interface TextAttachmentItem {
  id: string;
  name: string;
  content: string;
  kind: 'code' | 'text' | 'pdf';
  redactedCount: number;
  truncated: boolean;
  estimatedTokens: number;
}

export interface VisionImagePayload {
  data: string;
  mimeType: 'image/jpeg' | 'image/png' | 'image/webp';
  source: VisionSourceKind;
  label?: string;
}

export interface VisionTextAttachmentPayload {
  name: string;
  content: string;
  kind: 'code' | 'text' | 'pdf';
}

export interface VisionRequestConfigPayload {
  mode: VisionEngineMode;
  localBaseUrl?: string;
  localModel?: string;
  dedicatedApiKey?: string;
  redactSecrets: boolean;
  cloudConsentGranted?: boolean;
}

export interface FrameSourceCapabilities {
  screen: boolean;
  camera: boolean;
  nativeDesktop: boolean;
}

/**
 * Portable capture interface: Web (getDisplayMedia/getUserMedia) in v0.5.0,
 * swappable with native Rust/Tauri screen capture in v0.6.0 without rewriting callers.
 */
export interface FrameSource {
  getCapabilities(): FrameSourceCapabilities;
  startScreenStream(onEnded?: () => void): Promise<MediaStream>;
  stopScreenStream(): void;
  startCameraStream(deviceId?: string, onEnded?: () => void): Promise<MediaStream>;
  stopCameraStream(): void;
  getStream(kind: 'screen' | 'camera'): MediaStream | null;
  captureFrame(
    kind: 'screen' | 'camera',
    preset: VisionQualityPreset,
    overrideMaxWidth?: number
  ): Promise<CapturedFrame | null>;
  captureLumaGrid(kind: 'screen' | 'camera'): Float32Array | null;
  stopAll(): void;
}
