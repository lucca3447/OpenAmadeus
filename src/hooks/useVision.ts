import { useCallback, useEffect, useRef, useState, type ClipboardEvent as ReactClipboardEvent } from 'react';
import { AIProvider, suggestPresetFromKeyPrefix } from '../services/llmCatalog';
import {
  BackendService,
  type VisionChatOptions,
  type VisionStatusSnapshot,
  type VisionTelemetrySnapshot,
} from '../services/backendService';
import type { ExternalGazeTarget } from '../services/avatar/types';
import {
  isWindowsElectronRuntime,
  resolveCaptureOwnership,
  type CameraCaptureOwner,
  type ScreenCaptureOwner,
} from '../services/vision/captureOwnership';
import { compressImageFile, intakeAttachmentFile } from '../services/vision/fileIntake';
import {
  CapturedFrame,
  DEFAULT_VISION_SETTINGS,
  FrameSource,
  TextAttachmentItem,
  VisionCloudProvider,
  VisionImagePayload,
  VisionRequestConfigPayload,
  VisionSettings,
} from '../services/vision/types';
import { detectVisualVoiceTrigger } from '../services/vision/voiceTrigger';
import { webFrameSource } from '../services/vision/webFrameSource';
import type { ChatAttachmentMeta } from '../types/amadeus';

const STORAGE_VISION_SETTINGS = 'amadeus_vision_settings';
const MAX_PENDING_IMAGES = 4;
const MAX_PENDING_TEXT_FILES = 4;

function loadVisionSettings(): VisionSettings {
  try {
    const raw = localStorage.getItem(STORAGE_VISION_SETTINGS);
    if (!raw) return DEFAULT_VISION_SETTINGS;
    const parsed = JSON.parse(raw);
    return {
      ...DEFAULT_VISION_SETTINGS,
      ...parsed,
      cloudConsentProviders:
        parsed?.cloudConsentProviders && typeof parsed.cloudConsentProviders === 'object'
          ? parsed.cloudConsentProviders
          : {},
    };
  } catch {
    return DEFAULT_VISION_SETTINGS;
  }
}

function saveVisionSettings(next: VisionSettings): void {
  try {
    localStorage.setItem(STORAGE_VISION_SETTINGS, JSON.stringify(next));
  } catch {
    // ignore storage quota errors
  }
}

export interface PendingCloudConsent {
  provider: VisionCloudProvider;
  actionLabel: string;
}

export interface PreparedTurnVision {
  visionOpts?: VisionChatOptions;
  uiAttachments: ChatAttachmentMeta[];
  blockedByConsent?: boolean;
}

interface UseVisionParams {
  callState: 'incoming' | 'connected' | 'disconnected';
  apiKey: string;
  serverLlmProvider: AIProvider;
  anyModalOpen: boolean;
  frameSource?: FrameSource;
  onQuickSendSnapshot?: () => void;
  onDocumentExtractStart?: () => () => void;
}

export function resolveEffectiveVisionCloudProvider(
  settings: VisionSettings,
  apiKey: string,
  serverLlmProvider: AIProvider
): VisionCloudProvider | null {
  if (settings.engineMode === 'local') return null;
  if (settings.engineMode === 'dedicated_cloud' && settings.dedicatedCloudKey.trim()) {
    const p = suggestPresetFromKeyPrefix(settings.dedicatedCloudKey) || 'gemini';
    return p === 'groq' || p === 'openrouter' || p === 'gemini' ? p : null;
  }
  const active = apiKey.trim()
    ? suggestPresetFromKeyPrefix(apiKey) || 'gemini'
    : serverLlmProvider;
  return active === 'groq' || active === 'openrouter' || active === 'gemini' ? active : null;
}

export function useVision({
  callState,
  apiKey,
  serverLlmProvider,
  anyModalOpen,
  frameSource = webFrameSource,
  onQuickSendSnapshot,
  onDocumentExtractStart,
}: UseVisionParams) {
  const [visionSettings, setVisionSettings] = useState<VisionSettings>(() => loadVisionSettings());
  const [screenActive, setScreenActive] = useState(false);
  const [cameraActive, setCameraActive] = useState(false);
  const [lookNowArmed, setLookNowArmed] = useState(false);
  const lookNowArmedRef = useRef(false);

  const armLookNow = useCallback(() => {
    const next = !lookNowArmedRef.current;
    lookNowArmedRef.current = next;
    setLookNowArmed(next);
  }, []);
  const [screenStream, setScreenStream] = useState<MediaStream | null>(null);
  const [cameraStream, setCameraStream] = useState<MediaStream | null>(null);
  const [isPaused, setIsPaused] = useState(false);
  const [pendingImages, setPendingImages] = useState<CapturedFrame[]>([]);
  const [pendingTextFiles, setPendingTextFiles] = useState<TextAttachmentItem[]>([]);
  const [lastFrameSentAt, setLastFrameSentAt] = useState<number | null>(null);
  const [visionError, setVisionError] = useState<string | null>(null);
  const [isExtractingFile, setIsExtractingFile] = useState(false);
  const [pendingConsent, setPendingConsent] = useState<PendingCloudConsent | null>(null);
  const [nativeCapture, setNativeCapture] = useState<VisionStatusSnapshot['nativeCapture'] | null>(null);
  const [cameraPreviewEnabled, setCameraPreviewEnabledState] = useState(false);
  const [symbolicStatus, setSymbolicStatus] = useState<{
    activeWindow: string;
    screenSource: string;
    presence: boolean;
    posture: string;
    affectHint: string;
  }>({ activeWindow: '', screenSource: 'off', presence: false, posture: 'unknown', affectHint: 'neutral' });
  // Mutable ref read imperatively inside AvatarBehaviorEngine 60 FPS rAF (ZERO React re-renders on 2 Hz gaze ticks)
  const cameraGazeRef = useRef<ExternalGazeTarget | null>(null);

  const ownership = resolveCaptureOwnership({
    isWindowsElectron: isWindowsElectronRuntime(),
    nativeCapture,
    preferLocalCameraTelemetry: true,
  });
  const screenOwner: ScreenCaptureOwner = ownership.screenOwner;
  const cameraOwner: CameraCaptureOwner = ownership.cameraOwner;

  // Probe native sidecar capabilities on connect so Windows desktop enforces single-owner capture
  const applyVisionStatus = useCallback((st: VisionStatusSnapshot | null) => {
    if (st?.nativeCapture) {
      setNativeCapture(st.nativeCapture);
    }
  }, []);

  useEffect(() => {
    if (callState !== 'connected') return;
    let alive = true;
    void BackendService.getVisionStatus().then((st) => {
      if (alive) applyVisionStatus(st);
    });
    return () => {
      alive = false;
    };
  }, [applyVisionStatus, callState]);

  // Subscribe to <= 2 Hz symbolic telemetry SSE when any sidecar-owned channel is active
  useEffect(() => {
    const anySidecarChannel =
      (screenActive && screenOwner === 'sidecar_native') ||
      (cameraActive && cameraOwner === 'sidecar_local');
    if (callState !== 'connected' || !anySidecarChannel) {
      cameraGazeRef.current = null;
      return;
    }
    const unsub = BackendService.subscribeVisionTelemetry('_default', (snap: VisionTelemetrySnapshot) => {
      // Update 60 FPS gaze ref without touching React state
      if (snap.camera?.active && snap.camera.presence && snap.camera.gaze_confidence > 0.05) {
        cameraGazeRef.current = {
          x: snap.camera.gaze_x,
          y: snap.camera.gaze_y,
          confidence: snap.camera.gaze_confidence,
        };
      } else {
        cameraGazeRef.current = null;
      }
      // Only update React badge state when coarse symbolic fields actually change
      setSymbolicStatus((prev) => {
        const nextWin = snap.activeWindow || '';
        const nextSrc = snap.screenSource || 'off';
        const nextPres = Boolean(snap.camera?.presence);
        const nextPost = snap.camera?.posture || 'unknown';
        const nextAff = snap.camera?.affect_hint || 'neutral';
        if (
          prev.activeWindow === nextWin &&
          prev.screenSource === nextSrc &&
          prev.presence === nextPres &&
          prev.posture === nextPost &&
          prev.affectHint === nextAff
        ) {
          return prev;
        }
        return {
          activeWindow: nextWin,
          screenSource: nextSrc,
          presence: nextPres,
          posture: nextPost,
          affectHint: nextAff,
        };
      });
    });
    return () => {
      unsub();
      cameraGazeRef.current = null;
    };
  }, [callState, screenActive, screenOwner, cameraActive, cameraOwner]);

  const toggleCameraPreview = useCallback(() => {
    setCameraPreviewEnabledState((prev) => {
      const next = !prev;
      void BackendService.updatePerceptionConfig({ cameraPreviewEnabled: next });
      return next;
    });
  }, []);

  const settingsRef = useRef(visionSettings);
  settingsRef.current = visionSettings;
  const consentCallbackRef = useRef<(() => void) | null>(null);

  const effectiveCloudProvider = resolveEffectiveVisionCloudProvider(
    visionSettings,
    apiKey,
    serverLlmProvider
  );

  const updateVisionSettings = useCallback((patch: Partial<VisionSettings> | VisionSettings) => {
    setVisionSettings((prev) => {
      const next = { ...prev, ...patch };
      saveVisionSettings(next);
      return next;
    });
  }, []);

  const needsCloudConsent = useCallback(
    (settingsSnap: VisionSettings = settingsRef.current): VisionCloudProvider | null => {
      const prov = resolveEffectiveVisionCloudProvider(settingsSnap, apiKey, serverLlmProvider);
      if (!prov) return null;
      return settingsSnap.cloudConsentProviders?.[prov] ? null : prov;
    },
    [apiKey, serverLlmProvider]
  );

  const requestConsentIfNeeded = useCallback(
    (actionLabel: string, onAllowed: () => void): boolean => {
      const needed = needsCloudConsent();
      if (!needed) {
        onAllowed();
        return true;
      }
      consentCallbackRef.current = onAllowed;
      setPendingConsent({ provider: needed, actionLabel });
      return false;
    },
    [needsCloudConsent]
  );

  const approveCloudConsent = useCallback(() => {
    if (!pendingConsent) return;
    const prov = pendingConsent.provider;
    setVisionSettings((prev) => {
      const next: VisionSettings = {
        ...prev,
        cloudConsentProviders: { ...prev.cloudConsentProviders, [prov]: true },
      };
      saveVisionSettings(next);
      settingsRef.current = next;
      return next;
    });
    const cb = consentCallbackRef.current;
    consentCallbackRef.current = null;
    setPendingConsent(null);
    cb?.();
  }, [pendingConsent]);

  const dismissCloudConsent = useCallback(() => {
    consentCallbackRef.current = null;
    setPendingConsent(null);
  }, []);

  const revokeAllCloudConsents = useCallback(() => {
    updateVisionSettings({ cloudConsentProviders: {} });
  }, [updateVisionSettings]);

  const stopScreen = useCallback(() => {
    frameSource.stopScreenStream();
    if (screenOwner === 'sidecar_native') {
      void BackendService.updatePerceptionConfig({ screenEnabled: false });
    }
    setScreenActive(false);
    setScreenStream(null);
  }, [frameSource, screenOwner]);

  const stopCamera = useCallback(() => {
    frameSource.stopCameraStream();
    if (cameraOwner === 'sidecar_local') {
      void BackendService.updatePerceptionConfig({ cameraEnabled: false, cameraPreviewEnabled: false });
      setCameraPreviewEnabledState(false);
      cameraGazeRef.current = null;
    }
    setCameraActive(false);
    setCameraStream(null);
  }, [cameraOwner, frameSource]);

  const stopAllStreams = useCallback(() => {
    frameSource.stopAll();
    void BackendService.updatePerceptionConfig({
      screenEnabled: false,
      cameraEnabled: false,
      cameraPreviewEnabled: false,
      paused: false,
    });
    cameraGazeRef.current = null;
    setCameraPreviewEnabledState(false);
    setScreenActive(false);
    setCameraActive(false);
    setScreenStream(null);
    setCameraStream(null);
    setIsPaused(false);
  }, [frameSource]);

  // Always stop hardware camera/screen tracks when disconnecting or unmounting (LED turns off immediately).
  useEffect(() => {
    if (callState !== 'connected') {
      stopAllStreams();
    }
  }, [callState, stopAllStreams]);

  useEffect(() => {
    return () => {
      frameSource.stopAll();
    };
  }, [frameSource]);

  const toggleScreen = useCallback(async () => {
    setVisionError(null);
    if (screenActive) {
      stopScreen();
      return;
    }
    const startNow = async () => {
      try {
        if (screenOwner === 'sidecar_native') {
          // Single-owner invariant: ensure browser getDisplayMedia is stopped before activating native Canal A
          frameSource.stopScreenStream();
          setScreenStream(null);
          const ok = await BackendService.updatePerceptionConfig({ screenEnabled: true, paused: false });
          if (!ok) throw new Error('Failed to start native Windows screen perception.');
          setScreenActive(true);
          setIsPaused(false);
          return;
        }
        const stream = await frameSource.startScreenStream(() => {
          setScreenActive(false);
          setScreenStream(null);
        });
        setScreenStream(stream);
        setScreenActive(true);
        setIsPaused(false);
      } catch (err: any) {
        if (err?.name !== 'AbortError' && err?.name !== 'NotAllowedError') {
          setVisionError(err?.message || 'Failed to start screen sharing.');
        }
      }
    };
    if (screenOwner === 'sidecar_native') {
      // Zero-token CPU UIA/OCR runs 100% locally without cloud pixels by default
      void startNow();
      return;
    }
    requestConsentIfNeeded('screen', () => {
      void startNow();
    });
  }, [frameSource, requestConsentIfNeeded, screenActive, screenOwner, stopScreen]);

  const toggleCamera = useCallback(async () => {
    setVisionError(null);
    if (cameraActive) {
      stopCamera();
      return;
    }
    const startNow = async () => {
      try {
        if (cameraOwner === 'sidecar_local') {
          // Single-owner webcam handoff: stop browser stream before opening Python Canal B worker
          frameSource.stopCameraStream();
          setCameraStream(null);
          const ok = await BackendService.updatePerceptionConfig({ cameraEnabled: true, paused: false });
          if (!ok) throw new Error('Failed to start local CPU camera telemetry worker.');
          setCameraActive(true);
          setIsPaused(false);
          return;
        }
        // Ensure Python worker released hardware handle before browser getUserMedia
        await BackendService.updatePerceptionConfig({ cameraEnabled: false });
        const stream = await frameSource.startCameraStream(undefined, () => {
          setCameraActive(false);
          setCameraStream(null);
        });
        setCameraStream(stream);
        setCameraActive(true);
        setIsPaused(false);
      } catch (err: any) {
        if (err?.name !== 'AbortError') {
          setVisionError(err?.message || 'Failed to start camera.');
        }
      }
    };
    if (cameraOwner === 'sidecar_local') {
      // Local symbolic telemetry never sends pixels to cloud by default
      void startNow();
      return;
    }
    requestConsentIfNeeded('camera', () => {
      void startNow();
    });
  }, [cameraActive, cameraOwner, frameSource, requestConsentIfNeeded, stopCamera]);

  const captureManualSnapshot = useCallback(
    async (kind?: 'screen' | 'camera') => {
      setVisionError(null);
      const target: 'screen' | 'camera' = kind || (screenActive ? 'screen' : cameraActive ? 'camera' : 'screen');
      if (target === 'screen' && !screenActive) {
        await toggleScreen();
        return;
      }
      if (target === 'camera' && !cameraActive) {
        await toggleCamera();
        return;
      }
      const frame = await frameSource.captureFrame(target, settingsRef.current.qualityPreset);
      if (!frame) return;
      setPendingImages((prev) => [...prev.slice(-(MAX_PENDING_IMAGES - 1)), frame]);
      if (!settingsRef.current.confirmSnapshotPreview && onQuickSendSnapshot) {
        onQuickSendSnapshot();
      }
    },
    [cameraActive, frameSource, onQuickSendSnapshot, screenActive, toggleCamera, toggleScreen]
  );

  // In-app Alt+S (quick snapshot) and Alt+L (Look Now — bypass dHash on next turn)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (callState !== 'connected' || anyModalOpen) return;
      if (e.altKey && !e.ctrlKey && !e.metaKey && e.key.toLowerCase() === 's') {
        e.preventDefault();
        void captureManualSnapshot();
      } else if (e.altKey && !e.ctrlKey && !e.metaKey && e.key.toLowerCase() === 'l') {
        e.preventDefault();
        if (screenActive || cameraActive) armLookNow();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [anyModalOpen, armLookNow, callState, cameraActive, captureManualSnapshot, screenActive]);

  const addFiles = useCallback(
    async (files: FileList | File[]) => {
      const list = Array.from(files);
      if (list.length === 0) return;
      setVisionError(null);

      const processAll = async () => {
        setIsExtractingFile(true);
        try {
          const snap = settingsRef.current;
          const isLocal = snap.engineMode === 'local';
          for (const file of list) {
            const { image, textFile } = await intakeAttachmentFile(file, {
              preset: snap.qualityPreset,
              redactSecrets: snap.redactSecrets && !isLocal,
              source: 'file',
              extractDocument: async (docFile, redact) => {
                const cancelFiller = onDocumentExtractStart?.();
                try {
                  return await BackendService.extractDocument(docFile, redact);
                } finally {
                  cancelFiller?.();
                }
              },
            });
            if (image) {
              setPendingImages((prev) => [...prev.slice(-(MAX_PENDING_IMAGES - 1)), image]);
            }
            if (textFile) {
              setPendingTextFiles((prev) => [...prev.slice(-(MAX_PENDING_TEXT_FILES - 1)), textFile]);
            }
          }
        } catch (err: any) {
          setVisionError(err?.message || 'Failed to attach file.');
        } finally {
          setIsExtractingFile(false);
        }
      };

      requestConsentIfNeeded('file', () => {
        void processAll();
      });
    },
    [requestConsentIfNeeded]
  );

  const handlePasteEvent = useCallback(
    async (e: ClipboardEvent | ReactClipboardEvent) => {
      const items = e.clipboardData?.items;
      if (!items) return;
      const imageBlobs: Blob[] = [];
      for (let i = 0; i < items.length; i++) {
        const item = items[i];
        if (item.type.startsWith('image/')) {
          const blob = item.getAsFile();
          if (blob) imageBlobs.push(blob);
        }
      }
      if (imageBlobs.length === 0) return;
      e.preventDefault();
      setVisionError(null);

      const processBlobs = async () => {
        try {
          const preset = settingsRef.current.qualityPreset;
          for (const blob of imageBlobs) {
            const frame = await compressImageFile(blob, preset, 'clipboard', 'clipboard.jpg');
            setPendingImages((prev) => [...prev.slice(-(MAX_PENDING_IMAGES - 1)), frame]);
          }
        } catch (err: any) {
          setVisionError(err?.message || 'Failed to paste image.');
        }
      };

      requestConsentIfNeeded('clipboard', () => {
        void processBlobs();
      });
    },
    [requestConsentIfNeeded]
  );

  const removePendingImage = useCallback((id: string) => {
    setPendingImages((prev) => prev.filter((img) => img.id !== id));
  }, []);

  const removePendingTextFile = useCallback((id: string) => {
    setPendingTextFiles((prev) => prev.filter((f) => f.id !== id));
  }, []);

  const clearPendingAttachments = useCallback(() => {
    setPendingImages([]);
    setPendingTextFiles([]);
  }, []);

  const markFrameSent = useCallback(() => {
    setLastFrameSentAt(Date.now());
  }, []);

  const buildVisionRequestConfig = useCallback((): VisionRequestConfigPayload => {
    const s = settingsRef.current;
    return {
      mode: s.engineMode,
      localBaseUrl: s.engineMode === 'local' ? s.localBaseUrl : undefined,
      localModel: s.engineMode === 'local' ? s.localModel : undefined,
      dedicatedApiKey: s.engineMode === 'dedicated_cloud' ? s.dedicatedCloudKey.trim() || undefined : undefined,
      redactSecrets: s.redactSecrets,
      cloudConsentGranted: needsCloudConsent(s) === null,
    };
  }, [needsCloudConsent]);

  /**
   * Captures live frames (when active & unpaused) + queued attachments for the outgoing turn.
   * Clears manual attachments after bundling.
   */
  const prepareTurnVisionPayload = useCallback(
    async (userText: string): Promise<PreparedTurnVision> => {
      const snap = settingsRef.current;
      const queuedImages = [...pendingImages];
      const queuedText = [...pendingTextFiles];
      const liveFrames: CapturedFrame[] = [];

      const voiceTrigger = detectVisualVoiceTrigger(userText);
      const wasArmed = lookNowArmedRef.current;
      if (wasArmed) {
        lookNowArmedRef.current = false;
        setLookNowArmed(false);
      }
      const forceVisualRefresh = wasArmed || voiceTrigger.wantScreen || voiceTrigger.wantCamera;

      if (!isPaused && (screenActive || cameraActive)) {
        // Single-owner invariant: never capture browser frames in parallel when sidecar owns the channel
        const shouldCaptureScreen =
          screenActive &&
          screenOwner === 'browser_fallback' &&
          (snap.captureMode === 'live' || voiceTrigger.wantScreen || wasArmed);
        const shouldCaptureCamera =
          cameraActive &&
          cameraOwner === 'browser_fallback' &&
          (snap.captureMode === 'live' || voiceTrigger.wantCamera || wasArmed);

        if (shouldCaptureScreen && !queuedImages.some((i) => i.source === 'screen')) {
          const frame = await frameSource.captureFrame('screen', snap.qualityPreset);
          if (frame) liveFrames.push(frame);
        }
        if (shouldCaptureCamera && !queuedImages.some((i) => i.source === 'camera')) {
          const frame = await frameSource.captureFrame('camera', snap.qualityPreset);
          if (frame) liveFrames.push(frame);
        }
      }

      const allImages = [...queuedImages, ...liveFrames].slice(0, MAX_PENDING_IMAGES);
      const hasAnyVisual = allImages.length > 0 || queuedText.length > 0;
      const sidecarScreenActive = !isPaused && screenActive && screenOwner === 'sidecar_native';
      const sidecarCameraActive = !isPaused && cameraActive && cameraOwner === 'sidecar_local';
      const anySidecarActive = sidecarScreenActive || sidecarCameraActive;
      const explicitSidecarCamera =
        sidecarCameraActive &&
        (voiceTrigger.wantCamera || (wasArmed && !sidecarScreenActive && !voiceTrigger.wantScreen));

      if (!hasAnyVisual && !snap.activeWindowContextEnabled && !anySidecarActive) {
        return { uiAttachments: [] };
      }

      if ((hasAnyVisual || explicitSidecarCamera) && needsCloudConsent(snap)) {
        setPendingConsent({
          provider: needsCloudConsent(snap)!,
          actionLabel: explicitSidecarCamera ? 'camera' : (allImages[0]?.source || 'file'),
        });
        return { uiAttachments: [], blockedByConsent: true };
      }

      let activeWindowTitle: string | undefined;
      if (snap.activeWindowContextEnabled) {
        const win = await BackendService.getActiveWindow();
        if (win?.title && !win.isSensitive) {
          activeWindowTitle = win.title;
        }
      }

      if (queuedImages.length > 0 || queuedText.length > 0) {
        clearPendingAttachments();
      }
      if (allImages.length > 0) {
        setLastFrameSentAt(Date.now());
      }

      const imagesPayload: VisionImagePayload[] = allImages.map((img) => ({
        data: img.dataUrl,
        mimeType: img.mimeType,
        source: img.source,
        label: img.label,
      }));

      const textPayload = queuedText.map((f) => ({
        name: f.name,
        content: f.content,
        kind: f.kind,
      }));

      const uiAttachments: ChatAttachmentMeta[] = [
        ...allImages.map((img) => ({
          id: img.id,
          kind: img.source,
          label: img.label || (img.source === 'screen' ? 'Screen' : img.source === 'camera' ? 'Camera' : 'Image'),
          estimatedTokens: img.estimatedTokens,
          previewDataUrl: img.dataUrl,
        })),
        ...queuedText.map((f) => ({
          id: f.id,
          kind: f.kind,
          label: f.name,
          redactedCount: f.redactedCount,
          estimatedTokens: f.estimatedTokens,
        })),
      ];

      return {
        visionOpts:
          imagesPayload.length > 0 || textPayload.length > 0 || activeWindowTitle || anySidecarActive
            ? {
                images: imagesPayload,
                textAttachments: textPayload,
                visionConfig: buildVisionRequestConfig(),
                ...(forceVisualRefresh ? { forceVisualRefresh: true } : {}),
                activeWindowTitle,
              }
            : undefined,
        uiAttachments,
      };
    },
    [
      buildVisionRequestConfig,
      cameraActive,
      cameraOwner,
      clearPendingAttachments,
      frameSource,
      isPaused,
      needsCloudConsent,
      pendingImages,
      pendingTextFiles,
      screenActive,
      screenOwner,
    ]
  );

  const hasPendingAttachments = pendingImages.length > 0 || pendingTextFiles.length > 0;

  return {
    visionSettings,
    updateVisionSettings,
    effectiveCloudProvider,
    screenActive,
    cameraActive,
    screenStream,
    cameraStream,
    isPaused,
    setIsPaused,
    pendingImages,
    pendingTextFiles,
    hasPendingAttachments,
    lastFrameSentAt,
    markFrameSent,
    visionError,
    setVisionError,
    isExtractingFile,
    pendingConsent,
    approveCloudConsent,
    dismissCloudConsent,
    revokeAllCloudConsents,
    toggleScreen,
    toggleCamera,
    stopScreen,
    stopCamera,
    stopAllStreams,
    captureManualSnapshot,
    addFiles,
    handlePasteEvent,
    removePendingImage,
    removePendingTextFile,
    clearPendingAttachments,
    buildVisionRequestConfig,
    prepareTurnVisionPayload,
    frameSource,
    lookNowArmed,
    armLookNow,
    screenOwner,
    cameraOwner,
    nativeCapture,
    applyVisionStatus,
    symbolicStatus,
    cameraPreviewEnabled,
    toggleCameraPreview,
    cameraGazeRef,
  };
}
