import { useCallback, useEffect, useRef, useState, type ClipboardEvent as ReactClipboardEvent } from 'react';
import { AIProvider, getProviderFromKey } from '../services/llmCatalog';
import { BackendService, type VisionChatOptions } from '../services/backendService';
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
import {
  getDesktopPlatform,
  isDesktopApp,
  listDesktopSources,
  selectDesktopSource,
  type DesktopDisplaySource,
} from '../services/desktopBridge';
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
}

export function resolveEffectiveVisionCloudProvider(
  settings: VisionSettings,
  apiKey: string,
  serverLlmProvider: AIProvider
): VisionCloudProvider | null {
  if (settings.engineMode === 'local') return null;
  if (settings.engineMode === 'dedicated_cloud' && settings.dedicatedCloudKey.trim()) {
    const p = getProviderFromKey(settings.dedicatedCloudKey);
    return p === 'offline' ? null : p;
  }
  const active = apiKey.trim() ? getProviderFromKey(apiKey) : serverLlmProvider;
  return active === 'offline' ? null : active;
}

export function useVision({
  callState,
  apiKey,
  serverLlmProvider,
  anyModalOpen,
  frameSource = webFrameSource,
  onQuickSendSnapshot,
}: UseVisionParams) {
  const [visionSettings, setVisionSettings] = useState<VisionSettings>(() => loadVisionSettings());
  const [screenActive, setScreenActive] = useState(false);
  const [cameraActive, setCameraActive] = useState(false);
  const [screenStream, setScreenStream] = useState<MediaStream | null>(null);
  const [cameraStream, setCameraStream] = useState<MediaStream | null>(null);
  const [isPaused, setIsPaused] = useState(false);
  const [pendingImages, setPendingImages] = useState<CapturedFrame[]>([]);
  const [pendingTextFiles, setPendingTextFiles] = useState<TextAttachmentItem[]>([]);
  const [lastFrameSentAt, setLastFrameSentAt] = useState<number | null>(null);
  const [visionError, setVisionError] = useState<string | null>(null);
  const [isExtractingFile, setIsExtractingFile] = useState(false);
  const [pendingConsent, setPendingConsent] = useState<PendingCloudConsent | null>(null);
  const [desktopSources, setDesktopSources] = useState<DesktopDisplaySource[] | null>(null);
  const [isLoadingDesktopSources, setIsLoadingDesktopSources] = useState(false);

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
    setScreenActive(false);
    setScreenStream(null);
  }, [frameSource]);

  const stopCamera = useCallback(() => {
    frameSource.stopCameraStream();
    setCameraActive(false);
    setCameraStream(null);
  }, [frameSource]);

  const stopAllStreams = useCallback(() => {
    frameSource.stopAll();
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

  const startScreenStreamNow = useCallback(
    async (surfaceNotAllowed: boolean) => {
      try {
        const stream = await frameSource.startScreenStream(() => {
          setScreenActive(false);
          setScreenStream(null);
        });
        setScreenStream(stream);
        setScreenActive(true);
        setIsPaused(false);
      } catch (err: any) {
        console.warn('[Vision] startScreenStream failed:', err);
        const isUserCancel = err?.name === 'AbortError' || (!surfaceNotAllowed && err?.name === 'NotAllowedError');
        if (!isUserCancel) {
          setVisionError(err?.message || 'Failed to start screen sharing.');
        }
      }
    },
    [frameSource]
  );

  const openDesktopSourcePicker = useCallback(async () => {
    setIsLoadingDesktopSources(true);
    try {
      const sources = await listDesktopSources();
      if (sources.length === 0) {
        setDesktopSources(null);
        setVisionError('No screen or window available for capture.');
        return;
      }
      setDesktopSources(sources);
    } finally {
      setIsLoadingDesktopSources(false);
    }
  }, []);

  const confirmDesktopSource = useCallback(
    async (sourceId: string) => {
      setVisionError(null);
      setDesktopSources(null);
      await selectDesktopSource(sourceId);
      await startScreenStreamNow(true);
    },
    [startScreenStreamNow]
  );

  const cancelDesktopSourcePicker = useCallback(() => {
    setDesktopSources(null);
    void selectDesktopSource(null);
  }, []);

  const toggleScreen = useCallback(async () => {
    setVisionError(null);
    if (screenActive) {
      stopScreen();
      return;
    }
    const useCustomDesktopPicker = isDesktopApp() && getDesktopPlatform() !== 'darwin';
    requestConsentIfNeeded('screen', () => {
      if (useCustomDesktopPicker) {
        void openDesktopSourcePicker();
      } else {
        void startScreenStreamNow(false);
      }
    });
  }, [openDesktopSourcePicker, requestConsentIfNeeded, screenActive, startScreenStreamNow, stopScreen]);

  const toggleCamera = useCallback(async () => {
    setVisionError(null);
    if (cameraActive) {
      stopCamera();
      return;
    }
    const startNow = async () => {
      try {
        const stream = await frameSource.startCameraStream(undefined, () => {
          setCameraActive(false);
          setCameraStream(null);
        });
        setCameraStream(stream);
        setCameraActive(true);
        setIsPaused(false);
      } catch (err: any) {
        if (err?.name !== 'AbortError' && err?.name !== 'NotAllowedError') {
          setVisionError(err?.message || 'Failed to start camera.');
        }
      }
    };
    requestConsentIfNeeded('camera', () => {
      void startNow();
    });
  }, [cameraActive, frameSource, requestConsentIfNeeded, stopCamera]);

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

  // In-app Alt+S shortcut for quick snapshot (OS-wide global hotkey lands in v0.6.0 Tauri)
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (callState !== 'connected' || anyModalOpen || desktopSources) return;
      if (e.altKey && !e.ctrlKey && !e.metaKey && e.key.toLowerCase() === 's') {
        e.preventDefault();
        void captureManualSnapshot();
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [anyModalOpen, callState, captureManualSnapshot, desktopSources]);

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
              extractPdf: (pdfFile, redact) => BackendService.extractPdf(pdfFile, redact),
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

  const buildVisionRequestConfig = useCallback((): VisionRequestConfigPayload => {
    const s = settingsRef.current;
    return {
      mode: s.engineMode,
      localBaseUrl: s.engineMode === 'local' ? s.localBaseUrl : undefined,
      localModel: s.engineMode === 'local' ? s.localModel : undefined,
      dedicatedApiKey: s.engineMode === 'dedicated_cloud' ? s.dedicatedCloudKey.trim() || undefined : undefined,
      redactSecrets: s.redactSecrets,
    };
  }, []);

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

      if (!isPaused && (screenActive || cameraActive)) {
        const trigger =
          snap.captureMode === 'on_demand' ? detectVisualVoiceTrigger(userText) : { wantScreen: true, wantCamera: true };
        const shouldCaptureScreen = screenActive && (snap.captureMode === 'live' || trigger.wantScreen);
        const shouldCaptureCamera = cameraActive && (snap.captureMode === 'live' || trigger.wantCamera);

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

      if (!hasAnyVisual && !snap.activeWindowContextEnabled) {
        return { uiAttachments: [] };
      }

      if (hasAnyVisual && needsCloudConsent(snap)) {
        setPendingConsent({
          provider: needsCloudConsent(snap)!,
          actionLabel: allImages[0]?.source || 'file',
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
          imagesPayload.length > 0 || textPayload.length > 0 || activeWindowTitle
            ? {
                images: imagesPayload,
                textAttachments: textPayload,
                visionConfig: buildVisionRequestConfig(),
                activeWindowTitle,
              }
            : undefined,
        uiAttachments,
      };
    },
    [
      buildVisionRequestConfig,
      cameraActive,
      clearPendingAttachments,
      frameSource,
      isPaused,
      needsCloudConsent,
      pendingImages,
      pendingTextFiles,
      screenActive,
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
    visionError,
    setVisionError,
    isExtractingFile,
    pendingConsent,
    approveCloudConsent,
    dismissCloudConsent,
    revokeAllCloudConsents,
    desktopSources,
    isLoadingDesktopSources,
    confirmDesktopSource,
    cancelDesktopSourcePicker,
    refreshDesktopSources: openDesktopSourcePicker,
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
  };
}
