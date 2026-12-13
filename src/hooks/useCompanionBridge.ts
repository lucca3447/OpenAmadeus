import { useEffect, useRef, useState } from 'react';
import {
  AppLanguage,
  ApprovalDecisionResponse,
  CameraFraming,
  CameraMode,
  CharacterPose,
  Emotion,
  PendingToolApproval,
} from '../types/amadeus';
import { VisionCloudProvider } from '../services/vision/types';
import {
  DesktopDisplaySource,
  getCompanionMode,
  isDesktopApp,
  onDesktopEvent,
  publishCompanionState,
  replyCompanionCommand,
} from '../services/desktopBridge';

export interface CompanionSnapshot {
  lang: AppLanguage;
  personaName: string;
  emotion: Emotion;
  pose: CharacterPose;
  camera?: CameraFraming;
  cameraMode: CameraMode;
  spriteRevision: number;
  isSpeaking: boolean;
  isListening: boolean;
  isProcessing: boolean;
  memoryPulse: number;
  subtitle: string;
  interimTranscript: string;
  screenActive: boolean;
  backendOnline: boolean;
  errorNotice: string | null;
  pendingApprovals: PendingToolApproval[];
  visionError: string | null;
  pendingConsent: { provider: VisionCloudProvider } | null;
  desktopSources: DesktopDisplaySource[] | null;
  isLoadingDesktopSources: boolean;
}

export interface CompanionCommandHandlers {
  onToggleMic: () => void;
  onStopSpeaking: () => void;
  onSendMessage: (text: string) => void;
  onToggleScreen: () => void;
  onApproveTool: (approvalId: string) => Promise<ApprovalDecisionResponse>;
  onRejectTool: (approvalId: string) => Promise<ApprovalDecisionResponse>;
  onDismissApproval: (approvalId: string) => void;
  onVisionConsent: (action: 'approve' | 'local' | 'cancel') => void;
  onPickDesktopSource: (id: string | null) => void;
  onRefreshDesktopSources: () => void;
  onDismissVisionError: () => void;
}

export function useCompanionBridge(
  snapshot: CompanionSnapshot,
  handlers: CompanionCommandHandlers
): void {
  const [active, setActive] = useState(false);
  const handlersRef = useRef(handlers);
  handlersRef.current = handlers;

  useEffect(() => {
    if (!isDesktopApp()) return;
    let mounted = true;
    void getCompanionMode().then((on) => {
      if (mounted) setActive(on);
    });
    const unsubMode = onDesktopEvent<boolean>('amadeus://floating-mode', (enabled) => {
      if (mounted) setActive(Boolean(enabled));
    });
    const unsubCmd = onDesktopEvent<{ id: string; type: string; args?: Record<string, unknown> }>(
      'amadeus://companion-command',
      async (msg) => {
        if (!msg?.id || !msg?.type) return;
        const h = handlersRef.current;
        const args = msg.args ?? {};
        let result: unknown = true;
        try {
          switch (msg.type) {
            case 'toggleMic':
              h.onToggleMic();
              break;
            case 'stopSpeaking':
              h.onStopSpeaking();
              break;
            case 'sendMessage':
              if (typeof args.text === 'string') h.onSendMessage(args.text);
              break;
            case 'toggleScreen':
              h.onToggleScreen();
              break;
            case 'approveTool':
              if (typeof args.id === 'string') result = await h.onApproveTool(args.id);
              break;
            case 'rejectTool':
              if (typeof args.id === 'string') result = await h.onRejectTool(args.id);
              break;
            case 'dismissApproval':
              if (typeof args.id === 'string') h.onDismissApproval(args.id);
              break;
            case 'visionConsent':
              if (args.action === 'approve' || args.action === 'local' || args.action === 'cancel') {
                h.onVisionConsent(args.action);
              }
              break;
            case 'pickDesktopSource':
              h.onPickDesktopSource(typeof args.id === 'string' ? args.id : null);
              break;
            case 'refreshDesktopSources':
              h.onRefreshDesktopSources();
              break;
            case 'dismissVisionError':
              h.onDismissVisionError();
              break;
            default:
              result = null;
          }
        } catch {
          result = null;
        }
        await replyCompanionCommand(msg.id, result);
      }
    );
    return () => {
      mounted = false;
      unsubMode();
      unsubCmd();
    };
  }, []);

  useEffect(() => {
    if (!active || !isDesktopApp()) return;
    const raf = window.requestAnimationFrame(() => {
      void publishCompanionState(snapshot);
    });
    return () => window.cancelAnimationFrame(raf);
  }, [active, snapshot]);
}
