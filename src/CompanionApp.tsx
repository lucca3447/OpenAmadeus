import React, { useEffect, useState } from 'react';
import { Eye, X } from 'lucide-react';
import { ApprovalDecisionResponse } from './types/amadeus';
import { CompanionSnapshot } from './hooks/useCompanionBridge';
import { onDesktopEvent, sendCompanionCommand } from './services/desktopBridge';
import { FloatingCompanionView } from './components/FloatingCompanionView';
import { CloudVisionConsentModal } from './components/vision/CloudVisionConsentModal';
import { DesktopSourcePickerModal } from './components/vision/DesktopSourcePickerModal';
import { getUiText } from './i18n';

const makeFallbackApprovalErr = (approval: CompanionSnapshot['pendingApprovals'][number]): ApprovalDecisionResponse => ({
  ok: false,
  approval: { ...approval, status: 'failed' },
});

export const CompanionApp: React.FC = () => {
  const [snap, setSnap] = useState<CompanionSnapshot | null>(null);

  useEffect(() => {
    const unsub = onDesktopEvent<CompanionSnapshot | null>('amadeus://companion-state', (next) => {
      if (next && typeof next === 'object') setSnap(next);
    });
    void sendCompanionCommand('__sync__');
    return () => unsub();
  }, []);

  if (!snap) {
    const t = getUiText('pt').companionWindow;
    return (
      <div className="w-full h-dvh bg-transparent flex items-end justify-center pb-4 select-none">
        <div className="px-3 py-1.5 rounded-full bg-[#0b0a0d]/90 border border-orange-400/60 text-[11px] font-mono text-amber-100">
          {t.waiting}
        </div>
      </div>
    );
  }

  const dismissLabel = getUiText(snap.lang).appNotices.dismissNotice;

  return (
    <>
      <FloatingCompanionView
        lang={snap.lang}
        personaName={snap.personaName}
        emotion={snap.emotion}
        pose={snap.pose}
        camera={snap.camera}
        cameraMode={snap.cameraMode}
        spriteRevision={snap.spriteRevision}
        isSpeaking={snap.isSpeaking}
        isListening={snap.isListening}
        isProcessing={snap.isProcessing}
        memoryPulse={snap.memoryPulse}
        currentSubtitle={snap.subtitle}
        interimTranscript={snap.interimTranscript}
        screenActive={snap.screenActive}
        backendOnline={snap.backendOnline}
        errorNotice={snap.errorNotice}
        pendingApprovals={snap.pendingApprovals}
        onToggleMic={() => void sendCompanionCommand('toggleMic')}
        onStopSpeaking={() => void sendCompanionCommand('stopSpeaking')}
        onSendMessage={(text) => void sendCompanionCommand('sendMessage', { text })}
        onToggleScreen={() => void sendCompanionCommand('toggleScreen')}
        onApproveTool={async (id) => {
          const res = await sendCompanionCommand<ApprovalDecisionResponse>('approveTool', { id });
          if (res) return res;
          const found = snap.pendingApprovals.find((a) => a.id === id);
          return found ? makeFallbackApprovalErr(found) : ({ ok: false } as ApprovalDecisionResponse);
        }}
        onRejectTool={async (id) => {
          const res = await sendCompanionCommand<ApprovalDecisionResponse>('rejectTool', { id });
          if (res) return res;
          const found = snap.pendingApprovals.find((a) => a.id === id);
          return found ? makeFallbackApprovalErr(found) : ({ ok: false } as ApprovalDecisionResponse);
        }}
        onDismissApproval={(id) => void sendCompanionCommand('dismissApproval', { id })}
        onOpenWorkbench={() => void sendCompanionCommand('openWorkbench')}
      />

      {snap.visionError && (
        <div className="fixed top-2 left-2 right-2 z-50 pointer-events-auto">
          <div className="flex items-start gap-2 p-2 rounded border border-amber-500/50 bg-[#261505]/95 text-amber-200 text-[11px] font-sans shadow-lg">
            <Eye className="w-3.5 h-3.5 shrink-0 mt-0.5 text-amber-400" />
            <span className="flex-1">{snap.visionError}</span>
            <button
              type="button"
              onClick={() => void sendCompanionCommand('dismissVisionError')}
              className="shrink-0 hover:text-white"
              aria-label={dismissLabel}
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>
      )}

      {snap.pendingConsent && (
        <CloudVisionConsentModal
          isOpen={Boolean(snap.pendingConsent)}
          provider={snap.pendingConsent.provider}
          onApprove={() => void sendCompanionCommand('visionConsent', { action: 'approve' })}
          onConfigureLocal={() => void sendCompanionCommand('visionConsent', { action: 'local' })}
          onCancel={() => void sendCompanionCommand('visionConsent', { action: 'cancel' })}
          lang={snap.lang}
        />
      )}

      {snap.desktopSources && (
        <DesktopSourcePickerModal
          isOpen={Boolean(snap.desktopSources)}
          sources={snap.desktopSources}
          isLoading={snap.isLoadingDesktopSources}
          onSelect={(id) => void sendCompanionCommand('pickDesktopSource', { id })}
          onRefresh={() => void sendCompanionCommand('refreshDesktopSources')}
          onCancel={() => void sendCompanionCommand('pickDesktopSource', { id: null })}
          lang={snap.lang}
        />
      )}
    </>
  );
};
