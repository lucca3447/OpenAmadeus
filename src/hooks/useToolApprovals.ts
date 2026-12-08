import { useState, useCallback, Dispatch, SetStateAction, MutableRefObject } from 'react';
import {
  AffectState,
  ApprovalDecisionResponse,
  AppLanguage,
  CallSession,
  CharacterPose,
  ChatMessage,
  Emotion,
  PendingToolApproval,
  ToolExecutionEvent,
} from '../types/amadeus';
import { BackendService } from '../services/backendService';
import { SessionCache } from '../services/sessionCache';

const newApprovalMsgId = () => `${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;

interface UseToolApprovalsParams {
  sessionId: string;
  personaId: string;
  sessionIdRef: MutableRefObject<string>;
  mountedRef: MutableRefObject<boolean>;
  convLang: AppLanguage;
  history: ChatMessage[];
  setHistory: Dispatch<SetStateAction<ChatMessage[]>>;
  setSessions: Dispatch<SetStateAction<CallSession[]>>;
  setAffectState: Dispatch<SetStateAction<AffectState | null>>;
  setCurrentSubtitle: Dispatch<SetStateAction<string>>;
  setCurrentEmotion: Dispatch<SetStateAction<Emotion>>;
  setCurrentPose: Dispatch<SetStateAction<CharacterPose>>;
  speak: (text: string, emotion?: string, ttsResponse?: string) => void;
}

export function useToolApprovals({
  sessionId,
  personaId,
  sessionIdRef,
  mountedRef,
  convLang,
  history,
  setHistory,
  setSessions,
  setAffectState,
  setCurrentSubtitle,
  setCurrentEmotion,
  setCurrentPose,
  speak,
}: UseToolApprovalsParams) {
  const [activeToolStatus, setActiveToolStatus] = useState<ToolExecutionEvent | null>(null);
  const [sessionPendingApprovals, setSessionPendingApprovals] = useState<PendingToolApproval[]>([]);

  const hydrateCognitiveState = useCallback(
    async (
      langCode: string = 'pt',
      targetSessionId: string = sessionIdRef.current,
      targetPersonaId: string = personaId
    ) => {
      const [aff, pending] = await Promise.all([
        BackendService.getAffectState(langCode, targetPersonaId),
        BackendService.listToolApprovals('pending', 30, targetSessionId),
      ]);
      if (!mountedRef.current || sessionIdRef.current !== targetSessionId) return;
      if (aff) setAffectState(aff);
      setSessionPendingApprovals(pending);

      const activeSnap = SessionCache.loadSession(targetSessionId) || SessionCache.getActiveSession().messages;
      const livePendingIds = new Set(pending.map((p) => p.id));
      const staleIds = new Set<string>();
      for (const msg of activeSnap) {
        for (const a of msg.pendingApprovals || []) {
          if (a.status === 'pending' && !livePendingIds.has(a.id)) {
            staleIds.add(a.id);
          }
        }
      }
      if (staleIds.size === 0) return;

      const resolvedMap = new Map<string, PendingToolApproval>();
      await Promise.all(
        Array.from(staleIds).map(async (id) => {
          const remote = await BackendService.getToolApproval(id);
          if (remote) resolvedMap.set(id, remote);
        })
      );
      if (!mountedRef.current || sessionIdRef.current !== targetSessionId) return;

      setHistory((prev) => {
        if (sessionIdRef.current !== targetSessionId) return prev;
        let changed = false;
        const next = prev.map((msg) => {
          if (!msg.pendingApprovals?.some((a) => staleIds.has(a.id))) return msg;
          changed = true;
          return {
            ...msg,
            pendingApprovals: msg.pendingApprovals.map((a) => {
              if (!staleIds.has(a.id)) return a;
              return resolvedMap.get(a.id) || { ...a, status: 'expired' };
            }),
          };
        });
        if (changed) {
          SessionCache.saveActiveSession(targetSessionId, next, false);
        }
        return changed ? next : prev;
      });
    },
    [personaId, sessionIdRef, mountedRef, setAffectState, setHistory]
  );

  const mergeUpdatedApproval = useCallback(
    (updated: PendingToolApproval, targetSessionId: string = sessionIdRef.current) => {
      setSessionPendingApprovals((prev) => {
        const exists = prev.some((item) => item.id === updated.id);
        return exists
          ? prev.map((item) => (item.id === updated.id ? updated : item))
          : [...prev, updated];
      });
      setHistory((prev) => {
        const hasTarget = prev.some((msg) => msg.pendingApprovals?.some((a) => a.id === updated.id));
        if (!hasTarget) return prev;
        const next = prev.map((msg) =>
          msg.pendingApprovals && msg.pendingApprovals.some((a) => a.id === updated.id)
            ? {
                ...msg,
                pendingApprovals: msg.pendingApprovals.map((a) =>
                  a.id === updated.id ? updated : a
                ),
              }
            : msg
        );
        SessionCache.saveActiveSession(targetSessionId, next, false);
        return next;
      });
    },
    [sessionIdRef, setHistory]
  );

  const handleDismissApproval = useCallback(
    (approvalId: string) => {
      setSessionPendingApprovals((prev) => prev.filter((item) => item.id !== approvalId));
      setHistory((prev) => {
        const hasTarget = prev.some((msg) => msg.pendingApprovals?.some((a) => a.id === approvalId));
        if (!hasTarget) return prev;
        const next = prev.map((msg) => {
          if (!msg.pendingApprovals?.some((a) => a.id === approvalId)) return msg;
          const remaining = msg.pendingApprovals.filter((a) => a.id !== approvalId);
          return {
            ...msg,
            pendingApprovals: remaining.length > 0 ? remaining : undefined,
          };
        });
        SessionCache.saveActiveSession(sessionIdRef.current, next, false);
        return next;
      });
    },
    [sessionIdRef, setHistory]
  );

  const appendApprovalConfirmation = useCallback(
    (res: ApprovalDecisionResponse) => {
      const msgText = res.confirmation_message?.trim();
      if (!msgText) return;
      const emo: Emotion = res.confirmation_emotion || (res.ok ? 'smile' : 'worried');
      const confMsg: ChatMessage = {
        id: newApprovalMsgId(),
        sender: 'amadeus',
        content: msgText,
        timestamp: Date.now(),
        emotion: emo,
        pose: 'default',
        ttsResponse: res.confirmation_ja || undefined,
      };
      setCurrentSubtitle(msgText);
      setCurrentEmotion(emo);
      setCurrentPose('default');
      setHistory((prev) => {
        const next = [...prev, confMsg];
        SessionCache.saveActiveSession(sessionId, next);
        return next;
      });
      setSessions(SessionCache.getSessionLogs());
      speak(msgText, emo, res.confirmation_ja || undefined);
    },
    [sessionId, setCurrentSubtitle, setCurrentEmotion, setCurrentPose, setHistory, setSessions, speak]
  );

  const reconcileFailedApproval = useCallback(
    async (approvalId: string): Promise<ApprovalDecisionResponse | null> => {
      const remote = await BackendService.getToolApproval(approvalId);
      const fallback =
        sessionPendingApprovals.find((a) => a.id === approvalId) ||
        history.flatMap((m) => m.pendingApprovals || []).find((a) => a.id === approvalId);
      const reconciled: PendingToolApproval | null =
        remote || (fallback ? { ...fallback, status: 'expired' } : null);
      if (!reconciled) return null;
      mergeUpdatedApproval(reconciled);
      return { ok: false, approval: reconciled };
    },
    [sessionPendingApprovals, history, mergeUpdatedApproval]
  );

  const decideToolApproval = useCallback(
    async (approvalId: string, action: 'approve' | 'reject'): Promise<ApprovalDecisionResponse> => {
      try {
        const res =
          action === 'approve'
            ? await BackendService.approveToolApproval(approvalId, convLang)
            : await BackendService.rejectToolApproval(approvalId, convLang);
        mergeUpdatedApproval(res.approval);
        appendApprovalConfirmation(res);
        return res;
      } catch (err: unknown) {
        const status =
          typeof err === 'object' && err !== null && 'status' in err
            ? (err as { status?: number }).status
            : undefined;
        if (status === 409 || status === 410 || status === 404) {
          const reconciled = await reconcileFailedApproval(approvalId);
          if (reconciled) return reconciled;
        }
        throw err;
      }
    },
    [convLang, mergeUpdatedApproval, appendApprovalConfirmation, reconcileFailedApproval]
  );

  const handleApproveTool = useCallback(
    (approvalId: string) => decideToolApproval(approvalId, 'approve'),
    [decideToolApproval]
  );

  const handleRejectTool = useCallback(
    (approvalId: string) => decideToolApproval(approvalId, 'reject'),
    [decideToolApproval]
  );

  return {
    activeToolStatus,
    setActiveToolStatus,
    sessionPendingApprovals,
    setSessionPendingApprovals,
    hydrateCognitiveState,
    handleDismissApproval,
    handleApproveTool,
    handleRejectTool,
  };
}
