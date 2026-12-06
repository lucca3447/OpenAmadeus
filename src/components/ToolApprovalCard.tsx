import React, { useState } from 'react';
import {
  ShieldAlert,
  CheckCircle2,
  XCircle,
  Clock,
  Loader2,
  Terminal,
  AlertTriangle,
  ExternalLink,
  X,
} from 'lucide-react';
import { ApprovalDecisionResponse, PendingToolApproval } from '../types/amadeus';
import { getUiText } from '../i18n';

interface ToolApprovalCardProps {
  approval: PendingToolApproval;
  onApprove: (approvalId: string) => Promise<ApprovalDecisionResponse>;
  onReject: (approvalId: string) => Promise<ApprovalDecisionResponse>;
  onDismiss?: (approvalId: string) => void;
  lang?: string;
  compact?: boolean;
}

export const ToolApprovalCard: React.FC<ToolApprovalCardProps> = ({
  approval,
  onApprove,
  onReject,
  onDismiss,
  lang,
  compact = false,
}) => {
  const t = getUiText(lang).toolApproval;
  const [busyAction, setBusyAction] = useState<'approve' | 'reject' | null>(null);
  const [localError, setLocalError] = useState<string | null>(null);
  const [localLatencyMs, setLocalLatencyMs] = useState<number | null>(null);
  const [localOutput, setLocalOutput] = useState<string | null>(null);

  const isPending = approval.status === 'pending';
  const isResolved = !isPending;

  const formatClock = (epochSec?: number | null) => {
    if (!epochSec) return '';
    const d = new Date(epochSec * 1000);
    return `${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
  };

  const handleDecision = async (action: 'approve' | 'reject') => {
    if (busyAction || !isPending) return;
    setBusyAction(action);
    setLocalError(null);
    try {
      const res =
        action === 'approve'
          ? await onApprove(approval.id)
          : await onReject(approval.id);
      if (typeof res.latency_ms === 'number') {
        setLocalLatencyMs(Math.round(res.latency_ms));
      }
      const cleanPreview = res.approval?.result_preview || res.approval?.error;
      if (cleanPreview) {
        setLocalOutput(cleanPreview);
      }
    } catch (err: unknown) {
      const errObj = typeof err === 'object' && err !== null ? (err as { status?: number; message?: string }) : undefined;
      const status = errObj?.status;
      if (status === 410) {
        setLocalError(t.statusExpired);
      } else if (status === 409) {
        setLocalError(t.statusConflict);
      } else {
        setLocalError(errObj?.message || t.statusFailed);
      }
    } finally {
      setBusyAction(null);
    }
  };

  const riskBadgeClass =
    approval.risk_level === 'blocked'
      ? 'border-rose-500/60 bg-rose-950/60 text-rose-300'
      : approval.risk_level === 'read_only'
        ? 'border-emerald-500/50 bg-emerald-950/50 text-emerald-300'
        : 'border-amber-500/60 bg-amber-950/60 text-amber-200';

  const riskLabel =
    approval.risk_level === 'blocked'
      ? t.riskBlocked
      : approval.risk_level === 'read_only'
        ? t.riskReadOnly
        : t.riskMutating;

  const statusText = (() => {
    if (localError) return localError;
    if (approval.status === 'executed') return t.statusExecuted;
    if (approval.status === 'failed') return approval.error || t.statusFailed;
    if (approval.status === 'rejected') return t.statusRejected;
    if (approval.status === 'expired') return t.statusExpired;
    return null;
  })();

  const rawPreview = localOutput || approval.result_preview || approval.error || null;
  const previewText = rawPreview
    ? rawPreview
        .replace(/^\[TOOL_RESULT[^\]]*\]\s*/i, '')
        .replace(/\s*\[\/TOOL_RESULT\]$/i, '')
        .trim() || null
    : null;
  const displayToolLabel = approval.mcp_name || approval.tool_name;

  // Compact single-line summary once resolved (executed, rejected, expired, failed)
  if (isResolved) {
    return (
      <div
        role="status"
        aria-live="polite"
        className={`border ${
          approval.status === 'executed'
            ? 'border-emerald-500/45 bg-[#0b100e]/90'
            : 'border-zinc-700/80 bg-[#100e0f]/90'
        } px-3 py-2 space-y-1.5 font-mono text-[11px]`}
      >
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0 flex-wrap">
            {approval.status === 'executed' ? (
              <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
            ) : approval.status === 'rejected' ? (
              <XCircle className="w-3.5 h-3.5 text-zinc-400 shrink-0" />
            ) : (
              <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
            )}
            <span className="text-amber-100 font-bold truncate">{displayToolLabel}</span>
            <span
              className={
                approval.status === 'executed'
                  ? 'text-emerald-300'
                  : approval.status === 'rejected'
                    ? 'text-zinc-300'
                    : 'text-amber-300'
              }
            >
              • {statusText}
            </span>
            {localLatencyMs !== null && (
              <span className="text-[10px] text-zinc-400">({localLatencyMs} ms)</span>
            )}
          </div>

          {onDismiss && (
            <button
              type="button"
              onClick={() => onDismiss(approval.id)}
              title={t.dismissTitle}
              aria-label={`${t.dismissBtn} — ${displayToolLabel}`}
              className="min-w-[28px] min-h-[28px] flex items-center justify-center text-zinc-400 hover:text-white border border-transparent hover:border-zinc-700 transition-colors shrink-0"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>

        {previewText && previewText !== statusText && (
          <details className="amadeus-details bg-black/50 border border-zinc-800 px-2 py-0.5">
            <summary className="text-[10px] text-amber-200/85 hover:text-amber-100 select-none">
              <span>{t.outputLabel}</span>
            </summary>
            <div className="mt-1 mb-1 text-[11px] text-zinc-300 whitespace-pre-wrap break-words max-h-28 overflow-y-auto">
              {previewText}
            </div>
          </details>
        )}
      </div>
    );
  }

  return (
    <div
      className={`border border-orange-500/65 bg-[#0f0c0a]/95 shadow-[0_0_18px_rgba(249,115,22,0.18)] ${
        compact ? 'p-2.5' : 'p-3.5'
      } space-y-2.5 font-mono text-xs`}
    >
      {/* Top Interlock Strip */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <ShieldAlert className="w-4 h-4 shrink-0 text-orange-400" />
          <span className="engraved-serif text-[10px] font-bold tracking-widest text-amber-200/90">
            {t.badgeTitle}
          </span>
        </div>

        <div className="flex items-center gap-1.5 text-[10px]">
          <span className={`px-1.5 py-0.5 border font-bold tracking-wider ${riskBadgeClass}`}>
            {riskLabel}
          </span>
          {approval.expires_at > 0 && (
            <span className="text-zinc-400 inline-flex items-center gap-1">
              <Clock className="w-3 h-3 text-amber-400/80" />
              <span>
                {t.expiresLabel} {formatClock(approval.expires_at)}
              </span>
            </span>
          )}
          {onDismiss && localError && (
            <button
              type="button"
              onClick={() => onDismiss(approval.id)}
              title={t.dismissTitle}
              aria-label={`${t.dismissBtn} — ${displayToolLabel}`}
              className="min-w-[28px] min-h-[28px] flex items-center justify-center text-zinc-400 hover:text-white border border-transparent hover:border-zinc-700 transition-colors"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Tool Identity */}
      <div className="flex flex-wrap items-center gap-2 text-[11px] bg-black/60 border border-amber-900/40 px-2.5 py-1.5">
        <Terminal className="w-3.5 h-3.5 text-orange-400 shrink-0" />
        <code className="text-amber-100 font-bold break-all">{approval.tool_name}</code>
        <span className="text-zinc-500">({approval.server_id})</span>
      </div>

      {/* Friendly Destination Preview for open_media_url */}
      {approval.mcp_name === 'open_media_url' && typeof approval.arguments?.url === 'string' && (
        <div className="flex items-start gap-2 text-[11px] bg-black/55 border border-orange-500/35 px-2.5 py-2">
          <ExternalLink className="w-3.5 h-3.5 text-orange-400 shrink-0 mt-0.5" />
          <div className="min-w-0 space-y-0.5">
            {typeof approval.arguments?.title === 'string' && approval.arguments.title.trim() && (
              <div className="text-amber-100 font-bold truncate">{approval.arguments.title.trim()}</div>
            )}
            <div className="text-orange-300/90 break-all">{approval.arguments.url}</div>
          </div>
        </div>
      )}

      {/* Arguments Inspector (Native <details>, no heading inside <summary>) */}
      <details className="amadeus-details border border-amber-900/35 bg-black/50 px-2.5 py-1">
        <summary className="text-[11px] text-amber-200/90 hover:text-amber-100 select-none">
          <span>{t.argsSummary}</span>
        </summary>
        <pre className="mt-1.5 mb-1 p-2 bg-black/85 border border-zinc-800 text-[11px] text-amber-100/90 overflow-x-auto leading-relaxed">
          <code>{JSON.stringify(approval.arguments || {}, null, 2)}</code>
        </pre>
      </details>

      {/* Action Buttons (Pending only) */}
      {isPending && (
        <div className="flex flex-wrap items-center gap-2 pt-0.5">
          <button
            type="button"
            disabled={busyAction !== null}
            onClick={() => handleDecision('approve')}
            aria-label={`${t.approveBtn} — ${approval.tool_name}`}
            className="min-h-[32px] px-3.5 py-1.5 bg-emerald-950/70 hover:bg-emerald-900/70 border border-emerald-500/60 hover:border-emerald-400 text-emerald-200 hover:text-white font-bold text-[11px] tracking-wider inline-flex items-center gap-1.5 transition-colors disabled:opacity-50"
          >
            {busyAction === 'approve' ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <CheckCircle2 className="w-3.5 h-3.5" />
            )}
            <span>{busyAction === 'approve' ? t.approvingBtn : t.approveBtn}</span>
          </button>

          <button
            type="button"
            disabled={busyAction !== null}
            onClick={() => handleDecision('reject')}
            aria-label={`${t.rejectBtn} — ${approval.tool_name}`}
            className="min-h-[32px] px-3.5 py-1.5 bg-rose-950/50 hover:bg-rose-900/60 border border-rose-500/50 hover:border-rose-400 text-rose-200 hover:text-white font-bold text-[11px] tracking-wider inline-flex items-center gap-1.5 transition-colors disabled:opacity-50"
          >
            {busyAction === 'reject' ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <XCircle className="w-3.5 h-3.5" />
            )}
            <span>{busyAction === 'reject' ? t.rejectingBtn : t.rejectBtn}</span>
          </button>
        </div>
      )}

      {/* Accessible Status & Inline Execution Output */}
      {(statusText || previewText) && (
        <div role="status" aria-live="polite" className="space-y-1.5 pt-1 border-t border-amber-900/30">
          {statusText && (
            <div
              className={`flex items-center gap-1.5 text-[11px] font-bold ${
                approval.status === 'executed' && !localError
                  ? 'text-emerald-300'
                  : approval.status === 'rejected'
                    ? 'text-zinc-300'
                    : 'text-amber-300'
              }`}
            >
              {approval.status === 'executed' && !localError ? (
                <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
              ) : isResolved && approval.status === 'rejected' ? (
                <XCircle className="w-3.5 h-3.5 text-zinc-400 shrink-0" />
              ) : (
                <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
              )}
              <span>{statusText}</span>
              {localLatencyMs !== null && (
                <span className="text-[10px] text-zinc-400 font-normal">({localLatencyMs} ms)</span>
              )}
            </div>
          )}

          {previewText && (
            <div className="p-2 bg-black/80 border border-zinc-800 text-[11px] text-zinc-200 font-mono whitespace-pre-wrap break-words max-h-36 overflow-y-auto">
              <span className="text-orange-400 uppercase text-[10px] mr-1.5">{t.outputLabel}:</span>
              {previewText}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
