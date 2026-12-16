import React, { useRef } from 'react';
import { ShieldCheck, Trash2, X } from 'lucide-react';
import { useModalDialog } from '../../hooks/useModalDialog';
import type { PreviewableAttachment } from './AttachmentTray';
import { getUiText } from '../../i18n';

interface AttachmentPreviewModalProps {
  target: PreviewableAttachment | null;
  onClose: () => void;
  onRemove?: (target: PreviewableAttachment) => void;
  lang?: string;
}

export const AttachmentPreviewModal: React.FC<AttachmentPreviewModalProps> = ({
  target,
  onClose,
  onRemove,
  lang,
}) => {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  useModalDialog(dialogRef, Boolean(target));

  if (!target) return null;

  const t = getUiText(lang).vision;
  const title =
    target.kind === 'image'
      ? target.item.label || target.item.source.toUpperCase()
      : target.item.name;

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="amadeus-attachment-preview-title"
      onClose={onClose}
      {...({ closedby: 'any' } as Record<string, string>)}
      className="amadeus-modal-dialog animate-fadeIn select-none"
    >
      <div className="relative w-[calc(100vw-1rem)] sm:w-[calc(100vw-2rem)] max-w-3xl max-h-[88dvh] flex flex-col chalkboard-grid border border-orange-500/45 bg-[#0d0c0e]/95 shadow-[0_0_45px_rgba(0,0,0,0.95)] overflow-hidden font-mono">
        <div className="flex flex-wrap items-center justify-between gap-2 px-3 sm:px-4 py-2.5 sm:py-3 border-b border-amber-900/40 bg-black/60">
          <div className="flex items-center gap-2 min-w-0 flex-1">
            <h3 id="amadeus-attachment-preview-title" className="text-xs font-bold text-amber-100 truncate">
              {title}
            </h3>
            <span className="text-[10px] text-zinc-400 shrink-0">
              ~{target.item.estimatedTokens} tok
            </span>
            {target.kind === 'text' && target.item.redactedCount > 0 && (
              <span className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-emerald-950/70 border border-emerald-500/40 text-[10px] text-emerald-300 shrink-0">
                <ShieldCheck className="w-3 h-3" />
                {t.secretsRedactedBadge.replace('{n}', String(target.item.redactedCount))}
              </span>
            )}
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            {onRemove && (
              <button
                type="button"
                onClick={() => {
                  onRemove(target);
                  onClose();
                }}
                className="px-2 py-1 rounded border border-rose-500/50 bg-rose-950/40 text-rose-300 hover:text-white text-[10px] flex items-center gap-1"
              >
                <Trash2 className="w-3 h-3" />
                <span>{t.removeAttachmentTitle}</span>
              </button>
            )}
            <button
              type="button"
              onClick={onClose}
              aria-label="Close"
              className="w-7 h-7 rounded-full border border-amber-900/60 bg-black/60 flex items-center justify-center text-zinc-400 hover:text-amber-200 hover:border-orange-400"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        <div className="flex-1 overflow-auto p-4 bg-black/50 flex items-center justify-center">
          {target.kind === 'image' ? (
            <img
              src={target.item.dataUrl}
              alt={title}
              className="max-w-full max-h-[70vh] object-contain rounded border border-amber-900/40"
            />
          ) : (
            <pre className="w-full text-xs text-zinc-200 font-mono whitespace-pre-wrap break-words bg-[#080706] border border-amber-900/40 p-3 rounded max-h-[70vh] overflow-auto select-text">
              {target.item.content}
            </pre>
          )}
        </div>
      </div>
    </dialog>
  );
};
