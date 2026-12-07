import React, { useRef } from 'react';
import { ShieldAlert, Server, Check, X } from 'lucide-react';
import { useModalDialog } from '../../hooks/useModalDialog';
import type { VisionCloudProvider } from '../../services/vision/types';
import { getUiText } from '../../i18n';

interface CloudVisionConsentModalProps {
  isOpen: boolean;
  provider: VisionCloudProvider;
  onApprove: () => void;
  onConfigureLocal: () => void;
  onCancel: () => void;
  lang?: string;
}

const PROVIDER_DISPLAY: Record<VisionCloudProvider, string> = {
  gemini: 'Google Gemini',
  groq: 'Groq Cloud',
  openrouter: 'OpenRouter',
};

export const CloudVisionConsentModal: React.FC<CloudVisionConsentModalProps> = ({
  isOpen,
  provider,
  onApprove,
  onConfigureLocal,
  onCancel,
  lang,
}) => {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  useModalDialog(dialogRef, isOpen);

  if (!isOpen) return null;

  const t = getUiText(lang).vision.consent;
  const providerLabel = PROVIDER_DISPLAY[provider] || provider.toUpperCase();

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="amadeus-vision-consent-title"
      onClose={onCancel}
      {...({ closedby: 'any' } as Record<string, string>)}
      className="amadeus-modal-dialog animate-fadeIn select-none"
    >
      <div className="relative w-[calc(100vw-2rem)] max-w-lg chalkboard-grid border border-orange-500/50 bg-[#0d0c0e]/95 shadow-[0_0_45px_rgba(0,0,0,0.95)] p-5 space-y-4 font-mono">
        <div className="flex items-start justify-between gap-3 border-b border-amber-900/40 pb-3">
          <div className="flex items-center gap-2.5">
            <div className="w-9 h-9 rounded-full border border-amber-500/60 bg-amber-950/50 flex items-center justify-center shrink-0">
              <ShieldAlert className="w-5 h-5 text-amber-400" />
            </div>
            <div>
              <h2 id="amadeus-vision-consent-title" className="engraved-heading text-sm font-bold uppercase text-amber-100">
                {t.title}
              </h2>
              <p className="text-[11px] text-orange-400">
                {t.providerPrefix}: <span className="font-bold text-amber-200">{providerLabel}</span>
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onCancel}
            aria-label={t.cancelBtn}
            className="w-7 h-7 rounded-full border border-amber-900/60 bg-black/60 flex items-center justify-center text-zinc-400 hover:text-amber-200 hover:border-orange-400"
          >
            <X className="w-3.5 h-3.5" />
          </button>
        </div>

        <div className="space-y-2.5 text-xs font-sans text-zinc-200 leading-relaxed">
          <p>
            {t.bodyMain.replace('{provider}', providerLabel)}
          </p>
          <ul className="space-y-1.5 text-[11px] text-zinc-300 bg-black/55 border border-amber-900/40 p-3 list-disc list-inside">
            <li>{t.bulletEphemeral}</li>
            <li>{t.bulletRedaction}</li>
            <li>{t.bulletRevoke}</li>
          </ul>
        </div>

        <div className="flex flex-col sm:flex-row items-stretch sm:items-center justify-end gap-2 pt-2 border-t border-amber-900/40">
          <button
            type="button"
            onClick={onConfigureLocal}
            className="px-3.5 py-2 rounded border border-emerald-500/60 bg-emerald-950/40 hover:bg-emerald-900/50 text-emerald-200 text-xs font-mono font-bold flex items-center justify-center gap-1.5 transition-colors"
          >
            <Server className="w-3.5 h-3.5 text-emerald-400" />
            <span>{t.useLocalBtn}</span>
          </button>
          <button
            type="button"
            onClick={onApprove}
            className="copper-capsule px-4 py-2 text-xs font-bold text-amber-100 hover:text-white flex items-center justify-center gap-1.5"
          >
            <Check className="w-3.5 h-3.5 text-orange-400" />
            <span className="engraved-serif tracking-wider">{t.allowBtn}</span>
          </button>
        </div>
      </div>
    </dialog>
  );
};
