import React, { useRef } from 'react';
import { AppWindow, Monitor, RefreshCw, X } from 'lucide-react';
import { useModalDialog } from '../../hooks/useModalDialog';
import type { DesktopDisplaySource } from '../../services/desktopBridge';
import { getUiText } from '../../i18n';

interface DesktopSourcePickerModalProps {
  isOpen: boolean;
  sources: DesktopDisplaySource[];
  isLoading: boolean;
  onSelect: (sourceId: string) => void;
  onRefresh: () => void;
  onCancel: () => void;
  lang?: string;
}

export const DesktopSourcePickerModal: React.FC<DesktopSourcePickerModalProps> = ({
  isOpen,
  sources,
  isLoading,
  onSelect,
  onRefresh,
  onCancel,
  lang,
}) => {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  useModalDialog(dialogRef, isOpen);

  if (!isOpen) return null;

  const t = getUiText(lang).vision.picker;
  const screens = sources.filter((s) => s.kind === 'screen');
  const windows = sources.filter((s) => s.kind === 'window');

  const renderGroup = (title: string, items: DesktopDisplaySource[], isScreen: boolean) => {
    if (items.length === 0) return null;
    return (
      <div className="space-y-2">
        <div className="flex items-center gap-1.5 text-[11px] font-bold uppercase tracking-wider text-amber-300/90">
          {isScreen ? <Monitor className="w-3.5 h-3.5 text-sky-400" /> : <AppWindow className="w-3.5 h-3.5 text-orange-400" />}
          <span>{title}</span>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
          {items.map((src) => (
            <button
              key={src.id}
              type="button"
              onClick={() => onSelect(src.id)}
              className="group text-left rounded border border-amber-900/50 bg-black/60 hover:border-sky-400/80 hover:bg-sky-950/25 transition-colors overflow-hidden focus:outline-none focus:border-sky-400"
            >
              <div className="aspect-video w-full bg-zinc-950 flex items-center justify-center overflow-hidden border-b border-amber-900/30">
                {src.thumbnailDataUrl ? (
                  <img
                    src={src.thumbnailDataUrl}
                    alt={src.name}
                    className="w-full h-full object-contain group-hover:scale-[1.02] transition-transform"
                  />
                ) : isScreen ? (
                  <Monitor className="w-8 h-8 text-zinc-600" />
                ) : (
                  <AppWindow className="w-8 h-8 text-zinc-600" />
                )}
              </div>
              <div className="px-2.5 py-1.5 text-[11px] text-amber-100 truncate font-sans" title={src.name}>
                {src.name}
              </div>
            </button>
          ))}
        </div>
      </div>
    );
  };

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="amadeus-desktop-picker-title"
      onClose={onCancel}
      {...({ closedby: 'any' } as Record<string, string>)}
      className="amadeus-modal-dialog animate-fadeIn select-none"
    >
      <div className="relative w-[calc(100vw-1.5rem)] max-w-2xl max-h-[85vh] flex flex-col chalkboard-grid border border-orange-500/50 bg-[#0d0c0e]/95 shadow-[0_0_45px_rgba(0,0,0,0.95)] p-4 sm:p-5 gap-3 font-mono">
        <div className="flex items-center justify-between gap-2 border-b border-amber-900/40 pb-2.5 shrink-0">
          <div className="flex items-center gap-2 min-w-0">
            <Monitor className="w-4 h-4 text-sky-400 shrink-0" />
            <h2 id="amadeus-desktop-picker-title" className="engraved-heading text-xs sm:text-sm font-bold uppercase text-amber-100 truncate">
              {t.title}
            </h2>
          </div>
          <div className="flex items-center gap-1.5 shrink-0">
            <button
              type="button"
              onClick={onRefresh}
              disabled={isLoading}
              aria-label={t.refreshBtn}
              title={t.refreshBtn}
              className="px-2 py-1 rounded border border-amber-900/60 bg-black/60 text-[11px] text-zinc-300 hover:text-amber-200 hover:border-orange-400 flex items-center gap-1 disabled:opacity-50"
            >
              <RefreshCw className={`w-3 h-3 ${isLoading ? 'animate-spin' : ''}`} />
              <span className="hidden sm:inline">{t.refreshBtn}</span>
            </button>
            <button
              type="button"
              onClick={onCancel}
              aria-label={t.cancelBtn}
              className="w-7 h-7 rounded-full border border-amber-900/60 bg-black/60 flex items-center justify-center text-zinc-400 hover:text-amber-200 hover:border-orange-400"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        <div className="overflow-y-auto pr-1 space-y-4 min-h-0">
          {renderGroup(t.screensHeading, screens, true)}
          {renderGroup(t.windowsHeading, windows, false)}
          {sources.length === 0 && !isLoading && (
            <div className="py-8 text-center text-xs text-zinc-400 font-sans">{t.emptySourcesError}</div>
          )}
        </div>
      </div>
    </dialog>
  );
};
