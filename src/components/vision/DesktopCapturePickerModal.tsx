import React, { useEffect, useRef, useState } from 'react';
import { AppWindow, Monitor, X } from 'lucide-react';
import { useModalDialog } from '../../hooks/useModalDialog';
import { getUiText } from '../../i18n';
import type { DesktopCaptureSourcesRequest } from '../../types/desktop';

interface DesktopCapturePickerModalProps {
  lang?: string;
}

export const DesktopCapturePickerModal: React.FC<DesktopCapturePickerModalProps> = ({ lang }) => {
  const bridge = typeof window !== 'undefined' ? window.amadeusDesktop : undefined;
  const [request, setRequest] = useState<DesktopCaptureSourcesRequest | null>(null);
  const dialogRef = useRef<HTMLDialogElement | null>(null);

  useModalDialog(dialogRef, Boolean(request));

  useEffect(() => {
    if (!bridge) return;
    return bridge.onCaptureSourcesRequest((req) => {
      setRequest(req);
    });
  }, [bridge]);

  if (!bridge || !request) return null;

  const t = getUiText(lang).vision.desktopPicker;
  const screens = request.sources.filter((s) => s.kind === 'screen');
  const windows = request.sources.filter((s) => s.kind === 'window');

  const handleSelect = (sourceId: string | null) => {
    const reqId = request.requestId;
    setRequest(null);
    bridge.respondCaptureSources(reqId, sourceId);
  };

  return (
    <dialog
      ref={dialogRef}
      aria-label={t.title}
      onCancel={(e) => {
        e.preventDefault();
        handleSelect(null);
      }}
      onClose={() => {
        if (request) handleSelect(null);
      }}
      className="amadeus-modal-dialog"
    >
      <div className="w-[min(92vw,760px)] max-h-[82vh] flex flex-col border border-orange-500/50 bg-[#0d0c0e]/98 text-zinc-100 shadow-[0_0_45px_rgba(0,0,0,0.95)] font-mono">
        <div className="px-5 py-3.5 border-b border-amber-900/50 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2.5 min-w-0">
            <Monitor className="w-4 h-4 text-orange-400 shrink-0" />
            <h2 className="engraved-heading text-xs sm:text-sm font-bold tracking-widest truncate">
              {t.title}
            </h2>
          </div>
          <button
            type="button"
            onClick={() => handleSelect(null)}
            aria-label={t.cancelBtn}
            className="p-1 text-zinc-400 hover:text-white transition-colors"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-5 overflow-y-auto space-y-5">
          {screens.length > 0 && (
            <section className="space-y-2.5">
              <div className="flex items-center gap-1.5 text-[11px] font-bold text-amber-200 uppercase tracking-wider">
                <Monitor className="w-3.5 h-3.5 text-orange-400" />
                <span>{t.screensHeading}</span>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-3">
                {screens.map((src) => (
                  <button
                    key={src.id}
                    type="button"
                    onClick={() => handleSelect(src.id)}
                    className="group text-left border border-amber-900/50 bg-black/75 hover:border-orange-400 hover:bg-orange-950/20 transition-all overflow-hidden flex flex-col"
                  >
                    <div className="aspect-video w-full bg-zinc-950 overflow-hidden flex items-center justify-center">
                      <img
                        src={src.thumbnailDataUrl}
                        alt={src.name}
                        className="w-full h-full object-contain group-hover:scale-[1.02] transition-transform"
                      />
                    </div>
                    <div className="px-2.5 py-2 text-[11px] text-amber-100 truncate border-t border-zinc-800">
                      {src.name}
                    </div>
                  </button>
                ))}
              </div>
            </section>
          )}

          {windows.length > 0 && (
            <section className="space-y-2.5">
              <div className="flex items-center gap-1.5 text-[11px] font-bold text-amber-200 uppercase tracking-wider">
                <AppWindow className="w-3.5 h-3.5 text-orange-400" />
                <span>{t.windowsHeading}</span>
              </div>
              <div className="grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 gap-3">
                {windows.map((src) => (
                  <button
                    key={src.id}
                    type="button"
                    onClick={() => handleSelect(src.id)}
                    className="group text-left border border-zinc-800 bg-black/75 hover:border-orange-400 hover:bg-orange-950/20 transition-all overflow-hidden flex flex-col"
                  >
                    <div className="aspect-video w-full bg-zinc-950 overflow-hidden flex items-center justify-center">
                      <img
                        src={src.thumbnailDataUrl}
                        alt={src.name}
                        className="w-full h-full object-contain group-hover:scale-[1.02] transition-transform"
                      />
                    </div>
                    <div className="px-2.5 py-2 text-[11px] text-zinc-200 truncate border-t border-zinc-800" title={src.name}>
                      {src.name}
                    </div>
                  </button>
                ))}
              </div>
            </section>
          )}
        </div>

        <div className="px-5 py-3 border-t border-amber-900/40 bg-black/50 flex items-center justify-end">
          <button
            type="button"
            onClick={() => handleSelect(null)}
            className="px-3.5 py-1.5 border border-zinc-700 bg-zinc-900 text-zinc-300 hover:text-white hover:border-zinc-500 text-xs"
          >
            {t.cancelBtn}
          </button>
        </div>
      </div>
    </dialog>
  );
};
