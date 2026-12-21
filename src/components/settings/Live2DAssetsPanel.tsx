import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Layers,
  Loader2,
  ShieldCheck,
  Trash2,
  Upload,
} from 'lucide-react';
import { getUiText } from '../../i18n';
import {
  BackendService,
  type Live2DStatusSnapshot,
} from '../../services/backendService';

type SettingsUi = ReturnType<typeof getUiText>['settingsModal'];

interface Live2DAssetsPanelProps {
  t: SettingsUi;
  onLive2DUpdated?: (status: Live2DStatusSnapshot) => void;
}

function formatMb(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 MB';
  return bytes >= 1024 * 1024
    ? `${(bytes / (1024 * 1024)).toFixed(1)} MB`
    : `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

export const Live2DAssetsPanel: React.FC<Live2DAssetsPanelProps> = ({ t, onLive2DUpdated }) => {
  const ds = t.displaySec;
  const [status, setStatus] = useState<Live2DStatusSnapshot | null>(null);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [pendingUnverified, setPendingUnverified] = useState<{
    file: File;
    sha256: string;
    detail: string;
  } | null>(null);

  const runtimeInputRef = useRef<HTMLInputElement | null>(null);
  const zipInputRef = useRef<HTMLInputElement | null>(null);
  const onUpdatedRef = useRef(onLive2DUpdated);
  onUpdatedRef.current = onLive2DUpdated;

  const refresh = useCallback(async () => {
    const next = await BackendService.getLive2DStatus();
    if (next) {
      setStatus(next);
      onUpdatedRef.current?.(next);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const handleRuntimeUpload = async (file: File, allowUnverified = false) => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await BackendService.importLive2DRuntime(file, { allowUnverified });
      if (!res.ok) {
        setPendingUnverified({ file, sha256: res.sha256, detail: res.detail });
        return;
      }
      setPendingUnverified(null);
      setStatus(res.status);
      onUpdatedRef.current?.(res.status);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'Live2D runtime import failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteRuntime = async () => {
    setBusy(true);
    setErrorMsg(null);
    setPendingUnverified(null);
    try {
      const next = await BackendService.deleteLive2DRuntime();
      setStatus(next);
      onUpdatedRef.current?.(next);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed removing Live2D runtime.');
    } finally {
      setBusy(false);
    }
  };

  const handleModelZipUpload = async (file: File) => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await BackendService.importLive2DModelZip(file);
      setStatus(res.status);
      onUpdatedRef.current?.(res.status);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'Live2D ZIP import failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleSelectModel = async (modelId: string, modelFile?: string) => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const next = await BackendService.setActiveLive2DModel(modelId, modelFile);
      setStatus(next);
      onUpdatedRef.current?.(next);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed selecting Live2D model.');
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteModel = async (modelId: string) => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const next = await BackendService.deleteLive2DModel(modelId);
      setStatus(next);
      onUpdatedRef.current?.(next);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed removing Live2D model.');
    } finally {
      setBusy(false);
    }
  };

  const rt = status?.runtime;

  return (
    <div className="p-4 border border-orange-500/45 bg-black/65 space-y-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-amber-900/40 pb-2">
        <div>
          <span className="engraved-serif text-xs font-bold text-orange-400 tracking-wider flex items-center gap-1.5">
            <Layers className="w-3.5 h-3.5" />
            {ds.live2dPanelTitle}
          </span>
          <p className="text-[10px] font-sans text-zinc-400 mt-0.5">{ds.live2dPanelDesc}</p>
        </div>
        <div className="flex items-center gap-1.5">
          <input
            ref={runtimeInputRef}
            type="file"
            accept=".js,.zip"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleRuntimeUpload(f, false);
              e.target.value = '';
            }}
          />
          <input
            ref={zipInputRef}
            type="file"
            accept=".zip"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleModelZipUpload(f);
              e.target.value = '';
            }}
          />
          <button
            type="button"
            disabled={busy}
            onClick={() => runtimeInputRef.current?.click()}
            className="copper-capsule px-2.5 py-1 text-[10px] font-mono text-amber-100 hover:text-white inline-flex items-center gap-1 disabled:opacity-40"
          >
            {busy ? <Loader2 className="w-3 h-3 animate-spin text-orange-400" /> : <Cpu className="w-3 h-3 text-orange-400" />}
            <span>{ds.live2dImportRuntimeBtn}</span>
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => zipInputRef.current?.click()}
            className="copper-capsule px-2.5 py-1 text-[10px] font-mono text-amber-100 hover:text-white inline-flex items-center gap-1 disabled:opacity-40"
          >
            <Upload className="w-3 h-3 text-orange-400" />
            <span>{ds.live2dImportZipBtn}</span>
          </button>
        </div>
      </div>

      {errorMsg && (
        <div role="alert" className="px-3 py-1.5 border border-red-700/60 bg-red-950/40 text-red-200 text-[11px] font-mono">
          {errorMsg}
        </div>
      )}

      {/* Explicit Risk Confirmation for Unlisted SHA-256 Runtime */}
      {pendingUnverified && (
        <div
          role="alertdialog"
          className="p-3 border border-amber-500/70 bg-amber-950/40 space-y-2 text-[11px]"
        >
          <div className="flex items-start gap-2 text-amber-200 font-sans">
            <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
            <div className="space-y-1 min-w-0">
              <p className="font-bold">{ds.live2dUnverifiedTitle}</p>
              <p className="text-amber-100/80">{ds.live2dUnverifiedDesc}</p>
              <p className="font-mono text-[10px] break-all text-orange-300 bg-black/50 px-2 py-1 border border-amber-800/50">
                SHA-256: {pendingUnverified.sha256}
              </p>
            </div>
          </div>
          <div className="flex items-center justify-end gap-2">
            <button
              type="button"
              disabled={busy}
              onClick={() => setPendingUnverified(null)}
              className="px-2.5 py-1 border border-zinc-700 bg-black/60 text-zinc-300 hover:text-white font-mono text-[10px]"
            >
              {ds.live2dCancelBtn}
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleRuntimeUpload(pendingUnverified.file, true)}
              className="px-2.5 py-1 border border-amber-400 bg-amber-500/20 text-amber-100 hover:text-white font-mono text-[10px] font-bold"
            >
              {ds.live2dTrustConfirmBtn}
            </button>
          </div>
        </div>
      )}

      {/* Local Runtime Status */}
      <div className="space-y-1.5">
        <span className="engraved-label block text-[10px]">{ds.live2dRuntimeLabel}</span>
        {rt?.installed ? (
          <div className="p-2 border border-emerald-700/50 bg-emerald-950/20 flex items-center justify-between gap-2 font-mono text-[11px]">
            <div className="min-w-0 space-y-0.5">
              <div className="flex items-center gap-1.5 text-emerald-200 font-bold">
                <ShieldCheck className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                <span className="truncate">{rt.sdk_label || rt.display_name || 'live2dcubismcore.min.js'}</span>
                <span
                  className={`px-1.5 py-0.5 text-[9px] border ${
                    rt.verification_status === 'verified'
                      ? 'border-emerald-500/60 bg-emerald-500/15 text-emerald-300'
                      : 'border-amber-500/60 bg-amber-500/15 text-amber-300'
                  }`}
                >
                  {rt.verification_status === 'verified' ? 'SHA-256 VERIFIED' : 'USER TRUSTED'}
                </span>
              </div>
              <p className="text-[10px] text-zinc-400 truncate">
                {rt.sha256 ? `sha256:${rt.sha256.slice(0, 16)}…` : ''} · {formatMb(rt.bytes)} · sandbox iframe
              </p>
            </div>
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleDeleteRuntime()}
              aria-label="Remove Live2D runtime"
              className="p-1 text-zinc-500 hover:text-rose-400 transition-colors shrink-0"
            >
              <Trash2 className="w-3.5 h-3.5" />
            </button>
          </div>
        ) : (
          <p className="text-[11px] font-sans text-zinc-400 leading-snug">
            {ds.live2dRuntimeMissingHint}
          </p>
        )}
      </div>

      {/* Imported Live2D Models (.zip) */}
      <div className="space-y-1.5 pt-2 border-t border-amber-900/30">
        <span className="engraved-label block text-[10px]">{ds.live2dModelsLabel}</span>
        {!status || status.models.length === 0 ? (
          <p className="text-[11px] font-sans text-zinc-500">{ds.live2dModelsEmptyHint}</p>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            {status.models.map((item) => {
              const active = status.active_model_id === item.id;
              return (
                <div
                  key={item.id}
                  className={`p-2 border space-y-1.5 font-mono text-xs ${
                    active
                      ? 'border-orange-400 bg-orange-500/15 text-amber-100'
                      : 'border-amber-900/40 bg-black/50 text-zinc-400'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <button
                      type="button"
                      onClick={() => void handleSelectModel(item.id)}
                      className="flex-1 min-w-0 text-left flex items-center gap-1.5 hover:text-white"
                    >
                      {active && <CheckCircle2 className="w-3.5 h-3.5 text-orange-400 shrink-0" />}
                      <span className="truncate font-bold">{item.display_name}</span>
                      <span className="text-[10px] text-zinc-500 shrink-0">({formatMb(item.bytes)})</span>
                    </button>
                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => void handleDeleteModel(item.id)}
                      aria-label={`Remove ${item.display_name}`}
                      className="p-1 text-zinc-500 hover:text-rose-400 transition-colors shrink-0"
                    >
                      <Trash2 className="w-3.5 h-3.5" />
                    </button>
                  </div>
                  <div className="text-[10px] text-zinc-400 flex flex-wrap gap-x-2 gap-y-0.5">
                    <span>moc v{item.moc_version}</span>
                    <span>{item.expressions.length} expr</span>
                    <span>{item.motion_count} mot</span>
                    {item.has_physics && <span>physics</span>}
                  </div>
                  {item.entries.length > 1 && active && (
                    <div className="flex flex-wrap gap-1 pt-1 border-t border-amber-900/30">
                      {item.entries.map((entry) => (
                        <button
                          key={entry.model_file}
                          type="button"
                          disabled={busy}
                          onClick={() => void handleSelectModel(item.id, entry.model_file)}
                          className={`px-1.5 py-0.5 text-[9px] border ${
                            item.active_model_file === entry.model_file
                              ? 'border-orange-400 bg-orange-500/25 text-amber-100'
                              : 'border-amber-900/40 bg-black/40 text-zinc-400 hover:text-white'
                          }`}
                        >
                          {entry.name}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
