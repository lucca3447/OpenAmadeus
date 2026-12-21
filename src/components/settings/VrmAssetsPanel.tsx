import React, { useCallback, useEffect, useRef, useState } from 'react';
import { AlertTriangle, Box, CheckCircle2, Film, Loader2, Trash2, Upload } from 'lucide-react';
import { getUiText } from '../../i18n';
import { BackendService, type VrmAssetsStatusSnapshot } from '../../services/backendService';

type SettingsUi = ReturnType<typeof getUiText>['settingsModal'];

interface VrmAssetsPanelProps {
  t: SettingsUi;
  onVrmUpdated?: (status: VrmAssetsStatusSnapshot) => void;
}

function formatMb(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 MB';
  return bytes >= 1024 * 1024
    ? `${(bytes / (1024 * 1024)).toFixed(1)} MB`
    : `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

export const VrmAssetsPanel: React.FC<VrmAssetsPanelProps> = ({ t, onVrmUpdated }) => {
  const ds = t.displaySec;
  const [status, setStatus] = useState<VrmAssetsStatusSnapshot | null>(null);
  const [busy, setBusy] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const modelInputRef = useRef<HTMLInputElement | null>(null);
  const animInputRef = useRef<HTMLInputElement | null>(null);
  const onVrmUpdatedRef = useRef(onVrmUpdated);
  onVrmUpdatedRef.current = onVrmUpdated;

  const refresh = useCallback(async () => {
    const next = await BackendService.getVrmStatus();
    if (next) {
      setStatus(next);
      onVrmUpdatedRef.current?.(next);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  const handleUpload = async (file: File) => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const res = await BackendService.importVrmAsset(file);
      setStatus(res.status);
      onVrmUpdatedRef.current?.(res.status);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'VRM upload failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleSelectModel = async (modelId: string) => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const next = await BackendService.setActiveVrmAssets({ model_id: modelId });
      setStatus(next);
      onVrmUpdatedRef.current?.(next);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed selecting VRM model.');
    } finally {
      setBusy(false);
    }
  };

  const handleSelectAnimation = async (animationId: string | null) => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const next = await BackendService.setActiveVrmAssets({ animation_id: animationId });
      setStatus(next);
      onVrmUpdatedRef.current?.(next);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed selecting VRMA animation.');
    } finally {
      setBusy(false);
    }
  };

  const handleDelete = async (kind: 'models' | 'animations', id: string) => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const next = await BackendService.deleteVrmAsset(kind, id);
      setStatus(next);
      onVrmUpdatedRef.current?.(next);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed removing asset.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="p-4 border border-orange-500/45 bg-black/65 space-y-3.5">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-amber-900/40 pb-2">
        <div>
          <span className="engraved-serif text-xs font-bold text-orange-400 tracking-wider flex items-center gap-1.5">
            <Box className="w-3.5 h-3.5" />
            {ds.vrmPanelTitle}
          </span>
          <p className="text-[10px] font-sans text-zinc-400 mt-0.5">{ds.vrmPanelDesc}</p>
        </div>
        <div className="flex items-center gap-1.5">
          <input
            ref={modelInputRef}
            type="file"
            accept=".vrm"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleUpload(f);
              e.target.value = '';
            }}
          />
          <input
            ref={animInputRef}
            type="file"
            accept=".vrma"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleUpload(f);
              e.target.value = '';
            }}
          />
          <button
            type="button"
            disabled={busy}
            onClick={() => modelInputRef.current?.click()}
            className="copper-capsule px-2.5 py-1 text-[10px] font-mono text-amber-100 hover:text-white inline-flex items-center gap-1 disabled:opacity-40"
          >
            {busy ? <Loader2 className="w-3 h-3 animate-spin text-orange-400" /> : <Upload className="w-3 h-3 text-orange-400" />}
            <span>{ds.vrmImportBtn}</span>
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => animInputRef.current?.click()}
            className="copper-capsule px-2.5 py-1 text-[10px] font-mono text-amber-100 hover:text-white inline-flex items-center gap-1 disabled:opacity-40"
          >
            <Film className="w-3 h-3 text-orange-400" />
            <span>{ds.vrmaImportBtn}</span>
          </button>
        </div>
      </div>

      <div
        role="note"
        className="flex items-start gap-2 px-3 py-2 border border-amber-500/50 bg-amber-950/30 text-amber-200 text-[11px] font-sans leading-snug"
      >
        <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
        <span>{ds.vrmWipNotice}</span>
      </div>

      {errorMsg && (
        <div role="alert" className="px-3 py-1.5 border border-red-700/60 bg-red-950/40 text-red-200 text-[11px] font-mono">
          {errorMsg}
        </div>
      )}

      {/* Models (.vrm) */}
      <div className="space-y-1.5">
        <span className="engraved-label block text-[10px]">{ds.vrmModelsLabel}</span>
        {!status || status.models.length === 0 ? (
          <p className="text-[11px] font-sans text-zinc-500">{ds.vrmEmptyHint}</p>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            {status.models.map((item) => {
              const active = status.active_model_id === item.id;
              return (
                <div
                  key={item.id}
                  className={`p-2 border flex items-center justify-between gap-2 font-mono text-xs ${
                    active
                      ? 'border-orange-400 bg-orange-500/15 text-amber-100'
                      : 'border-amber-900/40 bg-black/50 text-zinc-400'
                  }`}
                >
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
                    onClick={() => void handleDelete('models', item.id)}
                    aria-label={`Remove ${item.display_name}`}
                    className="p-1 text-zinc-500 hover:text-rose-400 transition-colors shrink-0"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Animations (.vrma) */}
      <div className="space-y-1.5 pt-2 border-t border-amber-900/30">
        <span className="engraved-label block text-[10px]">{ds.vrmaClipsLabel}</span>
        <div className="flex flex-wrap gap-1.5">
          <button
            type="button"
            disabled={busy}
            onClick={() => void handleSelectAnimation(null)}
            className={`px-2.5 py-1 border font-mono text-[10px] transition-colors ${
              !status?.active_animation_id
                ? 'border-orange-400 bg-orange-500/20 text-amber-100 font-bold'
                : 'border-amber-900/40 bg-black/50 text-zinc-400 hover:text-zinc-200'
            }`}
          >
            {ds.vrmaProceduralIdle}
          </button>
          {(status?.animations || []).map((clip) => {
            const active = status?.active_animation_id === clip.id;
            return (
              <div
                key={clip.id}
                className={`inline-flex items-center border font-mono text-[10px] ${
                  active
                    ? 'border-orange-400 bg-orange-500/20 text-amber-100'
                    : 'border-amber-900/40 bg-black/50 text-zinc-400'
                }`}
              >
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void handleSelectAnimation(clip.id)}
                  className="px-2 py-1 hover:text-white truncate max-w-[160px]"
                  title={clip.display_name}
                >
                  {clip.display_name}
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => void handleDelete('animations', clip.id)}
                  aria-label={`Remove ${clip.display_name}`}
                  className="px-1.5 py-1 text-zinc-500 hover:text-rose-400 border-l border-amber-900/30"
                >
                  <Trash2 className="w-3 h-3" />
                </button>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
