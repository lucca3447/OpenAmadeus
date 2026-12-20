import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  Download,
  ExternalLink,
  FolderOpen,
  ImagePlus,
  Layers,
  Loader2,
  Sparkles,
  Upload,
} from 'lucide-react';
import {
  BACKEND_URL,
  BackendService,
  type SpriteJobEvent,
  type SpritesStatusSnapshot,
} from '../../services/backendService';
import { configureSpriteRuntime } from '../../services/spriteCatalog';
import { getUiText } from '../../i18n';

const SPRITERS_RESOURCE_URL = 'https://www.spriters-resource.com/pc_computer/steinsgate0/asset/108143/';

type SettingsUi = ReturnType<typeof getUiText>['settingsModal'];

interface SpritesSectionProps {
  t: SettingsUi;
  compact?: boolean;
  onSpritesUpdated?: (status: SpritesStatusSnapshot) => void;
  refreshSignal?: number;
}

export const SpritesSection: React.FC<SpritesSectionProps> = ({
  t,
  compact = false,
  onSpritesUpdated,
  refreshSignal = 0,
}) => {
  const s = t.spriteStudio;
  const [status, setStatus] = useState<SpritesStatusSnapshot | null>(null);
  const [loading, setLoading] = useState(true);
  const [job, setJob] = useState<SpriteJobEvent | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [localPath, setLocalPath] = useState('');
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const unsubRef = useRef<(() => void) | null>(null);
  const clearJobTimerRef = useRef<number | null>(null);
  const mountedRef = useRef(true);
  const fetchSeqRef = useRef(0);
  const onSpritesUpdatedRef = useRef(onSpritesUpdated);
  onSpritesUpdatedRef.current = onSpritesUpdated;

  const applyStatus = useCallback((next: SpritesStatusSnapshot) => {
    setStatus(next);
    configureSpriteRuntime({
      backendBaseUrl: BACKEND_URL,
      activePackId: next.active_pack_id,
      revision: next.revision,
      depthCount: next.depth_count ?? 0,
      customManifest: next.active_manifest ?? null,
    });
    onSpritesUpdatedRef.current?.(next);
  }, []);

  const refresh = useCallback(
    async (probeSteam = true): Promise<boolean> => {
      const seq = ++fetchSeqRef.current;
      setLoading(true);
      const data = await BackendService.getSpritesStatus(probeSteam);
      if (!mountedRef.current || seq !== fetchSeqRef.current) return true;
      if (data) {
        applyStatus(data);
        setLoading(false);
        return true;
      }
      setLoading(false);
      return false;
    },
    [applyStatus],
  );

  useEffect(() => {
    mountedRef.current = true;
    let cancelled = false;
    let timer: number | null = null;
    let attempts = 0;

    const poll = async () => {
      const ok = await refresh(true);
      if (!ok && !cancelled && attempts < 12) {
        attempts += 1;
        timer = window.setTimeout(() => void poll(), 2000);
      }
    };

    void poll();
    return () => {
      cancelled = true;
      mountedRef.current = false;
      fetchSeqRef.current += 1;
      if (timer !== null) window.clearTimeout(timer);
      if (clearJobTimerRef.current !== null) window.clearTimeout(clearJobTimerRef.current);
      unsubRef.current?.();
      unsubRef.current = null;
    };
  }, [refresh]);

  useEffect(() => {
    if (refreshSignal > 0) {
      void refresh(false);
    }
  }, [refreshSignal, refresh]);

  const formatJobLabel = (ev: SpriteJobEvent): string => {
    const stageMap = s.stages as Record<string, string | undefined>;
    if (ev.done && !ev.error) {
      const res = ev.result as { imported?: number; generated?: number; depth_count?: number } | null;
      if (res && typeof res.generated === 'number') {
        return s.depthGeneratedSuccess.replace('{count}', String(res.depth_count ?? res.generated));
      }
      const imported = Number(res?.imported ?? ev.message ?? 0);
      if (Number.isFinite(imported) && imported > 0) {
        return s.importedSuccess.replace('{count}', String(imported));
      }
      return stageMap.done || ev.stage;
    }
    const base = stageMap[ev.stage] || ev.stage;
    return ev.message ? `${base}: ${ev.message}` : base;
  };

  const trackJob = (jobId: string, initialMsg: string) => {
    setErrorMsg(null);
    if (clearJobTimerRef.current !== null) {
      window.clearTimeout(clearJobTimerRef.current);
      clearJobTimerRef.current = null;
    }
    setJob({
      job_id: jobId,
      stage: 'queued',
      current: 0,
      total: 174,
      percent: 0,
      message: initialMsg,
      done: false,
    });
    unsubRef.current?.();
    unsubRef.current = BackendService.subscribeSpriteJob(
      jobId,
      (ev) => {
        if (!mountedRef.current) return;
        setJob(ev);
        if (ev.done) {
          unsubRef.current = null;
          if (ev.error) {
            setErrorMsg(ev.error);
          } else if (ev.status) {
            applyStatus(ev.status);
          } else {
            void refresh(false);
          }
          clearJobTimerRef.current = window.setTimeout(() => {
            clearJobTimerRef.current = null;
            if (mountedRef.current) {
              setJob((cur) => (cur?.job_id === jobId ? null : cur));
            }
          }, 2500);
        }
      },
      (err) => {
        if (!mountedRef.current) return;
        unsubRef.current = null;
        setErrorMsg(err || s.errors.sse);
        setJob((cur) => (cur?.job_id === jobId ? { ...cur, done: true, stage: 'error', error: err } : cur));
      },
    );
  };

  const handleSteamImport = async () => {
    setErrorMsg(null);
    try {
      const { job_id } = await BackendService.importSpritesFromSteam();
      if (!mountedRef.current) return;
      trackJob(job_id, 'chara.mpk');
    } catch (err: any) {
      if (mountedRef.current) setErrorMsg(err?.message || s.errors.steam);
    }
  };

  const handlePathImport = async () => {
    if (!localPath.trim()) return;
    setErrorMsg(null);
    try {
      const target = localPath.trim();
      const { job_id } = await BackendService.importSpritesFromPath(target);
      if (!mountedRef.current) return;
      trackJob(job_id, target);
      setLocalPath('');
    } catch (err: any) {
      if (mountedRef.current) setErrorMsg(err?.message || s.errors.path);
    }
  };

  const handleFileUpload = async (file: File) => {
    setErrorMsg(null);
    try {
      const { job_id } = await BackendService.importSpritesFromUpload(file);
      if (!mountedRef.current) return;
      trackJob(job_id, file.name);
    } catch (err: any) {
      if (mountedRef.current) setErrorMsg(err?.message || s.errors.upload);
    }
  };

  const handleSelectPack = async (packId: string) => {
    setErrorMsg(null);
    try {
      const next = await BackendService.setActiveSpritePack(packId);
      if (mountedRef.current) applyStatus(next);
    } catch (err: any) {
      if (mountedRef.current) setErrorMsg(err?.message || s.errors.pack);
    }
  };

  const handleGenerateDepthMaps = async () => {
    if (!status) return;
    setErrorMsg(null);
    try {
      const { job_id } = await BackendService.generateSpriteDepthMaps(status.active_pack_id, false);
      if (!mountedRef.current) return;
      trackJob(job_id, status.active_pack_id);
    } catch (err: any) {
      if (mountedRef.current) setErrorMsg(err?.message || s.errors.depth);
    }
  };

  const busy = Boolean(job && !job.done);
  const activePackInfo = status?.packs.find((p) => p.id === status.active_pack_id);
  const activeSpriteCount = activePackInfo?.count ?? 0;
  const activeDepthCount = status?.depth_count ?? activePackInfo?.depth_count ?? 0;
  const summaryText = status
    ? s.summary
        .replace('{count}', String(status.count))
        .replace('{expected}', String(status.expected))
        .replace('{pack}', status.active_pack_id)
    : s.checking;

  return (
    <div className="p-4 border border-amber-900/60 bg-black/60 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-amber-900/40 pb-2">
        <div>
          <span className="engraved-serif text-xs font-bold text-orange-400 tracking-wider flex items-center gap-1.5">
            <ImagePlus className="w-3.5 h-3.5" />
            {s.title}
          </span>
          <p className="text-[10px] font-mono text-zinc-400 mt-0.5">
            {loading && !status ? s.checking : summaryText}
          </p>
        </div>

        <a
          href={BackendService.getSpriteTemplateUrl()}
          download="amadeus_custom_avatar_template.zip"
          className="copper-capsule px-2.5 py-1 text-[10px] font-mono text-amber-200 hover:text-white inline-flex items-center gap-1"
          title={s.downloadTemplateTitle}
        >
          <Download className="w-3 h-3 text-orange-400" />
          <span>{s.downloadTemplateBtn}</span>
        </a>
      </div>

      {/* Method A: 1-Click Steam chara.mpk extraction */}
      {status?.steam_detected_path && (
        <div className="p-3 border border-orange-500/70 bg-orange-950/20 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="space-y-0.5 min-w-0">
            <div className="text-xs font-mono font-bold text-amber-100 flex items-center gap-1.5">
              <Sparkles className="w-3.5 h-3.5 text-orange-400 shrink-0" />
              <span>{s.steamDetectedTitle}</span>
            </div>
            <div className="text-[10px] font-mono text-zinc-400 truncate" title={status.steam_detected_path}>
              {status.steam_detected_path}
            </div>
          </div>
          <button
            type="button"
            disabled={busy}
            onClick={() => void handleSteamImport()}
            className="copper-capsule px-3.5 py-2 text-xs font-mono font-bold text-amber-100 hover:text-white disabled:opacity-40 shrink-0 inline-flex items-center gap-1.5"
          >
            {busy ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin text-orange-400" />
            ) : (
              <ImagePlus className="w-3.5 h-3.5 text-orange-400" />
            )}
            <span>{s.steamImportBtn}</span>
          </button>
        </div>
      )}

      {/* Live SSE extraction progress */}
      {job && (
        <div role="status" aria-live="polite" className="p-3 border border-orange-500/60 bg-orange-950/25 space-y-1.5">
          <div className="flex items-center justify-between gap-2 text-xs font-mono text-amber-100">
            <span className="truncate">{formatJobLabel(job)}</span>
            <span className="shrink-0">{job.percent}%</span>
          </div>
          <div className="w-full h-1.5 bg-black/80 overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-orange-500 to-amber-300 transition-all duration-150"
              style={{ width: `${Math.max(4, Math.min(100, job.percent))}%` }}
            />
          </div>
        </div>
      )}

      {errorMsg && (
        <div role="alert" className="px-3 py-2 border border-red-700/60 bg-red-950/40 text-red-200 text-[11px] font-mono">
          {errorMsg}
        </div>
      )}

      {/* Pack Switcher */}
      {status && status.packs.length > 0 && (
        <div className="space-y-1.5">
          <span className="engraved-label block text-[10px]">{s.activePackLabel}</span>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            {status.packs.map((pack) => {
              const active = status.active_pack_id === pack.id;
              const subText =
                pack.kind === 'builtin'
                  ? s.packHologramDesc
                  : pack.kind === 'canonical'
                    ? s.packCanonicalDesc
                        .replace('{count}', String(pack.count))
                        .replace('{expected}', String(pack.expected ?? 174))
                    : s.packCustomDesc.replace('{count}', String(pack.count));
              return (
                <button
                  key={pack.id}
                  type="button"
                  onClick={() => void handleSelectPack(pack.id)}
                  className={`p-2.5 border text-left font-mono text-xs transition-all flex items-center justify-between gap-2 ${
                    active
                      ? 'border-orange-400 bg-orange-500/15 text-amber-100'
                      : 'border-amber-900/40 bg-black/50 text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="font-bold truncate">{pack.name}</div>
                    <div className="text-[10px] text-zinc-400">{subText}</div>
                  </div>
                  {active && <CheckCircle2 className="w-4 h-4 text-orange-400 shrink-0" />}
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Living 2.5D CPU Depth Map Cache (.depth.png) */}
      {!compact && status && status.active_pack_id !== 'hologram' && activeSpriteCount > 0 && (
        <div className="p-3 border border-amber-900/50 bg-zinc-950/75 flex flex-col sm:flex-row sm:items-center justify-between gap-2.5">
          <div className="space-y-0.5 min-w-0">
            <div className="text-[11px] font-mono font-bold text-amber-100 flex items-center gap-1.5">
              <Layers className="w-3.5 h-3.5 text-orange-400 shrink-0" />
              <span>
                {s.depthStatus
                  .replace('{depth}', String(activeDepthCount))
                  .replace('{total}', String(activeSpriteCount))}
              </span>
            </div>
            <p className="text-[10px] font-sans text-zinc-400 leading-snug">
              {status.depth_model_installed ? s.depthReadyHint : s.depthMissingModelHint}
            </p>
          </div>
          {status.depth_model_installed && (
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleGenerateDepthMaps()}
              className="copper-capsule px-3 py-1.5 text-[10px] font-mono font-bold text-amber-100 hover:text-white disabled:opacity-40 shrink-0 inline-flex items-center gap-1.5"
            >
              {busy ? (
                <Loader2 className="w-3 h-3 animate-spin text-orange-400" />
              ) : (
                <Layers className="w-3 h-3 text-orange-400" />
              )}
              <span>{s.generateDepthBtn}</span>
            </button>
          )}
        </div>
      )}

      {/* Drag & Drop + File Picker */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          const f = e.dataTransfer.files?.[0];
          if (f) void handleFileUpload(f);
        }}
        className={`p-4 border border-dashed text-center space-y-2 transition-colors ${
          isDragging ? 'border-orange-400 bg-orange-950/30' : 'border-amber-900/60 bg-black/40'
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".mpk,.zip"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void handleFileUpload(f);
            e.target.value = '';
          }}
        />
        <div className="text-xs font-mono text-amber-200/90">
          {s.dropzoneLead} <code className="text-orange-300">chara.mpk</code>
          {s.dropzoneMid} <code className="text-orange-300">.zip</code> {s.dropzoneTail}
        </div>
        <button
          type="button"
          disabled={busy}
          onClick={() => fileInputRef.current?.click()}
          className="copper-capsule px-3 py-1.5 text-[11px] font-mono text-amber-100 hover:text-white inline-flex items-center gap-1.5 disabled:opacity-40"
        >
          <Upload className="w-3.5 h-3.5 text-orange-400" />
          <span>{s.selectFileBtn}</span>
        </button>
      </div>

      {!compact && (
        <div className="flex flex-col sm:flex-row gap-2">
          <input
            type="text"
            placeholder={s.localPathPlaceholder}
            value={localPath}
            onChange={(e) => setLocalPath(e.target.value)}
            className="flex-1 min-w-0 h-8 px-2.5 bg-black/85 border border-amber-900/60 focus:border-orange-400 text-amber-100 font-mono text-xs outline-none"
          />
          <button
            type="button"
            disabled={busy || !localPath.trim()}
            onClick={() => void handlePathImport()}
            className="copper-capsule px-3 h-8 text-[11px] font-mono text-amber-100 disabled:opacity-40 inline-flex items-center justify-center gap-1 shrink-0"
          >
            <FolderOpen className="w-3.5 h-3.5 text-orange-400" />
            <span>{s.importBtn}</span>
          </button>
        </div>
      )}

      {/* Method A / Method B + Legal Disclaimer */}
      <div className="pt-2 border-t border-amber-900/40 text-[10px] font-sans text-zinc-400 leading-relaxed space-y-1">
        <div>
          <strong className="text-amber-300/90">{s.methodALabel}</strong> {s.methodADesc}{' '}
          <strong className="text-amber-300/90">{s.methodBLabel}</strong>{' '}
          <a
            href={SPRITERS_RESOURCE_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="text-orange-300 hover:text-amber-200 underline inline-flex items-center gap-0.5"
          >
            The Spriters Resource (#108143)
            <ExternalLink className="w-2.5 h-2.5" />
          </a>
        </div>
        <p className="text-zinc-500">{s.legalDisclaimer}</p>
      </div>
    </div>
  );
};
