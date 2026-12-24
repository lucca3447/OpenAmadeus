import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Download,
  FolderOpen,
  HardDrive,
  Loader2,
  Package,
  RefreshCw,
  Trash2,
  Wrench,
  XCircle,
} from 'lucide-react';
import {
  BackendService,
  type ModelHubCatalogSnapshot,
  type ModelHubItem,
  type ModelHubJobEvent,
} from '../../services/backendService';
import { SpeechService } from '../../services/speechService';
import {
  filterHubItems,
  formatHubDriftReasons,
  formatHubProgressLine,
  getHubItemBlockReason,
  getHubItemMinDiskMb,
  isHubItemLowVramWarning,
  type ModelHubFilter,
} from '../../services/modelHub';
import { formatMb } from '../../services/systemDoctor';
import { getUiText } from '../../i18n';

type SettingsUi = ReturnType<typeof getUiText>['settingsModal'];

interface ModelHubPanelProps {
  t: SettingsUi;
  filter: ModelHubFilter;
  onOpenStorage?: () => void;
  onCatalogUpdated?: (catalog: ModelHubCatalogSnapshot) => void;
}

export const ModelHubPanel: React.FC<ModelHubPanelProps> = ({
  t,
  filter,
  onOpenStorage,
  onCatalogUpdated,
}) => {
  const hub = t.modelHub;
  const [catalog, setCatalog] = useState<ModelHubCatalogSnapshot | null>(null);
  const [loading, setLoading] = useState(true);
  const [activeJob, setActiveJob] = useState<ModelHubJobEvent | null>(null);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const unsubRef = useRef<(() => void) | null>(null);
  const mountedRef = useRef(true);
  const fetchSeqRef = useRef(0);
  const onCatalogUpdatedRef = useRef(onCatalogUpdated);
  onCatalogUpdatedRef.current = onCatalogUpdated;
  const offlineErrorRef = useRef(hub.offlineError);
  offlineErrorRef.current = hub.offlineError;

  const syncCatalogSideEffects = useCallback((data: ModelHubCatalogSnapshot) => {
    const localStt = data.items.find((i) => i.id === 'whisper_local')?.installed ?? false;
    SpeechService.setLocalSttAvailable(localStt);
    const lipsyncReady = data.items.find((i) => i.id === 'lipsync_2d')?.installed ?? false;
    SpeechService.setLipSync2dAvailable(lipsyncReady);
    const callableReady = data.items.find((i) => i.id === 'callable_lipsync_tiny')?.installed ?? false;
    SpeechService.setCallableLipsyncAvailable(callableReady);
    onCatalogUpdatedRef.current?.(data);
  }, []);

  const loadCatalog = useCallback(
    async (force = false) => {
      const seq = ++fetchSeqRef.current;
      setLoading(true);
      const data = await BackendService.getModelHubCatalog(force);
      if (!mountedRef.current || seq !== fetchSeqRef.current) return;
      if (data) {
        setCatalog(data);
        setErrorMsg(null);
        syncCatalogSideEffects(data);
      } else {
        setErrorMsg(offlineErrorRef.current);
      }
      setLoading(false);
    },
    [syncCatalogSideEffects],
  );

  useEffect(() => {
    mountedRef.current = true;
    void loadCatalog(false);
    return () => {
      mountedRef.current = false;
      fetchSeqRef.current += 1;
      unsubRef.current?.();
      unsubRef.current = null;
    };
  }, [loadCatalog]);

  const handleInstall = async (item: ModelHubItem, repair = false) => {
    setErrorMsg(null);
    setConfirmDeleteId(null);
    unsubRef.current?.();
    unsubRef.current = null;

    try {
      const { job_id } = repair
        ? await BackendService.repairModelHubItem(item.id)
        : await BackendService.installModelHubItem(item.id);
      if (!mountedRef.current) return;
      setActiveJob({
        job_id,
        item_id: item.id,
        stage: 'queued',
        percent: 2,
        downloaded_mb: 0,
        total_mb: item.size_mb,
        eta_s: null,
        message: '',
        done: false,
        cancelled: false,
        error: null,
      });

      unsubRef.current = BackendService.subscribeModelHubJob(
        job_id,
        (ev) => {
          if (!mountedRef.current) return;
          setActiveJob(ev);
          if (ev.done) {
            unsubRef.current = null;
            if (ev.error && !ev.cancelled) {
              setErrorMsg(ev.error);
            }
            if (ev.catalog) {
              setCatalog(ev.catalog);
              syncCatalogSideEffects(ev.catalog);
            } else {
              void loadCatalog(true);
            }
          }
        },
        (err) => {
          if (!mountedRef.current) return;
          unsubRef.current = null;
          setErrorMsg(err);
          setActiveJob((prev) => (prev ? { ...prev, done: true, stage: 'error', error: err } : null));
        },
      );
    } catch (err: any) {
      if (!mountedRef.current) return;
      setErrorMsg(err?.message || hub.stages.error);
    }
  };

  const handleCancel = async () => {
    if (!activeJob || activeJob.done) return;
    await BackendService.cancelModelHubJob(activeJob.job_id);
  };

  const handleConfirmDelete = async (itemId: string) => {
    setDeletingId(itemId);
    setErrorMsg(null);
    try {
      await BackendService.deleteModelHubWeights(itemId);
      if (!mountedRef.current) return;
      setConfirmDeleteId(null);
      await loadCatalog(true);
    } catch (err: any) {
      if (!mountedRef.current) return;
      setErrorMsg(err?.message || hub.stages.error);
    } finally {
      if (mountedRef.current) setDeletingId(null);
    }
  };

  const visibleItems = catalog ? filterHubItems(catalog.items, filter) : [];
  const itemMetaMap = hub.items as Record<string, { title: string; desc: string } | undefined>;

  return (
    <div className="p-4 border border-amber-900/60 bg-black/65 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-amber-900/40 pb-2">
        <div className="flex items-center gap-2 min-w-0">
          <Package className="w-4 h-4 text-orange-400 shrink-0" />
          <div className="min-w-0">
            <h3 className="engraved-serif text-xs font-bold text-amber-100 tracking-wider">
              {hub.title}
            </h3>
            <p className="text-[10px] font-sans text-zinc-400">{hub.subtitle}</p>
          </div>
        </div>
        <button
          type="button"
          onClick={() => void loadCatalog(true)}
          disabled={loading}
          className="px-2 py-1 border border-amber-900/60 bg-black/70 text-[10px] font-mono text-zinc-300 hover:text-amber-100 hover:border-orange-400 inline-flex items-center gap-1 disabled:opacity-40"
        >
          <RefreshCw className={`w-3 h-3 text-orange-400 ${loading ? 'animate-spin' : ''}`} />
          <span>{hub.refreshBtn}</span>
        </button>
      </div>

      {catalog?.weights_dir?.path && (
        <div className="flex flex-wrap items-center justify-between gap-2 px-2.5 py-1.5 bg-zinc-950/90 border border-zinc-800 text-[10px] font-mono text-zinc-400">
          <span className="inline-flex items-center gap-1.5 min-w-0 truncate" title={catalog.weights_dir.path}>
            <FolderOpen className="w-3 h-3 text-orange-400 shrink-0" />
            <span className="text-amber-200/90 shrink-0">{hub.storagePrefix}:</span>
            <span className="truncate text-zinc-300">{catalog.weights_dir.path}</span>
          </span>
          <div className="flex items-center gap-2 shrink-0">
            <span>
              {formatMb(catalog.weights_dir.free_mb)} {hub.freeSuffix}
            </span>
            {onOpenStorage && (
              <button
                type="button"
                onClick={onOpenStorage}
                className="text-orange-400 hover:text-amber-200 underline"
              >
                {hub.storageChangeBtn}
              </button>
            )}
          </div>
        </div>
      )}

      {errorMsg && (
        <div
          role="alert"
          className="flex items-start gap-2 p-2.5 border border-rose-500/50 bg-rose-950/30 text-rose-200 text-[11px] font-sans"
        >
          <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
          <span className="break-words">{errorMsg}</span>
        </div>
      )}

      {loading && !catalog ? (
        <div className="flex items-center gap-2 text-[11px] font-mono text-zinc-400 py-1">
          <Loader2 className="w-3.5 h-3.5 animate-spin text-orange-400" />
          <span>{hub.loading}</span>
        </div>
      ) : (
        <div className="space-y-2.5">
          {visibleItems.map((item) => {
            const copy = itemMetaMap[item.id];
            const title = copy?.title || item.id;
            const desc = copy?.desc || '';
            const isJobForItem = activeJob?.item_id === item.id;
            const isBusy = Boolean(isJobForItem && activeJob && !activeJob.done);
            const anyJobBusy = Boolean(activeJob && !activeJob.done);
            const isDeleting = deletingId === item.id;
            const gpu = catalog?.gpu;
            const freeDiskMb = catalog?.weights_dir?.free_mb;
            const blockReason = getHubItemBlockReason(item, gpu, freeDiskMb);
            const lowVramWarn = isHubItemLowVramWarning(item, gpu);
            const minDiskMb = getHubItemMinDiskMb(item);
            const needsRepair = Boolean(item.needs_repair && !item.installed);
            const driftReasonText = needsRepair
              ? formatHubDriftReasons(item.drift_reasons, hub.driftReasons)
              : '';
            const removeBtnLabel = item.requires_gpu ? hub.uninstallBtn : hub.deleteBtn;
            const confirmPrompt = (
              item.requires_gpu ? hub.confirmUninstallPrompt : hub.confirmDeletePrompt
            ).replace('{name}', title);

            return (
              <div
                key={item.id}
                className="p-3 border border-amber-900/50 bg-zinc-950/85 space-y-2"
              >
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div className="space-y-1 min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-1.5">
                      <span className="engraved-serif text-xs font-bold text-amber-100">
                        {title}
                      </span>
                      <span className="px-1.5 py-0.5 text-[9px] font-mono border border-zinc-700 bg-black/70 text-zinc-300">
                        ~{formatMb(item.size_mb)}
                      </span>
                      {item.requires_gpu && (
                        <span className="px-1.5 py-0.5 text-[9px] font-mono border border-zinc-700 bg-black/70 text-zinc-400 inline-flex items-center gap-1">
                          <HardDrive className="w-2.5 h-2.5 text-orange-400" />
                          <span>
                            {hub.diskRequiredPrefix}: {formatMb(minDiskMb)}
                          </span>
                        </span>
                      )}
                      {item.installed && (
                        <span className="px-1.5 py-0.5 text-[9px] font-mono border border-emerald-500/50 bg-emerald-950/40 text-emerald-300 inline-flex items-center gap-1">
                          <CheckCircle2 className="w-2.5 h-2.5" />
                          <span>{hub.installedBadge}</span>
                        </span>
                      )}
                      {needsRepair && (
                        <span className="px-1.5 py-0.5 text-[9px] font-mono border border-amber-500/60 bg-amber-950/40 text-amber-300 inline-flex items-center gap-1">
                          <AlertTriangle className="w-2.5 h-2.5" />
                          <span>{hub.repairNeededBadge}</span>
                        </span>
                      )}
                      {item.installed && item.ready_manifest?.torch_version && (
                        <span className="px-1.5 py-0.5 text-[9px] font-mono border border-emerald-800/60 bg-black/70 text-emerald-200/90">
                          {item.ready_manifest.python_version ? `Py ${item.ready_manifest.python_version} • ` : ''}
                          PyTorch {item.ready_manifest.torch_version}
                        </span>
                      )}
                      {!item.installed && !needsRepair && item.recommended && !blockReason && (
                        <span className="px-1.5 py-0.5 text-[9px] font-mono border border-orange-500/50 bg-orange-950/40 text-orange-300">
                          {hub.recommendedBadge}
                        </span>
                      )}
                    </div>
                    {desc && (
                      <p className="text-[11px] font-sans text-zinc-400 leading-snug">{desc}</p>
                    )}
                    {item.requires_gpu && gpu?.available && (
                      <div className="flex flex-wrap items-center gap-1.5 text-[10px] font-mono text-zinc-300 pt-0.5">
                        <Cpu className="w-3 h-3 text-emerald-400 shrink-0" />
                        <span className="text-emerald-300">{hub.gpuDetectedPrefix}:</span>
                        <span>{gpu.name || 'NVIDIA'}</span>
                        <span className="text-zinc-500">•</span>
                        <span>{formatMb(gpu.vram_total_mb)} VRAM</span>
                        {gpu.driver_version && (
                          <>
                            <span className="text-zinc-500">•</span>
                            <span className="text-zinc-400">Driver {gpu.driver_version}</span>
                          </>
                        )}
                      </div>
                    )}
                  </div>

                  <div className="flex items-center gap-2 shrink-0">
                    {isBusy ? (
                      <button
                        type="button"
                        onClick={() => void handleCancel()}
                        className="px-2.5 py-1.5 border border-rose-500/60 bg-rose-950/40 text-rose-200 hover:bg-rose-900/50 text-[10px] font-mono inline-flex items-center gap-1"
                      >
                        <XCircle className="w-3 h-3" />
                        <span>{hub.cancelBtn}</span>
                      </button>
                    ) : item.installed ? (
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          disabled={anyJobBusy || isDeleting}
                          onClick={() => void handleInstall(item, true)}
                          title={hub.verifyRepairBtn}
                          className="px-2.5 py-1.5 border border-amber-900/60 bg-black/70 text-amber-200 hover:border-orange-400 hover:text-white text-[10px] font-mono inline-flex items-center gap-1 disabled:opacity-40"
                        >
                          <Wrench className="w-3 h-3 text-orange-400" />
                          <span>{hub.verifyRepairBtn}</span>
                        </button>
                        <button
                          type="button"
                          disabled={anyJobBusy || isDeleting}
                          onClick={() => setConfirmDeleteId(item.id)}
                          className="px-2.5 py-1.5 border border-zinc-700 bg-black/70 text-zinc-300 hover:border-rose-500/60 hover:text-rose-200 text-[10px] font-mono inline-flex items-center gap-1 disabled:opacity-40"
                        >
                          {isDeleting ? (
                            <Loader2 className="w-3 h-3 animate-spin text-rose-400" />
                          ) : (
                            <Trash2 className="w-3 h-3 text-rose-400" />
                          )}
                          <span>{isDeleting ? hub.deletingBtn : removeBtnLabel}</span>
                        </button>
                      </div>
                    ) : needsRepair ? (
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          disabled={anyJobBusy || isDeleting || blockReason !== null}
                          onClick={() => void handleInstall(item, true)}
                          className="copper-capsule px-3 py-1.5 text-[10px] font-mono font-bold text-amber-200 hover:text-white inline-flex items-center gap-1.5 disabled:opacity-40 disabled:cursor-not-allowed"
                        >
                          <Wrench className="w-3 h-3 text-orange-400" />
                          <span>{hub.repairBtn}</span>
                        </button>
                        <button
                          type="button"
                          disabled={anyJobBusy || isDeleting}
                          onClick={() => setConfirmDeleteId(item.id)}
                          className="px-2 py-1.5 border border-zinc-700 bg-black/70 text-zinc-300 hover:border-rose-500/60 hover:text-rose-200 text-[10px] font-mono inline-flex items-center gap-1 disabled:opacity-40"
                        >
                          {isDeleting ? (
                            <Loader2 className="w-3 h-3 animate-spin text-rose-400" />
                          ) : (
                            <Trash2 className="w-3 h-3 text-rose-400" />
                          )}
                          <span>{isDeleting ? hub.deletingBtn : removeBtnLabel}</span>
                        </button>
                      </div>
                    ) : (
                      <button
                        type="button"
                        disabled={anyJobBusy || isDeleting || blockReason !== null}
                        onClick={() => void handleInstall(item, false)}
                        className="copper-capsule px-3 py-1.5 text-[10px] font-mono font-bold text-amber-200 hover:text-white inline-flex items-center gap-1.5 disabled:opacity-40 disabled:cursor-not-allowed"
                      >
                        <Download className="w-3 h-3 text-orange-400" />
                        <span>{hub.installBtn}</span>
                      </button>
                    )}
                  </div>
                </div>

                {needsRepair && (
                  <div className="flex items-start gap-2 p-2 border border-amber-500/50 bg-amber-950/30 text-amber-200 text-[11px] font-sans">
                    <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
                    <div className="space-y-0.5">
                      <div>
                        <span className="font-bold">{hub.repairBannerTitle}: </span>
                        <span>{driftReasonText || hub.repairBannerFallback}</span>
                      </div>
                      {item.drift_details?.weights_present && (
                        <div className="text-[10px] text-emerald-300/90 font-mono">
                          {hub.repairWeightsPreservedNote}
                        </div>
                      )}
                    </div>
                  </div>
                )}

                {!item.installed && blockReason === 'no_nvidia_gpu' && (
                  <div className="flex items-start gap-2 p-2 border border-amber-500/40 bg-amber-950/25 text-amber-200 text-[11px] font-sans">
                    <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
                    <div>
                      <span className="font-bold">{hub.gpuMissingTitle}: </span>
                      <span>{hub.gpuMissingDesc}</span>
                    </div>
                  </div>
                )}

                {!item.installed && blockReason === 'vram_too_low' && (
                  <div className="flex items-start gap-2 p-2 border border-rose-500/40 bg-rose-950/25 text-rose-200 text-[11px] font-sans">
                    <AlertTriangle className="w-3.5 h-3.5 text-rose-400 shrink-0 mt-0.5" />
                    <span>
                      {hub.gpuVramTooLowDesc
                        .replace('{vram}', formatMb(gpu?.vram_total_mb))
                        .replace('{min}', formatMb(item.min_vram_mb))}
                    </span>
                  </div>
                )}

                {!item.installed && blockReason === 'low_disk' && (
                  <div className="flex items-start gap-2 p-2 border border-amber-500/40 bg-amber-950/25 text-amber-200 text-[11px] font-sans">
                    <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
                    <span>
                      {hub.lowDiskWarn
                        .replace('{free}', formatMb(freeDiskMb))
                        .replace('{min}', formatMb(minDiskMb))}
                    </span>
                  </div>
                )}

                {!item.installed && blockReason === null && lowVramWarn && (
                  <div className="flex items-start gap-2 p-2 border border-amber-500/40 bg-amber-950/20 text-amber-200 text-[11px] font-sans">
                    <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
                    <span>
                      {hub.gpuLowVramWarn.replace('{vram}', formatMb(gpu?.vram_total_mb))}
                    </span>
                  </div>
                )}

                {confirmDeleteId === item.id && (
                  <div
                    role="alertdialog"
                    aria-label={hub.confirmDeleteBtn}
                    className="p-2 border border-amber-500/60 bg-amber-950/30 flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono"
                  >
                    <span className="text-amber-100">{confirmPrompt}</span>
                    <div className="flex items-center gap-1.5 shrink-0">
                      <button
                        type="button"
                        disabled={isDeleting}
                        onClick={() => void handleConfirmDelete(item.id)}
                        className="px-2 py-1 border border-rose-400 bg-rose-500/20 text-rose-100 hover:bg-rose-500/35 font-bold disabled:opacity-50"
                      >
                        {isDeleting ? hub.deletingBtn : hub.confirmDeleteBtn}
                      </button>
                      <button
                        type="button"
                        disabled={isDeleting}
                        onClick={() => setConfirmDeleteId(null)}
                        className="px-2 py-1 border border-zinc-700 bg-zinc-900 text-zinc-300 hover:text-white"
                      >
                        {hub.cancelDeleteBtn}
                      </button>
                    </div>
                  </div>
                )}

                {isJobForItem && activeJob && (
                  <div className="space-y-1 pt-1" role="status" aria-live="polite">
                    <div className="flex items-center justify-between gap-2 text-[10px] font-mono text-amber-200">
                      <span className="inline-flex items-center gap-1.5 truncate">
                        {!activeJob.done && <Loader2 className="w-3 h-3 animate-spin text-orange-400 shrink-0" />}
                        <span className="truncate">
                          {formatHubProgressLine(activeJob, hub.stages)}
                        </span>
                      </span>
                      {activeJob.message && !activeJob.error && (
                        <span className="text-zinc-400 truncate max-w-[45%]">{activeJob.message}</span>
                      )}
                    </div>
                    <div className="h-1.5 bg-zinc-900 border border-zinc-800 overflow-hidden">
                      <div
                        className={`h-full transition-all duration-200 ${
                          activeJob.stage === 'error'
                            ? 'bg-rose-500'
                            : activeJob.stage === 'done'
                              ? 'bg-emerald-400'
                              : 'bg-orange-400'
                        }`}
                        style={{ width: `${Math.max(4, Math.min(100, activeJob.percent))}%` }}
                      />
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
};
