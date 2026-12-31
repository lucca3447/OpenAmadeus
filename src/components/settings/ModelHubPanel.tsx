import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  ChevronDown,
  ChevronUp,
  Cpu,
  Download,
  FolderOpen,
  Globe,
  HardDrive,
  Loader2,
  Package,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  Trash2,
  Wrench,
  XCircle,
} from 'lucide-react';
import {
  type ModelHubCatalogSnapshot,
  type ModelHubItem,
} from '../../services/backendService';
import { modelHubMonitor, type ModelHubMonitorState } from '../../services/modelHubMonitor';
import {
  filterHubItems,
  formatHubDriftReasons,
  formatHubProgressLine,
  formatHubVramTooLowDesc,
  getHubItemBlockReason,
  getHubItemMinDiskMb,
  isHubItemLowVramWarning,
  type ModelHubFilter,
} from '../../services/modelHub';
import { formatMb } from '../../services/systemDoctor';
import { getUiText } from '../../i18n';

type SettingsUi = ReturnType<typeof getUiText>['settingsModal'];

const MODEL_HUB_FILTER_ORDER: ReadonlyArray<ModelHubFilter> = [
  'all',
  'tts',
  'stt',
  'avatar',
  'vision',
  'memory',
];

interface ModelHubPanelProps {
  t: SettingsUi;
  filter: ModelHubFilter;
  lang?: string;
  avatarMode?: string;
  ttsRoute?: string;
  onFilterChange?: (next: ModelHubFilter) => void;
  onOpenStorage?: () => void;
  onCatalogUpdated?: (catalog: ModelHubCatalogSnapshot) => void;
}

export interface SmartBundleCardProps {
  t: SettingsUi;
  lang?: string;
  avatarMode?: string;
  ttsRoute?: string;
  compact?: boolean;
  onOpenModelHub?: () => void;
}

export const SmartBundleCard: React.FC<SmartBundleCardProps> = ({
  t,
  lang,
  avatarMode,
  ttsRoute,
  compact = false,
  onOpenModelHub,
}) => {
  const hub = t.modelHub;
  const [monitorState, setMonitorState] = useState<ModelHubMonitorState>(() =>
    modelHubMonitor.getState(),
  );

  useEffect(() => {
    const unsub = modelHubMonitor.subscribe((next) => setMonitorState(next));
    void modelHubMonitor.refreshCatalog(false, {
      silent: Boolean(modelHubMonitor.getState().catalog),
      offlineMessage: hub.offlineError,
      params: { lang, avatarMode, ttsRoute },
    });
    return unsub;
  }, [lang, avatarMode, ttsRoute, hub.offlineError]);

  const { catalog, loading, jobsByItemId, bundleQueue } = monitorState;
  const bundle = catalog?.recommendation_bundle;
  const itemMetaMap = hub.items as Record<string, { title: string; desc: string } | undefined>;
  const itemsById = new Map((catalog?.items ?? []).map((it) => [it.id, it]));
  const anySingleJobBusy = Object.values(jobsByItemId).some((j) => j && !j.done);
  const queueActive = Boolean(bundleQueue?.active);
  const currentJob =
    queueActive && bundleQueue?.currentItemId
      ? jobsByItemId[bundleQueue.currentItemId] ?? null
      : null;

  if (loading && !catalog) {
    return (
      <div className="p-3 border border-orange-500/45 bg-orange-950/15 flex items-center gap-2 text-[11px] font-mono text-zinc-300">
        <Loader2 className="w-3.5 h-3.5 animate-spin text-orange-400" />
        <span>{hub.loading}</span>
      </div>
    );
  }

  if (!bundle) {
    return null;
  }

  const pendingCount = bundle.pending_item_ids.length;
  const currentItemTitle = bundleQueue?.currentItemId
    ? itemMetaMap[bundleQueue.currentItemId]?.title || bundleQueue.currentItemId
    : '';

  return (
    <div className="p-3.5 border border-orange-500/55 bg-gradient-to-br from-orange-950/25 via-zinc-950/90 to-black/90 space-y-2.5">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="space-y-1 min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-1.5">
            <Sparkles className="w-3.5 h-3.5 text-orange-400 shrink-0" />
            <span className="engraved-serif text-xs font-bold text-amber-100 tracking-wide">
              {hub.bundleTitle}
            </span>
            <span className="px-1.5 py-0.5 text-[9px] font-mono border border-orange-500/45 bg-black/60 text-orange-300 uppercase">
              {bundle.lang} · {bundle.hardware_envelope} · {bundle.avatar_mode}
            </span>
          </div>
          {!compact && (
            <p className="text-[11px] font-sans text-zinc-300 leading-snug">{hub.bundleDesc}</p>
          )}
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          {queueActive ? (
            <button
              type="button"
              onClick={() => void modelHubMonitor.cancelBundle()}
              className="px-2.5 py-1.5 border border-rose-500/60 bg-rose-950/40 text-rose-200 hover:bg-rose-900/50 text-[10px] font-mono font-bold inline-flex items-center gap-1"
            >
              <XCircle className="w-3 h-3" />
              <span>{hub.bundleCancelBtn}</span>
            </button>
          ) : bundle.all_installed ? (
            <span className="px-2.5 py-1 border border-emerald-500/50 bg-emerald-950/40 text-emerald-300 text-[10px] font-mono font-bold inline-flex items-center gap-1">
              <CheckCircle2 className="w-3 h-3" />
              <span>{hub.bundleAllInstalledBadge}</span>
            </span>
          ) : (
            <button
              type="button"
              disabled={anySingleJobBusy}
              onClick={() => void modelHubMonitor.startBundleInstall(bundle.pending_item_ids)}
              className="copper-capsule px-3 py-1.5 text-[10px] font-mono font-bold text-amber-100 hover:text-white inline-flex items-center gap-1.5 disabled:opacity-40"
            >
              <Download className="w-3 h-3 text-orange-400" />
              <span>
                {hub.bundleInstallBtn
                  .replace('{count}', String(pendingCount))
                  .replace('{size}', formatMb(bundle.pending_size_mb))}
              </span>
            </button>
          )}
          {onOpenModelHub && (
            <button
              type="button"
              onClick={onOpenModelHub}
              className="px-2 py-1.5 border border-amber-900/60 bg-black/60 text-zinc-300 hover:text-amber-100 hover:border-orange-400 text-[10px] font-mono inline-flex items-center gap-1"
            >
              <span>{hub.openHubBtn}</span>
              <ArrowRight className="w-3 h-3 text-orange-400" />
            </button>
          )}
        </div>
      </div>

      <div className="flex flex-wrap gap-1.5">
        {bundle.item_ids.map((id) => {
          const item = itemsById.get(id);
          const title = itemMetaMap[id]?.title || id;
          const isInstalled = Boolean(item?.installed);
          const isCurrent = queueActive && bundleQueue?.currentItemId === id;
          const failed = bundleQueue?.failedItems.some((f) => f.itemId === id);
          return (
            <span
              key={id}
              className={`px-2 py-0.5 border text-[10px] font-mono inline-flex items-center gap-1 ${
                isInstalled
                  ? 'border-emerald-500/45 bg-emerald-950/30 text-emerald-200'
                  : failed
                    ? 'border-rose-500/50 bg-rose-950/30 text-rose-200'
                    : isCurrent
                      ? 'border-orange-400 bg-orange-500/20 text-amber-100'
                      : 'border-amber-900/50 bg-black/65 text-zinc-300'
              }`}
            >
              {isInstalled ? (
                <CheckCircle2 className="w-2.5 h-2.5 text-emerald-400" />
              ) : isCurrent ? (
                <Loader2 className="w-2.5 h-2.5 animate-spin text-orange-400" />
              ) : failed ? (
                <AlertTriangle className="w-2.5 h-2.5 text-rose-400" />
              ) : null}
              <span>{title}</span>
              {item && <span className="text-zinc-500">~{formatMb(item.size_mb)}</span>}
            </span>
          );
        })}
      </div>

      {queueActive && bundleQueue && (
        <div className="space-y-1 pt-1" role="status" aria-live="polite">
          <div className="flex items-center justify-between gap-2 text-[10px] font-mono text-amber-200">
            <span className="inline-flex items-center gap-1.5 truncate">
              <Loader2 className="w-3 h-3 animate-spin text-orange-400 shrink-0" />
              <span className="truncate">
                {hub.bundleProgressLabel
                  .replace('{current}', String(bundleQueue.currentIndex))
                  .replace('{total}', String(bundleQueue.total))
                  .replace('{name}', currentItemTitle)}
              </span>
            </span>
            {currentJob && (
              <span className="text-zinc-400 shrink-0">{Math.round(currentJob.percent || 0)}%</span>
            )}
          </div>
          <div className="h-1.5 bg-zinc-900 border border-zinc-800 overflow-hidden">
            <div
              className="h-full bg-orange-400 transition-all duration-200"
              style={{
                width: `${Math.max(
                  5,
                  Math.min(
                    100,
                    Math.round(
                      (((bundleQueue.completed + (currentJob ? (currentJob.percent || 0) / 100 : 0)) /
                        Math.max(1, bundleQueue.total)) *
                        100),
                    ),
                  ),
                )}%`,
              }}
            />
          </div>
        </div>
      )}

      {!queueActive && bundleQueue && bundleQueue.failedItems.length > 0 && (
        <div
          role="alert"
          className="flex items-start gap-1.5 p-2 border border-amber-500/45 bg-amber-950/30 text-[10px] font-mono text-amber-200"
        >
          <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
          <span>
            {hub.bundlePartialFailWarn
              .replace('{failed}', String(bundleQueue.failedItems.length))
              .replace('{ok}', String(bundleQueue.succeededItemIds.length))}
          </span>
        </div>
      )}
    </div>
  );
};

export interface ModelHubShortcutProps {
  t: SettingsUi;
  filter: ModelHubFilter;
  onOpenModelHub?: (filter: ModelHubFilter) => void;
}

export const ModelHubShortcut: React.FC<ModelHubShortcutProps> = ({
  t,
  filter,
  onOpenModelHub,
}) => {
  const hub = t.modelHub;
  const [monitorState, setMonitorState] = useState<ModelHubMonitorState>(() =>
    modelHubMonitor.getState(),
  );

  useEffect(() => {
    const unsub = modelHubMonitor.subscribe((next) => setMonitorState(next));
    return unsub;
  }, []);

  const items = monitorState.catalog ? filterHubItems(monitorState.catalog.items, filter) : [];
  const installedCount = items.filter((i) => i.installed).length;
  const repairCount = items.filter((i) => i.needs_repair && !i.installed).length;
  const activeJob = items
    .map((i) => monitorState.jobsByItemId[i.id])
    .find((j) => j && !j.done);
  const categoryLabel =
    (hub.categoryLabels as Record<string, string> | undefined)?.[filter] || filter.toUpperCase();

  return (
    <div className="px-3 py-2 border border-amber-900/50 bg-black/55 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
      <div className="flex flex-wrap items-center gap-2 min-w-0">
        <Package className="w-3.5 h-3.5 text-orange-400 shrink-0" />
        <span className="text-amber-100 font-bold truncate">{hub.title}</span>
        <span className="px-1.5 py-0.5 border border-amber-900/50 bg-zinc-950 text-[9px] text-orange-300 uppercase">
          {categoryLabel}
        </span>
        {monitorState.catalog && items.length > 0 && (
          <span className="text-[10px] text-zinc-400">
            {hub.shortcutCountLabel
              .replace('{installed}', String(installedCount))
              .replace('{total}', String(items.length))}
          </span>
        )}
        {activeJob && (
          <span className="inline-flex items-center gap-1 text-[10px] text-sky-300">
            <Loader2 className="w-3 h-3 animate-spin" />
            <span>{Math.round(activeJob.percent || 0)}%</span>
          </span>
        )}
        {!activeJob && repairCount > 0 && (
          <span className="inline-flex items-center gap-1 text-[10px] text-amber-300">
            <Wrench className="w-3 h-3" />
            <span>{hub.repairNeededBadge}</span>
          </span>
        )}
      </div>

      {onOpenModelHub && (
        <button
          type="button"
          onClick={() => onOpenModelHub(filter)}
          className="px-2.5 py-1 border border-orange-500/55 bg-orange-500/15 hover:bg-orange-500/25 text-[10px] font-mono font-bold text-amber-100 inline-flex items-center gap-1 transition-colors shrink-0"
        >
          <span>{hub.openHubBtn}</span>
          <ArrowRight className="w-3 h-3 text-orange-400" />
        </button>
      )}
    </div>
  );
};

export const ModelHubPanel: React.FC<ModelHubPanelProps> = ({
  t,
  filter,
  lang,
  avatarMode,
  ttsRoute,
  onFilterChange,
  onOpenStorage,
  onCatalogUpdated,
}) => {
  const hub = t.modelHub;
  const [monitorState, setMonitorState] = useState<ModelHubMonitorState>(() => modelHubMonitor.getState());
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [localError, setLocalError] = useState<string | null>(null);
  const [mirrorExpanded, setMirrorExpanded] = useState(false);
  const [mirrorInput, setMirrorInput] = useState('');
  const [mirrorSaving, setMirrorSaving] = useState(false);
  const [mirrorError, setMirrorError] = useState<string | null>(null);
  const mountedRef = useRef(true);
  const onCatalogUpdatedRef = useRef(onCatalogUpdated);
  onCatalogUpdatedRef.current = onCatalogUpdated;
  const offlineErrorRef = useRef(hub.offlineError);
  offlineErrorRef.current = hub.offlineError;

  const { catalog, loading, jobsByItemId, bundleQueue, errorMsg: monitorError } = monitorState;
  const errorMsg = localError || monitorError;

  const loadCatalog = useCallback(
    async (force = false) => {
      setLocalError(null);
      await modelHubMonitor.refreshCatalog(force, {
        offlineMessage: offlineErrorRef.current,
        params: { lang, avatarMode, ttsRoute },
      });
    },
    [lang, avatarMode, ttsRoute],
  );

  useEffect(() => {
    mountedRef.current = true;
    const unsubState = modelHubMonitor.subscribe((next) => {
      if (mountedRef.current) setMonitorState(next);
    });
    const unsubCatalog = modelHubMonitor.onCatalogUpdated((data) => {
      if (mountedRef.current) onCatalogUpdatedRef.current?.(data);
    });
    // Rehydrate active jobs + SSE snapshot immediately on modal reopen or tab switch
    void loadCatalog(false);
    return () => {
      mountedRef.current = false;
      unsubState();
      unsubCatalog();
    };
  }, [loadCatalog]);

  useEffect(() => {
    setMirrorInput(catalog?.hf_endpoint || '');
  }, [catalog?.hf_endpoint]);

  const handleSaveMirror = async (nextEndpoint: string | null) => {
    setMirrorSaving(true);
    setMirrorError(null);
    try {
      const cleaned = nextEndpoint && nextEndpoint.trim() ? nextEndpoint.trim() : null;
      await modelHubMonitor.updateMirror(cleaned);
    } catch (err: any) {
      if (mountedRef.current) {
        setMirrorError(err?.message || hub.stages.error);
      }
    } finally {
      if (mountedRef.current) setMirrorSaving(false);
    }
  };

  const handleInstall = async (item: ModelHubItem, repair = false) => {
    setLocalError(null);
    setConfirmDeleteId(null);
    try {
      await modelHubMonitor.startInstall(item, repair);
    } catch (err: any) {
      if (!mountedRef.current) return;
      setLocalError(err?.message || hub.stages.error);
    }
  };

  const handleCancel = async (jobId: string) => {
    await modelHubMonitor.cancelJob(jobId);
  };

  const handleConfirmDelete = async (itemId: string) => {
    setDeletingId(itemId);
    setLocalError(null);
    try {
      await modelHubMonitor.deleteWeights(itemId);
      if (!mountedRef.current) return;
      setConfirmDeleteId(null);
    } catch (err: any) {
      if (!mountedRef.current) return;
      setLocalError(err?.message || hub.stages.error);
    } finally {
      if (mountedRef.current) setDeletingId(null);
    }
  };

  const visibleItems = catalog ? filterHubItems(catalog.items, filter) : [];
  const itemMetaMap = hub.items as Record<string, { title: string; desc: string } | undefined>;
  const anyJobBusy =
    Boolean(bundleQueue?.active) || Object.values(jobsByItemId).some((j) => j && !j.done);

  const nonExperimentalItems = visibleItems.filter((i) => !i.experimental);
  const experimentalItems = visibleItems.filter((i) => Boolean(i.experimental));
  const level2Items = nonExperimentalItems.filter(
    (i) => i.ux_tier === 'optional' || i.ux_tier === 'gpu_upgrade',
  );

  const renderItemCard = (item: ModelHubItem) => {
    const copy = itemMetaMap[item.id];
    const title = copy?.title || item.id;
    const desc = copy?.desc || '';
    const itemJob = jobsByItemId[item.id] ?? null;
    const isJobForItem = Boolean(itemJob);
    const isBusy = Boolean(itemJob && !itemJob.done);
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
              {item.ux_tier === 'gpu_upgrade' && (
                <span className="px-1.5 py-0.5 text-[9px] font-mono border border-violet-500/50 bg-violet-950/35 text-violet-200">
                  {hub.level2GpuBadge}
                </span>
              )}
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
            {isBusy && itemJob ? (
              <button
                type="button"
                onClick={() => void handleCancel(itemJob.job_id)}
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
              {formatHubVramTooLowDesc(
                hub.gpuVramTooLowDesc,
                gpu?.vram_total_mb,
                item.min_vram_mb,
                title,
              )}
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

        {isJobForItem && itemJob && (
          <div className="space-y-1 pt-1" role="status" aria-live="polite">
            <div className="flex items-center justify-between gap-2 text-[10px] font-mono text-amber-200">
              <span className="inline-flex items-center gap-1.5 truncate">
                {!itemJob.done && <Loader2 className="w-3 h-3 animate-spin text-orange-400 shrink-0" />}
                <span className="truncate">
                  {formatHubProgressLine(itemJob, hub.stages)}
                </span>
              </span>
              {itemJob.message && !itemJob.error && (
                <span className="text-zinc-400 truncate max-w-[45%]">{itemJob.message}</span>
              )}
            </div>
            <div className="h-1.5 bg-zinc-900 border border-zinc-800 overflow-hidden">
              <div
                className={`h-full transition-all duration-200 ${
                  itemJob.stage === 'error'
                    ? 'bg-rose-500'
                    : itemJob.stage === 'done'
                      ? 'bg-emerald-400'
                      : 'bg-orange-400'
                }`}
                style={{ width: `${Math.max(4, Math.min(100, itemJob.percent))}%` }}
              />
            </div>
          </div>
        )}
      </div>
    );
  };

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

      {onFilterChange && (
        <div
          role="tablist"
          aria-label={hub.categoryFilterAria}
          className="flex flex-wrap items-center gap-1.5 font-mono text-[10px]"
        >
          {MODEL_HUB_FILTER_ORDER.map((cat) => {
            const selected = filter === cat;
            const catItems = catalog ? filterHubItems(catalog.items, cat) : [];
            const catInstalled = catItems.filter((i) => i.installed).length;
            const catLabel =
              (hub.categoryLabels as Record<string, string> | undefined)?.[cat] || cat.toUpperCase();
            return (
              <button
                key={cat}
                type="button"
                role="tab"
                aria-selected={selected}
                onClick={() => onFilterChange(cat)}
                className={`px-2.5 py-1 border transition-colors inline-flex items-center gap-1.5 ${
                  selected
                    ? 'border-orange-400 bg-orange-500/20 text-amber-100 font-bold'
                    : 'border-amber-900/45 bg-black/55 text-zinc-400 hover:text-zinc-200 hover:border-amber-700/60'
                }`}
              >
                <span>{catLabel}</span>
                {catalog && catItems.length > 0 && (
                  <span className={selected ? 'text-orange-300' : 'text-zinc-500'}>
                    {catInstalled}/{catItems.length}
                  </span>
                )}
              </button>
            );
          })}
        </div>
      )}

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

      {catalog && (
        <div className="border border-zinc-800 bg-zinc-950/90 text-[10px] font-mono">
          <button
            type="button"
            onClick={() => {
              setMirrorExpanded((v) => !v);
              setMirrorError(null);
            }}
            aria-expanded={mirrorExpanded}
            className="w-full flex flex-wrap items-center justify-between gap-2 px-2.5 py-1.5 text-zinc-300 hover:text-amber-100"
          >
            <span className="inline-flex items-center gap-1.5 min-w-0 truncate">
              <Globe className="w-3 h-3 text-orange-400 shrink-0" />
              <span className="text-amber-200/90 shrink-0">{hub.mirrorLabel}:</span>
              <span className="truncate text-zinc-200">
                {catalog.hf_endpoint_source === 'env_invalid'
                  ? hub.mirrorEnvInvalidBadge
                  : catalog.hf_endpoint || hub.mirrorOfficialLabel}
              </span>
            </span>
            <span className="inline-flex items-center gap-1.5 shrink-0">
              <span className="px-1.5 py-0.5 border border-emerald-500/40 bg-emerald-950/30 text-emerald-300 inline-flex items-center gap-1 text-[9px]">
                <ShieldCheck className="w-2.5 h-2.5" />
                <span>{hub.mirrorShaBadge}</span>
              </span>
              {mirrorExpanded ? (
                <ChevronUp className="w-3 h-3 text-zinc-400" />
              ) : (
                <ChevronDown className="w-3 h-3 text-zinc-400" />
              )}
            </span>
          </button>

          {mirrorExpanded && (
            <div className="px-2.5 pb-2.5 pt-1.5 border-t border-zinc-800/80 space-y-2 font-sans">
              <p className="text-[10px] text-zinc-400 leading-snug">{hub.mirrorDesc}</p>

              {(catalog.hf_endpoint_source === 'env' || catalog.hf_endpoint_source === 'env_invalid') && (
                <div className="flex items-start gap-1.5 p-2 border border-amber-500/50 bg-amber-950/30 text-amber-200 text-[10px]">
                  <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
                  <span>
                    {catalog.hf_endpoint_source === 'env_invalid'
                      ? hub.mirrorEnvInvalidNotice
                      : hub.mirrorEnvLockedNotice}
                  </span>
                </div>
              )}

              <div className="flex flex-wrap items-center gap-1.5 font-mono">
                <button
                  type="button"
                  disabled={
                    mirrorSaving ||
                    catalog.hf_endpoint_source === 'env' ||
                    catalog.hf_endpoint_source === 'env_invalid'
                  }
                  onClick={() => void handleSaveMirror(null)}
                  className={`px-2 py-1 border text-[10px] transition-colors disabled:opacity-40 ${
                    !catalog.hf_endpoint && catalog.hf_endpoint_source === 'default'
                      ? 'border-orange-400 bg-orange-500/20 text-amber-100'
                      : 'border-zinc-700 bg-black/70 text-zinc-300 hover:border-amber-700'
                  }`}
                >
                  {hub.mirrorPresetOfficial}
                </button>
                <button
                  type="button"
                  disabled={
                    mirrorSaving ||
                    catalog.hf_endpoint_source === 'env' ||
                    catalog.hf_endpoint_source === 'env_invalid'
                  }
                  onClick={() => void handleSaveMirror('https://hf-mirror.com')}
                  className={`px-2 py-1 border text-[10px] transition-colors disabled:opacity-40 ${
                    catalog.hf_endpoint === 'https://hf-mirror.com'
                      ? 'border-orange-400 bg-orange-500/20 text-amber-100'
                      : 'border-zinc-700 bg-black/70 text-zinc-300 hover:border-amber-700'
                  }`}
                >
                  {hub.mirrorPresetCn}
                </button>
              </div>

              <div className="flex items-center gap-1.5 font-mono">
                <input
                  type="url"
                  value={mirrorInput}
                  disabled={
                    mirrorSaving ||
                    catalog.hf_endpoint_source === 'env' ||
                    catalog.hf_endpoint_source === 'env_invalid'
                  }
                  onChange={(e) => setMirrorInput(e.target.value)}
                  placeholder={hub.mirrorPlaceholder}
                  className="flex-1 min-w-0 px-2 py-1 bg-black/80 border border-zinc-700 text-[10px] text-amber-100 placeholder:text-zinc-500 focus:outline-none focus:border-orange-400 disabled:opacity-40"
                />
                <button
                  type="button"
                  disabled={
                    mirrorSaving ||
                    catalog.hf_endpoint_source === 'env' ||
                    catalog.hf_endpoint_source === 'env_invalid'
                  }
                  onClick={() => void handleSaveMirror(mirrorInput)}
                  className="px-2.5 py-1 border border-orange-500/60 bg-orange-500/15 hover:bg-orange-500/25 text-amber-100 text-[10px] font-bold disabled:opacity-40"
                >
                  {mirrorSaving ? '...' : hub.mirrorSaveBtn}
                </button>
              </div>

              {mirrorError && (
                <div role="alert" className="text-[10px] text-rose-300 font-mono break-words">
                  {mirrorError}
                </div>
              )}
            </div>
          )}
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
      ) : filter === 'all' ? (
        <div className="space-y-3">
          {/* Level 1: 1-Click Smart Bundle Card */}
          <SmartBundleCard t={t} lang={lang} avatarMode={avatarMode} ttsRoute={ttsRoute} />

          {/* Level 2: Just-in-Time Optionals & GPU Upgrades */}
          {level2Items.length > 0 && (
            <div className="space-y-2">
              <div className="text-[10px] font-mono uppercase tracking-wider text-amber-200/80 border-b border-amber-900/35 pb-1">
                {hub.level2Heading}
              </div>
              <div className="space-y-2">{level2Items.map(renderItemCard)}</div>
            </div>
          )}

          {/* Level 3: Collapsed Full Catalog Accordion */}
          {nonExperimentalItems.length > 0 && (
            <details className="border border-amber-900/45 bg-black/45 px-3 py-2">
              <summary className="cursor-pointer text-[11px] font-mono font-bold text-zinc-300 hover:text-amber-100 select-none">
                {hub.level3CatalogSummary.replace('{count}', String(nonExperimentalItems.length))}
              </summary>
              <div className="space-y-2 pt-2.5">{nonExperimentalItems.map(renderItemCard)}</div>
            </details>
          )}

          {/* Isolated Experimental Section (Off by Default) */}
          {experimentalItems.length > 0 && (
            <details className="border border-zinc-700/70 bg-zinc-950/70 px-3 py-2">
              <summary className="cursor-pointer text-[11px] font-mono text-zinc-400 hover:text-amber-200 select-none">
                {hub.experimentalSummary.replace('{count}', String(experimentalItems.length))}
              </summary>
              <p className="text-[10px] font-sans text-zinc-400 pt-1.5 pb-2">{hub.experimentalHint}</p>
              <div className="space-y-2">{experimentalItems.map(renderItemCard)}</div>
            </details>
          )}
        </div>
      ) : (
        <div className="space-y-2.5">
          {nonExperimentalItems.map(renderItemCard)}
          {experimentalItems.length > 0 && (
            <details className="border border-zinc-700/70 bg-zinc-950/70 px-3 py-2">
              <summary className="cursor-pointer text-[11px] font-mono text-zinc-400 hover:text-amber-200 select-none">
                {hub.experimentalSummary.replace('{count}', String(experimentalItems.length))}
              </summary>
              <p className="text-[10px] font-sans text-zinc-400 pt-1.5 pb-2">{hub.experimentalHint}</p>
              <div className="space-y-2">{experimentalItems.map(renderItemCard)}</div>
            </details>
          )}
        </div>
      )}
    </div>
  );
};
