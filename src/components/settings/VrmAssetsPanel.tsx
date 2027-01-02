import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Box,
  CheckCircle2,
  ExternalLink,
  Film,
  Loader2,
  Play,
  Scale,
  ShieldCheck,
  Trash2,
  Upload,
} from 'lucide-react';
import { getUiText } from '../../i18n';
import {
  BackendService,
  type VrmaSlotTagOption,
  type VrmAssetsStatusSnapshot,
  type VrmModelInspection,
} from '../../services/backendService';
import {
  classifyVrmaClipSlot,
  inferVrmaRegionMask,
  VRMA_ONESHOT_EVENT,
} from '../../services/avatar/vrmaStateMachine';

type SettingsUi = ReturnType<typeof getUiText>['settingsModal'];

interface VrmAssetsPanelProps {
  t: SettingsUi;
  onVrmUpdated?: (status: VrmAssetsStatusSnapshot) => void;
}

const VRMA_SLOT_OPTIONS: readonly VrmaSlotTagOption[] = [
  'auto',
  'idle',
  'listening',
  'thinking',
  'speaking',
  'happy',
  'tsundere',
  'crossed_arms',
];

function formatMb(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return '0 MB';
  return bytes >= 1024 * 1024
    ? `${(bytes / (1024 * 1024)).toFixed(1)} MB`
    : `${Math.max(1, Math.round(bytes / 1024))} KB`;
}

function formatTris(tris: number): string {
  if (!Number.isFinite(tris) || tris <= 0) return '0';
  return tris >= 1000 ? `${(tris / 1000).toFixed(1)}k` : String(tris);
}

function isSafeHttpUrl(url: string | null | undefined): url is string {
  return typeof url === 'string' && /^https?:\/\//i.test(url.trim());
}

const VRMA_AUTO_MODE_STORAGE_KEY = 'amadeus_vrma_auto_mode';
const VRMA_AUTO_MODE_EVENT = 'amadeus:vrma-mode-changed';

export const VrmAssetsPanel: React.FC<VrmAssetsPanelProps> = ({ t, onVrmUpdated }) => {
  const ds = t.displaySec;
  const [status, setStatus] = useState<VrmAssetsStatusSnapshot | null>(null);
  const [vrmaAutoMode, setVrmaAutoMode] = useState<boolean>(() => {
    try {
      return localStorage.getItem(VRMA_AUTO_MODE_STORAGE_KEY) === 'true';
    } catch {
      return false;
    }
  });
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

  const activeModel = useMemo(
    () => status?.models.find((m) => m.id === status.active_model_id) ?? null,
    [status],
  );
  const activeInspection: VrmModelInspection | null = activeModel?.inspection ?? null;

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

  const setAutoMode = (enabled: boolean) => {
    setVrmaAutoMode(enabled);
    try {
      localStorage.setItem(VRMA_AUTO_MODE_STORAGE_KEY, String(enabled));
    } catch {}
    window.dispatchEvent(new Event(VRMA_AUTO_MODE_EVENT));
  };

  const handleSelectAnimation = async (animationId: string | null, autoStateMachine = false) => {
    setBusy(true);
    setErrorMsg(null);
    setAutoMode(animationId === null ? autoStateMachine : false);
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

  const handleChangeClipSlot = async (clipId: string, nextSlot: VrmaSlotTagOption) => {
    setBusy(true);
    setErrorMsg(null);
    try {
      const next = await BackendService.setVrmaClipTag(clipId, nextSlot);
      setStatus(next);
      onVrmUpdatedRef.current?.(next);
    } catch (err: unknown) {
      setErrorMsg(err instanceof Error ? err.message : 'Failed updating VRMA slot tag.');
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

      {/* Mandatory WIP Notice preserved in v0.9.5 */}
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
              const specBadge =
                item.inspection?.spec_version === '1.0'
                  ? '1.0'
                  : item.inspection?.spec_version === '0.0'
                    ? '0.0'
                    : null;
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
                    {specBadge && (
                      <span className="px-1 py-0.2 border border-amber-700/50 bg-black/70 text-[9px] text-amber-300 shrink-0">
                        VRM {specBadge}
                      </span>
                    )}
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

      {/* Active Avatar Inspection Card (Spec, ARKit-52, Budget Meter, Creator License Reader) */}
      {activeModel && (
        <div className="p-3 border border-amber-900/55 bg-zinc-950/85 space-y-2.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="engraved-label text-[10px] flex items-center gap-1.5">
              <ShieldCheck className="w-3.5 h-3.5 text-orange-400" />
              <span>{ds.vrmInspectTitle}</span>
            </span>
            {activeInspection && (
              <div className="flex flex-wrap items-center gap-1.5 font-mono text-[10px]">
                <span className="px-1.5 py-0.5 border border-orange-500/50 bg-orange-950/35 text-amber-200 font-bold">
                  {activeInspection.spec_version === '1.0'
                    ? 'VRM 1.0'
                    : activeInspection.spec_version === '0.0'
                      ? 'VRM 0.0'
                      : 'VRM ?'}
                </span>
                <span
                  className={`px-1.5 py-0.5 border font-bold ${
                    activeInspection.arkit52.matched_count >= 50
                      ? 'border-emerald-500/55 bg-emerald-950/35 text-emerald-300'
                      : activeInspection.arkit52.has_arkit
                        ? 'border-amber-500/55 bg-amber-950/35 text-amber-200'
                        : 'border-zinc-700 bg-zinc-900/70 text-zinc-400'
                  }`}
                >
                  {ds.vrmInspectArkitLabel} ({activeInspection.arkit52.matched_count}/{activeInspection.arkit52.total})
                </span>
                <span
                  className={`px-1.5 py-0.5 border font-bold ${
                    activeInspection.budget.overall_status === 'warn'
                      ? 'border-amber-500/60 bg-amber-950/40 text-amber-200'
                      : 'border-emerald-500/50 bg-emerald-950/30 text-emerald-300'
                  }`}
                >
                  {activeInspection.budget.overall_status === 'warn'
                    ? ds.vrmInspectBudgetWarn
                    : ds.vrmInspectBudgetOk}
                </span>
              </div>
            )}
          </div>

          {!activeInspection ? (
            <p className="text-[11px] font-sans text-zinc-500">{ds.vrmInspectUnavailable}</p>
          ) : (
            <>
              {/* Geometry & SpringBone Budget Meter */}
              <div className="space-y-1.5">
                <span className="text-[9px] font-mono text-zinc-500 uppercase tracking-wider block">
                  {ds.vrmInspectBudgetLabel}
                </span>
                <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 font-mono text-[10px]">
                  {(
                    [
                      {
                        label: ds.vrmInspectTrisLabel,
                        value: formatTris(activeInspection.budget.triangles),
                        target: '25k–55k',
                        status: activeInspection.budget.triangles_status,
                      },
                      {
                        label: ds.vrmInspectMatsLabel,
                        value: String(activeInspection.budget.materials),
                        target: '4–8',
                        status: activeInspection.budget.materials_status,
                      },
                      {
                        label: ds.vrmInspectSpringLabel,
                        value: String(activeInspection.budget.spring_bones),
                        target: '60–120',
                        status: activeInspection.budget.spring_bones_status,
                      },
                    ] as const
                  ).map((metric) => {
                    const warn = metric.status === 'warn';
                    return (
                      <div
                        key={metric.label}
                        className={`px-2.5 py-1.5 border ${
                          warn
                            ? 'border-amber-500/60 bg-amber-950/30 text-amber-200'
                            : 'border-amber-900/40 bg-black/60 text-zinc-200'
                        }`}
                      >
                        <div className="flex items-center justify-between gap-1 text-[9px] text-zinc-400">
                          <span>{metric.label}</span>
                          <span className={warn ? 'text-amber-300 font-bold' : 'text-emerald-400'}>
                            {warn ? 'WARN' : 'OK'}
                          </span>
                        </div>
                        <div className="flex items-baseline justify-between gap-1 mt-0.5">
                          <span className="text-xs font-bold">{metric.value}</span>
                          <span className="text-[9px] text-zinc-500">{metric.target}</span>
                        </div>
                      </div>
                    );
                  })}
                </div>
                {activeInspection.budget.overall_status === 'warn' && (
                  <p className="text-[10px] font-sans text-amber-300/90 leading-snug flex items-start gap-1.5">
                    <AlertTriangle className="w-3 h-3 text-amber-400 shrink-0 mt-0.5" />
                    <span>{ds.vrmInspectBudgetAlert}</span>
                  </p>
                )}
              </div>

              {/* Partial ARKit missing keys preview */}
              {activeInspection.arkit52.matched_count > 0 &&
                activeInspection.arkit52.missing_keys.length > 0 && (
                  <p className="text-[10px] font-mono text-zinc-400 leading-snug">
                    <span className="text-zinc-500">{ds.vrmInspectArkitMissing} </span>
                    {activeInspection.arkit52.missing_keys.slice(0, 8).join(', ')}
                    {activeInspection.arkit52.missing_keys.length > 8
                      ? ` (+${activeInspection.arkit52.missing_keys.length - 8})`
                      : ''}
                  </p>
                )}

              {/* Collapsible Creator License Reader */}
              <details className="border border-amber-900/35 bg-black/50 group">
                <summary className="px-2.5 py-1.5 cursor-pointer select-none flex items-center justify-between gap-2 text-[10px] font-mono text-amber-200/90 hover:text-white">
                  <span className="inline-flex items-center gap-1.5">
                    <Scale className="w-3 h-3 text-orange-400 shrink-0" />
                    <span>
                      {ds.vrmInspectLicenseTitle}
                      {activeInspection.license.title ? ` — ${activeInspection.license.title}` : ''}
                    </span>
                  </span>
                  <span className="text-zinc-500 group-open:rotate-180 transition-transform">▾</span>
                </summary>
                <div className="px-2.5 py-2 border-t border-amber-900/25 space-y-1 text-[10px] font-mono text-zinc-300">
                  {activeInspection.license.authors.length === 0 &&
                  !activeInspection.license.license_name &&
                  !activeInspection.license.commercial_usage &&
                  !activeInspection.license.license_url ? (
                    <p className="text-zinc-500 font-sans">{ds.vrmInspectLicenseEmpty}</p>
                  ) : (
                    <>
                      {activeInspection.license.authors.length > 0 && (
                        <div>
                          <span className="text-zinc-500">{ds.vrmInspectLicenseAuthor}: </span>
                          <span>{activeInspection.license.authors.join(', ')}</span>
                          {activeInspection.license.version && (
                            <span className="text-zinc-500"> (v{activeInspection.license.version})</span>
                          )}
                        </div>
                      )}
                      {activeInspection.license.license_name && (
                        <div>
                          <span className="text-zinc-500">{ds.vrmInspectLicenseName}: </span>
                          <span>{activeInspection.license.license_name}</span>
                        </div>
                      )}
                      {activeInspection.license.commercial_usage && (
                        <div>
                          <span className="text-zinc-500">{ds.vrmInspectLicenseCommercial}: </span>
                          <span>{activeInspection.license.commercial_usage}</span>
                        </div>
                      )}
                      {activeInspection.license.credit_notation && (
                        <div>
                          <span className="text-zinc-500">{ds.vrmInspectLicenseCredit}: </span>
                          <span>{activeInspection.license.credit_notation}</span>
                        </div>
                      )}
                      {activeInspection.license.redistribution && (
                        <div>
                          <span className="text-zinc-500">{ds.vrmInspectLicenseRedist}: </span>
                          <span>{activeInspection.license.redistribution}</span>
                        </div>
                      )}
                      {activeInspection.license.modification && (
                        <div>
                          <span className="text-zinc-500">{ds.vrmInspectLicenseMod}: </span>
                          <span>{activeInspection.license.modification}</span>
                        </div>
                      )}
                      {activeInspection.license.license_url && (
                        <div>
                          {isSafeHttpUrl(activeInspection.license.license_url) ? (
                            <a
                              href={activeInspection.license.license_url}
                              target="_blank"
                              rel="noopener noreferrer"
                              className="text-orange-300 hover:text-amber-200 underline inline-flex items-center gap-1"
                            >
                              <span>{ds.vrmInspectLicenseUrl}</span>
                              <ExternalLink className="w-2.5 h-2.5" />
                            </a>
                          ) : (
                            <span className="text-zinc-400 break-all">
                              {activeInspection.license.license_url}
                            </span>
                          )}
                        </div>
                      )}
                    </>
                  )}
                </div>
              </details>
            </>
          )}
        </div>
      )}

      {/* Animations (.vrma) & State Machine Slot Mapping */}
      <div className="space-y-2 pt-2 border-t border-amber-900/30">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="engraved-label block text-[10px]">{ds.vrmaClipsLabel}</span>
          <div className="flex flex-wrap gap-1.5">
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleSelectAnimation(null, false)}
              className={`px-2.5 py-1 border font-mono text-[10px] transition-colors ${
                !status?.active_animation_id && !vrmaAutoMode
                  ? 'border-orange-400 bg-orange-500/20 text-amber-100 font-bold'
                  : 'border-amber-900/40 bg-black/50 text-zinc-400 hover:text-zinc-200'
              }`}
            >
              {ds.vrmaProceduralIdle}
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => void handleSelectAnimation(null, true)}
              className={`px-2.5 py-1 border font-mono text-[10px] transition-colors ${
                !status?.active_animation_id && vrmaAutoMode
                  ? 'border-orange-400 bg-orange-500/20 text-amber-100 font-bold'
                  : 'border-amber-900/40 bg-black/50 text-zinc-400 hover:text-zinc-200'
              }`}
            >
              {ds.vrmaAutoStates}
            </button>
          </div>
        </div>

        <p className="text-[10px] font-sans text-zinc-500 leading-snug">{ds.vrmaFallbackHint}</p>

        {(status?.animations || []).length > 0 && (
          <div className="space-y-1.5">
            {(status?.animations || []).map((clip) => {
              const active = status?.active_animation_id === clip.id;
              const currentSlot: VrmaSlotTagOption = clip.slot_tag ?? 'auto';
              const inferredSlot = classifyVrmaClipSlot(clip.display_name, null);
              return (
                <div
                  key={clip.id}
                  className={`flex flex-wrap sm:flex-nowrap items-center justify-between gap-2 px-2 py-1.5 border font-mono text-[10px] ${
                    active
                      ? 'border-orange-400 bg-orange-500/15 text-amber-100'
                      : 'border-amber-900/40 bg-black/50 text-zinc-300'
                  }`}
                >
                  <button
                    type="button"
                    disabled={busy}
                    onClick={() => void handleSelectAnimation(clip.id)}
                    className="flex-1 min-w-0 text-left flex items-center gap-1.5 hover:text-white"
                    title={clip.display_name}
                  >
                    {active && <CheckCircle2 className="w-3 h-3 text-orange-400 shrink-0" />}
                    <span className="truncate font-bold">{clip.display_name}</span>
                  </button>

                  <div className="flex items-center gap-1.5 shrink-0">
                    <label className="inline-flex items-center gap-1 text-[9px] text-zinc-400">
                      <span>{ds.vrmaSlotLabel}</span>
                      <select
                        disabled={busy}
                        value={currentSlot}
                        aria-label={`${ds.vrmaSlotLabel} ${clip.display_name}`}
                        onChange={(e) =>
                          void handleChangeClipSlot(clip.id, e.target.value as VrmaSlotTagOption)
                        }
                        className="bg-black/85 border border-amber-900/60 text-amber-100 text-[10px] font-mono px-1.5 py-0.5 focus:outline-none focus:border-orange-400"
                      >
                        {VRMA_SLOT_OPTIONS.map((slotOpt) => {
                          const baseLabel = ds.vrmaSlots[slotOpt];
                          const label =
                            slotOpt === 'auto' && inferredSlot
                              ? `${baseLabel} (${ds.vrmaSlots[inferredSlot]})`
                              : baseLabel;
                          return (
                            <option key={slotOpt} value={slotOpt}>
                              {label}
                            </option>
                          );
                        })}
                      </select>
                    </label>

                    {inferVrmaRegionMask(clip.display_name).includes('oneShot') && (
                      <button
                        type="button"
                        disabled={busy}
                        onClick={() =>
                          window.dispatchEvent(
                            new CustomEvent(VRMA_ONESHOT_EVENT, { detail: { clipId: clip.id } }),
                          )
                        }
                        title="Test one-shot over IK"
                        aria-label={`Play one-shot ${clip.display_name}`}
                        className="p-1 text-zinc-400 hover:text-orange-300 transition-colors"
                      >
                        <Play className="w-3 h-3" />
                      </button>
                    )}

                    <button
                      type="button"
                      disabled={busy}
                      onClick={() => void handleDelete('animations', clip.id)}
                      aria-label={`Remove ${clip.display_name}`}
                      className="p-1 text-zinc-500 hover:text-rose-400 transition-colors"
                    >
                      <Trash2 className="w-3 h-3" />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
};
