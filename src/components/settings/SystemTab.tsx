import React, { useEffect, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  Check,
  CheckCircle2,
  Copy,
  Cpu,
  Download,
  ExternalLink,
  FolderOpen,
  HardDrive,
  Layers,
  Loader2,
  ShieldCheck,
  Sparkles,
  Upload,
  Zap,
} from 'lucide-react';
import {
  AffectState,
  BackendMetricsSnapshot,
  ClientTurnTelemetry,
  LLMFallbackSettings,
  McpToolsSnapshot,
  SettingsSectionId,
  VoiceEngineStatus,
  VoiceSettings,
} from '../../types/amadeus';
import {
  BackendHealth,
  BackendService,
  type SetupStatusSnapshot,
} from '../../services/backendService';
import { CORE_BLOCK_KEYS } from '../memory/CoreMemoryTab';
import {
  formatDoctorCheckDetail,
  formatDoctorCheckLabel,
  formatMb,
  formatVoiceTierLabel,
  type DoctorLocaleStrings,
} from '../../services/systemDoctor';
import { getUiText } from '../../i18n';
import type { DesktopUpdateState } from '../../types/desktop';
import { DesktopLogViewer } from './DesktopLogViewer';

type SettingsUi = ReturnType<typeof getUiText>['settingsModal'];

interface SystemTabProps {
  t: SettingsUi;
  voiceSettings: VoiceSettings;
  llmSettings?: LLMFallbackSettings;
  onSaveLlmSettings?: (settings: LLMFallbackSettings) => void;
  lastTurnTelemetry?: ClientTurnTelemetry | null;
  turnTelemetryHistory: ClientTurnTelemetry[];
  backendMetrics: BackendMetricsSnapshot | null;
  diagHealth: BackendHealth | null;
  diagVoice: VoiceEngineStatus | null;
  diagTools: McpToolsSnapshot | null;
  setupStatus: SetupStatusSnapshot | null;
  onSetupStatusChange: (next: SetupStatusSnapshot) => void;
  localAffect: AffectState | null;
  isRunningDiag: boolean;
  handleRunDiagnostics: (force?: boolean) => void;
  handleResetMetrics: () => void;
  isResettingAffect: boolean;
  handleResetAffectPad: () => void;
  affectResetNotice: string | null;
  tempApiKey: string;
  tempSttKey: string;
  effectiveServerProvider: string;
  setActiveSection: (sec: SettingsSectionId) => void;
  onReopenOnboarding?: () => void;
}

export const SystemTab: React.FC<SystemTabProps> = ({
  t,
  voiceSettings,
  llmSettings,
  onSaveLlmSettings,
  lastTurnTelemetry,
  turnTelemetryHistory,
  backendMetrics,
  diagHealth,
  diagVoice,
  diagTools,
  setupStatus,
  onSetupStatusChange,
  localAffect,
  isRunningDiag,
  handleRunDiagnostics,
  handleResetMetrics,
  isResettingAffect,
  handleResetAffectPad,
  affectResetNotice,
  tempApiKey,
  tempSttKey,
  effectiveServerProvider,
  setActiveSection,
  onReopenOnboarding,
}) => {
  const [weightsDirDraft, setWeightsDirDraft] = useState<string>(
    setupStatus?.storage.weights_dir.path ?? '',
  );
  const [savingStorage, setSavingStorage] = useState(false);
  const [storageNotice, setStorageNotice] = useState<{ ok: boolean; text: string } | null>(null);
  const [pendingRestoreFile, setPendingRestoreFile] = useState<File | null>(null);
  const [restoring, setRestoring] = useState(false);
  const [restoreNotice, setRestoreNotice] = useState<{ ok: boolean; text: string } | null>(null);
  const restoreInputRef = useRef<HTMLInputElement | null>(null);
  const [mcpSrvCfg, setMcpSrvCfg] = useState<{
    enabled: boolean;
    allow_speak_alert: boolean;
    allow_set_mood: boolean;
    allow_remember_fact: boolean;
    allow_lab_notes: boolean;
  } | null>(null);
  const [mcpSrvSnippet, setMcpSrvSnippet] = useState<string>('');
  const [mcpSrvSdkVer, setMcpSrvSdkVer] = useState<string>('');
  const [mcpSrvSaving, setMcpSrvSaving] = useState(false);
  const [mcpSnippetCopied, setMcpSnippetCopied] = useState(false);

  useEffect(() => {
    let active = true;
    void BackendService.getMcpServerConfig().then((res) => {
      if (!active || !res) return;
      setMcpSrvCfg(res.config);
      setMcpSrvSdkVer(res.sdkVersion || '');
      setMcpSrvSnippet(JSON.stringify(res.clientSnippet, null, 2));
    });
    return () => {
      active = false;
    };
  }, [diagHealth?.status]);

  const desktopBridge = typeof window !== 'undefined' ? window.amadeusDesktop : undefined;
  const [systemSubTab, setSystemSubTab] = useState<'general' | 'telemetry'>('general');
  const [updateState, setUpdateState] = useState<DesktopUpdateState | null>(null);
  const doctorAlertCount = setupStatus?.doctor
    ? setupStatus.doctor.filter((chk) => chk.status !== 'ok').length
    : 0;
  const healthVerMatch = diagHealth?.system?.match(/v(\d+\.\d+\.\d+[^\s]*)/i);
  const currentAppVersion =
    updateState?.currentVersion ||
    desktopBridge?.appVersion ||
    healthVerMatch?.[1] ||
    (typeof __APP_VERSION__ === 'string' && __APP_VERSION__ ? __APP_VERSION__ : '0.0.0');
  const RELEASES_URL = 'https://github.com/lucca3447/OpenAmadeus/releases';

  useEffect(() => {
    if (!desktopBridge?.getUpdateState || !desktopBridge?.onUpdateState) return;
    let active = true;
    const unsub = desktopBridge.onUpdateState((next) => {
      if (active && next) setUpdateState(next);
    });
    void desktopBridge.getUpdateState().then((initial) => {
      if (active && initial) setUpdateState(initial);
    });
    return () => {
      active = false;
      unsub();
    };
  }, [desktopBridge]);

  const handleCheckDesktopUpdates = async () => {
    if (!desktopBridge?.checkForUpdatesNow) return;
    const next = await desktopBridge.checkForUpdatesNow();
    if (next) setUpdateState(next);
  };

  const handleDownloadDesktopUpdate = async () => {
    if (!desktopBridge?.downloadUpdate) return;
    const next = await desktopBridge.downloadUpdate();
    if (next) setUpdateState(next);
  };

  const handleInstallDesktopUpdate = () => {
    if (!desktopBridge?.installUpdate) return;
    void desktopBridge.installUpdate();
  };

  const handleOpenUpdateRelease = () => {
    const url = updateState?.releaseUrl;
    if (!url || !desktopBridge?.openReleaseUrl) return;
    void desktopBridge.openReleaseUrl(url);
  };

  const handleUpdateMcpServer = async (patch: { enabled?: boolean; allow_speak_alert?: boolean }) => {
    setMcpSrvSaving(true);
    try {
      const res = await BackendService.updateMcpServerConfig(patch);
      if (res) {
        setMcpSrvCfg(res.config);
        setMcpSrvSnippet(JSON.stringify(res.clientSnippet, null, 2));
        window.dispatchEvent(new CustomEvent('amadeus:mcp-server-config-changed', { detail: res.config }));
      }
    } catch {
      // ignore transient network errors
    } finally {
      setMcpSrvSaving(false);
    }
  };

  const handleCopyMcpSnippet = async (e: React.MouseEvent<HTMLButtonElement>) => {
    if (!mcpSrvSnippet) return;
    let copied = false;
    try {
      if (navigator.clipboard?.writeText) {
        await navigator.clipboard.writeText(mcpSrvSnippet);
        copied = true;
      }
    } catch {
      // Fallback below (e.g. restricted clipboard permission or non-secure origin)
    }
    if (!copied) {
      try {
        const container = e.currentTarget.closest('dialog') || document.body;
        const ta = document.createElement('textarea');
        ta.value = mcpSrvSnippet;
        ta.setAttribute('readonly', 'true');
        ta.style.position = 'fixed';
        ta.style.opacity = '0';
        ta.style.pointerEvents = 'none';
        container.appendChild(ta);
        ta.focus();
        ta.select();
        copied = document.execCommand('copy');
        container.removeChild(ta);
      } catch {
        copied = false;
      }
    }
    if (copied) {
      setMcpSnippetCopied(true);
      window.setTimeout(() => setMcpSnippetCopied(false), 2000);
    }
  };

  useEffect(() => {
    const serverPath = setupStatus?.storage.weights_dir.path;
    if (serverPath) setWeightsDirDraft(serverPath);
  }, [setupStatus?.storage.weights_dir.path]);

  const doctorStrings: DoctorLocaleStrings = {
    checkIds: t.systemSec.doctorCheckIds,
    codes: t.systemSec.doctorCodes,
    voiceTiers: t.systemSec.doctorVoiceTiers,
  };

  const handleSaveWeightsDir = async () => {
    const trimmed = weightsDirDraft.trim();
    if (!trimmed) return;
    setSavingStorage(true);
    setStorageNotice(null);
    try {
      const updated = await BackendService.updateWeightsDir(trimmed);
      setStorageNotice({
        ok: true,
        text: t.systemSec.storageSavedMsg.replace('{free}', formatMb(updated.free_mb)),
      });
      const refreshed = await BackendService.getSetupStatus(true);
      if (refreshed) onSetupStatusChange(refreshed);
    } catch (err: any) {
      setStorageNotice({
        ok: false,
        text: `${t.systemSec.storageErrorPrefix}: ${err?.message || 'HTTP error'}`,
      });
    } finally {
      setSavingStorage(false);
    }
  };

  const handleConfirmRestore = async () => {
    if (!pendingRestoreFile) return;
    const file = pendingRestoreFile;
    setRestoring(true);
    setRestoreNotice(null);
    try {
      const res = await BackendService.restoreBackup(file);
      const items = res.restored.join(', ');
      const tpl = res.restart_required
        ? t.systemSec.restoreSuccessRestart
        : t.systemSec.restoreSuccessLive;
      setRestoreNotice({ ok: true, text: tpl.replace('{items}', items) });
      setPendingRestoreFile(null);
      if (!res.restart_required) {
        handleRunDiagnostics(true);
      }
    } catch (err: any) {
      setRestoreNotice({
        ok: false,
        text: `${t.systemSec.restoreErrorPrefix}: ${err?.message || 'HTTP error'}`,
      });
    } finally {
      setRestoring(false);
    }
  };
  const isOnlineBackend = diagHealth?.status === 'online';
  const qwenReady =
    diagVoice?.qwen_remote.status === 'ready' || diagVoice?.qwen_local.status === 'ready';
  const hasGroqStt =
    tempSttKey.trim().startsWith('gsk_') ||
    tempApiKey.trim().startsWith('gsk_') ||
    (llmSettings?.connections || []).some(
      (c) =>
        c.enabled &&
        Boolean(c.apiKey?.trim()) &&
        (c.presetId === 'groq' || (c.baseUrl || '').toLowerCase().includes('api.groq.com'))
    );
  const hasAnyEnabledConn = (llmSettings?.connections || []).some((c) => c.enabled);
  const stackRows: {
    id: string;
    title: string;
    spec: string;
    desc: string;
    dotClass: string;
    targetTab: SettingsSectionId;
    links: { label: string; href: string }[];
  }[] = [
    {
      id: 'voice-stack',
      title: t.systemSec.voiceStackTitle,
      spec: 'lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added • faster-qwen3-tts (CUDA Graphs)',
      desc: t.systemSec.voiceStackDesc,
      dotClass: qwenReady
        ? 'bg-emerald-400 shadow-[0_0_6px_#34d399]'
        : diagVoice
          ? 'bg-amber-400'
          : 'bg-zinc-500',
      targetTab: 'voice',
      links: [
        {
          label: 'HuggingFace',
          href: 'https://huggingface.co/lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added',
        },
      ],
    },
    {
      id: 'timbre-stack',
      title: t.systemSec.timbreStackTitle,
      spec: 'FrancescoCaracciolo/Kurisu-RVC • yky-h/japanese-hubert-base • hexgrad/Kokoro-82M',
      desc: t.systemSec.timbreStackDesc,
      dotClass:
        diagVoice?.rvc_available || diagVoice?.kokoro_available
          ? 'bg-emerald-400 shadow-[0_0_6px_#34d399]'
          : diagVoice
            ? 'bg-zinc-500'
            : 'bg-amber-400/60',
      targetTab: 'voice',
      links: [
        { label: 'Kurisu-RVC', href: 'https://huggingface.co/FrancescoCaracciolo/Kurisu-RVC' },
        { label: 'Kokoro-82M', href: 'https://huggingface.co/hexgrad/Kokoro-82M' },
      ],
    },
    {
      id: 'input-sync',
      title: t.systemSec.inputSyncTitle,
      spec: 'Silero VAD v5 (ONNX Web) • whisper-large-v3-turbo • F1/F2 Formants • 174 VN Sprites',
      desc: t.systemSec.inputSyncDesc,
      dotClass: hasGroqStt ? 'bg-emerald-400 shadow-[0_0_6px_#34d399]' : 'bg-amber-400',
      targetTab: 'whisper',
      links: [],
    },
    {
      id: 'memory-cortex',
      title: t.systemSec.memoryCortexTitle,
      spec: `FastAPI + SQLite WAL / sqlite-vec (${diagHealth?.vectorCount ?? diagHealth?.chromaCount ?? 36}+) • Groq / Gemini / OpenRouter`,
      desc: t.systemSec.memoryCortexDesc,
      dotClass:
        isOnlineBackend && (hasAnyEnabledConn || Boolean(tempApiKey.trim()) || effectiveServerProvider !== 'offline')
          ? 'bg-emerald-400 shadow-[0_0_6px_#34d399]'
          : isOnlineBackend
            ? 'bg-amber-400'
            : 'bg-zinc-500',
      targetTab: 'cortex',
      links: [],
    },
  ];

  return (
    <div className="space-y-4">
      {/* Sub-view Switcher: User Actions & Maintenance vs Telemetry & Debug */}
      <div
        role="tablist"
        aria-label={t.systemSec.subTabsAria}
        className="flex flex-wrap items-center gap-2 border-b border-amber-900/45 pb-2.5 font-mono text-[11px]"
      >
        <button
          type="button"
          role="tab"
          aria-selected={systemSubTab === 'general'}
          onClick={() => setSystemSubTab('general')}
          className={`px-3 py-1.5 border inline-flex items-center gap-1.5 transition-colors ${
            systemSubTab === 'general'
              ? 'border-orange-400 bg-orange-500/20 text-amber-100 font-bold'
              : 'border-amber-900/45 bg-black/55 text-zinc-400 hover:text-zinc-200'
          }`}
        >
          <ShieldCheck className="w-3.5 h-3.5 text-orange-400 shrink-0" />
          <span>{t.systemSec.subTabGeneral}</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={systemSubTab === 'telemetry'}
          onClick={() => setSystemSubTab('telemetry')}
          className={`px-3 py-1.5 border inline-flex items-center gap-1.5 transition-colors ${
            systemSubTab === 'telemetry'
              ? 'border-orange-400 bg-orange-500/20 text-amber-100 font-bold'
              : 'border-amber-900/45 bg-black/55 text-zinc-400 hover:text-zinc-200'
          }`}
        >
          <Activity className="w-3.5 h-3.5 text-orange-400 shrink-0" />
          <span>{t.systemSec.subTabTelemetry}</span>
          {doctorAlertCount > 0 && (
            <span className="px-1.5 py-0.2 border border-amber-500/60 bg-amber-950/50 text-amber-300 text-[9px] font-bold">
              {doctorAlertCount}
            </span>
          )}
        </button>
      </div>

      {systemSubTab === 'general' && (
        <>
      {/* Hardware Probe, Portable Storage & Backup/Restore */}
      <div className="p-4 border border-amber-900/60 bg-black/75 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-orange-400 shrink-0" />
            <h3 className="engraved-serif text-xs font-bold text-amber-100">
              {t.systemSec.doctorBackupTitle}
            </h3>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {onReopenOnboarding && (
              <button
                type="button"
                onClick={onReopenOnboarding}
                className="px-2.5 py-1 border border-orange-500/60 bg-orange-950/30 text-[10px] font-mono text-amber-200 hover:text-white hover:border-orange-400 inline-flex items-center gap-1"
              >
                <Sparkles className="w-3 h-3 text-orange-400" />
                <span>{t.systemSec.reopenOnboardingBtn}</span>
              </button>
            )}
            <a
              href={BackendService.getBackupDownloadUrl()}
              download
              className="copper-capsule px-2.5 py-1 text-[10px] font-mono text-amber-200 hover:text-white inline-flex items-center gap-1"
            >
              <Download className="w-3 h-3 text-orange-400" />
              <span>{t.systemSec.exportBackupBtn}</span>
            </a>
            <input
              ref={restoreInputRef}
              type="file"
              accept=".zip"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) {
                  setPendingRestoreFile(file);
                  setRestoreNotice(null);
                }
                e.target.value = '';
              }}
            />
            <button
              type="button"
              disabled={restoring}
              onClick={() => restoreInputRef.current?.click()}
              className="px-2.5 py-1 border border-amber-900/60 bg-black/70 text-[10px] font-mono text-zinc-200 hover:text-white hover:border-orange-400 inline-flex items-center gap-1 disabled:opacity-40"
            >
              {restoring ? (
                <Loader2 className="w-3 h-3 animate-spin text-orange-400" />
              ) : (
                <Upload className="w-3 h-3 text-orange-400" />
              )}
              <span>{restoring ? t.systemSec.restoringBackupBtn : t.systemSec.restoreBackupBtn}</span>
            </button>
          </div>
        </div>

        {pendingRestoreFile && (
          <div
            role="alertdialog"
            aria-label={t.systemSec.restoreConfirmBtn}
            className="p-2.5 border border-amber-500/60 bg-amber-950/30 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono"
          >
            <span className="text-amber-100">
              {t.systemSec.restoreConfirmPrompt.replace('{name}', pendingRestoreFile.name)}
            </span>
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                disabled={restoring}
                onClick={() => void handleConfirmRestore()}
                className="px-2.5 py-1 border border-orange-400 bg-orange-500/20 text-amber-100 hover:bg-orange-500/35 text-[10px] font-bold disabled:opacity-50"
              >
                {restoring ? t.systemSec.restoringBackupBtn : t.systemSec.restoreConfirmBtn}
              </button>
              <button
                type="button"
                disabled={restoring}
                onClick={() => setPendingRestoreFile(null)}
                className="px-2 py-1 border border-zinc-700 bg-zinc-900 text-zinc-300 hover:text-white text-[10px]"
              >
                {t.systemSec.restoreCancelBtn}
              </button>
            </div>
          </div>
        )}

        {restoreNotice && (
          <div
            role="status"
            aria-live="polite"
            className={`px-3 py-1.5 border text-[11px] font-mono ${
              restoreNotice.ok
                ? 'border-emerald-600/50 bg-emerald-950/30 text-emerald-200'
                : 'border-rose-600/50 bg-rose-950/30 text-rose-200'
            }`}
          >
            {restoreNotice.text}
          </div>
        )}

        {setupStatus ? (
          <>
            {/* Hardware Probe Summary */}
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-2 text-[10px] font-mono">
              <div className="p-2 bg-zinc-950/90 border border-zinc-800 space-y-0.5 min-w-0">
                <div className="text-zinc-500 flex items-center gap-1">
                  <Cpu className="w-3 h-3 text-orange-400 shrink-0" />
                  <span>{t.systemSec.hardwareOsCpuLabel}</span>
                </div>
                <div className="text-amber-100 font-bold break-words leading-snug">
                  {setupStatus.os} {setupStatus.arch} • {setupStatus.cpu_cores}C
                </div>
                <div className="text-zinc-400">
                  RAM: {formatMb(setupStatus.ram.available_mb)} / {formatMb(setupStatus.ram.total_mb)} • Py {setupStatus.python_version}
                </div>
              </div>

              <div className="p-2 bg-zinc-950/90 border border-zinc-800 space-y-0.5 min-w-0">
                <div className="text-zinc-500 flex items-center gap-1">
                  <HardDrive className="w-3 h-3 text-orange-400 shrink-0" />
                  <span>{t.systemSec.hardwareGpuLabel}</span>
                </div>
                {setupStatus.gpu.available ? (
                  <>
                    <div
                      className="text-emerald-300 font-bold break-words leading-snug"
                      title={setupStatus.gpu.name || ''}
                    >
                      {setupStatus.gpu.name}
                    </div>
                    <div className="text-zinc-400">
                      VRAM: {formatMb(setupStatus.gpu.vram_free_mb)} / {formatMb(setupStatus.gpu.vram_total_mb)}
                      {setupStatus.gpu.driver_version ? ` • drv ${setupStatus.gpu.driver_version}` : ''}
                    </div>
                  </>
                ) : (
                  <div className="text-amber-300">{t.systemSec.hardwareGpuNone}</div>
                )}
              </div>

              <div className="p-2 bg-zinc-950/90 border border-zinc-800 space-y-0.5 min-w-0">
                <div className="text-zinc-500">{t.systemSec.hardwareRecommendedTierLabel}</div>
                <div className="text-orange-300 font-bold break-words leading-snug">
                  {formatVoiceTierLabel(setupStatus.recommended_voice_tier, doctorStrings)}
                </div>
                <div className="text-zinc-400 break-words">
                  LLM: {setupStatus.server_llm_provider} • uv: {setupStatus.uv_available ? 'OK' : '—'}
                </div>
              </div>
            </div>

            {doctorAlertCount > 0 && (
              <div className="px-2.5 py-1.5 border border-amber-500/45 bg-amber-950/25 flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono text-amber-200">
                <span className="inline-flex items-center gap-1.5">
                  <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                  <span>
                    {t.systemSec.doctorAlertsBanner.replace('{count}', String(doctorAlertCount))}
                  </span>
                </span>
                <button
                  type="button"
                  onClick={() => setSystemSubTab('telemetry')}
                  className="text-orange-300 hover:text-white underline shrink-0"
                >
                  {t.systemSec.doctorOpenTelemetryBtn}
                </button>
              </div>
            )}

            {/* Portable Storage Controls */}
            <div className="pt-2 border-t border-amber-900/30 space-y-2 text-[10px] font-mono">
              <div className="flex flex-wrap items-center justify-between gap-2 text-zinc-400">
                <span className="flex items-center gap-1 text-amber-200/90">
                  <FolderOpen className="w-3 h-3 text-orange-400" />
                  <span>{t.systemSec.storageDataDirLabel}</span>
                </span>
                <span>{formatMb(setupStatus.storage.data_dir.free_mb)} free</span>
              </div>
              <div
                className="px-2.5 py-1.5 bg-zinc-950 border border-zinc-800 text-zinc-300 truncate"
                title={setupStatus.storage.data_dir.path}
              >
                {setupStatus.storage.data_dir.path}
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 text-zinc-400 pt-1">
                <label htmlFor="amadeus-weights-dir-input" className="text-amber-200/90">
                  {t.systemSec.storageWeightsDirLabel}
                </label>
                <span>{formatMb(setupStatus.storage.weights_dir.free_mb)} free</span>
              </div>
              <div className="flex flex-col sm:flex-row gap-2">
                <input
                  id="amadeus-weights-dir-input"
                  type="text"
                  value={weightsDirDraft}
                  onChange={(e) => setWeightsDirDraft(e.target.value)}
                  placeholder={t.systemSec.storageWeightsPlaceholder}
                  className="flex-1 min-w-0 px-2.5 py-1.5 bg-black/90 border border-amber-900/50 text-amber-100 text-[11px] font-mono focus:outline-none focus:border-orange-400"
                />
                <button
                  type="button"
                  disabled={savingStorage || !weightsDirDraft.trim()}
                  onClick={() => void handleSaveWeightsDir()}
                  className="copper-capsule px-3 py-1.5 text-[10px] font-bold text-amber-200 hover:text-white disabled:opacity-40 shrink-0"
                >
                  {savingStorage ? t.systemSec.storageSavingBtn : t.systemSec.storageSaveBtn}
                </button>
              </div>
              {storageNotice && (
                <div
                  role="status"
                  aria-live="polite"
                  className={`text-[10px] ${storageNotice.ok ? 'text-emerald-300' : 'text-rose-300'}`}
                >
                  {storageNotice.text}
                </div>
              )}
            </div>
          </>
        ) : (
          <p className="text-[11px] font-mono text-zinc-400">
            {isRunningDiag ? t.systemSec.doctorLoading : t.systemSec.doctorUnavailable}
          </p>
        )}
      </div>

      {/* User Controls: Desktop Sensors & External MCP Server */}
      {llmSettings && onSaveLlmSettings && (
        <div className="p-4 border border-amber-900/50 bg-black/70 space-y-3 text-[10px] font-mono">
          <div className="flex items-center gap-2 border-b border-amber-900/35 pb-2">
            <Zap className="w-3.5 h-3.5 text-orange-400 shrink-0" />
            <h3 className="engraved-serif text-xs font-bold text-amber-100">
              {t.systemSec.integrationsHeading}
            </h3>
          </div>

          <div className="space-y-1">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] text-amber-200/90 font-bold">
                {t.systemSec.mcpAutoOpenLabel}
              </span>
              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  className="engraved-toggle"
                  data-active={Boolean(llmSettings.allowAutoOpenMedia)}
                  onClick={() =>
                    onSaveLlmSettings({ ...llmSettings, allowAutoOpenMedia: true })
                  }
                >
                  ON
                </button>
                <span className="text-zinc-600 font-serif">/</span>
                <button
                  type="button"
                  className="engraved-toggle"
                  data-active={!llmSettings.allowAutoOpenMedia}
                  onClick={() =>
                    onSaveLlmSettings({ ...llmSettings, allowAutoOpenMedia: false })
                  }
                >
                  OFF
                </button>
              </div>
            </div>
            <p className="text-[10px] text-zinc-400 font-sans leading-snug">
              {t.systemSec.mcpAutoOpenDesc}
            </p>
          </div>

          <div className="pt-2 border-t border-zinc-800/70 space-y-1">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] text-amber-200/90 font-bold">
                {t.systemSec.autoPauseGamesLabel}
              </span>
              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  className="engraved-toggle"
                  data-active={llmSettings.autoPauseGames !== false}
                  onClick={() =>
                    onSaveLlmSettings({ ...llmSettings, autoPauseGames: true })
                  }
                >
                  ON
                </button>
                <span className="text-zinc-600 font-serif">/</span>
                <button
                  type="button"
                  className="engraved-toggle"
                  data-active={llmSettings.autoPauseGames === false}
                  onClick={() =>
                    onSaveLlmSettings({ ...llmSettings, autoPauseGames: false })
                  }
                >
                  OFF
                </button>
              </div>
            </div>
            <p className="text-[10px] text-zinc-400 font-sans leading-snug">
              {t.systemSec.autoPauseGamesDesc}
            </p>
          </div>

          <div className="pt-2 border-t border-zinc-800/70 space-y-1">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] text-amber-200/90 font-bold">
                {t.systemSec.musicSensorLabel}
              </span>
              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  className="engraved-toggle"
                  data-active={llmSettings.musicSensorEnabled !== false}
                  onClick={() =>
                    onSaveLlmSettings({ ...llmSettings, musicSensorEnabled: true })
                  }
                >
                  ON
                </button>
                <span className="text-zinc-600 font-serif">/</span>
                <button
                  type="button"
                  className="engraved-toggle"
                  data-active={llmSettings.musicSensorEnabled === false}
                  onClick={() =>
                    onSaveLlmSettings({ ...llmSettings, musicSensorEnabled: false })
                  }
                >
                  OFF
                </button>
              </div>
            </div>
            <p className="text-[10px] text-zinc-400 font-sans leading-snug">
              {t.systemSec.musicSensorDesc}
            </p>
          </div>

          {/* External amadeus-mcp Server (Opt-in, stdio, mcp >= 2.3.0) */}
          <div className="pt-2 border-t border-zinc-800/70 space-y-1.5">
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] text-amber-200/90 font-bold">
                {t.systemSec.mcpServerTitle}
                {mcpSrvSdkVer ? ` · mcp ${mcpSrvSdkVer}` : ''}
              </span>
              <div className="flex items-center gap-1.5 shrink-0">
                <button
                  type="button"
                  disabled={mcpSrvSaving || !mcpSrvCfg}
                  className="engraved-toggle"
                  data-active={Boolean(mcpSrvCfg?.enabled)}
                  onClick={() => void handleUpdateMcpServer({ enabled: true })}
                >
                  ON
                </button>
                <span className="text-zinc-600 font-serif">/</span>
                <button
                  type="button"
                  disabled={mcpSrvSaving || !mcpSrvCfg}
                  className="engraved-toggle"
                  data-active={!mcpSrvCfg?.enabled}
                  onClick={() => void handleUpdateMcpServer({ enabled: false })}
                >
                  OFF
                </button>
              </div>
            </div>
            <p className="text-[10px] text-zinc-400 font-sans leading-snug">
              {t.systemSec.mcpServerDesc}
            </p>
            {mcpSrvCfg?.enabled && (
              <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                <div className="flex items-center gap-2">
                  <span className="text-[10px] text-zinc-300 font-mono">
                    {t.systemSec.mcpServerSpeakAlertLabel}
                  </span>
                  <button
                    type="button"
                    disabled={mcpSrvSaving}
                    className="engraved-toggle"
                    data-active={Boolean(mcpSrvCfg.allow_speak_alert)}
                    onClick={() =>
                      void handleUpdateMcpServer({ allow_speak_alert: !mcpSrvCfg.allow_speak_alert })
                    }
                  >
                    {mcpSrvCfg.allow_speak_alert ? 'ON' : 'OFF'}
                  </button>
                </div>
                <button
                  type="button"
                  onClick={(e) => void handleCopyMcpSnippet(e)}
                  disabled={!mcpSrvSnippet}
                  className="copper-capsule px-2.5 py-1 text-[10px] font-mono text-amber-200 hover:text-white inline-flex items-center gap-1"
                >
                  {mcpSnippetCopied ? (
                    <>
                      <Check className="w-3 h-3 text-emerald-400" />
                      <span className="text-emerald-300">{t.systemSec.mcpServerCopiedBtn}</span>
                    </>
                  ) : (
                    <>
                      <Copy className="w-3 h-3 text-orange-400" />
                      <span>{t.systemSec.mcpServerCopySnippetBtn}</span>
                    </>
                  )}
                </button>
              </div>
            )}
            {mcpSrvCfg?.enabled && mcpSrvSnippet && (
              <pre className="p-2 bg-zinc-950/90 border border-zinc-800 text-[10px] font-mono text-amber-100/90 overflow-x-auto select-all leading-relaxed">
                {mcpSrvSnippet}
              </pre>
            )}
          </div>
        </div>
      )}

      {/* Version & Updates (Electron opt-in updater OR Web/self-hosted current version + Releases link) */}
      <div className="border border-amber-900/45 bg-black/65 p-4 space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <Download className="w-3.5 h-3.5 text-orange-400 shrink-0" />
            <h3 className="engraved-serif text-xs font-bold text-amber-100">
              {desktopBridge?.checkForUpdatesNow
                ? t.systemSec.desktopUpdatesHeading
                : t.systemSec.webVersionHeading}
            </h3>
            <span className="px-1.5 py-0.5 border border-amber-900/50 bg-zinc-950 text-[10px] font-mono text-amber-200 font-bold">
              v{currentAppVersion}
            </span>
            {!desktopBridge?.checkForUpdatesNow && (
              <span className="px-1.5 py-0.5 border border-sky-500/40 bg-sky-950/35 text-[9px] font-mono text-sky-300 uppercase">
                {t.systemSec.webRuntimeBadge}
              </span>
            )}
          </div>

          {desktopBridge?.checkForUpdatesNow ? (
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                disabled={updateState?.status === 'checking' || updateState?.status === 'downloading'}
                onClick={() => void handleCheckDesktopUpdates()}
                className="px-2.5 py-1 border border-amber-900/60 bg-black/80 hover:border-orange-400 text-[10px] font-mono text-amber-100 disabled:opacity-50 inline-flex items-center gap-1.5 transition-colors"
              >
                {updateState?.status === 'checking' && <Loader2 className="w-3 h-3 animate-spin text-orange-400" />}
                <span>
                  {updateState?.status === 'checking'
                    ? t.systemSec.desktopUpdatesChecking
                    : t.systemSec.desktopUpdatesCheckBtn}
                </span>
              </button>

              {updateState?.status === 'available' && updateState.canAutoInstall && (
                <button
                  type="button"
                  onClick={() => void handleDownloadDesktopUpdate()}
                  className="px-2.5 py-1 border border-orange-500/70 bg-orange-500/20 hover:bg-orange-500/30 text-[10px] font-mono font-bold text-amber-100 inline-flex items-center gap-1.5 transition-colors"
                >
                  <Download className="w-3 h-3 text-orange-300" />
                  <span>{t.systemSec.desktopUpdatesDownloadBtn}</span>
                </button>
              )}

              {updateState?.status === 'downloaded' && (
                <button
                  type="button"
                  onClick={handleInstallDesktopUpdate}
                  className="px-2.5 py-1 border border-emerald-500/70 bg-emerald-600/25 hover:bg-emerald-600/35 text-[10px] font-mono font-bold text-emerald-100 inline-flex items-center gap-1.5 transition-colors"
                >
                  <CheckCircle2 className="w-3 h-3 text-emerald-300" />
                  <span>{t.systemSec.desktopUpdatesInstallBtn}</span>
                </button>
              )}

              {updateState?.releaseUrl && (updateState.available || updateState.status === 'fallback_manual') && (
                <button
                  type="button"
                  onClick={handleOpenUpdateRelease}
                  className="px-2.5 py-1 border border-zinc-700 bg-zinc-900/90 hover:border-orange-400/70 text-[10px] font-mono text-zinc-200 inline-flex items-center gap-1.5 transition-colors"
                >
                  <ExternalLink className="w-3 h-3 text-orange-400" />
                  <span>{t.systemSec.desktopUpdatesOpenReleaseBtn}</span>
                </button>
              )}
            </div>
          ) : (
            <a
              href={RELEASES_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="copper-capsule px-2.5 py-1 text-[10px] font-mono text-amber-100 hover:text-white inline-flex items-center gap-1.5 transition-colors"
            >
              <ExternalLink className="w-3 h-3 text-orange-400" />
              <span>{t.systemSec.desktopUpdatesOpenReleaseBtn}</span>
            </a>
          )}
        </div>

        <p className="text-[11px] text-zinc-400 font-sans">
          {desktopBridge?.checkForUpdatesNow
            ? t.systemSec.desktopUpdatesDesc
            : t.systemSec.webVersionDesc}
        </p>

        {desktopBridge?.checkForUpdatesNow && updateState && updateState.status !== 'idle' && (
          <div className="p-2 border border-amber-900/35 bg-zinc-950/75 text-[10px] font-mono space-y-1.5">
            <div className="flex flex-wrap items-center gap-2">
              {updateState.status === 'up_to_date' && (
                <span className="text-emerald-300 inline-flex items-center gap-1">
                  <CheckCircle2 className="w-3 h-3" />
                  {t.systemSec.desktopUpdatesUpToDate}
                </span>
              )}
              {(updateState.status === 'available' || updateState.status === 'fallback_manual') &&
                updateState.latestVersion && (
                  <span className="text-amber-200 font-bold">
                    {t.systemSec.desktopUpdatesAvailable.replace('{version}', updateState.latestVersion)}
                  </span>
                )}
              {updateState.status === 'downloading' && (
                <span className="text-sky-300 inline-flex items-center gap-1">
                  <Loader2 className="w-3 h-3 animate-spin" />
                  {t.systemSec.desktopUpdatesDownloading.replace(
                    '{percent}',
                    String(updateState.downloadPercent ?? 0),
                  )}
                </span>
              )}
              {updateState.status === 'error' && (
                <span className="text-rose-300 inline-flex items-center gap-1">
                  <AlertTriangle className="w-3 h-3" />
                  {updateState.message || 'Update check failed'}
                </span>
              )}
            </div>

            {updateState.status === 'downloading' && (
              <div className="w-full h-1.5 bg-zinc-900 border border-zinc-800 overflow-hidden">
                <div
                  className="h-full bg-orange-400 transition-all"
                  style={{ width: `${Math.max(0, Math.min(100, updateState.downloadPercent ?? 0))}%` }}
                />
              </div>
            )}

            {updateState.status === 'fallback_manual' && (
              <p className="text-amber-300/90 font-sans text-[11px]">
                {updateState.message || t.systemSec.desktopUpdatesFallbackHint}
              </p>
            )}
          </div>
        )}
      </div>
        </>
      )}

      {systemSubTab === 'telemetry' && (
        <>
      {/* System Doctor Checks */}
      {setupStatus && setupStatus.doctor.length > 0 && (
        <div className="p-4 border border-amber-900/50 bg-black/75 space-y-2.5">
          <div className="flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-orange-400 shrink-0" />
            <h3 className="engraved-serif text-xs font-bold text-amber-100">
              {t.systemSec.doctorChecksHeading}
            </h3>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-[10px] font-mono">
            {setupStatus.doctor.map((chk) => {
              const detail = formatDoctorCheckDetail(chk, doctorStrings);
              return (
                <div
                  key={chk.id}
                  className="px-2.5 py-1.5 border border-zinc-800 bg-zinc-950/80 flex items-center gap-2"
                >
                  {chk.status === 'ok' ? (
                    <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                  ) : (
                    <AlertTriangle
                      className={`w-3.5 h-3.5 shrink-0 ${
                        chk.status === 'error' ? 'text-rose-400' : 'text-amber-400'
                      }`}
                    />
                  )}
                  <span className="text-zinc-300 truncate flex-1" title={detail}>
                    <strong className="text-amber-200 uppercase mr-1">
                      {formatDoctorCheckLabel(chk.id, doctorStrings)}:
                    </strong>
                    {detail}
                  </span>
                  {chk.code === 'gpu_runtime_drift' && (
                    <button
                      type="button"
                      onClick={() => setActiveSection('models')}
                      className="px-2 py-0.5 border border-amber-500/60 bg-amber-950/40 text-amber-200 hover:text-white hover:border-orange-400 shrink-0"
                    >
                      {t.systemSec.doctorRepairActionBtn}
                    </button>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Live Latency Telemetry & Diagnostics */}
      <div className="p-4 border border-orange-500/40 bg-black/75 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            <Activity className="w-4 h-4 text-orange-400 shrink-0" />
            <h3 className="engraved-serif text-xs font-bold text-amber-100">
              {t.systemSec.telemetryTitle}
            </h3>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => handleRunDiagnostics(true)}
              disabled={isRunningDiag}
              className="copper-capsule px-2.5 py-1 flex items-center gap-1.5 text-[10px] font-bold text-amber-200 hover:text-white disabled:opacity-50"
            >
              {isRunningDiag ? <Loader2 className="w-3 h-3 animate-spin text-orange-400" /> : <Zap className="w-3 h-3 text-orange-400" />}
              <span>{isRunningDiag ? t.systemSec.runningDiagBtn : t.systemSec.runDiagBtn}</span>
            </button>
            <button
              type="button"
              onClick={handleResetMetrics}
              className="px-2 py-1 border border-zinc-700 bg-zinc-900 text-[10px] font-mono text-zinc-300 hover:text-white hover:border-orange-500/50"
            >
              {t.systemSec.resetMetricsBtn}
            </button>
          </div>
        </div>

        {/* Last Turn Waterfall */}
        {lastTurnTelemetry ? (() => {
          const b = lastTurnTelemetry.backend;
          const a = lastTurnTelemetry.audio;
          const displayTtfa =
            lastTurnTelemetry.e2eTtfaMs != null
              ? Math.round(lastTurnTelemetry.e2eTtfaMs)
              : (b?.llm_first_sentence_ms != null
                  ? Math.round(b.llm_first_sentence_ms)
                  : (b?.total_ms != null ? Math.round(b.total_ms) : null));
          const total = displayTtfa ?? b?.total_ms ?? 0;
          const stages = [
            { label: 'STT (Whisper)', ms: lastTurnTelemetry.sttMs, color: 'bg-sky-400' },
            { label: 'RAG / sqlite-vec', ms: b?.rag_ms ?? null, color: 'bg-emerald-400' },
            { label: 'Model Discovery', ms: b?.model_discovery_ms ?? null, color: 'bg-amber-400' },
            { label: 'LLM TTFT', ms: b?.llm_ttft_ms ?? null, color: 'bg-orange-400' },
            { label: t.systemSec.firstSentenceLabel, ms: b?.llm_first_sentence_ms ?? null, color: 'bg-orange-500' },
            { label: 'TTS TTFB', ms: a?.ttsTtfbMs ?? null, color: 'bg-purple-400' },
          ].filter((s) => s.ms != null);
          const scaleMax = Math.max(total || 1, ...stages.map((s) => s.ms || 0), 100);
          return (
            <div className="space-y-2 pt-1 border-t border-amber-900/30">
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
                <div className="flex items-center gap-1.5 flex-wrap">
                  <span className="text-amber-200 font-bold">E2E TTFA: {displayTtfa ?? '-'}ms</span>
                  {b && (
                    <span className={`px-1.5 py-0.5 text-[9px] border ${b.cold_start ? 'border-amber-500/60 bg-amber-500/15 text-amber-300' : 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'}`}>
                      {b.cold_start ? t.systemSec.coldBadge : t.systemSec.warmBadge}
                    </span>
                  )}
                  {b && (
                    <span className={`px-1.5 py-0.5 text-[9px] border ${b.stream ? 'border-sky-500/40 bg-sky-500/10 text-sky-300' : 'border-amber-500/40 bg-amber-500/10 text-amber-300'}`}>
                      {b.stream ? 'STREAM' : 'HTTP'}
                    </span>
                  )}
                  {((b?.llm_fallback_attempts || 0) > 0 || a?.ttsFallback) && (
                    <span className="px-1.5 py-0.5 text-[9px] border border-rose-500/50 bg-rose-500/15 text-rose-300">
                      {t.systemSec.fallbackBadge}
                    </span>
                  )}
                </div>
                <span className="text-zinc-400 text-[10px]">
                  {b?.model || 'local'} • {a?.ttsEngine || voiceSettings.engine || 'qwen3'} • {t.systemSec.underrunsLabel}: <strong className={a?.underruns ? 'text-rose-400' : 'text-emerald-400'}>{a?.underruns ?? 0}</strong>
                </span>
              </div>
              <div className="space-y-1">
                {stages.map((s) => (
                  <div key={s.label} className="grid grid-cols-[112px_1fr_52px] items-center gap-2 text-[10px] font-mono">
                    <span className="text-zinc-400 truncate">{s.label}</span>
                    <div className="h-2 bg-zinc-900 border border-zinc-800 overflow-hidden">
                      <div className={`h-full ${s.color}`} style={{ width: `${Math.min(100, Math.max(2, ((s.ms || 0) / scaleMax) * 100))}%` }} />
                    </div>
                    <span className="text-right text-zinc-200">{Math.round(s.ms || 0)}ms</span>
                  </div>
                ))}
              </div>
              {b?.fallback_hops && b.fallback_hops.length > 0 && (
                <div className="text-[10px] font-mono text-rose-300/90 truncate" title={b.fallback_hops.join(' → ')}>
                  Fallback hops: {b.fallback_hops.join(' → ')}
                </div>
              )}
            </div>
          );
        })() : (
          <p className="text-[11px] text-zinc-400 font-mono">{t.systemSec.noTurnsYet}</p>
        )}

        {/* Aggregated Backend p50/p95 & Cold vs Warm */}
        {backendMetrics && (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-2 border-t border-amber-900/30 text-[10px] font-mono">
            <div className="p-2 bg-black/80 border border-zinc-800">
              <div className="text-zinc-500">RAG p50 / p95</div>
              <div className="text-emerald-300 font-bold">
                {backendMetrics.chat.rag_ms.p50 ?? '-'} / {backendMetrics.chat.rag_ms.p95 ?? '-'} ms
              </div>
            </div>
            <div className="p-2 bg-black/80 border border-zinc-800">
              <div className="text-zinc-500">Discovery p50 / p95</div>
              <div className="text-amber-300 font-bold">
                {backendMetrics.chat.model_discovery_ms.p50 ?? '-'} / {backendMetrics.chat.model_discovery_ms.p95 ?? '-'} ms
              </div>
            </div>
            <div className="p-2 bg-black/80 border border-zinc-800">
              <div className="text-zinc-500">{t.systemSec.firstSentenceLabel} p50/p95</div>
              <div className="text-orange-300 font-bold">
                {backendMetrics.chat.llm_first_sentence_ms.p50 ?? '-'} / {backendMetrics.chat.llm_first_sentence_ms.p95 ?? '-'} ms
              </div>
            </div>
            <div className="p-2 bg-black/80 border border-zinc-800">
              <div className="text-zinc-500">TTS TTFB / Speed</div>
              <div className="text-purple-300 font-bold">
                {backendMetrics.tts.ttfb_ms.p50 ?? '-'}ms / {backendMetrics.tts.realtime_speed_x.p50 ?? '-'}x
              </div>
            </div>
            <div className="col-span-2 sm:col-span-4 flex flex-wrap items-center justify-between gap-2 px-2 py-1.5 bg-zinc-950/90 border border-zinc-800 text-[10px]">
              <span className="text-zinc-400">
                {t.systemSec.coldVsWarmLabel}:{' '}
                <strong className="text-amber-300">{backendMetrics.chat.cold_vs_warm.cold_avg_total_ms ?? '-'}ms</strong>
                {' '}vs{' '}
                <strong className="text-emerald-300">{backendMetrics.chat.cold_vs_warm.warm_avg_total_ms ?? '-'}ms</strong>
                {' '}(Discovery cold: {backendMetrics.chat.cold_vs_warm.cold_avg_discovery_ms ?? '-'}ms)
              </span>
              <span className="text-zinc-400">
                {t.systemSec.turnsLabel}: {backendMetrics.counters.chat_total} ({turnTelemetryHistory.length} UI) • {t.systemSec.errorsLabel}: {backendMetrics.counters.chat_errors} • Fallbacks LLM/TTS: {backendMetrics.counters.llm_fallbacks}/{backendMetrics.counters.tts_fallbacks} • Aborts: {backendMetrics.counters.chat_aborts + backendMetrics.counters.tts_aborts}
              </span>
            </div>
          </div>
        )}

        {/* Quick Diagnostics Output */}
        {(diagHealth || diagVoice) && (
          <div className="p-2 bg-zinc-950 border border-amber-900/40 text-[10px] font-mono text-zinc-300 space-y-1">
            {diagHealth && (
              <div>
                Backend: <span className="text-emerald-400 font-bold">{diagHealth.status}</span> ({diagHealth.system}) • sqlite-vec: {diagHealth.vectorCount ?? diagHealth.chromaCount} • {t.systemSec.sessionsLabel}: {diagHealth.totalSessions}
              </div>
            )}
            {diagVoice && (
              <div>
                {t.systemSec.qwenRemoteLabel}: <span className={diagVoice.qwen_remote.status === 'ready' ? 'text-emerald-400 font-bold' : 'text-rose-400'}>{diagVoice.qwen_remote.status}</span>
                {diagVoice.qwen_remote.ping_ms != null ? ` (${diagVoice.qwen_remote.ping_ms}ms` : ''}
                {diagVoice.qwen_remote.vram_allocated_mb != null ? `, ${diagVoice.qwen_remote.vram_allocated_mb}MB VRAM)` : diagVoice.qwen_remote.ping_ms != null ? ')' : ''}
                {' '}• {t.systemSec.qwenLocalLabel}: <span className={diagVoice.qwen_local.status === 'ready' ? 'text-emerald-400' : 'text-zinc-500'}>{diagVoice.qwen_local.status}</span>
                {' '}• Kokoro: {diagVoice.kokoro_available ? 'OK' : 'OFF'} • RVC: {diagVoice.rvc_available ? diagVoice.rvc_models.join(', ') : 'OFF'} • Smart Turn: <span className={diagVoice.smart_turn_available ? 'text-emerald-400' : 'text-amber-300'}>{diagVoice.smart_turn_available ? 'ONNX' : 'HEURISTIC'}</span>
              </div>
            )}
          </div>
        )}

        {/* Cognitive Core, MCP Tools & PAD Affect Telemetry (v0.4.0) — always rendered immediately */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 pt-2 border-t border-amber-900/30 text-[10px] font-mono">
          {backendMetrics?.cognitive && (
            <div className="p-2.5 bg-zinc-950/90 border border-zinc-800 space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="engraved-serif text-[10px] font-bold text-amber-200">
                  {t.systemSec.cognitiveTitle}
                </span>
                <span
                  className={`px-1.5 py-0.5 text-[9px] border ${
                    backendMetrics.cognitive.circuit_open
                      ? 'border-rose-500/60 bg-rose-950/50 text-rose-300'
                      : backendMetrics.cognitive.worker_running
                        ? 'border-emerald-500/50 bg-emerald-950/40 text-emerald-300'
                        : 'border-zinc-700 bg-zinc-900 text-zinc-400'
                  }`}
                >
                  {backendMetrics.cognitive.circuit_open
                    ? t.systemSec.cognitiveCircuitOpen
                    : backendMetrics.cognitive.worker_running
                      ? t.systemSec.cognitiveWorkerOnline
                      : t.systemSec.cognitiveWorkerIdle}
                </span>
              </div>
              <div className="flex flex-wrap gap-x-3 gap-y-1 text-zinc-300">
                <span>{t.systemSec.cognitiveQueueLabel}: <strong className="text-amber-300">{backendMetrics.cognitive.queue_depth}</strong></span>
                <span>{t.systemSec.cognitiveJobsLabel}: <strong className="text-emerald-300">{backendMetrics.cognitive.jobs_completed}</strong>/<strong className="text-rose-300">{backendMetrics.cognitive.jobs_failed}</strong></span>
                <span>{t.systemSec.cognitiveCoreBlocksLabel}: <strong className="text-orange-300">{backendMetrics.cognitive.core_memory_blocks}/{CORE_BLOCK_KEYS.length}</strong></span>
              </div>
            </div>
          )}

          <div className="p-2.5 bg-zinc-950/90 border border-zinc-800 space-y-1.5">
            <div className="engraved-serif text-[10px] font-bold text-amber-200">
              {t.systemSec.mcpTitle}
            </div>
            <div className="flex flex-wrap gap-x-3 gap-y-1 text-zinc-300">
              <span>{t.systemSec.mcpServersLabel}: <strong className="text-emerald-300">{backendMetrics?.tools?.active_servers ?? diagTools?.servers.length ?? '—'}</strong></span>
              <span>{t.systemSec.mcpToolsLabel}: <strong className="text-amber-300">{backendMetrics?.tools?.registered_tools ?? diagTools?.tools.length ?? '—'}</strong></span>
              <span>{t.systemSec.mcpApprovalsLabel}: <strong className={(backendMetrics?.tools?.pending_approvals ?? 0) > 0 ? 'text-orange-400' : 'text-zinc-400'}>{backendMetrics?.tools?.pending_approvals ?? 0}</strong></span>
            </div>
            <details className="amadeus-details pt-0.5">
              <summary className="text-[10px] text-amber-200/85 hover:text-amber-100 select-none">
                <span>{t.systemSec.mcpToolsSummary} ({diagTools?.tools.length ?? backendMetrics?.tools?.registered_tools ?? 0})</span>
              </summary>
              <div className="mt-1.5 space-y-1 max-h-28 overflow-y-auto pr-1">
                {!diagTools || diagTools.tools.length === 0 ? (
                  <div className="text-zinc-500">{t.systemSec.mcpNoTools}</div>
                ) : (
                  diagTools.tools.map((tool) => (
                    <div key={tool.full_name} className="flex items-center justify-between gap-2 text-[10px] bg-black/70 border border-zinc-800 px-2 py-1">
                      <code className="text-amber-100 truncate">{tool.full_name}</code>
                      <span
                        className={`px-1 py-0.2 border text-[9px] shrink-0 ${
                          tool.risk_level === 'read_only'
                            ? 'border-emerald-500/40 text-emerald-300'
                            : tool.risk_level === 'blocked'
                              ? 'border-rose-500/50 text-rose-300'
                              : 'border-amber-500/50 text-amber-300'
                        }`}
                      >
                        {tool.risk_level}
                      </span>
                    </div>
                  ))
                )}
              </div>
            </details>
          </div>

          {backendMetrics?.turn_taking && (
            <div className="md:col-span-2 px-2.5 py-1.5 bg-zinc-950/90 border border-zinc-800 flex flex-wrap items-center justify-between gap-2 text-[10px]">
              <span className="text-zinc-400">
                {t.systemSec.turnTakingLabel}:{' '}
                <strong className="text-amber-200">{backendMetrics.turn_taking.checks_total}</strong>
                {' / '}
                <strong className="text-emerald-300">{backendMetrics.turn_taking.held_count} held</strong>
              </span>
              <span className="text-zinc-400">
                ONNX: <strong className="text-zinc-200">{backendMetrics.turn_taking.onnx_count}</strong> • Heuristic: <strong className="text-zinc-200">{backendMetrics.turn_taking.fallback_count}</strong> • p50: <strong className="text-sky-300">{backendMetrics.turn_taking.latency_ms.p50 ?? '-'}ms</strong>
              </span>
            </div>
          )}

          {localAffect && (
            <div className="md:col-span-2 p-2.5 bg-zinc-950/90 border border-zinc-800 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="space-y-0.5">
                  <div className="engraved-serif text-[10px] font-bold text-amber-200">
                    {t.systemSec.affectTitle}
                  </div>
                  <div className="text-zinc-300">
                    P <strong className="text-amber-200">{localAffect.pleasure.toFixed(2)}</strong> • A <strong className="text-orange-300">{localAffect.arousal.toFixed(2)}</strong> • D <strong className="text-sky-300">{localAffect.dominance.toFixed(2)}</strong> • Rapport: <strong className="text-emerald-300">{localAffect.stageLabel} ({Math.round(localAffect.rapport * 100)}%)</strong>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={handleResetAffectPad}
                  disabled={isResettingAffect}
                  className="min-h-[30px] px-2.5 py-1 border border-amber-700/60 bg-black/80 hover:border-orange-400 text-amber-200 hover:text-white text-[10px] font-bold disabled:opacity-50"
                >
                  {isResettingAffect ? t.systemSec.affectResettingBtn : t.systemSec.affectResetBtn}
                </button>
              </div>
              {affectResetNotice && (
                <div role="status" aria-live="polite" className="text-emerald-300 text-[10px]">
                  {affectResetNotice}
                </div>
              )}
            </div>
          )}

          {backendMetrics?.vision && (
            <div className="p-3 border border-amber-900/40 bg-black/50 space-y-1.5 text-[11px]">
              <div className="flex items-center justify-between">
                <span className="engraved-label">VISION &amp; PRIVACY TELEMETRY</span>
                <button
                  type="button"
                  onClick={() => setActiveSection('vision')}
                  className="text-[10px] text-orange-400 hover:text-amber-200 underline"
                >
                  {t.systemSec.configureAction}
                </button>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[10px] font-mono">
                <div className="p-1.5 bg-zinc-950/80 border border-zinc-800">
                  <div className="text-zinc-500">VISUAL TURNS</div>
                  <div className="text-amber-200 font-bold">{backendMetrics.vision.turns_with_images}</div>
                </div>
                <div className="p-1.5 bg-zinc-950/80 border border-zinc-800">
                  <div className="text-zinc-500">LOCAL VLM</div>
                  <div className="text-emerald-300 font-bold">{backendMetrics.vision.local_vlm_turns}</div>
                </div>
                <div className="p-1.5 bg-zinc-950/80 border border-zinc-800">
                  <div className="text-zinc-500">CO-PILOT SILENT</div>
                  <div className="text-sky-300 font-bold">
                    {backendMetrics.vision.proactive_no_comment}/{backendMetrics.vision.proactive_checks}
                  </div>
                </div>
                <div className="p-1.5 bg-zinc-950/80 border border-zinc-800">
                  <div className="text-zinc-500">REDACTED</div>
                  <div className="text-emerald-300 font-bold">{backendMetrics.vision.secrets_redacted}</div>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Live Desktop Logs Stream (visible only inside Electron shell) */}
      <DesktopLogViewer t={t} />

      {/* Active Runtime Architecture Spec Ledger */}
      <div className="border border-amber-900/45 bg-black/65 divide-y divide-amber-900/30">
        <div className="px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 bg-black/45">
          <div className="flex flex-wrap items-center gap-2">
            <Layers className="w-3.5 h-3.5 text-orange-400 shrink-0" />
            <h3 className="engraved-serif text-xs font-bold text-amber-100">
              {t.systemSec.stackHeading}
            </h3>
          </div>
          <div className="flex items-center gap-3 text-[10px] font-mono">
            <span className="px-2 py-0.5 border border-amber-900/50 bg-zinc-950 text-amber-200">
              {diagHealth?.system || 'AMADEUS OS'}
            </span>
            <a
              href="https://github.com/lucca3447/OpenAmadeus"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 text-zinc-400 hover:text-amber-200 transition-colors"
            >
              <span>GitHub</span>
              <ExternalLink className="w-3 h-3 text-orange-400" />
            </a>
          </div>
        </div>

        {stackRows.map((row) => (
          <div
            key={row.id}
            className="px-4 py-3 flex flex-col sm:flex-row sm:items-start justify-between gap-2.5"
          >
            <div className="flex items-start gap-2.5 min-w-0">
              <span className={`w-2 h-2 rounded-full shrink-0 mt-1.5 ${row.dotClass}`} />
              <div className="space-y-1 min-w-0">
                <div className="text-xs font-semibold text-amber-100 font-sans">
                  {row.title}
                </div>
                <div className="text-[10px] font-mono text-orange-300/80 break-words">
                  {row.spec}
                </div>
                <p className="text-[11px] text-zinc-300 font-sans leading-relaxed max-w-[74ch]">
                  {row.desc}
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2 sm:shrink-0 pl-4 sm:pl-0 pt-0.5">
              {row.links.map((lnk) => (
                <a
                  key={lnk.href}
                  href={lnk.href}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="px-2 py-1 border border-amber-900/50 bg-black/70 text-[10px] font-mono text-amber-200/90 hover:text-white hover:border-orange-400/70 inline-flex items-center gap-1 transition-colors"
                >
                  <span>{lnk.label}</span>
                  <ExternalLink className="w-2.5 h-2.5 text-orange-400" />
                </a>
              ))}
              <button
                type="button"
                onClick={() => setActiveSection(row.targetTab)}
                className="px-2 py-1 border border-zinc-700 bg-zinc-900/90 text-[10px] font-mono text-zinc-200 hover:text-white hover:border-orange-500/60 transition-colors"
              >
                {t.systemSec.configureAction}
              </button>
            </div>
          </div>
        ))}
      </div>
        </>
      )}
    </div>
  );
};
