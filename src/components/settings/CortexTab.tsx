import React, { useCallback, useEffect, useState } from 'react';
import {
  Key,
  Check,
  Zap,
  Loader2,
  AlertTriangle,
  UserCircle2,
  Cpu,
  HardDrive,
  Plus,
  Trash2,
  RefreshCw,
  Eye,
  EyeOff,
  ArrowUpCircle,
  Lock,
  ArrowRight,
  ShieldAlert,
} from 'lucide-react';
import {
  AppLanguage,
  LLMFallbackSettings,
  LlmInferenceMode,
  PersonaSummary,
  VramProfileMode,
} from '../../types/amadeus';
import { getUiText } from '../../i18n';
import {
  BackendService,
  LlmStatusSnapshot,
  LocalLlmModelEntry,
  VramPolicySnapshot,
} from '../../services/backendService';
import {
  CloudKeyFormat,
  detectCloudKeyFormat,
  maskApiKey,
  parseMultiApiKeys,
  testApiKeyConnection,
} from '../../services/llmCatalog';
import { EngravedToggleRow } from './EngravedToggleRow';

type SettingsUi = ReturnType<typeof getUiText>['settingsModal'];

const FALLBACK_PERSONAS: PersonaSummary[] = [
  {
    id: 'amadeus_kurisu',
    name: 'Amadeus [Kurisu]',
    codeName: 'Amadeus [Kurisu] — SG0',
    title: 'IA Cognitiva (Março/2010)',
    affiliation: 'Viktor Chondria — Lab 304',
    canonScope: 'amadeus_sg0',
    description: 'IA construída com o backup sináptico de março/2010 (pré-Akihabara).',
    avatarPrefix: 'CRS_JLD_',
    isDefault: true,
  },
  {
    id: 'makise_kurisu',
    name: 'Makise Kurisu',
    codeName: 'Makise Kurisu — LabMem 004',
    title: 'Pesquisadora em Neurociência',
    affiliation: 'Future Gadget Lab / Viktor Chondria',
    canonScope: 'steins_gate',
    description: 'Makise Kurisu humana com as memórias de Akihabara e do laboratório.',
    avatarPrefix: 'CRS_JLD_',
  },
  {
    id: 'amadeus_real',
    name: 'OpenAmadeus',
    codeName: 'OpenAmadeus — Mundo Real',
    title: 'Companheira IA Open-Source',
    affiliation: 'Execução Local',
    canonScope: 'real_world',
    description: 'Sabe que é o projeto open-source rodando no seu PC e trata Steins;Gate como ficção.',
    avatarPrefix: 'CRS_JLD_',
  },
];

interface CortexTabProps {
  t: SettingsUi;
  uiLang?: AppLanguage;
  activePersonaId?: string;
  personas?: PersonaSummary[];
  onSelectPersona?: (personaId: string) => void;
  tempApiKey: string;
  setTempApiKey: (val: string) => void;
  onSavePrimaryKey?: (nextKey: string) => void;
  effectiveServerProvider: 'offline' | 'groq' | 'openrouter' | 'gemini' | 'local';
  commitKeys: () => void;
  handleTestConnection: () => void;
  isTesting: boolean;
  testResult: { ok: boolean; message: string } | null;
  setTestResult: (val: { ok: boolean; message: string } | null) => void;
  llmSettings: LLMFallbackSettings;
  onSaveLlmSettings?: (settings: LLMFallbackSettings) => void;
}

interface RouteHop {
  label: string;
  detail: string;
  blocked?: boolean;
  invalid?: boolean;
  isLocal?: boolean;
}

function formatBadgeText(fmt: CloudKeyFormat, invalidLabel: string): string {
  if (fmt === 'groq') return 'GROQ';
  if (fmt === 'openrouter') return 'OPENROUTER';
  if (fmt === 'gemini') return 'GEMINI';
  if (fmt === 'unknown') return invalidLabel;
  return 'OFFLINE';
}

export const CortexTab: React.FC<CortexTabProps> = ({
  t,
  uiLang = 'pt',
  activePersonaId = 'amadeus_kurisu',
  personas,
  onSelectPersona,
  tempApiKey,
  setTempApiKey,
  onSavePrimaryKey,
  effectiveServerProvider,
  commitKeys,
  handleTestConnection,
  isTesting,
  testResult,
  setTestResult,
  llmSettings,
  onSaveLlmSettings,
}) => {
  const personaList = personas && personas.length > 0 ? personas : FALLBACK_PERSONAS;
  const [showPrimaryKey, setShowPrimaryKey] = useState(false);
  const [newBackupKey, setNewBackupKey] = useState('');
  const [backupTests, setBackupTests] = useState<
    Record<string, { testing: boolean; ok?: boolean; message?: string }>
  >({});
  const [discoveredModels, setDiscoveredModels] = useState<LocalLlmModelEntry[]>([]);
  const [isDiscovering, setIsDiscovering] = useState(false);
  const [localStatusMsg, setLocalStatusMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const [isTestingLocal, setIsTestingLocal] = useState(false);
  const [llmStatus, setLlmStatus] = useState<LlmStatusSnapshot | null>(null);
  const [vramSnapshot, setVramSnapshot] = useState<VramPolicySnapshot | null>(null);
  const [isRefreshingStatus, setIsRefreshingStatus] = useState(false);

  const backupKeys = llmSettings.backupApiKeys || [];
  const activeLlmMode: LlmInferenceMode = llmSettings.llmMode || 'auto';
  const activeVramProfile: VramProfileMode = llmSettings.vramProfile || 'auto';
  const autoOffloadTts = llmSettings.autoOffloadLocalTts !== false;
  const autoOffloadVision = llmSettings.autoOffloadLocalVision !== false;
  const isStrictMode = llmSettings.allowModelFallback === false;

  const primaryTrimmed = tempApiKey.trim();
  const primaryFmt = detectCloudKeyFormat(primaryTrimmed);
  const primaryIsInvalid = primaryFmt === 'unknown';
  const localConfigured = Boolean(
    (llmSettings.localLlmBaseUrl || '').trim() ||
      (llmSettings.localLlmModel || '').trim() ||
      activeLlmMode === 'local' ||
      activeLlmMode === 'openai_compat' ||
      llmStatus?.localDefaults?.envUrl
  );

  const refreshLlmStatus = useCallback(async () => {
    setIsRefreshingStatus(true);
    const snap = await BackendService.getLlmStatus();
    if (snap) {
      setLlmStatus(snap);
      if (snap.vram) setVramSnapshot(snap.vram);
    }
    setIsRefreshingStatus(false);
  }, []);

  useEffect(() => {
    void refreshLlmStatus();
  }, [refreshLlmStatus, activeVramProfile, autoOffloadTts, autoOffloadVision]);

  const handleAddBackupKey = () => {
    const parsed = parseMultiApiKeys(newBackupKey);
    if (parsed.length === 0) return;
    const merged = parseMultiApiKeys([...backupKeys, ...parsed]);
    onSaveLlmSettings?.({ ...llmSettings, backupApiKeys: merged });
    setNewBackupKey('');
  };

  const handleRemoveBackupKey = (keyToRemove: string) => {
    onSaveLlmSettings?.({
      ...llmSettings,
      backupApiKeys: backupKeys.filter((k) => k !== keyToRemove),
    });
    setBackupTests((prev) => {
      const next = { ...prev };
      delete next[keyToRemove];
      return next;
    });
  };

  const handlePromoteBackupKey = (keyToPromote: string) => {
    const prevPrimary = tempApiKey.trim();
    const remaining = backupKeys.filter((k) => k !== keyToPromote);
    const nextBackups =
      prevPrimary && detectCloudKeyFormat(prevPrimary) !== 'unknown'
        ? parseMultiApiKeys([prevPrimary, ...remaining])
        : remaining;
    if (onSavePrimaryKey) {
      onSavePrimaryKey(keyToPromote);
    } else {
      setTempApiKey(keyToPromote);
      setTestResult(null);
    }
    onSaveLlmSettings?.({ ...llmSettings, backupApiKeys: nextBackups });
  };

  const handleTestBackupKey = async (keyToTest: string) => {
    setBackupTests((prev) => ({ ...prev, [keyToTest]: { testing: true } }));
    const res = await testApiKeyConnection(keyToTest);
    setBackupTests((prev) => ({
      ...prev,
      [keyToTest]: { testing: false, ok: res.ok, message: res.message },
    }));
  };

  const handleDiscoverLocal = async (overrideUrl?: string) => {
    setIsDiscovering(true);
    setLocalStatusMsg(null);
    const res = await BackendService.discoverLocalLlms(
      overrideUrl !== undefined ? overrideUrl : llmSettings.localLlmBaseUrl || undefined,
      llmSettings.localLlmApiKey || undefined
    );
    setIsDiscovering(false);
    if (!res.ok) {
      setDiscoveredModels([]);
      setLocalStatusMsg({ ok: false, text: res.error || 'Nenhum servidor local encontrado.' });
      return;
    }
    setDiscoveredModels(res.models || []);
    const nextPatch: LLMFallbackSettings = {
      ...llmSettings,
      localLlmBaseUrl: res.baseUrl || llmSettings.localLlmBaseUrl,
    };
    if (!llmSettings.localLlmModel && res.models?.length > 0) {
      nextPatch.localLlmModel = res.models[0].id;
    }
    onSaveLlmSettings?.(nextPatch);
    setLocalStatusMsg({
      ok: true,
      text: `${res.runtime.toUpperCase()} (${res.baseUrl}) • ${res.models.length} modelo(s)`,
    });
  };

  const handleTestLocal = async () => {
    setIsTestingLocal(true);
    setLocalStatusMsg(null);
    const res = await BackendService.testLlmConnection({
      mode: activeLlmMode === 'openai_compat' ? 'openai_compat' : 'local',
      baseUrl: llmSettings.localLlmBaseUrl || 'http://127.0.0.1:11434/v1',
      apiKey: llmSettings.localLlmApiKey || undefined,
      model: llmSettings.localLlmModel || undefined,
    });
    setIsTestingLocal(false);
    if (res.ok) {
      if (res.model && !llmSettings.localLlmModel) {
        onSaveLlmSettings?.({ ...llmSettings, localLlmModel: res.model });
      }
      setLocalStatusMsg({
        ok: true,
        text: `${res.model} OK (${res.latencyMs ?? 0} ms)`,
      });
    } else {
      setLocalStatusMsg({ ok: false, text: res.error || 'Falha ao conectar.' });
    }
  };

  const handleUpdateVram = (patch: Partial<LLMFallbackSettings>) => {
    const next = { ...llmSettings, ...patch };
    onSaveLlmSettings?.(next);
    BackendService.updateVramProfile({
      profile: next.vramProfile || 'auto',
      autoOffloadLocalTts: next.autoOffloadLocalTts !== false,
      autoOffloadLocalVision: next.autoOffloadLocalVision !== false,
    }).then((res) => {
      if (res?.vram) setVramSnapshot(res.vram);
    });
  };

  // Compute live effective failover route preview
  const effectivePrimaryProvider =
    primaryFmt === 'groq' || primaryFmt === 'openrouter' || primaryFmt === 'gemini'
      ? primaryFmt
      : primaryFmt === 'unknown'
        ? 'gemini'
        : effectiveServerProvider !== 'offline'
          ? effectiveServerProvider
          : null;

  const cloudHops: RouteHop[] = [];
  if (primaryTrimmed) {
    cloudHops.push({
      label: formatBadgeText(primaryFmt, t.cortexSec.invalidKeyFormatBadge),
      detail: maskApiKey(primaryTrimmed),
      invalid: primaryIsInvalid,
    });
  } else if (effectiveServerProvider !== 'offline' && effectiveServerProvider !== 'local') {
    cloudHops.push({
      label: `${effectiveServerProvider.toUpperCase()} (.ENV)`,
      detail: 'server/.env',
    });
  }
  backupKeys.forEach((bk, idx) => {
    const fmt = detectCloudKeyFormat(bk);
    const bkProv = fmt === 'groq' || fmt === 'openrouter' || fmt === 'gemini' ? fmt : 'gemini';
    const blockedByStrict =
      isStrictMode &&
      effectivePrimaryProvider !== null &&
      bkProv !== effectivePrimaryProvider;
    cloudHops.push({
      label: `${formatBadgeText(fmt, t.cortexSec.invalidKeyFormatBadge)} #${idx + 2}`,
      detail: maskApiKey(bk),
      invalid: fmt === 'unknown',
      blocked: blockedByStrict,
    });
  });

  const localHop: RouteHop | null = localConfigured
    ? {
        label: 'LOCAL',
        detail: (llmSettings.localLlmModel || llmStatus?.localDefaults?.envModel || 'auto').trim(),
        isLocal: true,
        blocked:
          isStrictMode &&
          activeLlmMode === 'auto' &&
          cloudHops.length > 0,
      }
    : null;

  const routeHops: RouteHop[] = [];
  if (activeLlmMode === 'local' || activeLlmMode === 'openai_compat') {
    if (localHop) routeHops.push({ ...localHop, blocked: false });
    cloudHops.forEach((h) => routeHops.push({ ...h, blocked: isStrictMode }));
  } else if (activeLlmMode === 'cloud') {
    routeHops.push(...cloudHops);
  } else {
    routeHops.push(...cloudHops);
    if (localHop) routeHops.push(localHop);
  }

  const hasStrictConflict = isStrictMode && routeHops.some((h) => h.blocked);

  const primaryBadgeText =
    primaryFmt === 'groq'
      ? 'GROQ CLOUD LPU'
      : primaryFmt === 'gemini'
        ? 'GOOGLE GEMINI'
        : primaryFmt === 'openrouter'
          ? 'OPENROUTER'
          : primaryFmt === 'unknown'
            ? t.cortexSec.invalidKeyFormatBadge
            : effectiveServerProvider !== 'offline'
              ? `SERVER .ENV (${effectiveServerProvider.toUpperCase()})`
              : t.cortexSec.noCloudKeyBadge;

  const envCounts = llmStatus?.configuredKeyCounts;
  const totalEnvKeys = envCounts ? envCounts.gemini + envCounts.groq + envCounts.openrouter : 0;
  const cooldownEntries = [
    ...Object.entries(llmStatus?.cooldowns?.providers || {}).map(([k, s]) => `${k} (${Math.ceil(s)}s)`),
    ...Object.entries(llmStatus?.cooldowns?.models || {}).map(([k, s]) => `${k} (${Math.ceil(s)}s)`),
  ];

  const vramReasonText =
    (vramSnapshot?.reason_code &&
      (t.cortexSec.vramReasons as Record<string, string>)[vramSnapshot.reason_code]) ||
    vramSnapshot?.reason_code ||
    '';

  return (
    <div className="space-y-6">
      {/* 1. Persona Identity Selector */}
      <div className="space-y-2.5 pb-4 border-b border-amber-900/35">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="engraved-label flex items-center gap-2">
            <UserCircle2 className="w-4 h-4 text-orange-400" />
            <span>{t.cortexSec.personaSectionLabel}</span>
          </span>
          <span className="text-[10px] font-mono text-orange-300 uppercase">{activePersonaId}</span>
        </div>
        <p className="text-[11px] text-zinc-400 font-sans leading-relaxed">
          {t.cortexSec.personaSectionDesc}
        </p>
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 pt-1">
          {personaList.map((item) => {
            const isSelected = activePersonaId === item.id;
            const localizedDesc = item.descriptions?.[uiLang] || item.description;
            const badge =
              item.canonScope === 'real_world'
                ? 'REAL WORLD'
                : item.canonScope === 'steins_gate'
                  ? 'STEINS;GATE'
                  : 'SG0 AI';
            return (
              <button
                key={item.id}
                type="button"
                aria-pressed={isSelected}
                onClick={() => onSelectPersona?.(item.id)}
                className={`p-3 border text-left transition-all flex flex-col gap-1.5 ${
                  isSelected
                    ? 'border-orange-400 bg-orange-500/15 text-amber-100 shadow-[0_0_16px_rgba(251,146,60,0.12)]'
                    : 'border-amber-900/45 bg-black/55 text-zinc-300 hover:border-amber-700/70 hover:text-amber-100'
                }`}
              >
                <div className="flex items-center justify-between gap-1">
                  <span className="engraved-serif text-xs font-bold tracking-wider truncate">
                    {item.name}
                  </span>
                  <span
                    className={`text-[9px] font-mono px-1.5 py-0.5 border shrink-0 ${
                      isSelected
                        ? 'border-orange-400/70 bg-orange-500/20 text-orange-200'
                        : 'border-amber-900/50 bg-black/70 text-zinc-400'
                    }`}
                  >
                    {badge}
                  </span>
                </div>
                <p className="text-[10px] text-zinc-400 font-sans leading-snug line-clamp-3">
                  {localizedDesc}
                </p>
              </button>
            );
          })}
        </div>
      </div>

      {/* 2. Live Effective Route Summary Strip */}
      <div className="p-3 border border-amber-900/55 bg-black/65 space-y-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="engraved-label text-[11px] flex items-center gap-1.5">
            <Cpu className="w-3.5 h-3.5 text-orange-400" />
            <span>{t.cortexSec.routeSummaryTitle}</span>
          </span>
          <button
            type="button"
            onClick={() => void refreshLlmStatus()}
            disabled={isRefreshingStatus}
            className="text-[10px] font-mono text-zinc-400 hover:text-amber-200 flex items-center gap-1 disabled:opacity-50"
          >
            <RefreshCw className={`w-3 h-3 ${isRefreshingStatus ? 'animate-spin text-orange-400' : ''}`} />
            <span>{t.cortexSec.routeSummaryRefresh}</span>
          </button>
        </div>

        {/* Visual ordered hops */}
        <div className="flex flex-wrap items-center gap-1.5">
          {routeHops.length === 0 ? (
            <span className="text-[11px] font-sans text-zinc-400">{t.cortexSec.routeEmpty}</span>
          ) : (
            routeHops.map((hop, idx) => (
              <React.Fragment key={`${hop.label}-${hop.detail}-${idx}`}>
                {idx > 0 && <ArrowRight className="w-3 h-3 text-zinc-600 shrink-0" />}
                <span
                  className={`inline-flex items-center gap-1.5 px-2 py-1 border text-[10px] font-mono ${
                    hop.invalid
                      ? 'border-rose-500/60 bg-rose-950/40 text-rose-200'
                      : hop.blocked
                        ? 'border-zinc-700 bg-zinc-900/60 text-zinc-500 line-through'
                        : hop.isLocal
                          ? 'border-sky-500/50 bg-sky-950/35 text-sky-200'
                          : idx === 0
                            ? 'border-orange-400/70 bg-orange-500/20 text-amber-100'
                            : 'border-amber-900/55 bg-black/70 text-zinc-300'
                  }`}
                >
                  {hop.blocked && <Lock className="w-2.5 h-2.5 shrink-0 text-amber-400" />}
                  <span className="font-bold">{hop.label}</span>
                  <span className="text-[9px] opacity-75">{hop.detail}</span>
                </span>
              </React.Fragment>
            ))
          )}
        </div>

        {/* Server .env + active cooldowns line */}
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[10px] font-mono text-zinc-400 pt-1 border-t border-amber-900/25">
          <span>
            <strong className="text-zinc-300">{t.cortexSec.serverEnvLabel}</strong>{' '}
            {envCounts
              ? `Gemini ×${envCounts.gemini} · Groq ×${envCounts.groq} · OpenRouter ×${envCounts.openrouter}`
              : effectiveServerProvider.toUpperCase()}
          </span>
          {primaryTrimmed && totalEnvKeys > 0 && (
            <span className="text-amber-300/80">({t.cortexSec.serverEnvOverridden})</span>
          )}
          {cooldownEntries.length > 0 && (
            <span className="text-amber-300">
              <strong>{t.cortexSec.activeCooldownsLabel}</strong> {cooldownEntries.slice(0, 3).join(', ')}
            </span>
          )}
        </div>

        {/* Contextual conflict alert when Strict Mode blocks configured backups */}
        {hasStrictConflict && (
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 p-2.5 border border-amber-500/55 bg-amber-950/35 text-[11px] font-sans text-amber-200">
            <div className="flex items-start gap-2">
              <ShieldAlert className="w-4 h-4 shrink-0 text-amber-400 mt-0.5" />
              <span>{t.cortexSec.strictConflictWarning}</span>
            </div>
            <button
              type="button"
              onClick={() => onSaveLlmSettings?.({ ...llmSettings, allowModelFallback: true })}
              className="copper-capsule px-3 py-1.5 text-[10px] font-bold tracking-wider text-amber-100 hover:text-white shrink-0 self-start sm:self-center"
            >
              {t.cortexSec.enableCascadeBtn}
            </button>
          </div>
        )}
      </div>

      {/* 3. Cloud Credentials & Failover Policy */}
      <div className="space-y-4 pt-2 border-t border-amber-900/30">
        <span className="engraved-label flex items-center gap-2">
          <Key className="w-4 h-4 text-orange-400" />
          <span>{t.cortexSec.credentialsSectionTitle}</span>
        </span>

        {/* Primary API Key */}
        <div className="space-y-1.5">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <label htmlFor="setup-cortex-api-key" className="text-[11px] font-mono text-zinc-300">
              {t.cortexSec.primaryKeyLabel}
            </label>
            <span
              className={`text-[10px] font-mono uppercase px-1.5 py-0.5 border ${
                primaryIsInvalid
                  ? 'border-rose-500/60 bg-rose-950/40 text-rose-300'
                  : primaryFmt !== 'empty'
                    ? 'border-orange-400/50 bg-orange-500/15 text-orange-300'
                    : 'border-zinc-700 bg-zinc-900/70 text-zinc-400'
              }`}
            >
              {primaryBadgeText}
            </span>
          </div>
          <p className="text-[11px] text-zinc-400 font-sans leading-relaxed">
            {t.cortexSec.keyProvidersDesc}
          </p>

          <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2 pt-0.5">
            <div className="relative flex-1 flex items-center">
              <input
                id="setup-cortex-api-key"
                type={showPrimaryKey ? 'text' : 'password'}
                placeholder={t.cortexSec.keyPlaceholder}
                value={tempApiKey}
                onChange={(e) => {
                  setTempApiKey(e.target.value);
                  setTestResult(null);
                }}
                onBlur={commitKeys}
                className={`w-full h-9 bg-black/85 border px-3 pr-9 text-amber-100 font-mono text-xs outline-none shadow-inner ${
                  primaryIsInvalid
                    ? 'border-rose-500/70 focus:border-rose-400'
                    : 'border-amber-900/60 focus:border-orange-400'
                }`}
              />
              <button
                type="button"
                onClick={() => setShowPrimaryKey((prev) => !prev)}
                aria-label={showPrimaryKey ? 'Hide API key' : 'Show API key'}
                className="absolute right-2 text-zinc-400 hover:text-amber-200 p-1"
              >
                {showPrimaryKey ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
              </button>
            </div>
            <button
              type="button"
              onClick={handleTestConnection}
              disabled={isTesting || !primaryTrimmed}
              className="copper-capsule h-9 px-4 flex items-center justify-center gap-1.5 text-amber-200 hover:text-white disabled:opacity-40 shrink-0"
            >
              {isTesting ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin text-orange-400" />
              ) : (
                <Zap className="w-3.5 h-3.5 text-orange-400" />
              )}
              <span className="engraved-serif text-[11px] font-bold tracking-wider">
                {isTesting ? t.cortexSec.testingBtn : t.cortexSec.testConnBtn}
              </span>
            </button>
          </div>

          {primaryIsInvalid && (
            <div className="flex items-start gap-2 text-[11px] p-2 border border-rose-500/45 bg-rose-950/30 text-rose-300 font-sans">
              <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-rose-400 mt-0.5" />
              <span>{t.cortexSec.invalidKeyFormatHint}</span>
            </div>
          )}

          {testResult && (
            <div
              className={`flex items-start gap-2 text-[11px] p-2.5 border font-sans ${
                testResult.ok
                  ? 'text-emerald-300 border-emerald-500/40 bg-emerald-950/30'
                  : 'text-rose-300 border-rose-500/40 bg-rose-950/30'
              }`}
            >
              {testResult.ok ? (
                <Check className="w-4 h-4 shrink-0 text-emerald-400" />
              ) : (
                <AlertTriangle className="w-4 h-4 shrink-0 text-rose-400" />
              )}
              <span>{testResult.message}</span>
            </div>
          )}
        </div>

        {/* Backup API Keys Queue */}
        <div className="space-y-2 pt-3 border-t border-amber-900/25">
          <div className="flex items-center justify-between gap-2">
            <label htmlFor="setup-cortex-backup-key" className="text-[11px] font-mono text-zinc-300">
              {t.cortexSec.backupKeysLabel}
            </label>
            <span className="text-[10px] font-mono text-zinc-400">{backupKeys.length}</span>
          </div>
          <p className="text-[11px] text-zinc-400 font-sans leading-relaxed">
            {t.cortexSec.backupKeysDesc}
          </p>
          <div className="flex flex-col sm:flex-row gap-2">
            <input
              id="setup-cortex-backup-key"
              type="password"
              value={newBackupKey}
              onChange={(e) => setNewBackupKey(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  e.preventDefault();
                  handleAddBackupKey();
                }
              }}
              placeholder={t.cortexSec.backupKeyPlaceholder}
              className="flex-1 h-8 bg-black/85 border border-amber-900/60 focus:border-orange-400 px-2.5 text-amber-100 font-mono text-xs outline-none"
            />
            <button
              type="button"
              onClick={handleAddBackupKey}
              disabled={!newBackupKey.trim()}
              className="copper-capsule h-8 px-3 flex items-center justify-center gap-1 text-amber-200 hover:text-white disabled:opacity-40 shrink-0"
            >
              <Plus className="w-3.5 h-3.5 text-orange-400" />
              <span className="engraved-serif text-[10px] font-bold tracking-wider">
                {t.cortexSec.addKeyBtn}
              </span>
            </button>
          </div>
          {backupKeys.length > 0 && (
            <div className="space-y-1.5 pt-1">
              {backupKeys.map((k, idx) => {
                const fmt = detectCloudKeyFormat(k);
                const isBadFmt = fmt === 'unknown';
                const rowTest = backupTests[k];
                return (
                  <div
                    key={k}
                    className="px-2.5 py-2 bg-black/60 border border-amber-900/40 space-y-1.5"
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
                      <div className="flex items-center gap-2 min-w-0">
                        <span className="text-[10px] text-zinc-500">#{idx + 2}</span>
                        <span
                          className={`text-[9px] px-1.5 py-0.5 border shrink-0 ${
                            isBadFmt
                              ? 'border-rose-500/60 bg-rose-950/40 text-rose-300'
                              : 'border-orange-400/50 bg-orange-500/15 text-orange-200'
                          }`}
                        >
                          {formatBadgeText(fmt, t.cortexSec.invalidKeyFormatBadge)}
                        </span>
                        <span className="text-zinc-300 truncate">{maskApiKey(k)}</span>
                      </div>
                      <div className="flex items-center gap-1 shrink-0">
                        <button
                          type="button"
                          onClick={() => void handleTestBackupKey(k)}
                          disabled={rowTest?.testing}
                          className="px-2 py-0.5 border border-amber-900/60 bg-black/70 text-[10px] text-amber-200 hover:border-orange-400 hover:text-white disabled:opacity-40 flex items-center gap-1"
                        >
                          {rowTest?.testing ? (
                            <Loader2 className="w-3 h-3 animate-spin text-orange-400" />
                          ) : (
                            <Zap className="w-3 h-3 text-orange-400" />
                          )}
                          <span>{t.cortexSec.testKeyBtn}</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => handlePromoteBackupKey(k)}
                          title={t.cortexSec.promoteKeyBtn}
                          className="px-2 py-0.5 border border-amber-900/60 bg-black/70 text-[10px] text-zinc-300 hover:border-orange-400 hover:text-amber-100 flex items-center gap-1"
                        >
                          <ArrowUpCircle className="w-3 h-3 text-amber-400" />
                          <span className="hidden sm:inline">{t.cortexSec.promoteKeyBtn}</span>
                        </button>
                        <button
                          type="button"
                          onClick={() => handleRemoveBackupKey(k)}
                          className="text-zinc-400 hover:text-rose-400 p-1"
                          title="Remove"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      </div>
                    </div>
                    {rowTest && !rowTest.testing && rowTest.message && (
                      <div
                        className={`text-[10px] font-sans flex items-center gap-1.5 ${
                          rowTest.ok ? 'text-emerald-300' : 'text-rose-300'
                        }`}
                      >
                        {rowTest.ok ? (
                          <Check className="w-3 h-3 shrink-0 text-emerald-400" />
                        ) : (
                          <AlertTriangle className="w-3 h-3 shrink-0 text-rose-400" />
                        )}
                        <span className="truncate">{rowTest.message}</span>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Inference Mode Selector with clear per-mode descriptions */}
        <div className="space-y-2 pt-3 border-t border-amber-900/25">
          <span className="text-[11px] font-mono text-zinc-300 block">
            {t.cortexSec.inferenceModeLabel}
          </span>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
            {(
              [
                { id: 'auto', label: t.cortexSec.inferenceModes.auto, desc: t.cortexSec.inferenceModeDescs.auto },
                { id: 'cloud', label: t.cortexSec.inferenceModes.cloud, desc: t.cortexSec.inferenceModeDescs.cloud },
                { id: 'local', label: t.cortexSec.inferenceModes.local, desc: t.cortexSec.inferenceModeDescs.local },
              ] as const
            ).map((opt) => {
              const isSelected =
                activeLlmMode === opt.id || (opt.id === 'local' && activeLlmMode === 'openai_compat');
              return (
                <button
                  key={opt.id}
                  type="button"
                  aria-pressed={isSelected}
                  onClick={() => onSaveLlmSettings?.({ ...llmSettings, llmMode: opt.id })}
                  className={`p-2.5 border text-left transition-all flex flex-col gap-1 ${
                    isSelected
                      ? 'border-orange-400 bg-orange-500/20 text-amber-100'
                      : 'border-amber-900/40 bg-black/50 text-zinc-400 hover:text-zinc-200 hover:border-amber-700/60'
                  }`}
                >
                  <span className="font-bold text-[11px] font-mono">{opt.label}</span>
                  <span className="text-[10px] font-sans text-zinc-400 leading-snug">{opt.desc}</span>
                </button>
              );
            })}
          </div>
        </div>

        {/* Contingency / Failover Policy (grouped right next to credentials!) */}
        <div className="space-y-2.5 pt-3 border-t border-amber-900/25">
          <span className="text-[11px] font-mono text-zinc-300 block">
            {t.cortexSec.fallbackPolicyLabel}
          </span>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            <button
              type="button"
              aria-pressed={!isStrictMode}
              onClick={() => onSaveLlmSettings?.({ ...llmSettings, allowModelFallback: true })}
              className={`p-2.5 border text-left transition-all flex flex-col gap-1 ${
                !isStrictMode
                  ? 'border-orange-400 bg-orange-500/20 text-amber-100'
                  : 'border-amber-900/40 bg-black/50 text-zinc-400 hover:text-zinc-200'
              }`}
            >
              <span className="font-bold text-[11px] font-mono">{t.cortexSec.cascadeModeTitle}</span>
              <span className="text-[10px] font-sans text-zinc-400 leading-snug">
                {t.cortexSec.cascadeModeDesc}
              </span>
            </button>
            <button
              type="button"
              aria-pressed={isStrictMode}
              onClick={() => onSaveLlmSettings?.({ ...llmSettings, allowModelFallback: false })}
              className={`p-2.5 border text-left transition-all flex flex-col gap-1 ${
                isStrictMode
                  ? 'border-amber-400 bg-amber-500/20 text-amber-100'
                  : 'border-amber-900/40 bg-black/50 text-zinc-400 hover:text-zinc-200'
              }`}
            >
              <span className="font-bold text-[11px] font-mono flex items-center gap-1.5">
                <Lock className="w-3 h-3 text-amber-400" />
                <span>{t.cortexSec.strictModeTitle}</span>
              </span>
              <span className="text-[10px] font-sans text-zinc-400 leading-snug">
                {t.cortexSec.strictModeDesc}
              </span>
            </button>
          </div>

          <EngravedToggleRow
            label={t.cortexSec.blockOfflineSimLabel}
            description={t.cortexSec.blockOfflineSimDesc}
            active={llmSettings.allowOfflineSimulatorFallback === false}
            onChange={(blocked) =>
              onSaveLlmSettings?.({ ...llmSettings, allowOfflineSimulatorFallback: !blocked })
            }
          />
        </div>
      </div>

      {/* 4. Local LLM / OpenAI-Compatible Panel */}
      <div className="space-y-3 pt-4 border-t border-amber-900/35">
        <span className="engraved-label flex items-center gap-2">
          <Cpu className="w-4 h-4 text-orange-400" />
          <span>{t.cortexSec.localLlmLabel}</span>
        </span>
        <p className="text-[11px] text-zinc-400 font-sans leading-relaxed">
          {t.cortexSec.localLlmDesc}
        </p>

        <div className="flex flex-wrap gap-1.5">
          {[
            { label: 'Ollama :11434', url: 'http://127.0.0.1:11434/v1' },
            { label: 'LM Studio :1234', url: 'http://127.0.0.1:1234/v1' },
            { label: 'llama.cpp :8080', url: 'http://127.0.0.1:8080/v1' },
          ].map((preset) => (
            <button
              key={preset.url}
              type="button"
              onClick={() => {
                onSaveLlmSettings?.({ ...llmSettings, localLlmBaseUrl: preset.url });
                void handleDiscoverLocal(preset.url);
              }}
              className={`px-2.5 py-1 border text-[10px] font-mono transition-all ${
                (llmSettings.localLlmBaseUrl || '').trim() === preset.url
                  ? 'border-orange-400 bg-orange-500/20 text-amber-100'
                  : 'border-amber-900/45 bg-black/50 text-zinc-400 hover:text-amber-100'
              }`}
            >
              {preset.label}
            </button>
          ))}
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
          <div className="space-y-1">
            <label htmlFor="setup-local-base-url" className="text-[10px] font-mono text-zinc-400 block">
              {t.cortexSec.localUrlFieldLabel}
            </label>
            <input
              id="setup-local-base-url"
              type="text"
              value={llmSettings.localLlmBaseUrl || ''}
              onChange={(e) => onSaveLlmSettings?.({ ...llmSettings, localLlmBaseUrl: e.target.value })}
              placeholder={t.cortexSec.localBaseUrlLabel}
              className="w-full h-8 bg-black/85 border border-amber-900/60 focus:border-orange-400 px-2.5 text-amber-100 font-mono text-xs outline-none"
            />
          </div>
          <div className="space-y-1">
            <label htmlFor="setup-local-api-key" className="text-[10px] font-mono text-zinc-400 block">
              {t.cortexSec.localTokenFieldLabel}
            </label>
            <input
              id="setup-local-api-key"
              type="password"
              value={llmSettings.localLlmApiKey || ''}
              onChange={(e) => onSaveLlmSettings?.({ ...llmSettings, localLlmApiKey: e.target.value })}
              placeholder={t.cortexSec.localApiKeyPlaceholder}
              className="w-full h-8 bg-black/85 border border-amber-900/60 focus:border-orange-400 px-2.5 text-amber-100 font-mono text-xs outline-none"
            />
          </div>
        </div>

        <div className="space-y-1">
          <label htmlFor="setup-local-model" className="text-[10px] font-mono text-zinc-400 block">
            {t.cortexSec.localModelLabel}
          </label>
          <div className="flex flex-col sm:flex-row gap-2">
            {discoveredModels.length > 0 ? (
              <select
                id="setup-local-model"
                value={llmSettings.localLlmModel || ''}
                onChange={(e) => onSaveLlmSettings?.({ ...llmSettings, localLlmModel: e.target.value })}
                className="flex-1 h-8 bg-black/90 border border-amber-900/60 focus:border-orange-400 px-2.5 text-amber-100 font-mono text-xs outline-none"
              >
                <option value="">{t.cortexSec.localModelPlaceholder}</option>
                {discoveredModels.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.id}
                    {m.loaded ? ' [LOADED]' : ''}
                    {m.visionLikely ? ' [VISION]' : ''}
                    {m.estimatedVramMb ? ` (~${(m.estimatedVramMb / 1024).toFixed(1)}GB)` : ''}
                  </option>
                ))}
              </select>
            ) : (
              <input
                id="setup-local-model"
                type="text"
                value={llmSettings.localLlmModel || ''}
                onChange={(e) => onSaveLlmSettings?.({ ...llmSettings, localLlmModel: e.target.value })}
                placeholder={t.cortexSec.localModelPlaceholder}
                className="flex-1 h-8 bg-black/85 border border-amber-900/60 focus:border-orange-400 px-2.5 text-amber-100 font-mono text-xs outline-none"
              />
            )}
            <button
              type="button"
              onClick={() => void handleDiscoverLocal()}
              disabled={isDiscovering}
              className="copper-capsule h-8 px-3 flex items-center justify-center gap-1.5 text-amber-200 hover:text-white disabled:opacity-40 shrink-0"
            >
              {isDiscovering ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin text-orange-400" />
              ) : (
                <RefreshCw className="w-3.5 h-3.5 text-orange-400" />
              )}
              <span className="engraved-serif text-[10px] font-bold tracking-wider">
                {isDiscovering ? t.cortexSec.detectingBtn : t.cortexSec.autoDetectBtn}
              </span>
            </button>
            <button
              type="button"
              onClick={() => void handleTestLocal()}
              disabled={isTestingLocal}
              className="copper-capsule h-8 px-3 flex items-center justify-center gap-1.5 text-amber-200 hover:text-white disabled:opacity-40 shrink-0"
            >
              {isTestingLocal ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin text-orange-400" />
              ) : (
                <Zap className="w-3.5 h-3.5 text-orange-400" />
              )}
              <span className="engraved-serif text-[10px] font-bold tracking-wider">
                {t.cortexSec.testLocalBtn}
              </span>
            </button>
          </div>
        </div>

        <p className="text-[10px] text-zinc-500 font-sans leading-snug">
          {t.cortexSec.localSsrfHint}
        </p>

        {localStatusMsg && (
          <div
            className={`flex items-start gap-2 text-[11px] p-2 border font-mono ${
              localStatusMsg.ok
                ? 'text-emerald-300 border-emerald-500/40 bg-emerald-950/30'
                : 'text-rose-300 border-rose-500/40 bg-rose-950/30'
            }`}
          >
            {localStatusMsg.ok ? (
              <Check className="w-3.5 h-3.5 shrink-0 text-emerald-400 mt-0.5" />
            ) : (
              <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-rose-400 mt-0.5" />
            )}
            <span>{localStatusMsg.text}</span>
          </div>
        )}
      </div>

      {/* 5. Automatic VRAM Guard (ADR-05) */}
      <div className="space-y-2.5 pt-4 border-t border-amber-900/35">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <span className="engraved-label flex items-center gap-2">
            <HardDrive className="w-4 h-4 text-orange-400" />
            <span>{t.cortexSec.vramGuardLabel}</span>
          </span>
          <span className="text-[10px] font-mono text-orange-300">
            {vramSnapshot?.gpu?.available
              ? `${vramSnapshot.gpu.name || 'GPU'} • ${Math.round(((vramSnapshot.gpu.vram_free_mb || 0) / 1024) * 10) / 10}/${Math.round(((vramSnapshot.gpu.vram_total_mb || 0) / 1024) * 10) / 10} GB`
              : t.cortexSec.vramNoGpu}
          </span>
        </div>
        <p className="text-[11px] text-zinc-400 font-sans">{t.cortexSec.vramGuardDesc}</p>

        <div className="grid grid-cols-2 sm:grid-cols-5 gap-1.5">
          {(
            [
              { id: 'auto', label: t.cortexSec.vramProfiles.auto },
              { id: 'balanced_8gb', label: t.cortexSec.vramProfiles.balanced_8gb },
              { id: 'gpu_abundant', label: t.cortexSec.vramProfiles.gpu_abundant },
              { id: 'cloud_cpu', label: t.cortexSec.vramProfiles.cloud_cpu },
              { id: 'manual', label: t.cortexSec.vramProfiles.manual },
            ] as const
          ).map((opt) => {
            const isSelected = activeVramProfile === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                aria-pressed={isSelected}
                onClick={() => handleUpdateVram({ vramProfile: opt.id })}
                className={`py-1.5 px-2 border text-center font-bold text-[10px] transition-all ${
                  isSelected
                    ? 'border-orange-400 bg-orange-500/20 text-amber-100'
                    : 'border-amber-900/40 bg-black/50 text-zinc-400 hover:text-zinc-200'
                }`}
              >
                {opt.label}
              </button>
            );
          })}
        </div>

        {/* Selected profile explanation + live guard decision */}
        <div className="p-2.5 border border-amber-900/40 bg-black/55 space-y-1 text-[11px] font-sans">
          <p className="text-zinc-300 leading-snug">
            {(t.cortexSec.vramProfileDescs as Record<string, string>)[activeVramProfile]}
          </p>
          {vramSnapshot && (
            <p className="text-[10px] font-mono text-amber-200/90 pt-1 border-t border-amber-900/25">
              <span className="text-zinc-400">{t.cortexSec.vramLiveDecisionLabel}</span>{' '}
              <span className="uppercase text-orange-300">{vramSnapshot.effective_profile}</span>
              {' • '}
              {vramReasonText}
            </p>
          )}
        </div>

        <div className={`space-y-1.5 pt-0.5 ${activeVramProfile === 'manual' ? 'opacity-50' : ''}`}>
          <label className="flex items-start gap-2 text-[11px] text-zinc-300 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={autoOffloadTts}
              disabled={activeVramProfile === 'manual'}
              onChange={(e) => handleUpdateVram({ autoOffloadLocalTts: e.target.checked })}
              className="mt-0.5 accent-orange-500"
            />
            <span>{t.cortexSec.vramAutoOffloadTtsLabel}</span>
          </label>
          <label className="flex items-start gap-2 text-[11px] text-zinc-300 cursor-pointer select-none">
            <input
              type="checkbox"
              checked={autoOffloadVision}
              disabled={activeVramProfile === 'manual'}
              onChange={(e) => handleUpdateVram({ autoOffloadLocalVision: e.target.checked })}
              className="mt-0.5 accent-orange-500"
            />
            <span>{t.cortexSec.vramAutoOffloadVisionLabel}</span>
          </label>
        </div>
      </div>

      {/* 6. Cognitive Behavior & Initiative */}
      <div className="space-y-4 pt-4 border-t border-amber-900/35">
        <span className="engraved-label block">{t.cortexSec.cognitiveBehaviorTitle}</span>

        <EngravedToggleRow
          label={t.cortexSec.reasoningLabel}
          description={t.cortexSec.reasoningDesc}
          active={Boolean(llmSettings.enableReasoning)}
          onChange={(enabled) => onSaveLlmSettings?.({ ...llmSettings, enableReasoning: enabled })}
        />

        <EngravedToggleRow
          className="space-y-1.5 pt-3 border-t border-amber-900/25"
          label={t.cortexSec.subtextLabel}
          description={t.cortexSec.subtextDesc}
          active={Boolean(llmSettings.enableSubtext)}
          onChange={(enabled) => onSaveLlmSettings?.({ ...llmSettings, enableSubtext: enabled })}
        />

        {/* Spontaneous Initiative Mode */}
        <div className="space-y-2 pt-3 border-t border-amber-900/25">
          <span className="text-[11px] font-mono text-zinc-300 block">
            {t.cortexSec.idleInitiativeLabel}
          </span>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
            {(
              [
                { id: 'off', label: t.cortexSec.idleModes.off },
                { id: 'silent', label: t.cortexSec.idleModes.silent },
                { id: 'voice', label: t.cortexSec.idleModes.voice },
              ] as const
            ).map((opt) => {
              const activeMode = llmSettings.idleInitiativeMode || 'voice';
              const isSelected = activeMode === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() =>
                    onSaveLlmSettings?.({
                      ...llmSettings,
                      idleInitiativeMode: opt.id,
                    })
                  }
                  className={`py-2 px-3 border text-center font-bold text-[11px] transition-all ${
                    isSelected
                      ? 'border-orange-400 bg-orange-500/20 text-amber-100'
                      : 'border-amber-900/40 bg-black/50 text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
          <p className="text-[11px] text-zinc-400 font-sans">
            {t.cortexSec.idleInitiativeDesc}
          </p>
        </div>
      </div>
    </div>
  );
};
