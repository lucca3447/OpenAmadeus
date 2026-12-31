import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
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
  Lock,
  ArrowRight,
  ShieldAlert,
  ChevronUp,
  ChevronDown,
  GripVertical,
  Power,
  Radar,
  Upload,
  Download,
} from 'lucide-react';
import {
  AppLanguage,
  LLMFallbackSettings,
  LlmCodec,
  LlmConnection,
  LlmConnectionHealth,
  LlmPresetSpec,
  LlmReasoningLevel,
  PersonaSummary,
  VramProfileMode,
} from '../../types/amadeus';
import { getUiText } from '../../i18n';
import {
  BackendService,
  CatalogModelPayload,
  LlmStatusSnapshot,
  VramPolicySnapshot,
} from '../../services/backendService';
import {
  BUILTIN_LLM_PRESETS,
  createConnectionFromPreset,
  isLocalBaseUrl,
  maskApiKey,
  suggestPresetFromKeyPrefix,
} from '../../services/llmCatalog';
import { EngravedToggleRow } from './EngravedToggleRow';
import { ModelHubShortcut } from './ModelHubPanel';
import type { ModelHubFilter } from '../../services/modelHub';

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

const CANONICAL_PERSONA_IDS = new Set(['amadeus_kurisu', 'makise_kurisu', 'amadeus_real']);

interface CortexTabProps {
  t: SettingsUi;
  uiLang?: AppLanguage;
  activePersonaId?: string;
  personas?: PersonaSummary[];
  onSelectPersona?: (personaId: string) => void;
  onPersonasUpdated?: (deletedPersonaId?: string) => void;
  effectiveServerProvider: string;
  llmSettings: LLMFallbackSettings;
  onSaveLlmSettings?: (settings: LLMFallbackSettings) => void;
  onOpenModelHub?: (filter: ModelHubFilter) => void;
}

function healthBadgeMeta(health?: LlmConnectionHealth | null): { text: string; tone: string } | null {
  if (!health || !health.status || health.status === 'unknown') return null;
  switch (health.status) {
    case 'ok':
      return {
        text: health.latencyMs ? `OK ${Math.round(health.latencyMs)}ms` : 'OK',
        tone: 'border-emerald-500/55 bg-emerald-950/40 text-emerald-300',
      };
    case 'auth_error':
      return {
        text: health.code ? `${health.code} AUTH` : '401 AUTH',
        tone: 'border-rose-500/60 bg-rose-950/45 text-rose-300',
      };
    case 'rate_limited':
      return {
        text: health.cooldownRemainingSec ? `429 (${Math.ceil(health.cooldownRemainingSec)}s)` : '429',
        tone: 'border-amber-500/60 bg-amber-950/45 text-amber-300',
      };
    case 'model_not_found':
      return {
        text: '404 MODEL',
        tone: 'border-amber-500/60 bg-amber-950/45 text-amber-300',
      };
    case 'no_models':
      return {
        text: 'NO MODELS',
        tone: 'border-amber-500/60 bg-amber-950/45 text-amber-300',
      };
    case 'cooldown':
      return {
        text: health.cooldownRemainingSec ? `COOLDOWN (${Math.ceil(health.cooldownRemainingSec)}s)` : 'COOLDOWN',
        tone: 'border-amber-500/60 bg-amber-950/45 text-amber-300',
      };
    case 'unreachable':
    default:
      return {
        text: 'OFFLINE',
        tone: 'border-zinc-600 bg-zinc-900/70 text-zinc-400',
      };
  }
}

export const CortexTab: React.FC<CortexTabProps> = ({
  t,
  uiLang = 'pt',
  activePersonaId = 'amadeus_kurisu',
  personas,
  onSelectPersona,
  onPersonasUpdated,
  effectiveServerProvider,
  llmSettings,
  onSaveLlmSettings,
  onOpenModelHub,
}) => {
  const personaList = personas && personas.length > 0 ? personas : FALLBACK_PERSONAS;
  const canonicalPersonas = personaList.filter((p) => !p.isCustom || CANONICAL_PERSONA_IDS.has(p.id));
  const customPersonas = personaList.filter((p) => Boolean(p.isCustom) && !CANONICAL_PERSONA_IDS.has(p.id));
  const connections: LlmConnection[] = llmSettings.connections || [];

  const cardInputRef = useRef<HTMLInputElement | null>(null);
  const [isImportingCard, setIsImportingCard] = useState(false);
  const [exportingCardKey, setExportingCardKey] = useState<string | null>(null);
  const [cardNotice, setCardNotice] = useState<{ ok: boolean; text: string } | null>(null);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deletingPersonaId, setDeletingPersonaId] = useState<string | null>(null);
  const [failedAvatarIds, setFailedAvatarIds] = useState<Record<string, boolean>>({});

  useEffect(() => {
    setFailedAvatarIds({});
  }, [personas]);

  const [llmStatus, setLlmStatus] = useState<LlmStatusSnapshot | null>(null);
  const [vramSnapshot, setVramSnapshot] = useState<VramPolicySnapshot | null>(null);
  const [vramError, setVramError] = useState<string | null>(null);
  const [isRefreshingStatus, setIsRefreshingStatus] = useState(false);
  const [showPresetPicker, setShowPresetPicker] = useState(false);
  const [expandedIds, setExpandedIds] = useState<Record<string, boolean>>({});
  const [visibleKeyIds, setVisibleKeyIds] = useState<Record<string, boolean>>({});
  const [testingIds, setTestingIds] = useState<Record<string, boolean>>({});
  const [refreshingIds, setRefreshingIds] = useState<Record<string, boolean>>({});
  const [discoveredByConn, setDiscoveredByConn] = useState<Record<string, CatalogModelPayload[]>>({});
  const [connFeedback, setConnFeedback] = useState<Record<string, { ok: boolean; text: string }>>({});
  const [isDetectingLocal, setIsDetectingLocal] = useState(false);
  const [localDetectNote, setLocalDetectNote] = useState<{ ok: boolean; text: string } | null>(null);
  const [dragIndex, setDragIndex] = useState<number | null>(null);

  const presets: LlmPresetSpec[] =
    llmStatus?.presets && llmStatus.presets.length > 0 ? llmStatus.presets : BUILTIN_LLM_PRESETS;
  const activeVramProfile: VramProfileMode = llmSettings.vramProfile || 'auto';
  const autoOffloadTts = llmSettings.autoOffloadLocalTts !== false;
  const autoOffloadVision = llmSettings.autoOffloadLocalVision !== false;
  const isStrictMode = llmSettings.allowModelFallback === false;

  const saveConnections = useCallback(
    (nextConnections: LlmConnection[]) => {
      onSaveLlmSettings?.({
        ...llmSettings,
        registryVersion: 2,
        connections: nextConnections,
      });
    },
    [llmSettings, onSaveLlmSettings]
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

  const handleAddPreset = (presetId: string) => {
    const sameCount = connections.filter((c) => c.presetId === presetId).length;
    const preset = presets.find((p) => p.id === presetId);
    const label = sameCount > 0 && preset ? `${preset.label} #${sameCount + 1}` : undefined;
    const created = createConnectionFromPreset(presetId, label ? { label } : {}, presets);
    saveConnections([...connections, created]);
    setExpandedIds((prev) => ({ ...prev, [created.id]: true }));
    setShowPresetPicker(false);
  };

  const handleUpdateConnection = (id: string, patch: Partial<LlmConnection>) => {
    saveConnections(connections.map((c) => (c.id === id ? { ...c, ...patch } : c)));
  };

  const handleDeleteConnection = (id: string) => {
    saveConnections(connections.filter((c) => c.id !== id));
    setConnFeedback((prev) => {
      const next = { ...prev };
      delete next[id];
      return next;
    });
  };

  const handleMoveConnection = (fromIdx: number, toIdx: number) => {
    if (toIdx < 0 || toIdx >= connections.length || fromIdx === toIdx) return;
    const next = [...connections];
    const [moved] = next.splice(fromIdx, 1);
    next.splice(toIdx, 0, moved);
    saveConnections(next);
  };

  const handleRefreshModels = async (conn: LlmConnection) => {
    setRefreshingIds((prev) => ({ ...prev, [conn.id]: true }));
    setConnFeedback((prev) => {
      const next = { ...prev };
      delete next[conn.id];
      return next;
    });
    const snap = await BackendService.fetchLlmCatalog([{ ...conn, enabled: true }], true);
    setRefreshingIds((prev) => ({ ...prev, [conn.id]: false }));
    if (!snap || !snap.ok) {
      setConnFeedback((prev) => ({ ...prev, [conn.id]: { ok: false, text: 'Backend offline.' } }));
      return;
    }
    const entry = snap.connections.find((c) => c.id === conn.id) || snap.connections[0];
    if (!entry) return;
    setDiscoveredByConn((prev) => ({ ...prev, [conn.id]: entry.models || [] }));
    handleUpdateConnection(conn.id, { lastHealth: entry.health });
    if (entry.ok) {
      setConnFeedback((prev) => ({
        ...prev,
        [conn.id]: {
          ok: true,
          text: `${entry.models.length} modelo(s) (${entry.source})`,
        },
      }));
    } else {
      setConnFeedback((prev) => ({
        ...prev,
        [conn.id]: { ok: false, text: entry.error || 'Falha ao listar modelos.' },
      }));
    }
  };

  const handleTestConnection = async (conn: LlmConnection) => {
    setTestingIds((prev) => ({ ...prev, [conn.id]: true }));
    setConnFeedback((prev) => {
      const next = { ...prev };
      delete next[conn.id];
      return next;
    });
    const res = await BackendService.testLlmConnection({ connection: { ...conn, enabled: true } });
    setTestingIds((prev) => ({ ...prev, [conn.id]: false }));
    if (res.discoveredModels && res.discoveredModels.length > 0) {
      setDiscoveredByConn((prev) => ({ ...prev, [conn.id]: res.discoveredModels! }));
    }
    const nextHealth: LlmConnectionHealth = res.health || {
      status: res.ok ? 'ok' : 'unreachable',
      latencyMs: res.latencyMs ?? null,
      model: res.model ?? null,
      message: res.error ?? null,
      checkedAt: Date.now(),
    };
    handleUpdateConnection(conn.id, { lastHealth: nextHealth });
    setConnFeedback((prev) => ({
      ...prev,
      [conn.id]: res.ok
        ? { ok: true, text: `${res.model || 'OK'} (${res.latencyMs ?? 0} ms)` }
        : { ok: false, text: res.error || 'Falha ao conectar.' },
    }));
    void refreshLlmStatus();
  };

  const handleAutoDetectLocal = async () => {
    setIsDetectingLocal(true);
    setLocalDetectNote(null);
    const res = await BackendService.discoverLocalLlms();
    setIsDetectingLocal(false);
    if (!res.ok || !res.baseUrl) {
      setLocalDetectNote({ ok: false, text: res.error || 'Nenhum servidor local encontrado.' });
      return;
    }
    const normUrl = res.baseUrl.replace(/\/+$/, '');
    const existing = connections.find((c) => c.baseUrl.replace(/\/+$/, '') === normUrl);
    const presetId =
      res.runtime === 'ollama' || res.runtime === 'lmstudio' || res.runtime === 'llamacpp'
        ? res.runtime
        : 'custom';
    const firstModel = res.models?.[0]?.id || '';
    if (existing) {
      handleUpdateConnection(existing.id, {
        enabled: true,
        model: existing.model || firstModel,
        lastHealth: { status: 'ok', code: 200, model: firstModel || null, checkedAt: Date.now() },
      });
      setExpandedIds((prev) => ({ ...prev, [existing.id]: true }));
    } else {
      const created = createConnectionFromPreset(
        presetId,
        {
          baseUrl: normUrl,
          model: firstModel,
          enabled: true,
          lastHealth: { status: 'ok', code: 200, model: firstModel || null, checkedAt: Date.now() },
        },
        presets
      );
      saveConnections([...connections, created]);
      setExpandedIds((prev) => ({ ...prev, [created.id]: true }));
    }
    setLocalDetectNote({
      ok: true,
      text: `${res.runtime.toUpperCase()} (${normUrl}) • ${res.models.length} modelo(s)`,
    });
  };

  const handleImportCardFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    setIsImportingCard(true);
    setCardNotice(null);
    try {
      const res = await BackendService.importPersonaCard(file);
      const loreNote = res.lorebookEntries > 0 ? ` (${res.lorebookEntries} ${t.cortexSec.lorebookEntriesLabel})` : '';
      setCardNotice({
        ok: true,
        text: `${t.cortexSec.importCardSuccess} ${res.persona.name}${loreNote}`,
      });
      onPersonasUpdated?.();
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Character card import failed.';
      setCardNotice({ ok: false, text: msg });
    } finally {
      setIsImportingCard(false);
    }
  };

  const handleExportCard = async (personaId: string, format: 'png' | 'charx') => {
    const key = `${personaId}:${format}`;
    setExportingCardKey(key);
    setCardNotice(null);
    try {
      const { blob, filename } = await BackendService.exportPersonaCard(personaId, format);
      const blobUrl = URL.createObjectURL(blob);
      const link = document.createElement('a');
      link.href = blobUrl;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      window.setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Character card export failed.';
      setCardNotice({ ok: false, text: msg });
    } finally {
      setExportingCardKey((cur) => (cur === key ? null : cur));
    }
  };

  const handleDeleteCustomPersona = async (item: PersonaSummary) => {
    if (!item.isCustom || CANONICAL_PERSONA_IDS.has(item.id)) return;
    setDeletingPersonaId(item.id);
    setCardNotice(null);
    try {
      await BackendService.deletePersona(item.id);
      setConfirmDeleteId(null);
      setCardNotice({ ok: true, text: `${t.cortexSec.deletePersonaSuccess} ${item.name}` });
      onPersonasUpdated?.(item.id);
    } catch (err: unknown) {
      const msg = err instanceof Error ? err.message : 'Failed to delete persona.';
      setCardNotice({ ok: false, text: msg });
    } finally {
      setDeletingPersonaId(null);
    }
  };

  const handleUpdateVram = (patch: Partial<LLMFallbackSettings>) => {
    const next = { ...llmSettings, ...patch };
    onSaveLlmSettings?.(next);
    setVramError(null);
    BackendService.updateVramProfile({
      profile: next.vramProfile || 'auto',
      autoOffloadLocalTts: next.autoOffloadLocalTts !== false,
      autoOffloadLocalVision: next.autoOffloadLocalVision !== false,
      openAniMode: next.openAniMode || 'off',
    })
      .then((res) => {
        if (res?.vram) {
          setVramSnapshot(res.vram);
        } else {
          setVramError(t.cortexSec.vramSaveError);
        }
      })
      .catch(() => {
        setVramError(t.cortexSec.vramSaveError);
      });
  };

  // Effective route preview (ordered enabled connections, or .env fallback if browser list is empty)
  const enabledConns = connections.filter((c) => c.enabled);
  const envConns = llmStatus?.envConnections || [];
  const primaryConn = enabledConns[0] || null;
  const hasStrictConflict =
    isStrictMode &&
    primaryConn !== null &&
    enabledConns.some(
      (c, idx) =>
        idx > 0 &&
        (c.codec !== primaryConn.codec ||
          c.baseUrl.replace(/\/+$/, '') !== primaryConn.baseUrl.replace(/\/+$/, ''))
    );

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
          {canonicalPersonas.map((item) => {
            const isSelected = activePersonaId === item.id;
            const localizedDesc = item.descriptions?.[uiLang] || item.description;
            const badge =
              item.canonScope === 'real_world'
                ? 'REAL WORLD'
                : item.canonScope === 'steins_gate'
                  ? 'STEINS;GATE'
                  : 'SG0 AI';
            return (
              <div
                key={item.id}
                className={`border transition-all flex flex-col justify-between ${
                  isSelected
                    ? 'border-orange-400 bg-orange-500/15 text-amber-100 shadow-[0_0_16px_rgba(251,146,60,0.12)]'
                    : 'border-amber-900/45 bg-black/55 text-zinc-300 hover:border-amber-700/70 hover:text-amber-100'
                }`}
              >
                <button
                  type="button"
                  aria-pressed={isSelected}
                  onClick={() => onSelectPersona?.(item.id)}
                  className="p-3 text-left flex flex-col gap-1.5 flex-1 w-full"
                >
                  <div className="flex items-center justify-between gap-1 w-full">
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
                <div className="px-3 py-1.5 border-t border-amber-900/30 flex items-center justify-end gap-1.5 bg-black/35">
                  <button
                    type="button"
                    disabled={exportingCardKey === `${item.id}:png`}
                    onClick={() => void handleExportCard(item.id, 'png')}
                    title={t.cortexSec.exportPngTitle}
                    className="inline-flex items-center gap-1 px-1.5 py-0.5 border border-amber-900/50 text-[9px] font-mono text-zinc-400 hover:text-amber-200 hover:border-orange-400/70 disabled:opacity-50"
                  >
                    {exportingCardKey === `${item.id}:png` ? (
                      <Loader2 className="w-2.5 h-2.5 animate-spin text-orange-400" />
                    ) : (
                      <Download className="w-2.5 h-2.5" />
                    )}
                    <span>.PNG</span>
                  </button>
                  <button
                    type="button"
                    disabled={exportingCardKey === `${item.id}:charx`}
                    onClick={() => void handleExportCard(item.id, 'charx')}
                    title={t.cortexSec.exportCharxTitle}
                    className="inline-flex items-center gap-1 px-1.5 py-0.5 border border-amber-900/50 text-[9px] font-mono text-zinc-400 hover:text-amber-200 hover:border-orange-400/70 disabled:opacity-50"
                  >
                    {exportingCardKey === `${item.id}:charx` ? (
                      <Loader2 className="w-2.5 h-2.5 animate-spin text-orange-400" />
                    ) : (
                      <Download className="w-2.5 h-2.5" />
                    )}
                    <span>.CHARX</span>
                  </button>
                </div>
              </div>
            );
          })}
        </div>

        {/* Character Cards V2/V3 Import Toolbar */}
        <div className="pt-2 flex flex-wrap items-center justify-between gap-2">
          <span className="text-[10px] text-zinc-500 font-sans">{t.cortexSec.importCardHint}</span>
          <input
            ref={cardInputRef}
            type="file"
            accept=".png,.charx"
            onChange={(e) => void handleImportCardFile(e)}
            className="hidden"
          />
          <button
            type="button"
            disabled={isImportingCard}
            onClick={() => cardInputRef.current?.click()}
            className="px-2.5 py-1.5 border border-amber-700/60 bg-black/70 hover:border-orange-400 text-[10px] font-mono text-amber-200 hover:text-white inline-flex items-center gap-1.5 disabled:opacity-50"
          >
            {isImportingCard ? (
              <Loader2 className="w-3 h-3 animate-spin text-orange-400" />
            ) : (
              <Upload className="w-3 h-3 text-orange-400" />
            )}
            <span>{isImportingCard ? t.cortexSec.importingCardBtn : t.cortexSec.importCardBtn}</span>
          </button>
        </div>

        {cardNotice && (
          <div
            className={`flex items-start gap-2 text-[11px] p-2 border font-mono ${
              cardNotice.ok
                ? 'text-emerald-300 border-emerald-500/40 bg-emerald-950/30'
                : 'text-rose-300 border-rose-500/40 bg-rose-950/30'
            }`}
          >
            {cardNotice.ok ? (
              <Check className="w-3.5 h-3.5 shrink-0 text-emerald-400 mt-0.5" />
            ) : (
              <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-rose-400 mt-0.5" />
            )}
            <span>{cardNotice.text}</span>
          </div>
        )}

        {/* Custom Imported Character Cards */}
        {customPersonas.length > 0 && (
          <div className="space-y-2 pt-2 border-t border-amber-900/25">
            <span className="text-[10px] font-mono text-amber-300/85 uppercase tracking-wider block">
              {t.cortexSec.customPersonasTitle} ({customPersonas.length})
            </span>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
              {customPersonas.map((item) => {
                const isSelected = activePersonaId === item.id;
                const isConfirmingDelete = confirmDeleteId === item.id;
                const isDeleting = deletingPersonaId === item.id;
                const localizedDesc = item.descriptions?.[uiLang] || item.description;
                return (
                  <div
                    key={item.id}
                    className={`border transition-all flex flex-col justify-between ${
                      isSelected
                        ? 'border-orange-400 bg-orange-500/15 text-amber-100'
                        : 'border-amber-900/45 bg-black/50 text-zinc-300 hover:border-amber-700/70'
                    }`}
                  >
                    <button
                      type="button"
                      aria-pressed={isSelected}
                      onClick={() => onSelectPersona?.(item.id)}
                      className="p-2.5 text-left flex items-start gap-2.5 flex-1 w-full"
                    >
                      <div className="w-10 h-12 shrink-0 border border-amber-900/60 bg-black/80 overflow-hidden flex items-center justify-center">
                        {item.hasAvatar && !failedAvatarIds[item.id] ? (
                          <img
                            src={BackendService.getPersonaAvatarUrl(item.id)}
                            alt={item.name}
                            onError={() =>
                              setFailedAvatarIds((prev) =>
                                prev[item.id] ? prev : { ...prev, [item.id]: true }
                              )
                            }
                            className="w-full h-full object-cover"
                            loading="lazy"
                          />
                        ) : (
                          <UserCircle2 className="w-5 h-5 text-zinc-500" />
                        )}
                      </div>
                      <div className="min-w-0 flex-1 space-y-1">
                        <div className="flex items-center justify-between gap-1">
                          <span className="engraved-serif text-xs font-bold tracking-wider truncate">
                            {item.name}
                          </span>
                          <span className="text-[8px] font-mono px-1.5 py-0.5 border border-sky-500/45 bg-sky-950/30 text-sky-300 shrink-0">
                            {t.cortexSec.customCardBadge}
                          </span>
                        </div>
                        <p className="text-[10px] text-zinc-400 font-sans leading-snug line-clamp-2">
                          {localizedDesc}
                        </p>
                        {Boolean(item.lorebookCount) && (
                          <span className="text-[9px] font-mono text-zinc-500 block">
                            {item.lorebookCount} {t.cortexSec.lorebookEntriesLabel}
                          </span>
                        )}
                      </div>
                    </button>
                    <div className="px-2.5 py-1.5 border-t border-amber-900/30 flex items-center justify-between gap-1.5 bg-black/35">
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          disabled={exportingCardKey === `${item.id}:png`}
                          onClick={() => void handleExportCard(item.id, 'png')}
                          title={t.cortexSec.exportPngTitle}
                          className="inline-flex items-center gap-1 px-1.5 py-0.5 border border-amber-900/50 text-[9px] font-mono text-zinc-400 hover:text-amber-200 hover:border-orange-400/70 disabled:opacity-50"
                        >
                          {exportingCardKey === `${item.id}:png` ? (
                            <Loader2 className="w-2.5 h-2.5 animate-spin text-orange-400" />
                          ) : (
                            <Download className="w-2.5 h-2.5" />
                          )}
                          <span>.PNG</span>
                        </button>
                        <button
                          type="button"
                          disabled={exportingCardKey === `${item.id}:charx`}
                          onClick={() => void handleExportCard(item.id, 'charx')}
                          title={t.cortexSec.exportCharxTitle}
                          className="inline-flex items-center gap-1 px-1.5 py-0.5 border border-amber-900/50 text-[9px] font-mono text-zinc-400 hover:text-amber-200 hover:border-orange-400/70 disabled:opacity-50"
                        >
                          {exportingCardKey === `${item.id}:charx` ? (
                            <Loader2 className="w-2.5 h-2.5 animate-spin text-orange-400" />
                          ) : (
                            <Download className="w-2.5 h-2.5" />
                          )}
                          <span>.CHARX</span>
                        </button>
                      </div>
                      {isConfirmingDelete ? (
                        <div className="flex items-center gap-1">
                          <button
                            type="button"
                            disabled={isDeleting}
                            onClick={() => void handleDeleteCustomPersona(item)}
                            className="px-1.5 py-0.5 border border-rose-500/70 bg-rose-950/50 text-[9px] font-mono text-rose-200 hover:text-white disabled:opacity-40"
                          >
                            {isDeleting ? '...' : t.cortexSec.deletePersonaConfirm}
                          </button>
                          <button
                            type="button"
                            disabled={isDeleting}
                            onClick={() => setConfirmDeleteId(null)}
                            className="px-1.5 py-0.5 border border-zinc-700 text-[9px] font-mono text-zinc-400 hover:text-zinc-200"
                          >
                            {t.cortexSec.deletePersonaCancel}
                          </button>
                        </div>
                      ) : (
                        <button
                          type="button"
                          onClick={() => setConfirmDeleteId(item.id)}
                          title={t.cortexSec.deletePersonaTitle}
                          aria-label={t.cortexSec.deletePersonaTitle}
                          className="p-1 text-zinc-500 hover:text-rose-400"
                        >
                          <Trash2 className="w-3.5 h-3.5" />
                        </button>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>
        )}
      </div>

      {/* 2. Live Effective Route Summary Strip (collapsed when healthy; auto-opens on conflict/cooldown) */}
      <details
        open={hasStrictConflict || cooldownEntries.length > 0}
        className="amadeus-details p-3 border border-amber-900/55 bg-black/65"
      >
        <summary className="cursor-pointer list-none flex flex-wrap items-center justify-between gap-2 select-none">
          <span className="engraved-label text-[11px] flex items-center gap-1.5">
            <Cpu className="w-3.5 h-3.5 text-orange-400" />
            <span>{t.cortexSec.routeSummaryTitle}</span>
          </span>
          <div className="flex flex-wrap items-center gap-2 text-[10px] font-mono">
            <span className="px-1.5 py-0.5 border border-orange-500/45 bg-orange-500/15 text-amber-100">
              {primaryConn
                ? `#1 ${primaryConn.label}${primaryConn.model ? ` · ${primaryConn.model}` : ''}`
                : envConns.length > 0
                  ? `${envConns[0].label}${envConns[0].model ? ` · ${envConns[0].model}` : ''}`
                  : effectiveServerProvider.toUpperCase()}
            </span>
            {cooldownEntries.length > 0 && (
              <span className="text-amber-300 font-bold">
                {cooldownEntries.length} cooldown
              </span>
            )}
            {hasStrictConflict && (
              <span className="text-amber-300 font-bold">STRICT</span>
            )}
          </div>
        </summary>

        <div className="space-y-2.5 pt-2.5 mt-2 border-t border-amber-900/30">
          <div className="flex justify-end">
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

          <div className="flex flex-wrap items-center gap-1.5">
            {enabledConns.length > 0 ? (
              enabledConns.map((conn, idx) => {
                const isLocal = isLocalBaseUrl(conn.baseUrl);
                const blockedByStrict =
                  isStrictMode &&
                  idx > 0 &&
                  primaryConn !== null &&
                  (conn.codec !== primaryConn.codec ||
                    conn.baseUrl.replace(/\/+$/, '') !== primaryConn.baseUrl.replace(/\/+$/, ''));
                const badge = healthBadgeMeta(conn.lastHealth);
                return (
                  <React.Fragment key={conn.id}>
                    {idx > 0 && <ArrowRight className="w-3 h-3 text-zinc-600 shrink-0" />}
                    <span
                      className={`inline-flex items-center gap-1.5 px-2 py-1 border text-[10px] font-mono ${
                        blockedByStrict
                          ? 'border-zinc-700 bg-zinc-900/60 text-zinc-500 line-through'
                          : isLocal
                            ? 'border-sky-500/50 bg-sky-950/35 text-sky-200'
                            : idx === 0
                              ? 'border-orange-400/70 bg-orange-500/20 text-amber-100'
                              : 'border-amber-900/55 bg-black/70 text-zinc-300'
                      }`}
                    >
                      {blockedByStrict && <Lock className="w-2.5 h-2.5 shrink-0 text-amber-400" />}
                      <span className="font-bold">#{idx + 1} {conn.label}</span>
                      <span className="text-[9px] opacity-75">
                        {conn.model?.trim() || (conn.apiKey ? maskApiKey(conn.apiKey) : 'auto')}
                      </span>
                      {badge && (
                        <span className={`text-[8px] px-1 py-0.2 border ${badge.tone}`}>
                          {badge.text}
                        </span>
                      )}
                    </span>
                  </React.Fragment>
                );
              })
            ) : envConns.length > 0 ? (
              envConns.map((ec, idx) => (
                <React.Fragment key={ec.id}>
                  {idx > 0 && <ArrowRight className="w-3 h-3 text-zinc-600 shrink-0" />}
                  <span className="inline-flex items-center gap-1.5 px-2 py-1 border border-orange-400/50 bg-orange-500/15 text-amber-100 text-[10px] font-mono">
                    <span className="font-bold">{ec.label}</span>
                    <span className="text-[9px] opacity-75">{ec.model || 'auto'}</span>
                  </span>
                </React.Fragment>
              ))
            ) : (
              <span className="text-[11px] font-sans text-zinc-400">{t.cortexSec.routeEmpty}</span>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[10px] font-mono text-zinc-400 pt-1 border-t border-amber-900/25">
            <span>
              <strong className="text-zinc-300">{t.cortexSec.serverEnvLabel}</strong>{' '}
              {envConns.length > 0
                ? envConns.map((e) => e.presetId?.toUpperCase() || e.codec.toUpperCase()).join(' · ')
                : effectiveServerProvider.toUpperCase()}
            </span>
            {enabledConns.length > 0 && envConns.length > 0 && (
              <span className="text-amber-300/80">({t.cortexSec.serverEnvOverridden})</span>
            )}
            {cooldownEntries.length > 0 && (
              <span className="text-amber-300">
                <strong>{t.cortexSec.activeCooldownsLabel}</strong> {cooldownEntries.slice(0, 3).join(', ')}
              </span>
            )}
          </div>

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
      </details>

      {/* 3. Ordered Provider Connections Registry */}
      <div className="space-y-3 pt-2 border-t border-amber-900/30">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <span className="engraved-label flex items-center gap-2">
              <Cpu className="w-4 h-4 text-orange-400" />
              <span>{t.cortexSec.connectionsTitle}</span>
            </span>
            <p className="text-[11px] text-zinc-400 font-sans mt-0.5 leading-relaxed">
              {t.cortexSec.connectionsDesc}
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => void handleAutoDetectLocal()}
              disabled={isDetectingLocal}
              className="px-2.5 py-1.5 border border-sky-500/50 bg-sky-950/30 text-sky-200 hover:border-sky-400 hover:text-white text-[10px] font-mono flex items-center gap-1.5 disabled:opacity-40"
            >
              {isDetectingLocal ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin text-sky-300" />
              ) : (
                <Radar className="w-3.5 h-3.5 text-sky-300" />
              )}
              <span>{isDetectingLocal ? t.cortexSec.detectingBtn : t.cortexSec.autoDetectBtn}</span>
            </button>
            <button
              type="button"
              onClick={() => setShowPresetPicker((prev) => !prev)}
              className="copper-capsule px-3 py-1.5 text-amber-100 hover:text-white flex items-center gap-1.5"
            >
              <Plus className="w-3.5 h-3.5 text-orange-400" />
              <span className="engraved-serif text-[10px] font-bold tracking-wider">
                {t.cortexSec.addProviderBtn}
              </span>
            </button>
          </div>
        </div>

        {/* Preset Picker Drawer */}
        {showPresetPicker && (
          <div className="p-3 border border-orange-500/45 bg-black/80 space-y-2">
            <span className="text-[10px] font-mono text-orange-300 uppercase block">
              {t.cortexSec.presetPickerTitle}
            </span>
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-1.5">
              {presets.map((preset) => (
                <button
                  key={preset.id}
                  type="button"
                  onClick={() => handleAddPreset(preset.id)}
                  className="p-2 border border-amber-900/50 bg-black/60 hover:border-orange-400 hover:bg-orange-500/15 text-left transition-all flex flex-col gap-0.5"
                >
                  <div className="flex items-center justify-between gap-1">
                    <span className="text-[11px] font-mono font-bold text-amber-100 truncate">
                      {preset.label}
                    </span>
                    <span
                      className={`text-[8px] font-mono px-1 border shrink-0 ${
                        preset.isLocal
                          ? 'border-sky-500/50 text-sky-300'
                          : preset.codec === 'gemini'
                            ? 'border-orange-400/50 text-orange-300'
                            : 'border-amber-800/70 text-zinc-400'
                      }`}
                    >
                      {preset.isLocal ? 'LOCAL' : preset.codec.toUpperCase()}
                    </span>
                  </div>
                  <span className="text-[9px] font-mono text-zinc-500 truncate">
                    {preset.baseUrl || 'https://.../v1'}
                  </span>
                </button>
              ))}
            </div>
          </div>
        )}

        {localDetectNote && (
          <div
            className={`flex items-start gap-2 text-[11px] p-2 border font-mono ${
              localDetectNote.ok
                ? 'text-emerald-300 border-emerald-500/40 bg-emerald-950/30'
                : 'text-rose-300 border-rose-500/40 bg-rose-950/30'
            }`}
          >
            {localDetectNote.ok ? (
              <Check className="w-3.5 h-3.5 shrink-0 text-emerald-400 mt-0.5" />
            ) : (
              <AlertTriangle className="w-3.5 h-3.5 shrink-0 text-rose-400 mt-0.5" />
            )}
            <span>{localDetectNote.text}</span>
          </div>
        )}

        {/* Ordered Connection Cards */}
        {connections.length === 0 ? (
          <div className="p-4 border border-dashed border-amber-900/55 bg-black/45 text-center space-y-2">
            <p className="text-xs font-sans text-zinc-400">{t.cortexSec.connectionsEmptyHint}</p>
            <button
              type="button"
              onClick={() => setShowPresetPicker(true)}
              className="copper-capsule px-3.5 py-1.5 text-[10px] font-bold text-amber-100 inline-flex items-center gap-1.5"
            >
              <Plus className="w-3.5 h-3.5 text-orange-400" />
              <span>{t.cortexSec.addProviderBtn}</span>
            </button>
          </div>
        ) : (
          <div className="space-y-2">
            {connections.map((conn, idx) => {
              const isExpanded =
                expandedIds[conn.id] ?? (!conn.baseUrl.trim() || (!isLocalBaseUrl(conn.baseUrl) && !conn.apiKey?.trim()));
              const showKey = Boolean(visibleKeyIds[conn.id]);
              const isTestingConn = Boolean(testingIds[conn.id]);
              const isRefreshingConn = Boolean(refreshingIds[conn.id]);
              const liveModels = discoveredByConn[conn.id] || [];
              const feedback = connFeedback[conn.id];
              const badge = healthBadgeMeta(conn.lastHealth);
              const isLocal = isLocalBaseUrl(conn.baseUrl);
              const suggestedPreset =
                conn.presetId === 'custom' && conn.apiKey
                  ? suggestPresetFromKeyPrefix(conn.apiKey)
                  : null;

              return (
                <div
                  key={conn.id}
                  draggable
                  onDragStart={() => setDragIndex(idx)}
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={() => {
                    if (dragIndex !== null && dragIndex !== idx) {
                      handleMoveConnection(dragIndex, idx);
                    }
                    setDragIndex(null);
                  }}
                  onDragEnd={() => setDragIndex(null)}
                  className={`border transition-all ${
                    conn.enabled
                      ? 'border-amber-900/55 bg-black/65'
                      : 'border-zinc-800 bg-black/35 opacity-65'
                  }`}
                >
                  {/* Compact Card Header */}
                  <div className="px-2.5 py-2 flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-1.5 min-w-0 flex-1">
                      <span
                        className="cursor-grab text-zinc-600 hover:text-zinc-300 shrink-0"
                        title={t.cortexSec.dragReorderHint}
                      >
                        <GripVertical className="w-3.5 h-3.5" />
                      </span>
                      <span className="text-[10px] font-mono text-orange-300 font-bold shrink-0">
                        #{idx + 1}
                      </span>
                      <button
                        type="button"
                        onClick={() => handleUpdateConnection(conn.id, { enabled: !conn.enabled })}
                        aria-pressed={conn.enabled}
                        title={conn.enabled ? t.cortexSec.disableConnTitle : t.cortexSec.enableConnTitle}
                        className={`p-1 border shrink-0 transition-colors ${
                          conn.enabled
                            ? 'border-emerald-500/60 bg-emerald-950/40 text-emerald-300'
                            : 'border-zinc-700 bg-zinc-900 text-zinc-500'
                        }`}
                      >
                        <Power className="w-3 h-3" />
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          setExpandedIds((prev) => ({ ...prev, [conn.id]: !isExpanded }))
                        }
                        className="flex items-center gap-2 min-w-0 text-left flex-1"
                      >
                        <span className="text-xs font-mono font-bold text-amber-100 truncate">
                          {conn.label || conn.baseUrl || 'Provider'}
                        </span>
                        <span
                          className={`text-[8px] font-mono px-1.5 py-0.5 border shrink-0 ${
                            isLocal
                              ? 'border-sky-500/50 bg-sky-950/35 text-sky-300'
                              : 'border-amber-900/60 bg-black/70 text-zinc-400'
                          }`}
                        >
                          {conn.codec.toUpperCase()}
                        </span>
                        {badge && (
                          <span className={`text-[9px] font-mono px-1.5 py-0.5 border shrink-0 ${badge.tone}`}>
                            {badge.text}
                          </span>
                        )}
                        {conn.model?.trim() && (
                          <span className="hidden md:inline text-[10px] font-mono text-zinc-400 truncate">
                            • {conn.model.trim()}
                          </span>
                        )}
                      </button>
                    </div>

                    {/* Quick Row Actions */}
                    <div className="flex items-center gap-1 shrink-0 flex-wrap justify-end">
                      <select
                        aria-label={`${t.cortexSec.connReasoningField} (${conn.label || conn.id})`}
                        title={t.cortexSec.connReasoningTitle}
                        value={conn.reasoningLevel || 'auto'}
                        onClick={(e) => e.stopPropagation()}
                        onChange={(e) =>
                          handleUpdateConnection(conn.id, {
                            reasoningLevel: e.target.value as LlmReasoningLevel,
                          })
                        }
                        className="h-6 px-1.5 border border-amber-900/60 bg-black/85 focus:border-orange-400 text-[10px] font-mono text-amber-200 outline-none"
                      >
                        <option value="auto">{t.cortexSec.connReasoningField}: {t.cortexSec.reasoningLevels.auto}</option>
                        <option value="off">{t.cortexSec.connReasoningField}: {t.cortexSec.reasoningLevels.off}</option>
                        <option value="low">{t.cortexSec.connReasoningField}: {t.cortexSec.reasoningLevels.low}</option>
                        <option value="medium">{t.cortexSec.connReasoningField}: {t.cortexSec.reasoningLevels.medium}</option>
                        <option value="high">{t.cortexSec.connReasoningField}: {t.cortexSec.reasoningLevels.high}</option>
                      </select>
                      <button
                        type="button"
                        onClick={() => void handleTestConnection(conn)}
                        disabled={isTestingConn}
                        className="px-2 py-1 border border-amber-900/60 bg-black/70 text-[10px] font-mono text-amber-200 hover:border-orange-400 hover:text-white disabled:opacity-40 flex items-center gap-1"
                        title={t.cortexSec.testKeyBtn}
                      >
                        {isTestingConn ? (
                          <Loader2 className="w-3 h-3 animate-spin text-orange-400" />
                        ) : (
                          <Zap className="w-3 h-3 text-orange-400" />
                        )}
                        <span>{t.cortexSec.testKeyBtn}</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => void handleRefreshModels(conn)}
                        disabled={isRefreshingConn}
                        className="px-2 py-1 border border-amber-900/60 bg-black/70 text-[10px] font-mono text-zinc-300 hover:border-orange-400 hover:text-amber-100 disabled:opacity-40 flex items-center gap-1"
                        title={t.cortexSec.refreshModelsBtn}
                      >
                        <RefreshCw className={`w-3 h-3 ${isRefreshingConn ? 'animate-spin text-orange-400' : ''}`} />
                        <span className="hidden sm:inline">{t.cortexSec.refreshModelsBtn}</span>
                      </button>
                      <button
                        type="button"
                        disabled={idx === 0}
                        onClick={() => handleMoveConnection(idx, idx - 1)}
                        className="p-1 border border-amber-900/50 text-zinc-400 hover:text-amber-100 disabled:opacity-25"
                        title="Move Up"
                        aria-label="Move Up"
                      >
                        <ChevronUp className="w-3 h-3" />
                      </button>
                      <button
                        type="button"
                        disabled={idx === connections.length - 1}
                        onClick={() => handleMoveConnection(idx, idx + 1)}
                        className="p-1 border border-amber-900/50 text-zinc-400 hover:text-amber-100 disabled:opacity-25"
                        title="Move Down"
                        aria-label="Move Down"
                      >
                        <ChevronDown className="w-3 h-3" />
                      </button>
                      <button
                        type="button"
                        onClick={() => handleDeleteConnection(conn.id)}
                        className="p-1 text-zinc-500 hover:text-rose-400"
                        title="Remove"
                        aria-label="Remove"
                      >
                        <Trash2 className="w-3.5 h-3.5" />
                      </button>
                    </div>
                  </div>

                  {/* Expanded Connection Fields */}
                  {isExpanded && (
                    <div className="px-3 pb-3 pt-2 border-t border-amber-900/25 space-y-2.5">
                      <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                        <div className="space-y-1">
                          <label className="text-[10px] font-mono text-zinc-400 block">
                            {t.cortexSec.connLabelField}
                          </label>
                          <input
                            type="text"
                            value={conn.label}
                            onChange={(e) => handleUpdateConnection(conn.id, { label: e.target.value })}
                            className="w-full h-8 bg-black/85 border border-amber-900/60 focus:border-orange-400 px-2.5 text-amber-100 font-mono text-xs outline-none"
                          />
                        </div>
                        <div className="space-y-1">
                          <label className="text-[10px] font-mono text-zinc-400 block">
                            {t.cortexSec.connCodecField}
                          </label>
                          <select
                            value={conn.codec}
                            onChange={(e) =>
                              handleUpdateConnection(conn.id, { codec: e.target.value as LlmCodec })
                            }
                            className="w-full h-8 bg-black/90 border border-amber-900/60 focus:border-orange-400 px-2 text-amber-100 font-mono text-xs outline-none"
                          >
                            <option value="openai">OpenAI-Compatible</option>
                            <option value="gemini">Google Gemini</option>
                          </select>
                        </div>
                        <div className="space-y-1">
                          <label className="text-[10px] font-mono text-zinc-400 block">
                            {t.cortexSec.connApiKeyField}
                          </label>
                          <div className="relative flex items-center">
                            <input
                              type={showKey ? 'text' : 'password'}
                              value={conn.apiKey || ''}
                              onChange={(e) =>
                                handleUpdateConnection(conn.id, { apiKey: e.target.value })
                              }
                              placeholder={
                                isLocal ? t.cortexSec.localApiKeyPlaceholder : 'sk-... / gsk_... / AIza... / AQ....'
                              }
                              className="w-full h-8 bg-black/85 border border-amber-900/60 focus:border-orange-400 px-2.5 pr-8 text-amber-100 font-mono text-xs outline-none"
                            />
                            <button
                              type="button"
                              onClick={() =>
                                setVisibleKeyIds((prev) => ({ ...prev, [conn.id]: !showKey }))
                              }
                              aria-label={showKey ? 'Hide key' : 'Show key'}
                              className="absolute right-1.5 text-zinc-400 hover:text-amber-200 p-0.5"
                            >
                              {showKey ? <EyeOff className="w-3.5 h-3.5" /> : <Eye className="w-3.5 h-3.5" />}
                            </button>
                          </div>
                        </div>
                      </div>

                      {/* Non-binding preset hint when pasting a known key into Custom */}
                      {suggestedPreset && (
                        <div className="flex flex-wrap items-center justify-between gap-2 px-2.5 py-1.5 border border-amber-700/50 bg-amber-950/25 text-[10px] font-sans text-amber-200">
                          <span>
                            {t.cortexSec.presetHintPrefix} <strong>{suggestedPreset.toUpperCase()}</strong>
                          </span>
                          <button
                            type="button"
                            onClick={() => {
                              const p = presets.find((x) => x.id === suggestedPreset);
                              if (p) {
                                handleUpdateConnection(conn.id, {
                                  presetId: p.id,
                                  label: p.label,
                                  codec: p.codec,
                                  baseUrl: p.baseUrl,
                                });
                              }
                            }}
                            className="px-2 py-0.5 border border-orange-400/60 text-orange-200 hover:text-white font-mono text-[9px]"
                          >
                            {t.cortexSec.applyPresetBtn}
                          </button>
                        </div>
                      )}

                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                        <div className="space-y-1">
                          <label className="text-[10px] font-mono text-zinc-400 block">
                            {t.cortexSec.localUrlFieldLabel}
                          </label>
                          <input
                            type="text"
                            value={conn.baseUrl}
                            onChange={(e) =>
                              handleUpdateConnection(conn.id, { baseUrl: e.target.value })
                            }
                            placeholder="https://api.deepseek.com/v1"
                            className="w-full h-8 bg-black/85 border border-amber-900/60 focus:border-orange-400 px-2.5 text-amber-100 font-mono text-xs outline-none"
                          />
                        </div>
                        <div className="space-y-1">
                          <label className="text-[10px] font-mono text-zinc-400 block">
                            {t.cortexSec.connModelField}
                          </label>
                          <div className="flex gap-1.5">
                            <input
                              type="text"
                              value={conn.model || ''}
                              onChange={(e) =>
                                handleUpdateConnection(conn.id, { model: e.target.value })
                              }
                              placeholder={t.cortexSec.connModelPlaceholder}
                              className="flex-1 min-w-0 h-8 bg-black/85 border border-amber-900/60 focus:border-orange-400 px-2.5 text-amber-100 font-mono text-xs outline-none"
                            />
                            {liveModels.length > 0 && (
                              <select
                                aria-label="Discovered models"
                                value={liveModels.some((m) => m.id === (conn.model || '')) ? conn.model || '' : ''}
                                onChange={(e) => {
                                  if (e.target.value) {
                                    handleUpdateConnection(conn.id, { model: e.target.value });
                                  }
                                }}
                                className="w-36 h-8 bg-black/90 border border-amber-900/60 focus:border-orange-400 px-1.5 text-amber-100 font-mono text-[10px] outline-none"
                              >
                                <option value="">{t.cortexSec.pickDiscoveredPlaceholder}</option>
                                {liveModels.map((m) => (
                                  <option key={m.id} value={m.id}>
                                    {m.id}
                                    {m.isFree ? ' [FREE]' : ''}
                                    {m.loaded ? ' [LOADED]' : ''}
                                    {m.capabilities?.vision ? ' [VIS]' : ''}
                                  </option>
                                ))}
                              </select>
                            )}
                          </div>
                        </div>
                      </div>
                    </div>
                  )}

                  {/* Per-connection test/refresh feedback line */}
                  {(feedback || (conn.lastHealth?.message && conn.lastHealth.status !== 'ok')) && (
                    <div
                      className={`px-3 py-1.5 border-t border-amber-900/20 text-[10px] font-mono flex items-center gap-1.5 ${
                        feedback?.ok ? 'text-emerald-300' : 'text-rose-300'
                      }`}
                    >
                      {feedback?.ok ? (
                        <Check className="w-3 h-3 shrink-0 text-emerald-400" />
                      ) : (
                        <AlertTriangle className="w-3 h-3 shrink-0 text-rose-400" />
                      )}
                      <span className="truncate">
                        {feedback?.text || conn.lastHealth?.message}
                      </span>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}

        <p className="text-[10px] text-zinc-500 font-sans leading-snug">
          {t.cortexSec.localSsrfHint}
        </p>

        {/* Failover Policy & Cognitive Slot Split (collapsible advanced routing) */}
        <details className="amadeus-details border border-amber-900/40 bg-black/45 px-3 py-2">
          <summary className="cursor-pointer flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-amber-100 select-none">
            <span>{t.cortexSec.advancedRoutingSummary}</span>
            <span className="text-[10px] text-orange-300">
              {isStrictMode ? t.cortexSec.strictModeTitle : t.cortexSec.cascadeModeTitle}
            </span>
          </summary>

          <div className="space-y-2.5 pt-3 mt-2 border-t border-amber-900/25">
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

            {/* Cognitive / Background Slot Split (ADR-06) */}
            <div className="space-y-1.5 pt-3 border-t border-amber-900/25">
              <label
                htmlFor="amadeus-cognitive-slot-select"
                className="text-[11px] font-mono text-zinc-300 block"
              >
                {t.cortexSec.cognitiveSlotLabel}
              </label>
              <select
                id="amadeus-cognitive-slot-select"
                value={
                  connections.some((c) => c.enabled !== false && c.id === llmSettings.cognitiveConnectionId)
                    ? llmSettings.cognitiveConnectionId || ''
                    : ''
                }
                onChange={(e) =>
                  onSaveLlmSettings?.({
                    ...llmSettings,
                    cognitiveConnectionId: e.target.value || null,
                  })
                }
                className="w-full bg-black/70 border border-amber-900/50 text-amber-100 text-[11px] font-mono px-2.5 py-2 focus:outline-none focus:border-orange-400"
              >
                <option value="">{t.cortexSec.cognitiveSlotAuto}</option>
                {connections
                  .filter((c) => c.enabled !== false)
                  .map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.label}
                      {c.model ? ` (${c.model})` : ''}
                    </option>
                  ))}
              </select>
              <p className="text-[10px] text-zinc-400 font-sans leading-snug">
                {t.cortexSec.cognitiveSlotDesc}
              </p>
            </div>
          </div>
        </details>
      </div>

      {/* 4. Automatic VRAM Guard (ADR-05) */}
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

        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-1.5">
          {(
            [
              { id: 'auto', label: t.cortexSec.vramProfiles.auto, code: 'AUTO' },
              { id: 'e1_a', label: t.cortexSec.vramProfiles.e1_a, code: 'E1-A' },
              { id: 'e1_b', label: t.cortexSec.vramProfiles.e1_b, code: 'E1-B' },
              { id: 'e1_c', label: t.cortexSec.vramProfiles.e1_c, code: 'E1-C' },
              { id: 'e1_d', label: t.cortexSec.vramProfiles.e1_d, code: 'E1-D' },
              { id: 'cloud_cpu', label: t.cortexSec.vramProfiles.cloud_cpu, aliases: ['e0'], code: 'E0' },
            ] as ReadonlyArray<{ id: VramProfileMode; label: string; aliases?: VramProfileMode[]; code: string }>
          ).map((opt) => {
            const isSelected =
              activeVramProfile === opt.id || Boolean(opt.aliases?.includes(activeVramProfile));
            return (
              <button
                key={opt.id}
                type="button"
                title={opt.code}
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

        <details
          open={['tier_6gb', 'tier_8gb', 'balanced_8gb', 'tier_12gb', 'tier_16gb', 'tier_24gb', 'gpu_abundant', 'manual'].includes(
            activeVramProfile
          )}
          className="border border-amber-900/30 bg-black/35 px-2.5 py-1.5"
        >
          <summary className="cursor-pointer text-[10px] font-mono text-zinc-400 hover:text-amber-200 select-none">
            {t.cortexSec.vramAdvancedSummary}
          </summary>
          <div className="grid grid-cols-2 sm:grid-cols-6 gap-1.5 pt-2">
            {(
              [
                { id: 'tier_6gb', label: t.cortexSec.vramProfiles.tier_6gb },
                { id: 'tier_8gb', label: t.cortexSec.vramProfiles.tier_8gb, aliases: ['balanced_8gb'] },
                { id: 'tier_12gb', label: t.cortexSec.vramProfiles.tier_12gb },
                { id: 'tier_16gb', label: t.cortexSec.vramProfiles.tier_16gb },
                { id: 'tier_24gb', label: t.cortexSec.vramProfiles.tier_24gb, aliases: ['gpu_abundant'] },
                { id: 'manual', label: t.cortexSec.vramProfiles.manual },
              ] as ReadonlyArray<{ id: VramProfileMode; label: string; aliases?: VramProfileMode[] }>
            ).map((opt) => {
              const isSelected =
                activeVramProfile === opt.id || Boolean(opt.aliases?.includes(activeVramProfile));
              return (
                <button
                  key={opt.id}
                  type="button"
                  aria-pressed={isSelected}
                  onClick={() => handleUpdateVram({ vramProfile: opt.id })}
                  className={`py-1.5 px-2 border text-center font-mono font-bold text-[10px] transition-all ${
                    isSelected
                      ? 'border-orange-400 bg-orange-500/20 text-amber-100'
                      : 'border-amber-900/35 bg-black/45 text-zinc-400 hover:text-zinc-200 hover:border-amber-800/60'
                  }`}
                >
                  {opt.label}
                </button>
              );
            })}
          </div>
        </details>

        {vramError && (
          <div
            role="alert"
            className="px-2.5 py-1.5 border border-rose-500/50 bg-rose-950/35 text-[10px] font-mono text-rose-200 flex items-center gap-1.5"
          >
            <AlertTriangle className="w-3.5 h-3.5 text-rose-400 shrink-0" />
            <span>{vramError}</span>
          </div>
        )}

        <div className="p-2.5 border border-amber-900/40 bg-black/55 space-y-2 text-[11px] font-sans">
          <p className="text-zinc-300 leading-snug">
            {(t.cortexSec.vramProfileDescs as Record<string, string>)[activeVramProfile]}
          </p>
          {vramSnapshot && (
            <div className="space-y-1.5 pt-1.5 border-t border-amber-900/25">
              <div className="flex flex-wrap items-center gap-1.5 text-[10px] font-mono text-amber-200/90">
                <span className="text-zinc-400">{t.cortexSec.vramLiveDecisionLabel}</span>
                <span className="text-orange-300">
                  {(t.cortexSec.vramDecisionLabels as Record<string, string>)[vramSnapshot.effective_profile] ||
                    vramSnapshot.effective_profile}
                </span>
                {vramSnapshot.envelope && (
                  <span
                    title={`${vramSnapshot.envelope}${vramSnapshot.active_subprofile ? ` / ${vramSnapshot.active_subprofile}` : ''}`}
                    className="px-1.5 py-0.5 border border-amber-500/45 bg-amber-950/35 text-amber-200"
                  >
                    {t.cortexSec.vramEnvelopeLabel}{' '}
                    {vramSnapshot.active_subprofile || vramSnapshot.envelope}
                  </span>
                )}
                {vramSnapshot.vram_tier && (
                  <span className="px-1.5 py-0.5 border border-orange-500/45 bg-orange-950/35 text-orange-200">
                    {(t.cortexSec.vramTierLabels as Record<string, string>)[vramSnapshot.vram_tier] ||
                      vramSnapshot.vram_tier.toUpperCase()}
                  </span>
                )}
                {(vramSnapshot.continuous_perception_vram_mb ?? 0) === 0 && (
                  <span className="px-1.5 py-0.5 border border-emerald-500/45 bg-emerald-950/30 text-emerald-300">
                    {t.cortexSec.vramPerceptionZeroBadge}
                  </span>
                )}
                {(() => {
                  const effDev = vramSnapshot.openani_locked_device || vramSnapshot.openani_device;
                  const activeOpenAniMode = llmSettings.openAniMode || 'off';
                  const isOff = activeOpenAniMode === 'off' || effDev === 'disabled';
                  const isGpu = !isOff && effDev === 'gpu';
                  return (
                    <span
                      title={vramSnapshot.openani_reason_code || ''}
                      className={`px-1.5 py-0.5 border ${
                        isOff
                          ? 'border-zinc-700 bg-zinc-900/60 text-zinc-400'
                          : isGpu
                            ? 'border-orange-500/50 bg-orange-950/35 text-orange-200'
                            : 'border-sky-500/45 bg-sky-950/30 text-sky-300'
                      }`}
                    >
                      {isOff
                        ? t.cortexSec.vramOpenAniOffBadge
                        : isGpu
                          ? t.cortexSec.vramOpenAniGpuBadge
                          : t.cortexSec.vramOpenAniCpuBadge}
                    </span>
                  );
                })()}
                <span className="text-zinc-300">• {vramReasonText}</span>
              </div>

              <details
                open={(llmSettings.openAniMode || 'off') !== 'off'}
                className="pt-1 border-t border-amber-900/20 text-[10px] font-mono"
              >
                <summary className="cursor-pointer select-none flex flex-wrap items-center justify-between gap-2 text-zinc-400 hover:text-amber-200">
                  <span>{t.cortexSec.vramOpenAniExperimentalSummary}</span>
                  <span className="text-zinc-500">
                    {t.cortexSec.vramOpenAniModes[llmSettings.openAniMode || 'off']}
                  </span>
                </summary>
                <div className="pt-1.5 space-y-1.5">
                  <p className="text-[10px] font-sans text-zinc-400 leading-snug">
                    {t.cortexSec.vramOpenAniExperimentalHint}
                  </p>
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-zinc-400">{t.cortexSec.vramOpenAniLabel}</span>
                    <div className="inline-flex items-center gap-1">
                      {(['off', 'auto', 'cpu'] as const).map((mode) => {
                        const activeMode = llmSettings.openAniMode || 'off';
                        const isSelected = activeMode === mode;
                        return (
                          <button
                            key={mode}
                            type="button"
                            aria-pressed={isSelected}
                            onClick={() => handleUpdateVram({ openAniMode: mode })}
                            className={`px-2 py-0.5 border transition-all ${
                              isSelected
                                ? 'border-orange-400 bg-orange-500/20 text-amber-100 font-bold'
                                : 'border-amber-900/40 bg-black/50 text-zinc-400 hover:text-zinc-200'
                            }`}
                          >
                            {t.cortexSec.vramOpenAniModes[mode]}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                </div>
              </details>

              {(vramSnapshot.desktop_reserve_mb || vramSnapshot.anti_sysmem_margin_mb) &&
                vramSnapshot.envelope !== 'E0' && (
                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[10px] font-mono text-zinc-400">
                    {typeof vramSnapshot.desktop_reserve_mb === 'number' && (
                      <span>
                        {t.cortexSec.vramDesktopReserveLabel}{' '}
                        <strong className="text-amber-200">{vramSnapshot.desktop_reserve_mb} MB</strong>
                      </span>
                    )}
                    {typeof vramSnapshot.anti_sysmem_margin_mb === 'number' && (
                      <span>
                        {t.cortexSec.vramAntiSysmemLabel}{' '}
                        <strong className="text-emerald-300">{vramSnapshot.anti_sysmem_margin_mb} MB</strong>
                      </span>
                    )}
                  </div>
                )}

              {vramSnapshot.llamacpp_warnings && vramSnapshot.llamacpp_warnings.length > 0 && (
                <div className="p-2 border border-amber-500/50 bg-amber-950/30 text-[10px] font-mono text-amber-200 space-y-0.5">
                  <span className="font-bold text-amber-300 block">{t.cortexSec.vramLlamacppWarnLabel}</span>
                  {vramSnapshot.llamacpp_warnings.map((warn, idx) => (
                    <p key={idx} className="leading-snug text-amber-100/90">
                      • {warn}
                    </p>
                  ))}
                </div>
              )}

              {vramSnapshot.coexistence_plan && (
                <div className="space-y-1 text-[10px] font-mono text-zinc-300">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span className="text-zinc-400">{t.cortexSec.vramRecommendedModelsLabel}</span>
                    {vramSnapshot.coexistence_plan.llm.map((modelName) => (
                      <span
                        key={modelName}
                        className="px-1.5 py-0.5 border border-amber-800/60 bg-black/75 text-amber-100"
                      >
                        {modelName}
                      </span>
                    ))}
                  </div>
                  <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-zinc-400">
                    <span>
                      {t.cortexSec.vramCoexistenceLabel}{' '}
                      <strong
                        className={
                          vramSnapshot.coexistence_plan.coexistence ? 'text-emerald-300' : 'text-amber-200'
                        }
                      >
                        {vramSnapshot.coexistence_plan.coexistence
                          ? t.cortexSec.vramCoexistenceYes
                          : t.cortexSec.vramCoexistenceNo}
                      </strong>
                    </span>
                    {vramSnapshot.coexistence_plan.kv_cache_quant && (
                      <span>
                        {t.cortexSec.vramKvQuantLabel}{' '}
                        <strong className="text-sky-300 uppercase">
                          {vramSnapshot.coexistence_plan.kv_cache_quant}
                        </strong>
                      </span>
                    )}
                  </div>
                </div>
              )}

              {!['E0', 'E1-B', 'E1-C', 'E1-D'].includes(vramSnapshot.active_subprofile || '') &&
                ((vramSnapshot.llamacpp_flags && vramSnapshot.llamacpp_flags.length > 0) ||
                  (vramSnapshot.kv_cache_flags && vramSnapshot.kv_cache_flags.length > 0)) && (
                  <div className="space-y-1 pt-1 border-t border-amber-900/20">
                    <span className="text-[10px] font-mono text-zinc-400 block">
                      {t.cortexSec.vramKvCacheLabel}
                    </span>
                    <code className="block px-2 py-1 bg-black/80 border border-zinc-800 text-[10px] font-mono text-emerald-300 break-all select-text">
                      {(vramSnapshot.llamacpp_flags && vramSnapshot.llamacpp_flags.length > 0
                        ? vramSnapshot.llamacpp_flags
                        : vramSnapshot.kv_cache_flags || []
                      ).join(' ')}
                    </code>
                  </div>
                )}
            </div>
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

      {/* 5. Cognitive Behavior & Initiative (collapsible secondary settings) */}
      <details className="amadeus-details border border-amber-900/40 bg-black/45 px-3 py-2">
        <summary className="cursor-pointer flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-amber-100 select-none">
          <span className="engraved-label">{t.cortexSec.cognitiveBehaviorTitle}</span>
          <span className="text-[10px] text-orange-300">
            {t.cortexSec.idleModes[llmSettings.idleInitiativeMode || 'voice']}
          </span>
        </summary>

        <div className="space-y-4 pt-3 mt-2 border-t border-amber-900/25">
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
      </details>

      {/* Shortcut to unified Model Hub tab (Memory / Embeddings tier) */}
      <ModelHubShortcut t={t} filter="memory" onOpenModelHub={onOpenModelHub} />
    </div>
  );
};
