import React, { useEffect, useRef, useState } from 'react';
import { Activity, AlertTriangle, Globe, Loader2, Radio, Trash2, Upload } from 'lucide-react';
import { AppLanguage, QwenWorkerStatus, TtsFallbackEngine, VoiceSettings } from '../../types/amadeus';
import { BackendService, type ModelHubCatalogSnapshot } from '../../services/backendService';
import { getBcp47Lang, getUiText } from '../../i18n';
import { DEFAULT_TTS_FALLBACKS } from '../../hooks/usePersistedSettings';
import { EngravedToggleRow } from './EngravedToggleRow';
import { PlasmaMeter } from './PlasmaMeter';
import { ModelHubShortcut } from './ModelHubPanel';
import { modelHubMonitor } from '../../services/modelHubMonitor';
import type { ModelHubFilter } from '../../services/modelHub';
import {
  getStoredWorkerToken,
  parseWorkerEndpointInput,
  setStoredWorkerToken,
} from '../../utils/workerEndpoint';

type SettingsUi = ReturnType<typeof getUiText>['settingsModal'];

const DEFAULT_FALLBACK_ENGINES: { id: TtsFallbackEngine; label: string }[] = [
  { id: 'qwen_local', label: 'Qwen3 Local (:8005)' },
  { id: 'pocket', label: 'Pocket TTS (EN CPU)' },
  { id: 'kokoro', label: 'Kokoro-TTS 82M' },
  { id: 'edge_rvc', label: 'Edge-TTS + RVC v2' },
  { id: 'web_speech', label: 'Web Speech Nativo' },
];

interface VoiceTabProps {
  t: SettingsUi;
  currentUiLang: AppLanguage;
  currentConvLang: AppLanguage;
  onChangeUiLang?: (lang: AppLanguage) => void;
  voiceSettings: VoiceSettings;
  onSaveVoiceSettings: (settings: VoiceSettings) => void;
  availableVoices: SpeechSynthesisVoice[];
  availableRvcModels: string[];
  qwenPingStatus: QwenWorkerStatus | null;
  isPinging: boolean;
  handlePingWorker: (targetUrl?: string) => void;
  toggleFallbackEngine: (engineId: TtsFallbackEngine) => void;
  handleTestVoice: () => void;
  isTestingVoice: boolean;
  voiceTestError: string | null;
  onOpenModelHub?: (filter: ModelHubFilter) => void;
}

export const VoiceTab: React.FC<VoiceTabProps> = ({
  t,
  currentUiLang,
  currentConvLang,
  onChangeUiLang,
  voiceSettings,
  onSaveVoiceSettings,
  availableVoices,
  availableRvcModels,
  qwenPingStatus,
  isPinging,
  handlePingWorker,
  toggleFallbackEngine,
  handleTestVoice,
  isTestingVoice,
  voiceTestError,
  onOpenModelHub,
}) => {
  const [hubCatalog, setHubCatalog] = useState<ModelHubCatalogSnapshot | null>(
    () => modelHubMonitor.getState().catalog,
  );
  const [workerToken, setWorkerToken] = useState<string>(() => getStoredWorkerToken());
  const [tokenExtractedNotice, setTokenExtractedNotice] = useState<boolean>(false);
  useEffect(() => {
    const unsub = modelHubMonitor.subscribe((s) => setHubCatalog(s.catalog));
    return unsub;
  }, []);
  const [pocketRefs, setPocketRefs] = useState<string[]>([]);
  const [uploadingRef, setUploadingRef] = useState(false);
  const [refError, setRefError] = useState<string | null>(null);
  const refInputRef = useRef<HTMLInputElement | null>(null);
  const qwenGpuItem = hubCatalog?.items.find((i) => i.id === 'qwen3-tts-gpu');
  const pocketItem = hubCatalog?.items.find((i) => i.id === 'pocket_tts_en_int8');
  const hasNvidiaGpu = hubCatalog?.gpu ? Boolean(hubCatalog.gpu.available) : true;
  const qwenLocalDrift = Boolean(qwenGpuItem && qwenGpuItem.needs_repair && !qwenGpuItem.installed);
  const qwenLocalMissing = Boolean(qwenGpuItem && !qwenGpuItem.installed && !qwenLocalDrift);
  const pocketMissing = Boolean(pocketItem && !pocketItem.installed);

  useEffect(() => {
    let cancelled = false;
    BackendService.getVoiceModels().then((models) => {
      if (!cancelled && models && Array.isArray(models.pocket_ref_voices)) {
        setPocketRefs(models.pocket_ref_voices);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [hubCatalog]);

  const handleUploadPocketRef = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    e.target.value = '';
    if (!file) return;
    if (!voiceSettings.pocketVoiceConsent) {
      setRefError(t.voiceSec.pocketConsentRequiredErr);
      return;
    }
    setRefError(null);
    setUploadingRef(true);
    try {
      const res = await BackendService.uploadPocketReference(file, true);
      setPocketRefs(res.pocket_ref_voices || []);
      onSaveVoiceSettings({
        ...voiceSettings,
        pocketRefVoice: res.ref_id,
        pocketVoiceConsent: true,
      });
    } catch (err: any) {
      setRefError(err?.message || t.voiceSec.pocketUploadErr);
    } finally {
      setUploadingRef(false);
    }
  };

  const handleDeletePocketRef = async (refId: string) => {
    setRefError(null);
    try {
      const res = await BackendService.deletePocketReference(refId);
      setPocketRefs(res.pocket_ref_voices || []);
      if (voiceSettings.pocketRefVoice === refId) {
        onSaveVoiceSettings({ ...voiceSettings, pocketRefVoice: '' });
      }
    } catch (err: any) {
      setRefError(err?.message || t.voiceSec.pocketUploadErr);
    }
  };

  return (
  <div className="space-y-6">
    {/* Trilingual & Canonical Voice Settings */}
    <div className="p-4 border border-amber-900/60 bg-black/60 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-amber-900/40 pb-2">
        <span className="engraved-serif text-xs font-bold text-orange-400 tracking-wider">
          {t.langSectionTitle}
        </span>
        <span className="text-[10px] font-mono text-zinc-400 uppercase">
          MULTILINGUAL ENGINE
        </span>
      </div>

      {/* 1. Interface Language (UI) */}
      <div className="space-y-2">
        <div>
          <label className="engraved-label block text-xs">
            {t.uiLangLabel}
          </label>
          <p className="text-[11px] text-zinc-400 font-sans mt-0.5">
            {t.uiLangDesc}
          </p>
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
          {(['pt', 'en', 'ja', 'zh'] as AppLanguage[]).map((lCode) => {
            const isSelected = currentUiLang === lCode;
            const shortName = { pt: 'Português (BR)', en: 'English (US)', ja: '日本語', zh: '简体中文' }[lCode];
            return (
              <button
                key={`ui-${lCode}`}
                type="button"
                title={t.langOptions[lCode]}
                onClick={() => {
                  onChangeUiLang?.(lCode);
                }}
                className={`py-2 px-3 border text-left font-mono text-xs transition-all ${
                  isSelected
                    ? 'border-amber-400 bg-amber-500/20 text-amber-100 shadow-[0_0_12px_rgba(245,158,11,0.3)]'
                    : 'border-amber-900/40 bg-black/50 text-zinc-400 hover:text-zinc-200'
                }`}
              >
                <div className="font-bold text-amber-300 uppercase">{lCode.toUpperCase()}</div>
                <div className="text-[10px] text-zinc-400 truncate mt-0.5">
                  {shortName}
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* 2. Conversation Language (Dialogue, Voice, STT) */}
      <div className="pt-3 border-t border-amber-900/40 space-y-2">
        <div>
          <label className="engraved-label block text-xs">
            {t.convLangLabel}
          </label>
          <p className="text-[11px] text-zinc-400 font-sans mt-0.5">
            {t.convLangDesc}
          </p>
        </div>
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
          {(['pt', 'en', 'ja', 'zh'] as AppLanguage[]).map((lCode) => {
            const isSelected = currentConvLang === lCode;
            const shortName = { pt: 'Português (BR)', en: 'English (US)', ja: '日本語', zh: '简体中文' }[lCode];
            return (
              <button
                key={`conv-${lCode}`}
                type="button"
                title={t.langOptions[lCode]}
                onClick={() =>
                  onSaveVoiceSettings({
                    ...voiceSettings,
                    lang: getBcp47Lang(lCode),
                  })
                }
                className={`py-2 px-3 border text-left font-mono text-xs transition-all ${
                  isSelected
                    ? 'border-orange-400 bg-orange-500/20 text-amber-100 shadow-[0_0_12px_rgba(249,115,22,0.3)]'
                    : 'border-amber-900/40 bg-black/50 text-zinc-400 hover:text-zinc-200'
                }`}
              >
                <div className="font-bold text-orange-400 uppercase">{lCode.toUpperCase()}</div>
                <div className="text-[10px] text-zinc-400 truncate mt-0.5">
                  {shortName}
                </div>
              </button>
            );
          })}
        </div>
      </div>

      {/* 3. Canonical Voice Toggle (only when conversation language is not Japanese) */}
      {currentConvLang !== 'ja' && (
        <EngravedToggleRow
          className="pt-3 border-t border-amber-900/40 space-y-2"
          label={t.canonicalJpTitle}
          description={t.canonicalJpDesc}
          active={Boolean(voiceSettings.canonicalJpVoice)}
          onChange={(canonicalJpVoice) => onSaveVoiceSettings({ ...voiceSettings, canonicalJpVoice })}
        />
      )}
    </div>

    {/* Shortcut to unified Model Hub tab (TTS tier) */}
    <ModelHubShortcut t={t} filter="tts" onOpenModelHub={onOpenModelHub} />

    {/* Primary Engine Row */}
    <div className="space-y-2">
      <span className="engraved-label block">{t.voiceSec.primaryEngineLabel}</span>
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-2.5">
        {[
          {
            id: 'qwen3' as const,
            title: t.voiceSec.engineQwenTitle,
            sub: t.voiceSec.engineQwenSub,
          },
          {
            id: 'pocket' as const,
            title: t.voiceSec.enginePocketTitle,
            sub: t.voiceSec.enginePocketSub,
          },
          {
            id: 'kokoro' as const,
            title: t.voiceSec.engineKokoroTitle,
            sub: t.voiceSec.engineKokoroSub,
          },
          {
            id: 'edge_rvc' as const,
            title: t.voiceSec.engineEdgeTitle,
            sub: t.voiceSec.engineEdgeSub,
          },
        ].map((eng) => {
          const active = (voiceSettings.engine || 'qwen3') === eng.id;
          return (
            <button
              key={eng.id}
              type="button"
              onClick={() => {
                if ((voiceSettings.engine || 'qwen3') !== eng.id) {
                  void BackendService.unloadUnusedVoiceEngines(eng.id, voiceSettings.qwenMode || 'remote');
                }
                onSaveVoiceSettings({ ...voiceSettings, engine: eng.id });
              }}
              className={`p-3 border text-left transition-all ${
                active
                  ? 'border-orange-400 bg-orange-500/15 text-amber-100 shadow-[0_0_16px_rgba(249,115,22,0.25)]'
                  : 'border-amber-900/40 bg-black/50 text-zinc-400 hover:border-orange-500/50 hover:text-zinc-200'
              }`}
            >
              <div className="engraved-serif font-bold text-xs text-orange-400 tracking-wider">
                {eng.title}
              </div>
              <div className="text-[10px] text-zinc-400 font-sans mt-1">{eng.sub}</div>
            </button>
          );
        })}
      </div>
    </div>

    {/* QWEN3-TTS SPECIFIC WORKBENCH */}
    {(voiceSettings.engine || 'qwen3') === 'qwen3' && (
      <div className="p-4 border border-amber-900/50 bg-black/55 space-y-4">
        <EngravedToggleRow
          className=""
          label={t.voiceSec.qwenTopologyLabel}
          onLabel={t.voiceSec.qwenColabToggle}
          offLabel={t.voiceSec.qwenCudaToggle}
          active={(voiceSettings.qwenMode || 'remote') === 'remote'}
          onChange={(isRemote) => {
            const nextMode = isRemote ? 'remote' : 'local';
            if ((voiceSettings.qwenMode || 'remote') !== nextMode) {
              void BackendService.unloadUnusedVoiceEngines('qwen3', nextMode);
              onSaveVoiceSettings({ ...voiceSettings, qwenMode: nextMode });
            }
          }}
        />

        <EngravedToggleRow
          className=""
          label={t.voiceSec.deliveryProtocolLabel}
          onLabel={t.voiceSec.streamToggle}
          offLabel={t.voiceSec.wavToggle}
          active={Boolean(voiceSettings.stream)}
          onChange={(stream) => onSaveVoiceSettings({ ...voiceSettings, stream })}
        />

        {/* Remote Cloudflare Tunnel URL or Local Loopback */}
        {(voiceSettings.qwenMode || 'remote') === 'remote' ? (
          <div className="space-y-2 pt-2 border-t border-amber-900/30">
            <label className="text-[11px] text-amber-200/90 flex items-center gap-1.5">
              <Globe className="w-3.5 h-3.5 text-orange-400" />
              <span>{t.voiceSec.endpointLabel}</span>
            </label>
            <div className="flex flex-col sm:flex-row gap-2">
              <input
                type="url"
                placeholder="https://seu-tunel.trycloudflare.com#token=..."
                value={voiceSettings.qwenRemoteUrl || ''}
                onChange={(e) => {
                  const parsed = parseWorkerEndpointInput(e.target.value);
                  onSaveVoiceSettings({
                    ...voiceSettings,
                    qwenRemoteUrl: parsed.url,
                  });
                  if (parsed.extractedToken && parsed.token) {
                    setWorkerToken(parsed.token);
                    setStoredWorkerToken(parsed.token);
                    setTokenExtractedNotice(true);
                    void BackendService.configureGpuWorker(parsed.url, parsed.token);
                  } else {
                    setTokenExtractedNotice(false);
                    void BackendService.configureGpuWorker(parsed.url, undefined);
                  }
                }}
                className="flex-1 h-9 px-3 bg-black/85 border border-amber-900/60 focus:border-orange-400 text-amber-100 font-mono text-xs outline-none"
              />
              <button
                type="button"
                onClick={() => handlePingWorker(voiceSettings.qwenRemoteUrl)}
                disabled={isPinging}
                className="copper-capsule h-9 px-4 flex items-center justify-center gap-1.5 text-amber-200 hover:text-white disabled:opacity-50 shrink-0"
              >
                {isPinging ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin text-orange-400" />
                ) : (
                  <Activity className="w-3.5 h-3.5 text-orange-400" />
                )}
                <span className="engraved-serif text-[11px] font-bold">{t.voiceSec.pingBtn}</span>
              </button>
            </div>
            <div className="space-y-1">
              <label className="text-[10px] text-zinc-400 block">{t.voiceSec.workerTokenLabel}</label>
              <input
                type="password"
                autoComplete="off"
                placeholder={t.voiceSec.workerTokenPlaceholder}
                value={workerToken}
                onChange={(e) => {
                  const nextTok = e.target.value.trim();
                  setWorkerToken(nextTok);
                  setStoredWorkerToken(nextTok);
                  setTokenExtractedNotice(false);
                  void BackendService.configureGpuWorker(
                    voiceSettings.qwenRemoteUrl || '',
                    nextTok,
                    !nextTok,
                  );
                }}
                className="w-full h-8 px-3 bg-black/85 border border-amber-900/50 focus:border-orange-400 text-amber-100 font-mono text-xs outline-none"
              />
              {tokenExtractedNotice && (
                <p className="text-[10px] text-emerald-400 font-sans">
                  {t.voiceSec.workerTokenExtractedNotice}
                </p>
              )}
            </div>
          </div>
        ) : (
          <div className="space-y-2 pt-2 border-t border-amber-900/30 text-[11px]">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-zinc-400">{t.voiceSec.loopbackLabel} <code className="text-amber-300">http://127.0.0.1:8005</code></span>
              <button
                type="button"
                onClick={() => handlePingWorker('http://127.0.0.1:8005')}
                className="text-orange-400 hover:underline flex items-center gap-1"
              >
                <Activity className="w-3.5 h-3.5" />
                <span>{t.voiceSec.checkLocalWorkerBtn}</span>
              </button>
            </div>
            {!hasNvidiaGpu ? (
              <div className="flex items-start gap-2 p-2 border border-amber-500/40 bg-amber-950/25 text-amber-200 font-sans">
                <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
                <span>{t.voiceSec.qwenLocalNoGpuNotice}</span>
              </div>
            ) : qwenLocalDrift ? (
              <div className="flex items-start gap-2 p-2 border border-amber-500/50 bg-amber-950/30 text-amber-200 font-sans">
                <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
                <span>{t.voiceSec.qwenLocalDriftNotice}</span>
              </div>
            ) : qwenLocalMissing ? (
              <div className="flex items-start gap-2 p-2 border border-amber-500/40 bg-amber-950/25 text-amber-200 font-sans">
                <AlertTriangle className="w-3.5 h-3.5 text-amber-400 shrink-0 mt-0.5" />
                <span>{t.voiceSec.qwenLocalNotInstalledNotice}</span>
              </div>
            ) : null}
          </div>
        )}

        {/* Live Worker Telemetry Bar */}
        <div className="flex flex-wrap items-center justify-between gap-2 px-3 py-1.5 bg-black/80 border border-zinc-800 text-[11px]">
          <span className="text-zinc-400">{t.voiceSec.telemetryLabel}</span>
          {qwenPingStatus ? (
            qwenPingStatus.status === 'ready' ? (
              <span className="text-emerald-400 font-bold flex items-center gap-1.5">
                <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse" />
                {t.voiceSec.statusReady} • {qwenPingStatus.device || 'GPU'} ({qwenPingStatus.ping_ms}ms)
              </span>
            ) : qwenPingStatus.status === 'initializing' || qwenPingStatus.status === 'warming_up' ? (
              <span className="text-amber-400 font-bold flex items-center gap-1.5">
                <Loader2 className="w-3 h-3 animate-spin" />
                {t.voiceSec.statusLoading} ({qwenPingStatus.ping_ms}ms)
              </span>
            ) : (
              <span className="text-rose-400 font-bold">
                {t.voiceSec.statusOffline} ({qwenPingStatus.error ? t.voiceSec.statusUnreachable : t.voiceSec.statusDisconnected})
              </span>
            )
          ) : (
            <span className="text-zinc-500">{t.voiceSec.statusUnchecked}</span>
          )}
        </div>
      </div>
    )}

    {/* POCKET TTS (EN CPU) SPECIFIC WORKBENCH */}
    {voiceSettings.engine === 'pocket' && (
      <div className="p-4 border border-amber-900/50 bg-black/55 space-y-4">
        <p className="text-[11px] font-sans text-zinc-300">{t.voiceSec.pocketRoutingNote}</p>
        {pocketMissing && (
          <div className="p-2.5 border border-amber-500/40 bg-amber-950/25 text-amber-200 text-[11px] font-sans flex items-start gap-2">
            <AlertTriangle className="w-3.5 h-3.5 mt-0.5 shrink-0 text-amber-400" />
            <span>{t.voiceSec.pocketNotInstalledNotice}</span>
          </div>
        )}

        {/* Voice reference selector (default Apache-2.0 Bria vs custom zero-shot WAV with ADR-02 consent) */}
        <div className="space-y-2.5 pt-2 border-t border-amber-900/30">
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <span className="engraved-label">{t.voiceSec.pocketRefVoiceLabel}</span>
            <div className="flex items-center gap-2">
              <select
                value={voiceSettings.pocketVoiceConsent ? (voiceSettings.pocketRefVoice || '') : ''}
                onChange={(e) =>
                  onSaveVoiceSettings({
                    ...voiceSettings,
                    pocketRefVoice: e.target.value,
                  })
                }
                className="h-8 px-3 bg-black border border-amber-900/60 text-amber-100 text-xs outline-none focus:border-orange-400"
              >
                <option value="">{t.voiceSec.pocketDefaultVoiceOption}</option>
                {pocketRefs.map((refId) => (
                  <option
                    key={refId}
                    value={refId}
                    disabled={!voiceSettings.pocketVoiceConsent}
                  >
                    {refId}.wav
                  </option>
                ))}
              </select>
              {voiceSettings.pocketRefVoice && pocketRefs.includes(voiceSettings.pocketRefVoice) && (
                <button
                  type="button"
                  onClick={() => void handleDeletePocketRef(voiceSettings.pocketRefVoice!)}
                  title={t.voiceSec.pocketDeleteRefTitle}
                  className="h-8 px-2 border border-red-900/60 bg-black/70 text-red-400 hover:text-red-300 hover:border-red-500"
                >
                  <Trash2 className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
          </div>

          {/* ADR-02 Explicit Voice Owner Consent Gate */}
          <div className="p-3 border border-amber-700/50 bg-amber-950/20 space-y-2">
            <div className="flex items-start gap-2 text-[11px] font-sans text-amber-200/90">
              <AlertTriangle className="w-3.5 h-3.5 mt-0.5 shrink-0 text-amber-400" />
              <span>{t.voiceSec.pocketConsentWarning}</span>
            </div>
            <label className="flex items-start gap-2 cursor-pointer text-[11px] font-sans text-zinc-200">
              <input
                type="checkbox"
                checked={Boolean(voiceSettings.pocketVoiceConsent)}
                onChange={(e) => {
                  const consented = e.target.checked;
                  onSaveVoiceSettings({
                    ...voiceSettings,
                    pocketVoiceConsent: consented,
                    ...(consented ? {} : { pocketRefVoice: '' }),
                  });
                }}
                className="mt-0.5 accent-orange-500"
              />
              <span>{t.voiceSec.pocketConsentCheckbox}</span>
            </label>
            <div className="flex items-center gap-2 pt-1">
              <input
                ref={refInputRef}
                type="file"
                accept=".wav,audio/wav"
                onChange={(e) => void handleUploadPocketRef(e)}
                className="hidden"
              />
              <button
                type="button"
                disabled={!voiceSettings.pocketVoiceConsent || uploadingRef}
                onClick={() => refInputRef.current?.click()}
                className="px-3 py-1.5 border border-amber-900/60 bg-black/75 text-[11px] font-mono text-amber-200 hover:border-orange-400 inline-flex items-center gap-1.5 disabled:opacity-40 disabled:cursor-not-allowed"
              >
                {uploadingRef ? <Loader2 className="w-3 h-3 animate-spin" /> : <Upload className="w-3 h-3 text-orange-400" />}
                <span>{t.voiceSec.pocketUploadRefBtn}</span>
              </button>
              {refError && <span className="text-[11px] text-red-400 font-sans">{refError}</span>}
            </div>
          </div>
        </div>
      </div>
    )}

    {/* KOKORO-TTS SPECIFIC WORKBENCH */}
    {voiceSettings.engine === 'kokoro' && (
      <div className="p-4 border border-amber-900/50 bg-black/55 space-y-4">
        <p className="text-[11px] font-sans text-zinc-400">{t.voiceSec.kokoroTrilingualNote}</p>
        <EngravedToggleRow
          className=""
          label={t.voiceSec.kokoroRvcLabel}
          active={Boolean(voiceSettings.useRvc)}
          onChange={(useRvc) => onSaveVoiceSettings({ ...voiceSettings, useRvc })}
        />

        {voiceSettings.useRvc && (
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 sm:gap-4 pt-2 border-t border-amber-900/30">
            <span className="text-zinc-300">{t.voiceSec.rvcModelLabel}</span>
            <select
              value={voiceSettings.rvcModel || 'KurisuRVCv147'}
              onChange={(e) =>
                onSaveVoiceSettings({ ...voiceSettings, rvcModel: e.target.value })
              }
              className="h-8 w-full sm:w-auto max-w-full px-3 bg-black border border-amber-900/60 text-amber-100 text-xs outline-none focus:border-orange-400"
            >
              {availableRvcModels.map((m) => (
                <option key={m} value={m}>
                  {m}
                </option>
              ))}
            </select>
          </div>
        )}
      </div>
    )}

    {/* EDGE-TTS + RVC SPECIFIC WORKBENCH */}
    {voiceSettings.engine === 'edge_rvc' && (
      <div className="p-4 border border-amber-900/50 bg-black/55 space-y-4">
        <EngravedToggleRow
          className=""
          label={t.voiceSec.baseVoiceSourceLabel}
          onLabel={t.voiceSec.edgeNeuralToggle}
          offLabel={t.voiceSec.browserVoiceToggle}
          active={voiceSettings.useNeural !== false}
          onChange={(useNeural) => onSaveVoiceSettings({ ...voiceSettings, useNeural })}
        />

        {voiceSettings.useNeural !== false ? (
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <span className="text-zinc-300">{t.voiceSec.neuralVoiceBaseLabel}</span>
            <select
              value={voiceSettings.neuralVoice || 'pt-BR-FranciscaNeural'}
              onChange={(e) =>
                onSaveVoiceSettings({ ...voiceSettings, neuralVoice: e.target.value })
              }
              className="h-8 w-full sm:w-auto sm:max-w-[260px] max-w-full px-3 bg-black border border-amber-900/60 text-amber-100 text-xs outline-none focus:border-orange-400"
            >
              <option value="pt-BR-FranciscaNeural">Francisca Neural (pt-BR)</option>
              <option value="pt-BR-ThalitaNeural">Thalita Neural (pt-BR)</option>
              <option value="pt-BR-ElzaNeural">Elza Neural (pt-BR)</option>
              <option value="ja-JP-NanamiNeural">Nanami Neural (ja-JP)</option>
              <option value="ja-JP-AoiNeural">Aoi Neural (ja-JP)</option>
              <option value="en-US-JennyNeural">Jenny Neural (en-US)</option>
              <option value="zh-CN-XiaoxiaoNeural">Xiaoxiao Neural (zh-CN)</option>
              <option value="zh-CN-XiaoyiNeural">Xiaoyi Neural (zh-CN)</option>
            </select>
          </div>
        ) : (
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2">
            <span className="text-zinc-300">{t.voiceSec.osVoiceLabel}</span>
            <select
              value={voiceSettings.voiceURI || ''}
              onChange={(e) =>
                onSaveVoiceSettings({ ...voiceSettings, voiceURI: e.target.value })
              }
              className="h-8 w-full sm:w-auto sm:max-w-[260px] max-w-full px-3 bg-black border border-amber-900/60 text-amber-100 text-xs outline-none focus:border-orange-400"
            >
              <option value="">{t.voiceSec.osVoiceDefault}</option>
              {availableVoices.map((v) => (
                <option key={v.voiceURI} value={v.voiceURI}>
                  {v.name} ({v.lang})
                </option>
              ))}
            </select>
          </div>
        )}

        <EngravedToggleRow
          className="pt-2 border-t border-amber-900/30"
          label={t.voiceSec.rvcCloningLabel}
          active={Boolean(voiceSettings.useRvc)}
          onChange={(useRvc) =>
            onSaveVoiceSettings(
              useRvc ? { ...voiceSettings, useRvc: true, useNeural: true } : { ...voiceSettings, useRvc: false }
            )
          }
        />

        {voiceSettings.useRvc && (
          <div className="space-y-4 pt-2">
            <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-2 sm:gap-4">
              <span className="text-zinc-300">{t.voiceSec.rvcModelLabel}</span>
              <select
                value={voiceSettings.rvcModel || 'KurisuRVCv147'}
                onChange={(e) =>
                  onSaveVoiceSettings({ ...voiceSettings, rvcModel: e.target.value })
                }
                className="h-8 w-full sm:w-auto max-w-full px-3 bg-black border border-amber-900/60 text-amber-100 text-xs outline-none focus:border-orange-400"
              >
                {availableRvcModels.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <PlasmaMeter
                label={t.voiceSec.rvcPitchLabel}
                displayValue={`${voiceSettings.rvcPitch ?? 0} st`}
                min={-6}
                max={6}
                step={1}
                value={voiceSettings.rvcPitch ?? 0}
                onChange={(val) =>
                  onSaveVoiceSettings({ ...voiceSettings, rvcPitch: Math.round(val) })
                }
              />
              <PlasmaMeter
                label={t.voiceSec.rvcIndexLabel}
                displayValue={`${Math.round((voiceSettings.rvcIndexRate ?? 0.75) * 100)}%`}
                min={0.2}
                max={1.0}
                step={0.05}
                value={voiceSettings.rvcIndexRate ?? 0.75}
                onChange={(val) =>
                  onSaveVoiceSettings({ ...voiceSettings, rvcIndexRate: val })
                }
              />
              <PlasmaMeter
                label="RVC Protect"
                displayValue={`${(voiceSettings.rvcProtect ?? 0.33).toFixed(2)}`}
                min={0.0}
                max={0.5}
                step={0.05}
                value={voiceSettings.rvcProtect ?? 0.33}
                onChange={(val) =>
                  onSaveVoiceSettings({ ...voiceSettings, rvcProtect: val })
                }
              />
            </div>
          </div>
        )}
      </div>
    )}

    {/* STRICT TTS FALLBACK CONTROL */}
    <div className="space-y-3 pt-3 border-t border-amber-900/40">
      <EngravedToggleRow
        className="space-y-1.5"
        label={t.voiceSec.strictTtsLabel}
        description={t.voiceSec.strictTtsDesc}
        active={voiceSettings.allowTtsFallback === false}
        onChange={(strict) => onSaveVoiceSettings({ ...voiceSettings, allowTtsFallback: !strict })}
      />

      {/* Allowed Fallback Queue when Cascade is permitted */}
      {voiceSettings.allowTtsFallback !== false && (
        <div className="p-3 bg-black/50 border border-zinc-800 space-y-2">
          <span className="text-[10px] font-mono text-orange-400 uppercase tracking-wider block">
            {t.voiceSec.fallbackQueueLabel}
          </span>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            {DEFAULT_FALLBACK_ENGINES.map((item) => {
              const currentList = voiceSettings.allowedTtsFallbacks || DEFAULT_TTS_FALLBACKS;
              const isAllowed = currentList.includes(item.id);
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => toggleFallbackEngine(item.id)}
                  className={`px-3 py-1.5 border text-left flex items-center justify-between transition-colors ${
                    isAllowed
                      ? 'border-orange-500/50 bg-orange-500/10 text-amber-100'
                      : 'border-zinc-800 bg-black/40 text-zinc-500'
                  }`}
                >
                  <span>{(t.voiceSec.fallbackEngines as Record<string, string>)[item.id] || item.label}</span>
                  <span className="font-bold text-[10px]">
                    {isAllowed ? t.voiceSec.engineActive : t.voiceSec.engineBlocked}
                  </span>
                </button>
              );
            })}
          </div>
        </div>
      )}
    </div>

    <EngravedToggleRow
      className="pt-2 border-t border-amber-900/30"
      label={t.voiceSec.autoSpeakLabel}
      active={voiceSettings.autoSpeak}
      onChange={(autoSpeak) => onSaveVoiceSettings({ ...voiceSettings, autoSpeak })}
    />

    <EngravedToggleRow
      className="space-y-1.5 pt-2 border-t border-amber-900/30"
      label={t.voiceSec.prosodyFromAffectLabel}
      description={t.voiceSec.prosodyFromAffectDesc}
      active={Boolean(voiceSettings.prosodyFromAffect)}
      onChange={(prosodyFromAffect) => onSaveVoiceSettings({ ...voiceSettings, prosodyFromAffect })}
    />

    <EngravedToggleRow
      className="space-y-1.5 pt-2 border-t border-amber-900/30"
      label={t.voiceSec.microFillersLabel}
      description={t.voiceSec.microFillersDesc}
      active={Boolean(voiceSettings.microFillersEnabled)}
      onChange={(microFillersEnabled) => onSaveVoiceSettings({ ...voiceSettings, microFillersEnabled })}
    />

    {/* Prosody Plasma Meters: Rate & Pitch */}
    <div className="grid grid-cols-1 sm:grid-cols-2 gap-5 pt-2">
      <PlasmaMeter
        label={t.voiceSec.prosodyRateLabel}
        displayValue={`${voiceSettings.rate.toFixed(2)}x`}
        min={0.8}
        max={1.4}
        step={0.05}
        value={voiceSettings.rate}
        onChange={(val) => onSaveVoiceSettings({ ...voiceSettings, rate: val })}
      />
      <PlasmaMeter
        label={t.voiceSec.prosodyPitchLabel}
        displayValue={`${voiceSettings.pitch.toFixed(2)}`}
        min={0.8}
        max={1.6}
        step={0.05}
        value={voiceSettings.pitch}
        onChange={(val) => onSaveVoiceSettings({ ...voiceSettings, pitch: val })}
      />
    </div>

    {/* Sample Audio Test Button */}
    <div className="space-y-2 pt-2">
      <button
        type="button"
        onClick={handleTestVoice}
        disabled={isTestingVoice}
        className="copper-capsule w-full py-2.5 flex items-center justify-center gap-2 text-amber-200 hover:text-white disabled:opacity-50"
      >
        {isTestingVoice ? (
          <Loader2 className="w-4 h-4 animate-spin text-orange-400" />
        ) : (
          <Radio className="w-4 h-4 text-orange-400" />
        )}
        <span className="engraved-serif text-xs font-bold tracking-widest">
          {isTestingVoice ? t.voiceSec.testingSampleBtn : t.voiceSec.testSampleBtn}
        </span>
      </button>

      {voiceTestError && (
        <div className="flex items-start gap-2 p-2.5 border border-rose-500/50 bg-rose-950/30 text-rose-200 text-[11px] font-sans">
          <AlertTriangle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
          <span>{voiceTestError}</span>
        </div>
      )}
    </div>
  </div>
  );
};
