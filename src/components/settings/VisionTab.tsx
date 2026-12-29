import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Check,
  Cloud,
  Cpu,
  Eye,
  KeyRound,
  Loader2,
  RefreshCw,
  Server,
  ShieldCheck,
  Sparkles,
  Trash2,
} from 'lucide-react';
import {
  BackendService,
  type LocalVisionModelEntry,
  type VisionStatusSnapshot,
} from '../../services/backendService';
import {
  VISION_PROACTIVE_STYLE_PRESETS,
  type VisionCaptureMode,
  type VisionEngineMode,
  type VisionProactiveMode,
  type VisionProactiveStyle,
  type VisionQualityPreset,
  type VisionSettings,
} from '../../services/vision/types';
import { getUiText } from '../../i18n';
import { EngravedToggleRow } from './EngravedToggleRow';
import { ModelHubShortcut } from './ModelHubPanel';
import { PlasmaMeter } from './PlasmaMeter';
import { modelHubMonitor } from '../../services/modelHubMonitor';
import type { ModelHubFilter } from '../../services/modelHub';

interface VisionTabProps {
  visionSettings: VisionSettings;
  onSaveVisionSettings: (patch: Partial<VisionSettings>) => void;
  onRevokeCloudConsents: () => void;
  onOpenModelHub?: (filter: ModelHubFilter) => void;
  onVisionStatusUpdated?: (status: VisionStatusSnapshot) => void;
  lang?: string;
}

export const VisionTab: React.FC<VisionTabProps> = ({
  visionSettings,
  onSaveVisionSettings,
  onRevokeCloudConsents,
  onOpenModelHub,
  onVisionStatusUpdated,
  lang,
}) => {
  const ui = getUiText(lang);
  const t = ui.vision.settings;
  const settingsT = ui.settingsModal;
  const [visionStatus, setVisionStatus] = useState<VisionStatusSnapshot | null>(null);
  const [localModels, setLocalModels] = useState<LocalVisionModelEntry[]>([]);
  const [isDetecting, setIsDetecting] = useState(false);
  const [detectMsg, setDetectMsg] = useState<string | null>(null);
  const [isTesting, setIsTesting] = useState(false);
  const [testResult, setTestResult] = useState<{ ok: boolean; msg: string } | null>(null);
  const mountedRef = useRef(true);
  const onVisionStatusUpdatedRef = useRef(onVisionStatusUpdated);
  onVisionStatusUpdatedRef.current = onVisionStatusUpdated;

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const refreshVisionStatus = useCallback(async () => {
    const st = await BackendService.getVisionStatus();
    if (!mountedRef.current || !st) return;
    setVisionStatus(st);
    onVisionStatusUpdatedRef.current?.(st);
  }, []);

  useEffect(() => {
    const unsubCatalog = modelHubMonitor.onCatalogUpdated(() => {
      void refreshVisionStatus();
    });
    const unsubVision = modelHubMonitor.onVisionStatusRefreshed((st) => {
      if (!mountedRef.current) return;
      setVisionStatus(st);
      onVisionStatusUpdatedRef.current?.(st);
    });
    return () => {
      unsubCatalog();
      unsubVision();
    };
  }, [refreshVisionStatus]);

  const handleDetectLocal = async () => {
    setIsDetecting(true);
    setDetectMsg(null);
    const res = await BackendService.listLocalVisionModels(visionSettings.localBaseUrl);
    setIsDetecting(false);
    if (res.ok && res.models.length > 0) {
      setLocalModels(res.models);
      if (!visionSettings.localModel) {
        onSaveVisionSettings({ localModel: res.models[0].id });
      }
      setDetectMsg(t.detectedCount.replace('{n}', String(res.models.length)));
    } else {
      setLocalModels([]);
      setDetectMsg(res.error || t.detectFailed);
    }
  };

  const handleTestLocal = async () => {
    setIsTesting(true);
    setTestResult(null);
    const res = await BackendService.testLocalVision(visionSettings.localBaseUrl, visionSettings.localModel);
    setIsTesting(false);
    if (res.ok) {
      setTestResult({
        ok: true,
        msg: `${t.testOkPrefix} (${res.model}${res.latency_ms != null ? ` • ${res.latency_ms}ms` : ''})`,
      });
    } else {
      setTestResult({ ok: false, msg: res.error || t.testFailed });
    }
  };

  const consentedProviders = Object.entries(visionSettings.cloudConsentProviders || {})
    .filter(([, allowed]) => Boolean(allowed))
    .map(([k]) => k.toUpperCase());

  const engineCards: { id: VisionEngineMode; title: string; desc: string; icon: React.FC<{ className?: string }> }[] = [
    { id: 'auto', title: t.engineAutoTitle, desc: t.engineAutoDesc, icon: Cloud },
    { id: 'local', title: t.engineLocalTitle, desc: t.engineLocalDesc, icon: Server },
    { id: 'dedicated_cloud', title: t.engineDedicatedTitle, desc: t.engineDedicatedDesc, icon: KeyRound },
  ];

  const qualityOptions: { id: VisionQualityPreset; label: string; hint: string }[] = [
    { id: 'eco', label: 'ECO', hint: '~260 tok' },
    { id: 'balanced', label: 'BALANCED', hint: '~520 tok' },
    { id: 'hd', label: 'HD CODE', hint: '1280px' },
  ];

  const proactiveModes: { id: VisionProactiveMode; label: string }[] = [
    { id: 'off', label: t.proactiveOff },
    { id: 'silent', label: t.proactiveSilent },
    { id: 'voice', label: t.proactiveVoice },
  ];

  const proactiveStyles: { id: VisionProactiveStyle; title: string; desc: string }[] = [
    { id: 'companion', title: t.proactiveStyleCompanionTitle, desc: t.proactiveStyleCompanionDesc },
    { id: 'focus', title: t.proactiveStyleFocusTitle, desc: t.proactiveStyleFocusDesc },
  ];

  return (
    <div className="space-y-6">
      {/* 1. 3-Tier Vision Engine */}
      <div className="space-y-2.5">
        <div className="engraved-label flex items-center gap-1.5">
          <Eye className="w-3.5 h-3.5 text-orange-400" />
          <span>{t.engineSectionLabel}</span>
        </div>
        <div className="grid grid-cols-1 md:grid-cols-3 gap-2.5">
          {engineCards.map((card) => {
            const Icon = card.icon;
            const active = visionSettings.engineMode === card.id;
            return (
              <button
                key={card.id}
                type="button"
                onClick={() => onSaveVisionSettings({ engineMode: card.id })}
                className={`p-3 text-left border transition-all space-y-1.5 ${
                  active
                    ? 'border-orange-400 bg-orange-950/25 shadow-[0_0_14px_rgba(249,115,22,0.2)]'
                    : 'border-amber-900/50 bg-black/50 hover:border-amber-700/70'
                }`}
              >
                <div className="flex items-center justify-between">
                  <Icon className={`w-4 h-4 ${active ? 'text-orange-400' : 'text-zinc-400'}`} />
                  {active && <Check className="w-3.5 h-3.5 text-emerald-400" />}
                </div>
                <div className="text-xs font-bold text-amber-100 font-sans">{card.title}</div>
                <div className="text-[10px] text-zinc-400 font-sans leading-snug">{card.desc}</div>
              </button>
            );
          })}
        </div>

        {/* Tier 2 Local VLM Panel */}
        {visionSettings.engineMode === 'local' && (
          <div className="p-3.5 border border-emerald-500/40 bg-emerald-950/15 space-y-3">
            <div className="text-[11px] text-emerald-200 font-sans">
              {t.localQuickHint}{' '}
              <code className="px-1.5 py-0.5 bg-black/70 border border-emerald-800/60 text-emerald-300 font-mono">
                ollama pull qwen2.5vl:7b
              </code>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
              <div className="space-y-1">
                <label htmlFor="setup-vision-local-url" className="text-[10px] text-zinc-400 uppercase block">
                  {t.localUrlLabel}
                </label>
                <input
                  id="setup-vision-local-url"
                  type="text"
                  value={visionSettings.localBaseUrl}
                  onChange={(e) => onSaveVisionSettings({ localBaseUrl: e.target.value })}
                  placeholder="http://127.0.0.1:11434/v1"
                  className="w-full h-9 bg-black/85 border border-amber-900/60 focus:border-orange-400 px-2.5 text-amber-100 font-mono text-xs outline-none"
                />
              </div>
              <div className="space-y-1">
                <label htmlFor="setup-vision-local-model" className="text-[10px] text-zinc-400 uppercase block">
                  {t.localModelLabel}
                </label>
                {localModels.length > 0 ? (
                  <select
                    id="setup-vision-local-model"
                    value={visionSettings.localModel}
                    onChange={(e) => onSaveVisionSettings({ localModel: e.target.value })}
                    className="w-full h-9 bg-black/85 border border-amber-900/60 focus:border-orange-400 px-2.5 text-amber-100 font-mono text-xs outline-none"
                  >
                    {localModels.map((m) => (
                      <option key={m.id} value={m.id} className="bg-zinc-950">
                        {m.visionLikely ? `★ ${m.id}` : m.id}
                      </option>
                    ))}
                  </select>
                ) : (
                  <input
                    id="setup-vision-local-model"
                    type="text"
                    value={visionSettings.localModel}
                    onChange={(e) => onSaveVisionSettings({ localModel: e.target.value })}
                    placeholder="qwen2.5vl:7b"
                    className="w-full h-9 bg-black/85 border border-amber-900/60 focus:border-orange-400 px-2.5 text-amber-100 font-mono text-xs outline-none"
                  />
                )}
              </div>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <button
                type="button"
                onClick={() => void handleDetectLocal()}
                disabled={isDetecting}
                className="px-3 py-1.5 border border-amber-800/70 bg-black/70 hover:border-orange-400 text-amber-200 text-[11px] flex items-center gap-1.5 disabled:opacity-50"
              >
                {isDetecting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <RefreshCw className="w-3.5 h-3.5" />}
                <span>{t.detectModelsBtn}</span>
              </button>
              <button
                type="button"
                onClick={() => void handleTestLocal()}
                disabled={isTesting || !visionSettings.localModel.trim()}
                className="px-3 py-1.5 border border-emerald-500/60 bg-emerald-950/40 hover:bg-emerald-900/50 text-emerald-200 text-[11px] flex items-center gap-1.5 disabled:opacity-50"
              >
                {isTesting ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Sparkles className="w-3.5 h-3.5" />}
                <span>{t.testVisionBtn}</span>
              </button>
              {detectMsg && <span className="text-[11px] text-zinc-300 font-sans">{detectMsg}</span>}
              {testResult && (
                <span className={`text-[11px] font-sans ${testResult.ok ? 'text-emerald-300' : 'text-rose-300'}`}>
                  {testResult.msg}
                </span>
              )}
            </div>
          </div>
        )}

        {/* Dedicated Cloud Key Panel */}
        {visionSettings.engineMode === 'dedicated_cloud' && (
          <div className="p-3.5 border border-amber-900/50 bg-black/50 space-y-2">
            <label htmlFor="setup-vision-dedicated-key" className="engraved-label block">
              {t.dedicatedKeyLabel}
            </label>
            <input
              id="setup-vision-dedicated-key"
              type="password"
              value={visionSettings.dedicatedCloudKey}
              onChange={(e) => onSaveVisionSettings({ dedicatedCloudKey: e.target.value })}
              placeholder="AIzaSy... / gsk_... / sk-or-..."
              className="w-full h-9 bg-black/85 border border-amber-900/60 focus:border-orange-400 px-3 text-amber-100 font-mono text-xs outline-none"
            />
            <p className="text-[10px] text-zinc-400 font-sans">{t.dedicatedKeyHint}</p>
          </div>
        )}
      </div>

      {/* 1.5 Local CPU Perception Packs (0 GB VRAM: camera_local_telemetry & rapidocr_ppocrv5) */}
      <div className="space-y-2.5 pt-3 border-t border-amber-900/30">
        <div className="space-y-1">
          <div className="engraved-label flex items-center gap-1.5">
            <Cpu className="w-3.5 h-3.5 text-emerald-400" />
            <span>{t.localPerceptionSectionLabel}</span>
          </div>
          <p className="text-[11px] text-zinc-400 font-sans">{t.localPerceptionDesc}</p>
        </div>

        {visionStatus?.nativeCapture && (
          <div className="flex flex-wrap items-center gap-1.5 text-[10px] font-mono">
            {[
              {
                id: 'camera',
                label: t.cameraWorkerLabel,
                ready: Boolean(visionStatus.nativeCapture.cameraWorkerAvailable),
              },
              {
                id: 'rapidocr',
                label: t.rapidOcrLabel,
                ready: Boolean(visionStatus.nativeCapture.rapidOcrAvailable),
              },
              ...(visionStatus.nativeCapture.supported
                ? [
                    {
                      id: 'uia',
                      label: t.uiaSensorLabel,
                      ready: Boolean(visionStatus.nativeCapture.uiaAvailable),
                    },
                    {
                      id: 'winrt',
                      label: t.winrtOcrLabel,
                      ready: Boolean(visionStatus.nativeCapture.winrtOcrAvailable),
                    },
                  ]
                : []),
            ].map((item) => (
              <span
                key={item.id}
                className={`px-2 py-0.5 border inline-flex items-center gap-1 ${
                  item.ready
                    ? 'border-emerald-500/50 bg-emerald-950/35 text-emerald-300'
                    : 'border-zinc-700 bg-black/60 text-zinc-400'
                }`}
              >
                <span>{item.label}:</span>
                <span className="font-bold">{item.ready ? t.statusReady : t.statusUnavailable}</span>
              </span>
            ))}
          </div>
        )}

        <ModelHubShortcut
          t={settingsT}
          filter="vision"
          onOpenModelHub={onOpenModelHub}
        />
      </div>

      {/* 2. Capture Mode & Token Quality Preset */}
      <div className="space-y-4 pt-3 border-t border-amber-900/30">
        <EngravedToggleRow
          label={t.captureModeLabel}
          description={t.captureModeDesc}
          onLabel={t.captureLiveLabel}
          offLabel={t.captureEconomyLabel}
          active={visionSettings.captureMode === 'live'}
          onChange={(isLive) =>
            onSaveVisionSettings({ captureMode: (isLive ? 'live' : 'on_demand') as VisionCaptureMode })
          }
        />

        <div className="space-y-1.5">
          <div className="engraved-label">{t.qualityPresetLabel}</div>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
            {qualityOptions.map((opt) => {
              const active = visionSettings.qualityPreset === opt.id;
              return (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => onSaveVisionSettings({ qualityPreset: opt.id })}
                  className={`py-2 px-2.5 border text-center transition-all ${
                    active
                      ? 'border-orange-400 bg-orange-950/30 text-amber-100'
                      : 'border-amber-900/50 bg-black/50 text-zinc-400 hover:text-amber-200'
                  }`}
                >
                  <div className="text-[11px] font-bold">{opt.label}</div>
                  <div className="text-[9px] text-zinc-400">{opt.hint}</div>
                </button>
              );
            })}
          </div>
        </div>
      </div>

      {/* 3. Privacy & Security */}
      <div className="space-y-4 pt-3 border-t border-amber-900/30">
        <div className="engraved-label flex items-center gap-1.5">
          <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />
          <span>{t.privacySectionLabel}</span>
        </div>

        <EngravedToggleRow
          label={t.redactSecretsLabel}
          description={t.redactSecretsDesc}
          active={visionSettings.redactSecrets}
          onChange={(redactSecrets) => onSaveVisionSettings({ redactSecrets })}
        />

        <EngravedToggleRow
          label={t.confirmPreviewLabel}
          description={t.confirmPreviewDesc}
          active={visionSettings.confirmSnapshotPreview}
          onChange={(confirmSnapshotPreview) => onSaveVisionSettings({ confirmSnapshotPreview })}
        />

        <EngravedToggleRow
          label={t.activeWindowLabel}
          description={t.activeWindowDesc}
          active={visionSettings.activeWindowContextEnabled}
          onChange={(activeWindowContextEnabled) => onSaveVisionSettings({ activeWindowContextEnabled })}
        />

        <div className="flex flex-wrap items-center justify-between gap-2 p-2.5 border border-amber-900/40 bg-black/50 text-[11px]">
          <div className="font-sans text-zinc-300">
            <span className="font-mono text-zinc-400 mr-1.5">{t.consentedProvidersLabel}:</span>
            {consentedProviders.length > 0 ? (
              <span className="text-amber-200 font-mono">{consentedProviders.join(', ')}</span>
            ) : (
              <span className="text-zinc-500">{t.noneConsented}</span>
            )}
          </div>
          {consentedProviders.length > 0 && (
            <button
              type="button"
              onClick={onRevokeCloudConsents}
              className="px-2.5 py-1 border border-rose-500/50 bg-rose-950/35 hover:bg-rose-900/50 text-rose-200 text-[10px] font-mono flex items-center gap-1"
            >
              <Trash2 className="w-3 h-3" />
              <span>{t.revokeConsentBtn}</span>
            </button>
          )}
        </div>
      </div>

      {/* 4. Proactive Co-Pilot (Opt-In) */}
      <div className="space-y-4 pt-3 border-t border-amber-900/30">
        <div className="space-y-1.5">
          <div className="engraved-label">{t.proactiveSectionLabel}</div>
          <p className="text-[11px] text-zinc-400 font-sans">{t.proactiveSectionDesc}</p>
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-2 pt-1">
            {proactiveModes.map((m) => {
              const active = visionSettings.proactiveMode === m.id;
              return (
                <button
                  key={m.id}
                  type="button"
                  onClick={() => onSaveVisionSettings({ proactiveMode: m.id })}
                  className={`py-2 px-2.5 border text-[11px] font-bold transition-all ${
                    active
                      ? 'border-orange-400 bg-orange-950/30 text-amber-100'
                      : 'border-amber-900/50 bg-black/50 text-zinc-400 hover:text-amber-200'
                  }`}
                >
                  {m.label}
                </button>
              );
            })}
          </div>
        </div>

        {visionSettings.proactiveMode !== 'off' && (
          <div className="space-y-3 pl-3 border-l-2 border-orange-500/40">
            <div className="space-y-1.5">
              <div className="engraved-label">{t.proactiveStyleLabel}</div>
              <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
                {proactiveStyles.map((st) => {
                  const active = (visionSettings.proactiveStyle || 'companion') === st.id;
                  return (
                    <button
                      key={st.id}
                      type="button"
                      onClick={() =>
                        onSaveVisionSettings({
                          proactiveStyle: st.id,
                          ...VISION_PROACTIVE_STYLE_PRESETS[st.id],
                        })
                      }
                      className={`p-2.5 text-left border transition-all space-y-1 ${
                        active
                          ? 'border-orange-400 bg-orange-950/30 text-amber-100'
                          : 'border-amber-900/50 bg-black/50 text-zinc-400 hover:border-amber-700/70 hover:text-amber-200'
                      }`}
                    >
                      <div className="text-[11px] font-bold font-sans">{st.title}</div>
                      <div className="text-[10px] text-zinc-400 font-sans leading-snug">{st.desc}</div>
                    </button>
                  );
                })}
              </div>
            </div>
            <PlasmaMeter
              label={t.proactiveIntervalLabel}
              displayValue={`${visionSettings.proactiveIntervalSec}s`}
              min={3}
              max={60}
              step={1}
              value={visionSettings.proactiveIntervalSec}
              onChange={(val) => onSaveVisionSettings({ proactiveIntervalSec: val })}
            />
            <PlasmaMeter
              label={t.proactiveCooldownLabel}
              displayValue={`${visionSettings.proactiveCooldownSec}s`}
              min={8}
              max={180}
              step={2}
              value={visionSettings.proactiveCooldownSec}
              onChange={(val) => onSaveVisionSettings({ proactiveCooldownSec: val })}
            />
            <PlasmaMeter
              label={t.proactiveMaxHourLabel}
              displayValue={`${visionSettings.proactiveMaxPerHour}/h`}
              min={10}
              max={180}
              step={10}
              value={visionSettings.proactiveMaxPerHour}
              onChange={(val) => onSaveVisionSettings({ proactiveMaxPerHour: val })}
            />
            <EngravedToggleRow
              label={t.proactiveCameraLabel}
              description={t.proactiveCameraDesc}
              active={visionSettings.proactiveIncludeCamera}
              onChange={(proactiveIncludeCamera) => onSaveVisionSettings({ proactiveIncludeCamera })}
            />
          </div>
        )}
      </div>
    </div>
  );
};
