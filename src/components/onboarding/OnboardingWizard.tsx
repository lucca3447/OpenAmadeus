import React, { useEffect, useRef, useState } from 'react';
import {
  ArrowLeft,
  ArrowRight,
  Check,
  CheckCircle2,
  Cpu,
  ExternalLink,
  Globe,
  ImagePlus,
  Loader2,
  Sparkles,
  Volume2,
  X,
} from 'lucide-react';
import { useModalDialog } from '../../hooks/useModalDialog';
import { getBcp47Lang, getUiText } from '../../i18n';
import {
  BUILTIN_LLM_PRESETS,
  createConnectionFromPreset,
  suggestPresetFromKeyPrefix,
} from '../../services/llmCatalog';
import { BackendService, type SpritesStatusSnapshot } from '../../services/backendService';
import type { AppLanguage, PersonaSummary, VoiceSettings } from '../../types/amadeus';
import { SmartBundleCard } from '../settings/ModelHubPanel';
import { SpritesSection } from '../settings/SpritesSection';

interface OnboardingWizardProps {
  isOpen: boolean;
  onClose: () => void;
  uiLang: AppLanguage;
  convLang: AppLanguage;
  onChangeUiLang: (lang: AppLanguage) => void;
  voiceSettings: VoiceSettings;
  onSaveVoiceSettings: (settings: VoiceSettings) => void;
  apiKey: string;
  onSaveApiKey: (key: string, presetId?: string) => void;
  personas: PersonaSummary[];
  activePersonaId: string;
  onSelectPersona: (id: string) => void;
  onSpritesUpdated?: (status: SpritesStatusSnapshot) => void;
  onOpenModelHub?: () => void;
}

export const OnboardingWizard: React.FC<OnboardingWizardProps> = ({
  isOpen,
  onClose,
  uiLang,
  convLang,
  onChangeUiLang,
  voiceSettings,
  onSaveVoiceSettings,
  apiKey,
  onSaveApiKey,
  personas,
  activePersonaId,
  onSelectPersona,
  onSpritesUpdated,
  onOpenModelHub,
}) => {
  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const mountedRef = useRef(true);
  const ui = getUiText(uiLang);
  const t = ui.onboarding;
  const [step, setStep] = useState(0);
  const [bundleAvatarMode, setBundleAvatarMode] = useState<'2d' | '2.5d' | 'live2d' | 'vrm_3d'>('2d');
  const [tempKey, setTempKey] = useState(apiKey);
  const [selectedPreset, setSelectedPreset] = useState<string>(
    () => suggestPresetFromKeyPrefix(apiKey) || 'groq'
  );
  const [testingKey, setTestingKey] = useState(false);
  const [keyResult, setKeyResult] = useState<{ ok: boolean; msg: string } | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (isOpen) {
      setTempKey(apiKey);
      setKeyResult(null);
    }
  }, [isOpen, apiKey]);

  const handleFinish = () => {
    try {
      localStorage.setItem('amadeus_onboarding_done', 'true');
    } catch {
      // ignore storage errors
    }
    if (tempKey.trim() !== apiKey && tempKey.trim()) {
      onSaveApiKey(tempKey.trim(), selectedPreset);
    }
    onClose();
  };

  useModalDialog(dialogRef, isOpen);

  if (!isOpen) return null;

  const stepsMeta = [
    { id: 'lang', icon: Globe, label: t.step1Title },
    { id: 'brain', icon: Cpu, label: t.step2Title },
    { id: 'voice', icon: Volume2, label: t.step3Title },
    { id: 'visual', icon: ImagePlus, label: t.step4Title },
  ];

  const handleTestKey = async () => {
    const cleaned = tempKey.trim();
    if (!cleaned) return;
    setTestingKey(true);
    setKeyResult(null);
    try {
      const conn = createConnectionFromPreset(selectedPreset, {
        id: 'onboarding-test',
        apiKey: cleaned,
        enabled: true,
      });
      const res = await BackendService.testLlmConnection({ connection: conn });
      if (!mountedRef.current) return;
      setKeyResult({
        ok: res.ok,
        msg: res.ok
          ? `${conn.label}: ${res.model || 'OK'} (${res.latencyMs ?? 0} ms)`
          : res.error || t.testKeyError,
      });
      if (res.ok) {
        onSaveApiKey(cleaned, selectedPreset);
      }
    } catch (err: any) {
      if (mountedRef.current) {
        setKeyResult({ ok: false, msg: err?.message || t.testKeyError });
      }
    } finally {
      if (mountedRef.current) setTestingKey(false);
    }
  };

  return (
    <dialog
      ref={dialogRef}
      onClose={handleFinish}
      aria-labelledby="onboarding-wizard-title"
      {...({ closedby: 'any' } as Record<string, string>)}
      className="amadeus-modal-dialog animate-fadeIn select-none"
    >
      <div className="w-[calc(100vw-1rem)] sm:w-[calc(100vw-1.5rem)] max-w-2xl max-h-[90dvh] flex flex-col chalkboard-grid bg-[#0d0a08] border border-orange-500/70 text-amber-100 shadow-[0_0_50px_rgba(249,115,22,0.25)] overflow-hidden">
        {/* Header */}
        <div className="px-4 sm:px-5 py-3 sm:py-3.5 border-b border-amber-900/60 bg-black/80 flex items-center justify-between gap-3">
          <div className="flex items-center gap-2 min-w-0">
            <Sparkles className="w-4 h-4 text-orange-400 shrink-0" />
            <h2 id="onboarding-wizard-title" className="engraved-serif text-xs sm:text-sm font-bold text-amber-100 tracking-wider truncate">
              {t.title}
            </h2>
          </div>
          <button
            type="button"
            onClick={handleFinish}
            className="text-xs font-mono text-zinc-400 hover:text-white inline-flex items-center gap-1 shrink-0"
          >
            <span>{t.skipBtn}</span>
            <X className="w-4 h-4" />
          </button>
        </div>

        {/* Stepper */}
        <div className="px-4 sm:px-5 py-2 sm:py-2.5 border-b border-amber-900/40 bg-black/50 grid grid-cols-2 sm:grid-cols-4 gap-2">
          {stepsMeta.map((s, idx) => {
            const Icon = s.icon;
            const active = idx === step;
            const done = idx < step;
            return (
              <button
                key={s.id}
                type="button"
                onClick={() => setStep(idx)}
                className={`px-2 py-1.5 border text-left font-mono text-[10px] flex items-center gap-1.5 transition-colors ${
                  active
                    ? 'border-orange-400 bg-orange-500/20 text-amber-100'
                    : done
                      ? 'border-emerald-700/60 bg-emerald-950/20 text-emerald-300'
                      : 'border-amber-900/30 bg-black/40 text-zinc-500 hover:text-zinc-300'
                }`}
              >
                {done ? <CheckCircle2 className="w-3.5 h-3.5 shrink-0" /> : <Icon className="w-3.5 h-3.5 shrink-0" />}
                <span className="truncate">{s.label}</span>
              </button>
            );
          })}
        </div>

        {/* Body */}
        <div className="flex-1 p-4 sm:p-5 overflow-y-auto space-y-4">
          {step === 0 && (
            <div className="space-y-4">
              <p className="text-xs text-zinc-300 font-sans leading-relaxed">{t.step1Desc}</p>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2">
                {(['pt', 'en', 'ja', 'zh'] as AppLanguage[]).map((code) => (
                  <button
                    key={code}
                    type="button"
                    onClick={() => {
                      onChangeUiLang(code);
                      onSaveVoiceSettings({ ...voiceSettings, lang: getBcp47Lang(code) });
                    }}
                    className={`py-2.5 px-3 border font-mono text-xs transition-all ${
                      uiLang === code
                        ? 'border-orange-400 bg-orange-500/20 text-amber-100 font-bold'
                        : 'border-amber-900/40 bg-black/50 text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    {code === 'pt'
                      ? 'Português (BR)'
                      : code === 'en'
                        ? 'English'
                        : code === 'ja'
                          ? '日本語'
                          : '简体中文'}
                  </button>
                ))}
              </div>

              {personas.length > 0 && (
                <div className="space-y-2 pt-2 border-t border-amber-900/40">
                  <span className="engraved-label block text-[10px]">{t.personaLabel}</span>
                  <div className="grid grid-cols-1 sm:grid-cols-3 gap-2">
                    {personas.map((p) => (
                      <button
                        key={p.id}
                        type="button"
                        onClick={() => onSelectPersona(p.id)}
                        className={`p-2.5 border text-left transition-all ${
                          activePersonaId === p.id
                            ? 'border-orange-400 bg-orange-500/15 text-amber-100'
                            : 'border-amber-900/40 bg-black/50 text-zinc-400 hover:text-zinc-200'
                        }`}
                      >
                        <div className="font-mono text-xs font-bold text-orange-300">{p.name}</div>
                        <div className="text-[10px] text-zinc-400 line-clamp-2 mt-0.5">{p.title}</div>
                      </button>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {step === 1 && (
            <div className="space-y-4">
              <p className="text-xs text-zinc-300 font-sans leading-relaxed">{t.step2Desc}</p>
              <div className="p-3 border border-orange-500/60 bg-orange-950/20 text-xs font-sans text-amber-100/95 flex flex-wrap items-center justify-between gap-2">
                <span>{t.groqAllInOneTip}</span>
                <a
                  href="https://console.groq.com/keys"
                  target="_blank"
                  rel="noopener noreferrer"
                  className="text-orange-300 hover:text-amber-200 font-mono text-[11px] underline inline-flex items-center gap-1"
                >
                  <span>console.groq.com</span>
                  <ExternalLink className="w-3 h-3" />
                </a>
              </div>

              <div className="flex flex-col sm:flex-row gap-2">
                <select
                  aria-label="Provider preset"
                  value={selectedPreset}
                  onChange={(e) => setSelectedPreset(e.target.value)}
                  className="h-9 px-2.5 bg-black border border-amber-900/60 focus:border-orange-400 text-amber-100 font-mono text-xs outline-none shrink-0"
                >
                  {BUILTIN_LLM_PRESETS.filter((p) => !p.isLocal && p.id !== 'custom').map((p) => (
                    <option key={p.id} value={p.id}>
                      {p.label}
                    </option>
                  ))}
                </select>
                <input
                  type="password"
                  value={tempKey}
                  onChange={(e) => {
                    const val = e.target.value;
                    setTempKey(val);
                    const hint = suggestPresetFromKeyPrefix(val);
                    if (hint) setSelectedPreset(hint);
                  }}
                  placeholder="gsk_... / AIza... / AQ.... / sk-or-..."
                  className="flex-1 min-w-0 h-9 px-3 bg-black border border-amber-900/60 focus:border-orange-400 text-amber-100 font-mono text-xs outline-none"
                />
                <button
                  type="button"
                  disabled={testingKey || !tempKey.trim()}
                  onClick={() => void handleTestKey()}
                  className="copper-capsule px-3.5 h-9 text-xs font-mono text-amber-100 disabled:opacity-40 inline-flex items-center justify-center gap-1.5 shrink-0"
                >
                  {testingKey ? (
                    <Loader2 className="w-3.5 h-3.5 animate-spin text-orange-400" />
                  ) : (
                    <Check className="w-3.5 h-3.5 text-orange-400" />
                  )}
                  <span>{t.testKeyBtn}</span>
                </button>
              </div>

              {keyResult && (
                <div
                  role="status"
                  aria-live="polite"
                  className={`px-3 py-2 border text-xs font-mono ${
                    keyResult.ok
                      ? 'border-emerald-600/60 bg-emerald-950/40 text-emerald-200'
                      : 'border-red-700/60 bg-red-950/40 text-red-200'
                  }`}
                >
                  {keyResult.msg}
                </div>
              )}

              <p className="text-[11px] font-mono text-zinc-500">{t.offlineNote}</p>
            </div>
          )}

          {step === 2 && (
            <div className="space-y-4">
              <p className="text-xs text-zinc-300 font-sans leading-relaxed">{t.step3Desc}</p>
              <div className="flex flex-wrap items-center gap-1.5 text-[10px] font-mono">
                <span className="text-zinc-400">{ui.settingsModal.modelHub.bundleAvatarModeLabel}</span>
                {(
                  [
                    { id: '2d', label: '2D' },
                    { id: '2.5d', label: '2.5D' },
                    { id: 'live2d', label: 'Live2D' },
                    { id: 'vrm_3d', label: 'VRM 3D' },
                  ] as const
                ).map((modeOpt) => (
                  <button
                    key={modeOpt.id}
                    type="button"
                    onClick={() => setBundleAvatarMode(modeOpt.id)}
                    className={`px-2 py-0.5 border transition-colors ${
                      bundleAvatarMode === modeOpt.id
                        ? 'border-orange-400 bg-orange-500/20 text-amber-100 font-bold'
                        : 'border-amber-900/45 bg-black/50 text-zinc-400 hover:text-zinc-200'
                    }`}
                  >
                    {modeOpt.label}
                  </button>
                ))}
              </div>
              <SmartBundleCard
                t={ui.settingsModal}
                lang={uiLang}
                avatarMode={bundleAvatarMode}
                ttsRoute="auto"
                onOpenModelHub={
                  onOpenModelHub
                    ? () => {
                        handleFinish();
                        onOpenModelHub();
                      }
                    : undefined
                }
              />
              <p className="text-[11px] font-mono text-zinc-400">{t.modelHubLaterHint}</p>
            </div>
          )}

          {step === 3 && (
            <div className="space-y-4">
              <p className="text-xs text-zinc-300 font-sans leading-relaxed">{t.step4Desc}</p>
              <SpritesSection t={ui.settingsModal} compact onSpritesUpdated={onSpritesUpdated} />
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="px-4 sm:px-5 py-3 border-t border-amber-900/60 bg-black/80 flex items-center justify-between gap-2">
          <button
            type="button"
            disabled={step === 0}
            onClick={() => setStep((s) => Math.max(0, s - 1))}
            className="px-3 py-1.5 border border-amber-900/50 text-xs font-mono text-zinc-300 hover:text-white disabled:opacity-30 inline-flex items-center gap-1"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            <span>{t.backBtn}</span>
          </button>

          <div className="text-[10px] font-mono text-zinc-500">
            {step + 1} / {stepsMeta.length} · {convLang.toUpperCase()}
          </div>

          {step < stepsMeta.length - 1 ? (
            <button
              type="button"
              onClick={() => setStep((s) => Math.min(stepsMeta.length - 1, s + 1))}
              className="copper-capsule px-4 py-1.5 text-xs font-mono font-bold text-amber-100 hover:text-white inline-flex items-center gap-1"
            >
              <span>{t.nextBtn}</span>
              <ArrowRight className="w-3.5 h-3.5 text-orange-400" />
            </button>
          ) : (
            <button
              type="button"
              onClick={handleFinish}
              className="copper-capsule px-4 py-1.5 text-xs font-mono font-bold text-amber-100 hover:text-white inline-flex items-center gap-1"
            >
              <Check className="w-3.5 h-3.5 text-orange-400" />
              <span>{t.finishBtn}</span>
            </button>
          )}
        </div>
      </div>
    </dialog>
  );
};
