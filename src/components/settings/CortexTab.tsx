import React from 'react';
import { Key, Check, Zap, Loader2, AlertTriangle, UserCircle2 } from 'lucide-react';
import { AppLanguage, LLMFallbackSettings, PersonaSummary } from '../../types/amadeus';
import { getUiText } from '../../i18n';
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
  effectiveServerProvider: 'offline' | 'groq' | 'openrouter' | 'gemini';
  commitKeys: () => void;
  handleTestConnection: () => void;
  isTesting: boolean;
  testResult: { ok: boolean; message: string } | null;
  setTestResult: (val: { ok: boolean; message: string } | null) => void;
  llmSettings: LLMFallbackSettings;
  onSaveLlmSettings?: (settings: LLMFallbackSettings) => void;
}

export const CortexTab: React.FC<CortexTabProps> = ({
  t,
  uiLang = 'pt',
  activePersonaId = 'amadeus_kurisu',
  personas,
  onSelectPersona,
  tempApiKey,
  setTempApiKey,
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

  return (
    <div className="space-y-6">
      {/* Persona Identity Selector */}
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

      {/* Main API Key Input */}
      <div className="space-y-2">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <label htmlFor="setup-cortex-api-key" className="engraved-label flex items-center gap-2">
            <Key className="w-4 h-4 text-orange-400" />
            <span>{t.cortexSec.primaryKeyLabel}</span>
          </label>
          <span className="text-[10px] font-mono text-orange-400 uppercase">
            {tempApiKey.trim().startsWith('gsk_')
              ? 'GROQ CLOUD LPU'
              : tempApiKey.trim().startsWith('AIza')
                ? 'GOOGLE GEMINI'
                : tempApiKey.trim().startsWith('sk-or-')
                  ? 'OPENROUTER'
                  : effectiveServerProvider !== 'offline'
                    ? `SERVER .ENV (${effectiveServerProvider.toUpperCase()})`
                    : 'MODO OFFLINE'}
          </span>
        </div>
        <p className="text-[11px] text-zinc-400 font-sans leading-relaxed">
          {t.cortexSec.keyProvidersDesc}
        </p>

        <div className="flex flex-col sm:flex-row items-stretch sm:items-center gap-2 pt-1">
          <input
            id="setup-cortex-api-key"
            type="password"
            placeholder={t.cortexSec.keyPlaceholder}
            value={tempApiKey}
            onChange={(e) => {
              setTempApiKey(e.target.value);
              setTestResult(null);
            }}
            onBlur={commitKeys}
            className="flex-1 h-9 bg-black/85 border border-amber-900/60 focus:border-orange-400 px-3 text-amber-100 font-mono text-xs outline-none shadow-inner"
          />
          <button
            type="button"
            onClick={handleTestConnection}
            disabled={isTesting || !tempApiKey.trim()}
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

      <EngravedToggleRow
        className="space-y-1.5 pt-3 border-t border-amber-900/30"
        label={t.cortexSec.reasoningLabel}
        description={t.cortexSec.reasoningDesc}
        active={Boolean(llmSettings.enableReasoning)}
        onChange={(enabled) => onSaveLlmSettings?.({ ...llmSettings, enableReasoning: enabled })}
      />

      <EngravedToggleRow
        className="space-y-1.5 pt-3 border-t border-amber-900/30"
        label={t.cortexSec.subtextLabel}
        description={t.cortexSec.subtextDesc}
        active={Boolean(llmSettings.enableSubtext)}
        onChange={(enabled) => onSaveLlmSettings?.({ ...llmSettings, enableSubtext: enabled })}
      />

      <EngravedToggleRow
        className="space-y-1.5 pt-3 border-t border-amber-900/30"
        label={t.cortexSec.strictModelLabel}
        description={t.cortexSec.strictModelDesc}
        active={llmSettings.allowModelFallback === false}
        onChange={(locked) => onSaveLlmSettings?.({ ...llmSettings, allowModelFallback: !locked })}
      />

      <EngravedToggleRow
        label={t.cortexSec.blockOfflineSimLabel}
        description={t.cortexSec.blockOfflineSimDesc}
        active={llmSettings.allowOfflineSimulatorFallback === false}
        onChange={(blocked) =>
          onSaveLlmSettings?.({ ...llmSettings, allowOfflineSimulatorFallback: !blocked })
        }
      />

      {/* Spontaneous Initiative Mode */}
      <div className="space-y-2 pt-3 border-t border-amber-900/30">
        <span className="engraved-label block">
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
  );
};
