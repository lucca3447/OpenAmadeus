import React from 'react';
import { Key, Check, Zap, Loader2, AlertTriangle } from 'lucide-react';
import { LLMFallbackSettings } from '../../types/amadeus';
import { getUiText } from '../../i18n';
import { EngravedToggleRow } from './EngravedToggleRow';

type SettingsUi = ReturnType<typeof getUiText>['settingsModal'];

interface CortexTabProps {
  t: SettingsUi;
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
}) => (
  <div className="space-y-6">
    {/* Main API Key Input */}
    <div className="space-y-2">
      <div className="flex items-center justify-between">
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

    {/* Spontaneous Initiative & Impatience Mode */}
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
