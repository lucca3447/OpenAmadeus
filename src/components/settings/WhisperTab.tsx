import React, { useCallback, useEffect, useState } from 'react';
import { AlertTriangle, Keyboard, Mic, RefreshCw } from 'lucide-react';
import { VoiceSettings } from '../../types/amadeus';
import { BackendService, type ModelHubCatalogSnapshot } from '../../services/backendService';
import { getUiText } from '../../i18n';
import {
  DEFAULT_GLOBAL_PTT_ACCELERATOR,
  GLOBAL_PTT_ACCELERATOR_KEY,
  GLOBAL_PTT_ENABLED_KEY,
} from '../../hooks/useVoiceInput';
import { EngravedToggleRow } from './EngravedToggleRow';
import { PlasmaMeter } from './PlasmaMeter';
import { ModelHubShortcut } from './ModelHubPanel';
import { modelHubMonitor } from '../../services/modelHubMonitor';
import type { ModelHubFilter } from '../../services/modelHub';

const GLOBAL_PTT_PRESETS: { value: string; label: string }[] = [
  { value: 'CommandOrControl+Shift+Space', label: 'Ctrl+Shift+Space' },
  { value: 'Alt+Shift+Space', label: 'Alt+Shift+Space' },
  { value: 'CommandOrControl+Alt+Space', label: 'Ctrl+Alt+Space' },
  { value: 'F9', label: 'F9' },
];

type SettingsUi = ReturnType<typeof getUiText>['settingsModal'];

interface WhisperTabProps {
  t: SettingsUi;
  voiceSettings: VoiceSettings;
  onSaveVoiceSettings: (settings: VoiceSettings) => void;
  sttMode: 'unified' | 'separate';
  isMainKeyGroq: boolean;
  tempSttKey: string;
  setTempSttKey: (val: string) => void;
  onOpenModelHub?: (filter: ModelHubFilter) => void;
}

export const WhisperTab: React.FC<WhisperTabProps> = ({
  t,
  voiceSettings,
  onSaveVoiceSettings,
  sttMode,
  isMainKeyGroq,
  tempSttKey,
  setTempSttKey,
  onOpenModelHub,
}) => {
  const [sttHubCatalog, setSttHubCatalog] = useState<ModelHubCatalogSnapshot | null>(
    () => modelHubMonitor.getState().catalog,
  );
  useEffect(() => {
    const unsub = modelHubMonitor.subscribe((s) => setSttHubCatalog(s.catalog));
    return unsub;
  }, []);
  const [wakeBackend, setWakeBackend] = useState<string>('fallback_text');
  const kwsPackItem = sttHubCatalog?.items.find((i) => i.id === 'kws_zipformer_en_int8');
  const isLocalKwsInstalled = Boolean(kwsPackItem?.installed || wakeBackend === 'sherpa_kws');

  useEffect(() => {
    let cancelled = false;
    BackendService.getVoiceModels().then((models) => {
      if (!cancelled && models?.wake_word_backend) {
        setWakeBackend(models.wake_word_backend);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [sttHubCatalog]);

  const desktopBridge = typeof window !== 'undefined' ? window.amadeusDesktop : undefined;
  const [globalPttEnabled, setGlobalPttEnabled] = useState<boolean>(() => {
    try {
      const saved = localStorage.getItem(GLOBAL_PTT_ENABLED_KEY);
      return saved === null ? true : saved !== 'false';
    } catch {
      return true;
    }
  });
  const [globalPttAccel, setGlobalPttAccel] = useState<string>(() => {
    try {
      return (localStorage.getItem(GLOBAL_PTT_ACCELERATOR_KEY) || '').trim() || DEFAULT_GLOBAL_PTT_ACCELERATOR;
    } catch {
      return DEFAULT_GLOBAL_PTT_ACCELERATOR;
    }
  });
  const [globalPttError, setGlobalPttError] = useState<string | null>(null);
  const [micDevices, setMicDevices] = useState<MediaDeviceInfo[]>([]);
  const [loadingMics, setLoadingMics] = useState(false);

  const loadMicDevices = useCallback(async (requestPermission = false) => {
    if (typeof navigator === 'undefined' || !navigator.mediaDevices?.enumerateDevices) return;
    setLoadingMics(true);
    try {
      if (requestPermission && navigator.mediaDevices.getUserMedia) {
        const tmpStream = await navigator.mediaDevices.getUserMedia({ audio: true });
        tmpStream.getTracks().forEach((tr) => tr.stop());
      }
      const devices = await navigator.mediaDevices.enumerateDevices();
      const inputs = devices.filter(
        (d) => d.kind === 'audioinput' && d.deviceId && d.deviceId !== 'default' && d.deviceId !== 'communications'
      );
      setMicDevices(inputs);
    } catch {
      // Ignore permission denial here; user can still use system default
    } finally {
      setLoadingMics(false);
    }
  }, []);

  useEffect(() => {
    void loadMicDevices(false);
    const md = typeof navigator !== 'undefined' ? navigator.mediaDevices : undefined;
    if (!md?.addEventListener) return;
    const onDeviceChange = () => {
      void loadMicDevices(false);
    };
    md.addEventListener('devicechange', onDeviceChange);
    return () => {
      md.removeEventListener('devicechange', onDeviceChange);
    };
  }, [loadMicDevices]);

  const savedMicId = voiceSettings.micDeviceId || '';
  const hasUnlabeledMics = micDevices.some((d) => !d.label);
  const savedMicMissing = Boolean(savedMicId && !micDevices.some((d) => d.deviceId === savedMicId));

  const applyGlobalPtt = async (nextEnabled: boolean, nextAccel: string) => {
    setGlobalPttEnabled(nextEnabled);
    setGlobalPttAccel(nextAccel);
    setGlobalPttError(null);
    try {
      localStorage.setItem(GLOBAL_PTT_ENABLED_KEY, String(nextEnabled));
      localStorage.setItem(GLOBAL_PTT_ACCELERATOR_KEY, nextAccel);
    } catch {
      // Ignore storage errors
    }
    if (!desktopBridge) return;
    const res = await desktopBridge.configureGlobalPtt({
      enabled: nextEnabled,
      accelerator: nextAccel,
    });
    if (!res.ok) {
      setGlobalPttError(res.error || t.whisperSec.globalPttConflictError);
    }
  };

  return (
  <div className="space-y-6">
    <div className="space-y-2">
      <EngravedToggleRow
        className="space-y-1.5"
        label={t.whisperSec.whisperKeyLabel}
        description={t.whisperSec.whisperKeyDesc}
        onLabel="UNIFIED"
        offLabel="DEDICATED"
        active={sttMode === 'unified'}
        onChange={(isUnified) =>
          onSaveVoiceSettings({ ...voiceSettings, sttKeyMode: isUnified ? 'unified' : 'separate' })
        }
      />

      {sttMode === 'unified' && !isMainKeyGroq && (
        <div className="flex items-start gap-2 p-2.5 border border-amber-500/50 bg-amber-950/30 text-amber-200 text-[11px] font-sans">
          <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />
          <span>{t.whisperSec.whisperKeyWarning}</span>
        </div>
      )}
    </div>

    {/* Dedicated Groq STT Key Input */}
    {sttMode === 'separate' && (
      <div className="space-y-2 pt-2 border-t border-amber-900/30">
        <label htmlFor="setup-whisper-stt-key" className="engraved-label block">
          {t.whisperSec.dedicatedKeyLabel}
        </label>
        <input
          id="setup-whisper-stt-key"
          type="password"
          placeholder="gsk_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
          value={tempSttKey}
          onChange={(e) => setTempSttKey(e.target.value)}
          onBlur={() => {
            const trimmed = tempSttKey.trim();
            localStorage.setItem('amadeus_groq_stt_key', trimmed);
            if (trimmed !== (voiceSettings.separateGroqSttKey || '')) {
              onSaveVoiceSettings({
                ...voiceSettings,
                separateGroqSttKey: trimmed,
              });
            }
          }}
          className="w-full h-9 bg-black/85 border border-amber-900/60 focus:border-orange-400 px-3 text-amber-100 font-mono text-xs outline-none shadow-inner"
        />
      </div>
    )}

    <EngravedToggleRow
      className="pt-3 border-t border-amber-900/30"
      label={t.whisperSec.micOperationLabel}
      onLabel="PUSH-TO-TALK"
      offLabel="HANDS-FREE (VAD)"
      active={(voiceSettings.micMode || 'ptt') === 'ptt'}
      onChange={(isPtt) =>
        onSaveVoiceSettings({ ...voiceSettings, micMode: isPtt ? 'ptt' : 'hands_free' })
      }
    />

    {/* Input Microphone Device Selector */}
    <div className="space-y-2 pt-3 border-t border-amber-900/30">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <label htmlFor="setup-mic-device" className="engraved-label inline-flex items-center gap-1.5">
          <Mic className="w-3.5 h-3.5 text-orange-400" />
          <span>{t.whisperSec.micDeviceLabel}</span>
        </label>
        <button
          type="button"
          onClick={() => void loadMicDevices(hasUnlabeledMics || micDevices.length === 0)}
          disabled={loadingMics}
          className="px-2 py-1 border border-amber-900/60 bg-black/70 text-[10px] font-mono text-zinc-300 hover:text-amber-100 hover:border-orange-400 inline-flex items-center gap-1 disabled:opacity-40"
        >
          <RefreshCw className={`w-3 h-3 text-orange-400 ${loadingMics ? 'animate-spin' : ''}`} />
          <span>{t.whisperSec.micDeviceRefreshBtn}</span>
        </button>
      </div>
      <select
        id="setup-mic-device"
        value={savedMicId}
        onChange={(e) =>
          onSaveVoiceSettings({ ...voiceSettings, micDeviceId: e.target.value })
        }
        className="w-full h-9 bg-black/85 border border-amber-900/60 focus:border-orange-400 px-3 text-amber-100 font-mono text-xs outline-none shadow-inner"
      >
        <option value="">{t.whisperSec.micDeviceDefaultOption}</option>
        {savedMicMissing && (
          <option value={savedMicId}>
            {t.whisperSec.micDeviceSavedUnavailable}
          </option>
        )}
        {micDevices.map((dev, idx) => (
          <option key={dev.deviceId} value={dev.deviceId}>
            {dev.label || `${t.whisperSec.micDeviceFallbackName} #${idx + 1}`}
          </option>
        ))}
      </select>
      <p className="text-[11px] font-sans text-zinc-400 leading-snug">
        {t.whisperSec.micDeviceDesc}
      </p>
    </div>

    {desktopBridge && (
      <div className="pt-3 border-t border-amber-900/30 space-y-2.5">
        <EngravedToggleRow
          label={t.whisperSec.globalPttLabel}
          description={t.whisperSec.globalPttDesc}
          active={globalPttEnabled}
          onChange={(enabled) => void applyGlobalPtt(enabled, globalPttAccel)}
        />
        {globalPttEnabled && (
          <div className="flex flex-wrap items-center gap-2 text-[11px] font-mono">
            <span className="text-zinc-400 inline-flex items-center gap-1">
              <Keyboard className="w-3.5 h-3.5 text-orange-400" />
              <span>{t.whisperSec.globalPttShortcutLabel}:</span>
            </span>
            <div className="flex flex-wrap gap-1.5">
              {GLOBAL_PTT_PRESETS.map((preset) => {
                const selected = globalPttAccel === preset.value;
                return (
                  <button
                    key={preset.value}
                    type="button"
                    onClick={() => void applyGlobalPtt(true, preset.value)}
                    className={`px-2.5 py-1 border text-[10px] font-bold transition-colors ${
                      selected
                        ? 'border-orange-400 bg-orange-950/40 text-amber-100'
                        : 'border-zinc-800 bg-black/70 text-zinc-400 hover:text-amber-200 hover:border-amber-700'
                    }`}
                  >
                    {preset.label}
                  </button>
                );
              })}
            </div>
          </div>
        )}
        {globalPttError && (
          <div className="flex items-start gap-2 p-2 border border-rose-500/50 bg-rose-950/30 text-rose-200 text-[11px] font-sans">
            <AlertTriangle className="w-3.5 h-3.5 text-rose-400 shrink-0 mt-0.5" />
            <span>{globalPttError}</span>
          </div>
        )}
      </div>
    )}

    {/* VAD Gate Sensitivity Plasma Meter */}
    <PlasmaMeter
      label={t.whisperSec.vadSensitivityLabel}
      displayValue={`${(voiceSettings.vadSensitivity ?? 1.0).toFixed(2)}x`}
      min={0.5}
      max={2.0}
      step={0.1}
      value={voiceSettings.vadSensitivity ?? 1.0}
      onChange={(val) =>
        onSaveVoiceSettings({ ...voiceSettings, vadSensitivity: val })
      }
    />

    {/* Shortcut to unified Model Hub tab (STT tier) */}
    <ModelHubShortcut t={t} filter="stt" onOpenModelHub={onOpenModelHub} />

    <EngravedToggleRow
      className="space-y-1.5 pt-3 border-t border-amber-900/30"
      label={t.whisperSec.preferLocalSttLabel}
      description={t.whisperSec.preferLocalSttDesc}
      active={Boolean(voiceSettings.preferLocalStt)}
      onChange={(preferLocalStt) =>
        onSaveVoiceSettings({ ...voiceSettings, preferLocalStt })
      }
    />

    <div className="space-y-1.5 pt-3 border-t border-amber-900/30">
      <label htmlFor="setup-local-stt-engine" className="engraved-label block">
        {t.whisperSec.localSttEngineLabel}
      </label>
      <select
        id="setup-local-stt-engine"
        value={voiceSettings.localSttEngine || 'auto'}
        onChange={(e) =>
          onSaveVoiceSettings({
            ...voiceSettings,
            localSttEngine: e.target.value as 'auto' | 'parakeet' | 'moonshine' | 'whisper',
          })
        }
        className="w-full bg-black/50 border border-amber-800/40 rounded px-2.5 py-1.5 text-xs text-amber-100 focus:outline-none focus:border-amber-500/70"
      >
        <option value="auto">{t.whisperSec.localSttEngineAuto}</option>
        <option value="parakeet">{t.whisperSec.localSttEngineParakeet}</option>
        <option value="moonshine">{t.whisperSec.localSttEngineMoonshine}</option>
        <option value="whisper">{t.whisperSec.localSttEngineWhisper}</option>
      </select>
      <p className="text-[11px] text-amber-400/60 leading-relaxed">
        {t.whisperSec.localSttEngineDesc}
      </p>
    </div>

    <EngravedToggleRow
      className="space-y-1.5 pt-3 border-t border-amber-900/30"
      label={t.whisperSec.webSpeechFallbackLabel}
      description={t.whisperSec.webSpeechFallbackDesc}
      active={voiceSettings.allowSttWebSpeechFallback !== false}
      onChange={(allowSttWebSpeechFallback) =>
        onSaveVoiceSettings({ ...voiceSettings, allowSttWebSpeechFallback })
      }
    />

    <EngravedToggleRow
      className="space-y-1.5 pt-3 border-t border-amber-900/30"
      label={t.whisperSec.smartTurnLabel}
      description={t.whisperSec.smartTurnDesc}
      active={voiceSettings.smartTurnEnabled !== false}
      onChange={(smartTurnEnabled) =>
        onSaveVoiceSettings({ ...voiceSettings, smartTurnEnabled })
      }
    />

    <EngravedToggleRow
      className="space-y-1.5 pt-3 border-t border-amber-900/30"
      label={t.whisperSec.voiceDuplexLabel}
      description={t.whisperSec.voiceDuplexDesc}
      active={voiceSettings.voiceDuplexEnabled !== false}
      onChange={(voiceDuplexEnabled) =>
        onSaveVoiceSettings({ ...voiceSettings, voiceDuplexEnabled })
      }
    />

    {/* Speakerphone Mode (WebRTC AEC3 + AGC2 + Min Speech Duration) */}
    <EngravedToggleRow
      className="space-y-1.5 pt-3 border-t border-amber-900/30"
      label={t.whisperSec.speakerphoneLabel}
      description={t.whisperSec.speakerphoneDesc}
      active={Boolean(voiceSettings.speakerphoneMode)}
      onChange={(speakerphoneMode) =>
        onSaveVoiceSettings({ ...voiceSettings, speakerphoneMode })
      }
    />

    {voiceSettings.speakerphoneMode && (
      <PlasmaMeter
        label={t.whisperSec.minSpeechMsLabel}
        displayValue={`${voiceSettings.minSpeechMs ?? 350} ms`}
        min={150}
        max={800}
        step={50}
        value={voiceSettings.minSpeechMs ?? 350}
        onChange={(minSpeechMs) =>
          onSaveVoiceSettings({ ...voiceSettings, minSpeechMs })
        }
      />
    )}

    {/* Wake Word (Silero VAD Gated in Hands-Free mode) */}
    <div className="space-y-2 pt-3 border-t border-amber-900/30">
      <EngravedToggleRow
        label={t.whisperSec.wakeWordLabel}
        description={t.whisperSec.wakeWordDesc}
        active={Boolean(voiceSettings.wakeWordEnabled)}
        onChange={(wakeWordEnabled) =>
          onSaveVoiceSettings({ ...voiceSettings, wakeWordEnabled })
        }
      />
      {voiceSettings.wakeWordEnabled && (
        <div className="space-y-2">
          <div className="flex flex-wrap items-center justify-between gap-2 text-[10px] font-mono">
            <span
              className={`px-2 py-0.5 border ${
                isLocalKwsInstalled
                  ? 'border-emerald-500/50 bg-emerald-950/30 text-emerald-300'
                  : 'border-amber-700/60 bg-amber-950/25 text-amber-300'
              }`}
            >
              {isLocalKwsInstalled ? t.whisperSec.wakeWordBackendLocalKws : t.whisperSec.wakeWordBackendFallback}
            </span>
            {!isLocalKwsInstalled && (
              <span className="text-zinc-400 font-sans text-[11px]">{t.whisperSec.wakeWordInstallKwsHint}</span>
            )}
          </div>
          <label htmlFor="setup-wake-word-phrases" className="engraved-label block">
            {t.whisperSec.wakeWordPhrasesLabel}
          </label>
          <input
            id="setup-wake-word-phrases"
            type="text"
            placeholder="amadeus, kurisu"
            value={voiceSettings.wakeWordPhrases ?? 'amadeus, kurisu'}
            onChange={(e) =>
              onSaveVoiceSettings({ ...voiceSettings, wakeWordPhrases: e.target.value })
            }
            className="w-full h-9 bg-black/85 border border-amber-900/60 focus:border-orange-400 px-3 text-amber-100 font-mono text-xs outline-none shadow-inner"
          />
        </div>
      )}
    </div>
  </div>
  );
};
