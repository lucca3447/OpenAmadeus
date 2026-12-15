import React from 'react';
import { AlertTriangle } from 'lucide-react';
import { VoiceSettings } from '../../types/amadeus';
import { getUiText } from '../../i18n';
import { EngravedToggleRow } from './EngravedToggleRow';
import { PlasmaMeter } from './PlasmaMeter';
import { ModelHubPanel } from './ModelHubPanel';

type SettingsUi = ReturnType<typeof getUiText>['settingsModal'];

interface WhisperTabProps {
  t: SettingsUi;
  voiceSettings: VoiceSettings;
  onSaveVoiceSettings: (settings: VoiceSettings) => void;
  sttMode: 'unified' | 'separate';
  isMainKeyGroq: boolean;
  tempSttKey: string;
  setTempSttKey: (val: string) => void;
  onOpenStorage?: () => void;
}

export const WhisperTab: React.FC<WhisperTabProps> = ({
  t,
  voiceSettings,
  onSaveVoiceSettings,
  sttMode,
  isMainKeyGroq,
  tempSttKey,
  setTempSttKey,
  onOpenStorage,
}) => (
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

    {/* 1-Click Local Model Hub (faster-whisper CPU) */}
    <ModelHubPanel t={t} filter="stt" onOpenStorage={onOpenStorage} />

    <EngravedToggleRow
      className="space-y-1.5 pt-3 border-t border-amber-900/30"
      label={t.whisperSec.preferLocalSttLabel}
      description={t.whisperSec.preferLocalSttDesc}
      active={Boolean(voiceSettings.preferLocalStt)}
      onChange={(preferLocalStt) =>
        onSaveVoiceSettings({ ...voiceSettings, preferLocalStt })
      }
    />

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
  </div>
);
