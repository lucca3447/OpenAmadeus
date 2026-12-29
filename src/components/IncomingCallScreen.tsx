import React, { useEffect, useState } from 'react';
import { Globe, Phone, PhoneOff, Sparkles } from 'lucide-react';
import { AppLanguage, PersonaProfile } from '../types/amadeus';
import type { BackendConnectionState } from '../services/backendService';
import { resolveKurisuSprite } from '../services/spriteCatalog';
import { LabBackground } from './LabBackground';
import { getUiText, normalizeAppLang } from '../i18n';
import { OpenAmadeusLockup, OpenAmadeusMark } from './OpenAmadeusBrand';

const ENTRY_LANGUAGES: ReadonlyArray<{ code: AppLanguage; label: string }> = [
  { code: 'pt', label: 'PT' },
  { code: 'en', label: 'EN' },
  { code: 'ja', label: '日本語' },
  { code: 'zh', label: '中文' },
];

interface IncomingCallScreenProps {
  persona: PersonaProfile;
  onAccept: () => void;
  onDecline: () => void;
  isFirstRun?: boolean;
  onChangeUiLang?: (lang: AppLanguage) => void;
  scanlines?: boolean;
  spriteRevision?: number;
  backendState?: BackendConnectionState;
  lang?: string;
}

export const IncomingCallScreen: React.FC<IncomingCallScreenProps> = ({
  persona,
  onAccept,
  onDecline,
  isFirstRun = false,
  onChangeUiLang,
  scanlines = false,
  spriteRevision = 1,
  backendState,
  lang,
}) => {
  const t = getUiText(lang).incoming;
  const activeLang = normalizeAppLang(lang);
  const avatarUrl = resolveKurisuSprite('neutral', 'closed', false, 'default', 'closeup');
  const [avatarError, setAvatarError] = useState(false);

  useEffect(() => {
    setAvatarError(false);
  }, [avatarUrl, spriteRevision]);
  return (
    <div className="relative w-full min-h-[100dvh] flex flex-col items-center justify-between gap-4 p-4 sm:p-6 bg-[#09090b] overflow-y-auto select-none font-mono">
      <LabBackground scanlines={scanlines} />

      {/* Top Banner + Immediate Entry Language Switcher */}
      <div className="z-10 text-center space-y-1.5 pt-2 sm:pt-6 max-w-full flex flex-col items-center">
        {onChangeUiLang && (
          <div
            role="group"
            aria-label={t.languagePickerAria}
            className="inline-flex items-center gap-1 p-1 mb-1 border border-amber-900/60 bg-black/75"
          >
            <Globe className="w-3 h-3 text-orange-400 mx-1 shrink-0" />
            {ENTRY_LANGUAGES.map((item) => {
              const selected = activeLang === item.code;
              return (
                <button
                  key={item.code}
                  type="button"
                  aria-pressed={selected}
                  onClick={() => onChangeUiLang(item.code)}
                  className={`px-2 py-0.5 text-[10px] font-mono transition-colors ${
                    selected
                      ? 'bg-orange-500/25 border border-orange-400 text-amber-100 font-bold'
                      : 'border border-transparent text-zinc-400 hover:text-amber-100'
                  }`}
                >
                  {item.label}
                </button>
              );
            })}
          </div>
        )}
        <div className="inline-flex items-center gap-2 copper-capsule px-3 sm:px-4 py-1 text-amber-200 text-[11px] sm:text-xs max-w-full">
          <OpenAmadeusMark showDockAccent className="w-3.5 h-3.5 shrink-0" />
          <span className="engraved-serif font-bold tracking-widest truncate">{t.incomingCallBadge} // OPENAMADEUS</span>
        </div>
        <h1 className="pt-1 sm:pt-2 flex justify-center">
          <OpenAmadeusLockup tight className="h-9 sm:h-12 md:h-14 w-auto max-w-full" title="OpenAmadeus Workbench" />
        </h1>
        <p className="text-[11px] sm:text-xs text-zinc-400 tracking-wider uppercase px-2">
          {t.systemHeader}
        </p>
      </div>

      {/* Center Clockwork Astrolabe / Caller Profile */}
      <div className="z-10 flex flex-col items-center justify-center space-y-4 sm:space-y-6 my-auto">
        <div className="relative flex items-center justify-center">
          {/* Concentric Clockwork SVG Rings */}
          <svg className="absolute w-44 h-44 sm:w-56 sm:h-56 md:w-64 md:h-64 spin-cw-slow pointer-events-none" viewBox="0 0 200 200">
            <circle cx="100" cy="100" r="92" fill="none" stroke="#f97316" strokeWidth="1" strokeDasharray="6 4" opacity="0.45" />
            <circle cx="100" cy="100" r="82" fill="none" stroke="#fbbf24" strokeWidth="0.75" opacity="0.3" />
          </svg>
          <svg className="absolute w-36 h-36 sm:w-48 sm:h-48 md:w-56 md:h-56 spin-ccw-med pointer-events-none" viewBox="0 0 200 200">
            <circle cx="100" cy="100" r="88" fill="none" stroke="#f97316" strokeWidth="1.2" strokeDasharray="16 8" opacity="0.4" />
          </svg>

          {/* Avatar Ring */}
          <div className="w-28 h-28 sm:w-32 sm:h-32 md:w-40 md:h-40 rounded-full border-2 border-orange-400 p-1 shadow-[0_0_35px_rgba(249,115,22,0.45)] bg-[#120e0b] flex items-center justify-center overflow-hidden">
            {avatarUrl && !avatarError ? (
              <img
                src={avatarUrl}
                alt={persona.name}
                onError={() => setAvatarError(true)}
                className="w-full h-full object-cover object-top scale-150 translate-y-3"
              />
            ) : (
              <svg viewBox="0 0 100 100" className="w-20 h-20 text-orange-400" fill="currentColor" aria-hidden="true">
                <path
                  d="M50 18 A18 18 0 0 0 32 36 C32 44 36 49 40 52 C30 56 20 66 18 80 C28 83 40 84 50 84 C60 84 72 83 82 80 C80 66 70 56 60 52 C64 49 68 44 68 36 A18 18 0 0 0 50 18 Z"
                  opacity="0.88"
                />
              </svg>
            )}
          </div>
        </div>

        {/* Identity Information */}
        <div className="text-center space-y-1">
          <div className="engraved-heading text-lg md:text-xl font-bold tracking-widest">
            {persona.name}
          </div>
          <div className="text-xs text-orange-400 font-semibold tracking-widest">
            [{t.neuralUnitActive}]
          </div>
          <div className="text-[11px] text-zinc-400 max-w-sm px-4 font-sans">
            {t.neuralSubtitle}
          </div>
          {backendState === 'starting' && (
            <div
              role="status"
              aria-live="polite"
              className="inline-flex items-center gap-1.5 mt-2 px-2.5 py-0.5 rounded-full border border-amber-500/35 bg-amber-950/35 text-[10px] text-amber-300/90 font-mono"
            >
              <span className="w-1.5 h-1.5 rounded-full bg-amber-400 motion-safe:animate-pulse shrink-0" />
              <span>{t.backendStartingHint}</span>
            </div>
          )}
        </div>
      </div>

      {/* Bottom Call Action Buttons (single setup CTA on first run; classic Accept/Decline afterwards) */}
      {isFirstRun ? (
        <div className="z-10 w-full max-w-sm flex flex-col items-center gap-2 pb-4 sm:pb-10">
          <button
            type="button"
            onClick={onAccept}
            className="copper-capsule px-7 py-3.5 flex items-center gap-2.5 text-amber-100 hover:text-white transition-transform active:scale-95 shadow-[0_0_25px_rgba(249,115,22,0.45)]"
          >
            <Sparkles className="w-4 h-4 text-orange-400 shrink-0" />
            <span className="engraved-serif text-xs sm:text-sm font-bold tracking-widest">
              {t.startSetupBtn}
            </span>
          </button>
        </div>
      ) : (
        <div className="z-10 w-full max-w-sm flex items-center justify-around gap-4 pb-4 sm:pb-10">
          {/* Decline Button */}
          <button
            type="button"
            onClick={onDecline}
            className="flex flex-col items-center gap-2 group transition-transform active:scale-95"
          >
            <div className="w-16 h-16 rounded-full bg-rose-950/50 border-2 border-rose-500 flex items-center justify-center text-rose-400 group-hover:bg-rose-600 group-hover:text-white transition-all shadow-[0_0_20px_rgba(244,63,94,0.3)]">
              <PhoneOff className="w-7 h-7" />
            </div>
            <span className="engraved-serif text-xs text-zinc-400 group-hover:text-rose-400 tracking-widest font-bold">
              {t.declineBtn}
            </span>
          </button>

          {/* Accept Button */}
          <button
            type="button"
            onClick={onAccept}
            className="flex flex-col items-center gap-2 group transition-transform active:scale-95"
          >
            <div className="w-16 h-16 rounded-full bg-orange-500/20 border-2 border-orange-400 flex items-center justify-center text-amber-300 group-hover:bg-orange-500 group-hover:text-black transition-all shadow-[0_0_25px_rgba(249,115,22,0.5)]">
              <Phone className="w-7 h-7" />
            </div>
            <span className="engraved-serif text-xs text-amber-300 group-hover:text-white tracking-widest font-bold">
              {t.acceptBtn}
            </span>
          </button>
        </div>
      )}
    </div>
  );
};
