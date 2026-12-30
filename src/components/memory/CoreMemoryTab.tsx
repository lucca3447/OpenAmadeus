import React from 'react';
import { Save, Trash2, BookOpen } from 'lucide-react';
import { CoreMemorySnapshot } from '../../types/amadeus';
import { getUiText } from '../../i18n';

type MemoryUi = ReturnType<typeof getUiText>['memoryModal'];

export const CORE_BLOCK_KEYS = ['operator_profile', 'current_projects', 'preferences', 'open_loops'] as const;
export type CoreBlockKey = (typeof CORE_BLOCK_KEYS)[number];

export const PERSONA_DIARY_KEYS = [
  'last_reflection',
  'open_curiosities',
  'relationship_notes',
  'current_threads',
  'user_mental_model',
] as const;
export type PersonaDiaryKey = (typeof PERSONA_DIARY_KEYS)[number];

interface CoreMemoryTabProps {
  t: MemoryUi;
  personaName?: string;
  backendAvailable: boolean;
  coreSnapshot: CoreMemorySnapshot | null;
  coreDrafts: Record<string, string>;
  setCoreDrafts: React.Dispatch<React.SetStateAction<Record<string, string>>>;
  personaDrafts?: Record<string, string>;
  setPersonaDrafts?: React.Dispatch<React.SetStateAction<Record<string, string>>>;
  coreBusyKey: string | null;
  coreStatusMsg: string | null;
  maxCoreChars: number;
  onSaveBlock: (key: CoreBlockKey) => void;
  onClearBlock: (key: CoreBlockKey) => void;
  onSavePersonaBlock?: (key: PersonaDiaryKey) => void;
  onClearPersonaBlock?: (key: PersonaDiaryKey) => void;
}

export const CoreMemoryTab: React.FC<CoreMemoryTabProps> = ({
  t,
  personaName,
  backendAvailable,
  coreSnapshot,
  coreDrafts,
  setCoreDrafts,
  personaDrafts = {},
  setPersonaDrafts,
  coreBusyKey,
  coreStatusMsg,
  maxCoreChars,
  onSaveBlock,
  onClearBlock,
  onSavePersonaBlock,
  onClearPersonaBlock,
}) => (
  <div className="space-y-6">
    <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-amber-900/40">
      <div>
        <div className="engraved-serif text-xs font-bold text-amber-100 tracking-wider">
          {t.coreMemorySec.title}
        </div>
        <p className="text-[11px] text-zinc-400 font-sans mt-0.5">{t.coreMemorySec.subtitle}</p>
      </div>
      {coreStatusMsg && (
        <div
          role="status"
          aria-live="polite"
          className="px-2.5 py-1 border border-emerald-500/50 bg-emerald-950/40 text-emerald-300 text-[11px]"
        >
          {coreStatusMsg}
        </div>
      )}
    </div>

    {!backendAvailable ? (
      <div className="p-6 text-center text-xs text-zinc-400 border border-dashed border-amber-900/40 bg-black/40 font-sans">
        {t.coreMemorySec.offlineNotice}
      </div>
    ) : (
      <>
        {/* Per-Persona Private Diary & Curiosities */}
        <div className="space-y-3">
          <div className="flex items-center gap-2">
            <BookOpen className="w-3.5 h-3.5 text-orange-400" />
            <div>
              <div className="engraved-serif text-xs font-bold text-orange-200 tracking-wider">
                {t.coreMemorySec.personaDiaryTitle}
                {personaName ? ` — ${personaName}` : ''}
              </div>
              <p className="text-[11px] text-zinc-400 font-sans">{t.coreMemorySec.personaDiarySubtitle}</p>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3">
            {PERSONA_DIARY_KEYS.map((key) => {
              const meta = coreSnapshot?.personaBlocks?.[key];
              const draft = personaDrafts[key] ?? '';
              const isBusy = coreBusyKey === `persona:${key}`;
              const label = t.coreMemorySec.personaBlocks[key];
              return (
                <div key={key} className="p-4 border border-orange-500/30 bg-black/65 space-y-2.5">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <label
                      htmlFor={`persona-block-${key}`}
                      className="engraved-serif text-xs font-bold text-orange-100 tracking-wider"
                    >
                      {label}
                    </label>
                    <div className="flex items-center gap-2 text-[10px]">
                      <code className="text-zinc-500">{key}</code>
                      <span className="px-1.5 py-0.5 bg-zinc-900 border border-amber-900/50 text-orange-300">
                        v{meta?.version ?? 0}
                      </span>
                      <span className={draft.length > maxCoreChars ? 'text-rose-400 font-bold' : 'text-zinc-400'}>
                        {draft.length}/{maxCoreChars}
                      </span>
                    </div>
                  </div>
                  <textarea
                    id={`persona-block-${key}`}
                    rows={2}
                    maxLength={maxCoreChars}
                    placeholder={t.coreMemorySec.emptyPlaceholder}
                    value={draft}
                    onChange={(e) => setPersonaDrafts?.((prev) => ({ ...prev, [key]: e.target.value }))}
                    className="w-full p-2.5 bg-black/85 border border-amber-900/60 focus:border-orange-400 text-xs text-amber-100 outline-none resize-y font-sans"
                  />
                  <div className="flex items-center justify-end gap-2">
                    {meta?.content && onClearPersonaBlock && (
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => onClearPersonaBlock(key)}
                        aria-label={`${t.coreMemorySec.clearBtn} — ${label}`}
                        className="min-h-[32px] px-3 py-1 bg-rose-950/35 border border-rose-500/40 hover:border-rose-400 text-rose-300 hover:text-white text-[10px] inline-flex items-center gap-1 transition-colors disabled:opacity-50"
                      >
                        <Trash2 className="w-3 h-3" />
                        <span>{t.coreMemorySec.clearBtn}</span>
                      </button>
                    )}
                    {onSavePersonaBlock && (
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => onSavePersonaBlock(key)}
                        aria-label={`${t.coreMemorySec.saveBtn} — ${label}`}
                        className="min-h-[32px] copper-capsule px-4 py-1 text-amber-100 hover:text-white text-[10px] inline-flex items-center gap-1.5 disabled:opacity-50"
                      >
                        <Save className="w-3 h-3 text-orange-400" />
                        <span className="engraved-serif font-bold tracking-wider">
                          {isBusy ? t.coreMemorySec.savingBtn : t.coreMemorySec.saveBtn}
                        </span>
                      </button>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Shared Operator Core Memory Blocks */}
        <div className="grid grid-cols-1 gap-3.5 pt-2 border-t border-amber-900/35">
          {CORE_BLOCK_KEYS.map((key) => {
            const meta = coreSnapshot?.blocks[key];
            const draft = coreDrafts[key] ?? '';
            const isBusy = coreBusyKey === key;
            const label = t.coreMemorySec.blocks[key];
            return (
              <div key={key} className="p-4 border border-amber-900/50 bg-black/65 space-y-2.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <label
                    htmlFor={`core-block-${key}`}
                    className="engraved-serif text-xs font-bold text-amber-100 tracking-wider"
                  >
                    {label}
                  </label>
                  <div className="flex items-center gap-2 text-[10px]">
                    <code className="text-zinc-500">{key}</code>
                    <span className="px-1.5 py-0.5 bg-zinc-900 border border-amber-900/50 text-orange-300">
                      v{meta?.version ?? 0}
                    </span>
                    <span className={draft.length > maxCoreChars ? 'text-rose-400 font-bold' : 'text-zinc-400'}>
                      {draft.length}/{maxCoreChars}
                    </span>
                  </div>
                </div>
                <textarea
                  id={`core-block-${key}`}
                  rows={2}
                  maxLength={maxCoreChars}
                  placeholder={t.coreMemorySec.emptyPlaceholder}
                  value={draft}
                  onChange={(e) => setCoreDrafts((prev) => ({ ...prev, [key]: e.target.value }))}
                  className="w-full p-2.5 bg-black/85 border border-amber-900/60 focus:border-orange-400 text-xs text-amber-100 outline-none resize-y font-sans"
                />
                <div className="flex items-center justify-end gap-2">
                  {meta?.content && (
                    <button
                      type="button"
                      disabled={isBusy}
                      onClick={() => onClearBlock(key)}
                      aria-label={`${t.coreMemorySec.clearBtn} — ${label}`}
                      className="min-h-[32px] px-3 py-1 bg-rose-950/35 border border-rose-500/40 hover:border-rose-400 text-rose-300 hover:text-white text-[10px] inline-flex items-center gap-1 transition-colors disabled:opacity-50"
                    >
                      <Trash2 className="w-3 h-3" />
                      <span>{t.coreMemorySec.clearBtn}</span>
                    </button>
                  )}
                  <button
                    type="button"
                    disabled={isBusy}
                    onClick={() => onSaveBlock(key)}
                    aria-label={`${t.coreMemorySec.saveBtn} — ${label}`}
                    className="min-h-[32px] copper-capsule px-4 py-1 text-amber-100 hover:text-white text-[10px] inline-flex items-center gap-1.5 disabled:opacity-50"
                  >
                    <Save className="w-3 h-3 text-orange-400" />
                    <span className="engraved-serif font-bold tracking-wider">
                      {isBusy ? t.coreMemorySec.savingBtn : t.coreMemorySec.saveBtn}
                    </span>
                  </button>
                </div>
              </div>
            );
          })}
        </div>
      </>
    )}
  </div>
);
