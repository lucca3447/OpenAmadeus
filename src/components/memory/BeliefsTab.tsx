import React from 'react';
import { Trash2 } from 'lucide-react';
import { MemoryItem } from '../../types/amadeus';
import { getUiText } from '../../i18n';

type MemoryUi = ReturnType<typeof getUiText>['memoryModal'];

interface BeliefsTabProps {
  t: MemoryUi;
  backendAvailable: boolean;
  includeHistory: boolean;
  setIncludeHistory: (val: boolean) => void;
  beliefItems: MemoryItem[];
  historyChains: Record<string, MemoryItem[]>;
  loadingChainId: string | null;
  formatDateShort: (ts?: number | null) => string;
  onDeleteMemory: (id: string) => void;
  onToggleBeliefHistory: (id: string, isOpen: boolean) => void;
}

export const BeliefsTab: React.FC<BeliefsTabProps> = ({
  t,
  backendAvailable,
  includeHistory,
  setIncludeHistory,
  beliefItems,
  historyChains,
  loadingChainId,
  formatDateShort,
  onDeleteMemory,
  onToggleBeliefHistory,
}) => (
  <div className="space-y-4">
    <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-amber-900/40">
      <div className="engraved-serif text-xs font-bold text-amber-100 tracking-wider">
        {t.beliefsSec.title}
      </div>
      {backendAvailable && (
        <label
          htmlFor="beliefs-include-history"
          className="inline-flex items-center gap-2 text-[11px] text-zinc-300 cursor-pointer min-h-[28px]"
        >
          <input
            id="beliefs-include-history"
            type="checkbox"
            checked={includeHistory}
            onChange={(e) => setIncludeHistory(e.target.checked)}
            className="accent-orange-500"
          />
          <span>{t.beliefsSec.includeHistoryLabel}</span>
        </label>
      )}
    </div>

    {beliefItems.length === 0 ? (
      <div className="p-10 text-center text-xs text-zinc-500 border border-dashed border-amber-900/40 bg-black/40">
        {t.beliefsSec.emptyBeliefs}
      </div>
    ) : (
      <div className="space-y-3">
        {beliefItems.map((mem) => {
          const conf = Math.max(0, Math.min(1, mem.confidence ?? 0.85));
          const confPct = Math.round(conf * 100);
          const acc = mem.accessCount ?? 0;
          const isSuperseded = mem.validTo != null;
          const chain = historyChains[mem.id];

          return (
            <div
              key={mem.id}
              className={`p-4 border space-y-2.5 ${
                isSuperseded
                  ? 'bg-zinc-950/60 border-zinc-800 opacity-80'
                  : 'bg-purple-950/20 border-purple-500/40'
              }`}
            >
              <div className="flex flex-wrap items-start justify-between gap-2">
                <div className="flex items-center gap-2 flex-wrap">
                  <span className="engraved-serif text-xs font-bold text-amber-100 tracking-wider">
                    {mem.title}
                  </span>
                  <span
                    className={`text-[9px] px-1.5 py-0.5 border font-bold ${
                      isSuperseded
                        ? 'border-zinc-700 bg-zinc-900 text-zinc-400'
                        : 'border-emerald-500/50 bg-emerald-950/50 text-emerald-300'
                    }`}
                  >
                    {isSuperseded ? t.beliefsSec.supersededBadge : t.beliefsSec.activeBadge}
                  </span>
                  <span className="text-[10px] px-1.5 py-0.5 bg-black/70 border border-amber-900/50 text-orange-300">
                    ×{acc}
                  </span>
                </div>

                {!isSuperseded && (
                  <button
                    type="button"
                    onClick={() => onDeleteMemory(mem.id)}
                    title={t.deleteTitle}
                    aria-label={`${t.deleteTitle} — ${mem.title}`}
                    className="min-w-[28px] min-h-[28px] flex items-center justify-center text-zinc-500 hover:text-rose-400 transition-colors"
                  >
                    <Trash2 className="w-3.5 h-3.5" />
                  </button>
                )}
              </div>

              <p className="text-xs text-zinc-200 font-sans leading-relaxed">{mem.content}</p>

              <div className="space-y-1">
                <div className="flex items-center justify-between text-[10px] text-zinc-400">
                  <span>
                    {t.beliefsSec.confidenceLabel}: <strong className="text-amber-200">{confPct}%</strong>
                  </span>
                  <span>
                    {t.beliefsSec.recalledPrefix}: <strong className="text-orange-300">×{acc}</strong>
                    {mem.validFrom ? ` • ${formatDateShort(mem.validFrom)}` : ''}
                  </span>
                </div>
                <progress
                  className="amadeus-progress"
                  value={conf}
                  max={1}
                  aria-label={`${t.beliefsSec.confidenceLabel} ${mem.title}: ${confPct}%`}
                />
              </div>

              {backendAvailable && (
                <details
                  className="amadeus-details border border-amber-900/35 bg-black/50 px-2.5 py-1"
                  onToggle={(e) => onToggleBeliefHistory(mem.id, e.currentTarget.open)}
                >
                  <summary className="text-[10px] text-amber-200/85 hover:text-amber-100 select-none">
                    <span>{t.beliefsSec.historySummary}</span>
                  </summary>
                  <div className="mt-1.5 mb-1 space-y-1.5 pl-2 border-l border-orange-500/40">
                    {loadingChainId === mem.id ? (
                      <div className="text-[10px] text-zinc-400">{t.beliefsSec.historyLoading}</div>
                    ) : !chain || chain.length <= 1 ? (
                      <div className="text-[10px] text-zinc-500">{t.beliefsSec.historyEmpty}</div>
                    ) : (
                      chain.map((node, idx) => (
                        <div key={node.id} className="text-[10px] space-y-0.5">
                          <div className="flex items-center gap-2 text-zinc-400">
                            <span className="text-orange-400 font-bold">v{idx + 1}</span>
                            <span>{formatDateShort(node.validFrom)}</span>
                            {node.validTo && (
                              <span className="text-zinc-500">→ {formatDateShort(node.validTo)}</span>
                            )}
                            <span className="text-amber-300">
                              {Math.round((node.confidence ?? 0.85) * 100)}%
                            </span>
                          </div>
                          <div className="text-zinc-300 font-sans">{node.content}</div>
                        </div>
                      ))
                    )}
                  </div>
                </details>
              )}
            </div>
          );
        })}
      </div>
    )}
  </div>
);
