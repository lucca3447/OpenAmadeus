import React, { useEffect, useRef, useState } from 'react';
import { ArrowDownToLine, Check, Copy, ExternalLink, Terminal } from 'lucide-react';
import type { DesktopLogEntry } from '../../types/desktop';
import { getUiText } from '../../i18n';

type SettingsUi = ReturnType<typeof getUiText>['settingsModal'];

const MAX_CLIENT_LOG_ENTRIES = 800;

interface DesktopLogViewerProps {
  t: SettingsUi;
}

export const DesktopLogViewer: React.FC<DesktopLogViewerProps> = ({ t }) => {
  const bridge = typeof window !== 'undefined' ? window.amadeusDesktop : undefined;
  const [entries, setEntries] = useState<DesktopLogEntry[]>([]);
  const [autoScroll, setAutoScroll] = useState(true);
  const [copied, setCopied] = useState(false);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const copiedTimerRef = useRef<number | null>(null);

  useEffect(() => {
    if (!bridge) return;
    let active = true;

    const appendEntries = (incoming: DesktopLogEntry[]) => {
      if (!active || incoming.length === 0) return;
      setEntries((prev) => {
        const lastId = prev.length > 0 ? prev[prev.length - 1].id : 0;
        const fresh = incoming.filter((e) => e.id > lastId);
        if (fresh.length === 0) return prev;
        const merged = prev.concat(fresh);
        return merged.length > MAX_CLIENT_LOG_ENTRIES
          ? merged.slice(merged.length - MAX_CLIENT_LOG_ENTRIES)
          : merged;
      });
    };

    const unsubscribeBatch = bridge.onLogBatch((batch) => {
      appendEntries(batch);
    });

    void bridge.subscribeLogs().then((snapshot) => {
      if (!active || !Array.isArray(snapshot)) return;
      const trimmed =
        snapshot.length > MAX_CLIENT_LOG_ENTRIES
          ? snapshot.slice(snapshot.length - MAX_CLIENT_LOG_ENTRIES)
          : snapshot;
      setEntries(trimmed);
    });

    return () => {
      active = false;
      unsubscribeBatch();
      bridge.unsubscribeLogs();
      if (copiedTimerRef.current !== null) {
        window.clearTimeout(copiedTimerRef.current);
      }
    };
  }, [bridge]);

  useEffect(() => {
    if (!autoScroll || !scrollRef.current) return;
    scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
  }, [entries, autoScroll]);

  if (!bridge) return null;

  const logsText = t.systemSec.desktopLogs;

  const handleCopy = async () => {
    if (entries.length === 0) return;
    try {
      await navigator.clipboard.writeText(entries.map((e) => e.line).join('\n'));
      setCopied(true);
      if (copiedTimerRef.current !== null) window.clearTimeout(copiedTimerRef.current);
      copiedTimerRef.current = window.setTimeout(() => setCopied(false), 2000);
    } catch {
      // Clipboard unavailable
    }
  };

  return (
    <div className="p-4 border border-amber-900/60 bg-black/75 space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 min-w-0">
          <Terminal className="w-4 h-4 text-orange-400 shrink-0" />
          <h3 className="engraved-serif text-xs font-bold text-amber-100">
            {logsText.title}
          </h3>
          <span className="px-1.5 py-0.5 text-[9px] font-mono border border-zinc-800 bg-zinc-950 text-zinc-400">
            {entries.length}/{MAX_CLIENT_LOG_ENTRIES}
          </span>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => setAutoScroll((prev) => !prev)}
            aria-pressed={autoScroll}
            className={`px-2.5 py-1 border text-[10px] font-mono inline-flex items-center gap-1 transition-colors ${
              autoScroll
                ? 'border-orange-500/60 bg-orange-950/35 text-amber-200'
                : 'border-zinc-700 bg-zinc-900 text-zinc-400 hover:text-zinc-200'
            }`}
          >
            <ArrowDownToLine className="w-3 h-3 text-orange-400" />
            <span>{logsText.autoScrollBtn}: {autoScroll ? 'ON' : 'OFF'}</span>
          </button>

          <button
            type="button"
            disabled={entries.length === 0}
            onClick={() => void handleCopy()}
            className="px-2.5 py-1 border border-amber-900/60 bg-black/70 text-[10px] font-mono text-zinc-200 hover:text-white hover:border-orange-400 inline-flex items-center gap-1 disabled:opacity-40"
          >
            {copied ? (
              <Check className="w-3 h-3 text-emerald-400" />
            ) : (
              <Copy className="w-3 h-3 text-orange-400" />
            )}
            <span>{copied ? logsText.copiedBtn : logsText.copyBtn}</span>
          </button>

          <button
            type="button"
            onClick={() => void bridge.openLogFile()}
            title={bridge.logPath || 'app.log'}
            className="copper-capsule px-2.5 py-1 text-[10px] font-mono text-amber-200 hover:text-white inline-flex items-center gap-1"
          >
            <ExternalLink className="w-3 h-3 text-orange-400" />
            <span>{logsText.openFileBtn}</span>
          </button>
        </div>
      </div>

      {bridge.logPath && (
        <div
          className="text-[10px] font-mono text-zinc-500 truncate"
          title={bridge.logPath}
        >
          {bridge.logPath}
        </div>
      )}

      <div
        ref={scrollRef}
        className="h-56 overflow-y-auto bg-[#070709] border border-zinc-800 p-2.5 font-mono text-[10px] leading-relaxed select-text space-y-0.5"
      >
        {entries.length === 0 ? (
          <div className="text-zinc-500">{logsText.empty}</div>
        ) : (
          entries.map((entry) => {
            const levelClass =
              entry.level === 'ERROR'
                ? 'text-rose-400'
                : entry.level === 'WARN'
                  ? 'text-amber-300'
                  : 'text-zinc-300';
            return (
              <div key={entry.id} className={`whitespace-pre-wrap break-words ${levelClass}`}>
                {entry.line}
              </div>
            );
          })
        )}
      </div>
    </div>
  );
};
