import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Volume2,
  VolumeX,
  Brain,
  ChevronDown,
  Copy,
  Check,
  Cpu,
  AlertCircle,
  AlertTriangle,
  X,
  Terminal,
  Wrench,
} from 'lucide-react';
import {
  ApprovalDecisionResponse,
  ChatMessage,
  PendingToolApproval,
  ToolExecutionEvent,
} from '../types/amadeus';
import amadeusAvatarUrl from '../assets/amadeus-avatar.svg';
import { EMOTION_LABELS, getUiText, normalizeAppLang } from '../i18n';
import { ToolApprovalCard } from './ToolApprovalCard';
import { OpenAmadeusLockup } from './OpenAmadeusBrand';

interface ChatFeedStreamProps {
  messages: ChatMessage[];
  isProcessing: boolean;
  activeToolStatus?: ToolExecutionEvent | null;
  pendingApprovals?: PendingToolApproval[];
  activeSessionId?: string;
  showEmotionHud?: boolean;
  showThinkingBubble?: boolean;
  onApproveTool?: (approvalId: string) => Promise<ApprovalDecisionResponse>;
  onRejectTool?: (approvalId: string) => Promise<ApprovalDecisionResponse>;
  onDismissApproval?: (approvalId: string) => void;
  errorNotice?: string | null;
  onDismissError?: () => void;
  modelNotice?: string | null;
  onDismissModelNotice?: () => void;
  onReplayAudio: (text: string, emotion?: string, ttsResponse?: string) => void;
  personaAvatarUrl?: string;
  personaName: string;
  lang?: string;
}

const EMPTY_APPROVALS: PendingToolApproval[] = [];

const formatTime = (timestamp?: number) => {
  if (!timestamp) return '';
  const d = new Date(timestamp);
  return `${d.getHours().toString().padStart(2, '0')}:${d.getMinutes().toString().padStart(2, '0')}`;
};

const renderBoldText = (chunk: string, keyPrefix: string): React.ReactNode => {
  const boldParts = chunk.split(/(\*\*[^*]+\*\*)/g);
  return boldParts.map((bPart, bIdx) => {
    if (bPart.startsWith('**') && bPart.endsWith('**') && bPart.length > 4) {
      return (
        <strong key={`${keyPrefix}_b_${bIdx}`} className="font-bold text-amber-200">
          {bPart.slice(2, -2)}
        </strong>
      );
    }
    return <React.Fragment key={`${keyPrefix}_t_${bIdx}`}>{bPart}</React.Fragment>;
  });
};

const renderInlineFormatted = (text: string): React.ReactNode => {
  const parts = text.split(/(`[^`]+`)/g);

  return parts.map((part, pIdx) => {
    if (part.startsWith('`') && part.endsWith('`') && part.length > 2) {
      return (
        <code
          key={pIdx}
          className="px-1.5 py-0.5 mx-0.5 bg-black/80 border border-amber-900/60 text-amber-300 font-mono text-[12px]"
        >
          {part.slice(1, -1)}
        </code>
      );
    }

    const linkRe = /\[([^\]]+)\]\((https:\/\/[^\s)]+)\)/g;
    const segments: React.ReactNode[] = [];
    let lastIdx = 0;
    let match: RegExpExecArray | null;
    let linkIdx = 0;

    while ((match = linkRe.exec(part)) !== null) {
      if (match.index > lastIdx) {
        segments.push(renderBoldText(part.slice(lastIdx, match.index), `${pIdx}_pre_${linkIdx}`));
      }
      const label = match[1];
      const href = match[2];
      segments.push(
        <a
          key={`${pIdx}_a_${linkIdx}`}
          href={href}
          target="_blank"
          rel="noopener noreferrer"
          className="text-orange-300 hover:text-amber-200 underline decoration-orange-500/60 underline-offset-2 break-words"
        >
          {renderBoldText(label, `${pIdx}_lbl_${linkIdx}`)}
        </a>
      );
      lastIdx = match.index + match[0].length;
      linkIdx += 1;
    }

    if (lastIdx < part.length) {
      segments.push(renderBoldText(part.slice(lastIdx), `${pIdx}_post`));
    }

    return <span key={pIdx}>{segments}</span>;
  });
};

const parseTableRow = (line: string): string[] => {
  const inner = line.trim().replace(/^\|/, '').replace(/\|$/, '');
  return inner.split('|').map((c) => c.trim());
};

const renderTextWithTables = (content: string, keyPrefix: string = 'seg'): React.ReactNode => {
  const lines = content.split('\n');
  const firstTableIdx = lines.findIndex((l) => l.trim().startsWith('|') && l.trim().endsWith('|'));

  if (firstTableIdx === -1) {
    return (
      <div className="leading-relaxed whitespace-pre-wrap font-sans text-sm">
        {renderInlineFormatted(content)}
      </div>
    );
  }

  let lastTableIdx = firstTableIdx;
  while (
    lastTableIdx + 1 < lines.length &&
    lines[lastTableIdx + 1].trim().startsWith('|') &&
    lines[lastTableIdx + 1].trim().endsWith('|')
  ) {
    lastTableIdx++;
  }

  const textBefore = lines.slice(0, firstTableIdx).join('\n').trim();
  const tableLines = lines.slice(firstTableIdx, lastTableIdx + 1);
  const textAfter = lines.slice(lastTableIdx + 1).join('\n').trim();
  const headers = parseTableRow(tableLines[0] || '');
  const hasSeparator =
    tableLines.length >= 2 && /^\|[\s:|\-]+\|$/.test((tableLines[1] || '').trim());
  const bodyRows = (hasSeparator ? tableLines.slice(2) : tableLines.slice(1)).map(parseTableRow);

  return (
    <div key={keyPrefix} className="space-y-3 font-sans">
      {textBefore && (
        <div className="leading-relaxed whitespace-pre-wrap">{renderInlineFormatted(textBefore)}</div>
      )}
      <div className="overflow-x-auto my-2 border border-amber-900/60 bg-[#080706]">
        <table className="w-full text-xs font-sans text-left">
          <thead className="bg-[#14100d] text-orange-400 font-mono border-b border-amber-900/50">
            <tr>
              {headers.map((header, idx) => (
                <th key={idx} className="p-2.5 font-bold uppercase tracking-wider">
                  {header}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-amber-900/30 text-zinc-200">
            {bodyRows.map((cells, rowIdx) => (
              <tr key={rowIdx} className="hover:bg-orange-500/5 transition-colors">
                {headers.map((_, cellIdx) => (
                  <td key={cellIdx} className="p-2.5">
                    {renderInlineFormatted(cells[cellIdx] ?? '')}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {textAfter && renderTextWithTables(textAfter, `${keyPrefix}_after`)}
    </div>
  );
};

const renderFormattedContent = (
  content: string,
  messageId: string,
  copiedCodeId: string | null,
  onCopyCode: (codeKey: string, codeText: string) => void,
  t: ReturnType<typeof getUiText>['chatFeed']
) => {
  if (content.includes('```')) {
    const segments: React.ReactNode[] = [];
    const codeRegex = /```([a-zA-Z0-9_-]*)\n([\s\S]*?)```/g;
    let lastIndex = 0;
    let match: RegExpExecArray | null;
    let blockIndex = 0;

    while ((match = codeRegex.exec(content)) !== null) {
      if (match.index > lastIndex) {
        const textBefore = content.substring(lastIndex, match.index).trim();
        if (textBefore) {
          segments.push(
            <div key={`txt_${blockIndex}`}>
              {renderTextWithTables(textBefore, `txt_${blockIndex}`)}
            </div>
          );
        }
      }

      const lang = match[1] || 'code';
      const codeText = match[2].trim();
      const codeKey = `${messageId}_code_${blockIndex}`;

      segments.push(
        <div
          key={codeKey}
          className="my-3 border border-amber-900/60 bg-[#080706] overflow-hidden text-xs font-mono shadow-lg"
        >
          <div className="flex items-center justify-between px-3 py-1.5 bg-[#120e0b] border-b border-amber-900/50 text-zinc-400">
            <span className="text-[11px] font-bold text-orange-400 uppercase tracking-widest flex items-center gap-1.5">
              <Terminal className="w-3 h-3" />
              <span>{lang}</span>
            </span>
            <button
              type="button"
              onClick={() => onCopyCode(codeKey, codeText)}
              className="flex items-center gap-1 text-[11px] hover:text-amber-200 transition-colors"
              title={t.copyCodeTitle}
            >
              {copiedCodeId === codeKey ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-400" />
                  <span className="text-emerald-400">{t.copiedBadge}</span>
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5" />
                  <span>{t.copyBtn}</span>
                </>
              )}
            </button>
          </div>
          <pre className="p-3 overflow-x-auto text-amber-100/90 leading-relaxed">
            <code>{codeText}</code>
          </pre>
        </div>
      );

      lastIndex = match.index + match[0].length;
      blockIndex++;
    }

    if (lastIndex < content.length) {
      const textAfter = content.substring(lastIndex).trim();
      if (textAfter) {
        segments.push(
          <div key="txt_after">{renderTextWithTables(textAfter, 'txt_after')}</div>
        );
      }
    }

    return <div className="space-y-2">{segments}</div>;
  }

  return renderTextWithTables(content, 'root');
};

interface ChatMessageRowProps {
  msg: ChatMessage;
  personaName: string;
  personaAvatarUrl: string;
  showEmotionHud: boolean;
  showThinkingBubble: boolean;
  lang?: string;
  t: ReturnType<typeof getUiText>['chatFeed'];
  isCopied: boolean;
  copiedCodeId: string | null;
  liveApprovals: PendingToolApproval[];
  onApproveTool?: (approvalId: string) => Promise<ApprovalDecisionResponse>;
  onRejectTool?: (approvalId: string) => Promise<ApprovalDecisionResponse>;
  onDismissApproval?: (approvalId: string) => void;
  onReplayAudio: (text: string, emotion?: string, ttsResponse?: string) => void;
  onCopy: (id: string, text: string) => void;
  onCopyCode: (codeKey: string, codeText: string) => void;
}

const ChatMessageRow = React.memo<ChatMessageRowProps>(({
  msg,
  personaName,
  personaAvatarUrl,
  showEmotionHud,
  showThinkingBubble,
  lang,
  t,
  isCopied,
  copiedCodeId,
  liveApprovals,
  onApproveTool,
  onRejectTool,
  onDismissApproval,
  onReplayAudio,
  onCopy,
  onCopyCode,
}) => {
  const isUser = msg.sender === 'user';
  const [thinkingOpen, setThinkingOpen] = useState(false);
  const [avatarFailed, setAvatarFailed] = useState(false);
  const thinkingText = !isUser && showThinkingBubble ? (msg.thinking || '').trim() : '';

  useEffect(() => {
    setAvatarFailed(false);
  }, [personaAvatarUrl, personaName]);

  const effectiveAvatarSrc = !avatarFailed && personaAvatarUrl ? personaAvatarUrl : amadeusAvatarUrl;
  const isFallbackMark = effectiveAvatarSrc === amadeusAvatarUrl;

  return (
    <div
      className={`flex gap-2 sm:gap-3.5 w-full max-w-4xl min-w-0 ${
        isUser ? 'ml-auto justify-end' : 'mr-auto justify-start'
      }`}
    >
      {/* Kurisu Astrolabe Avatar */}
      {!isUser && (
        <div className="relative w-8 h-8 sm:w-10 sm:h-10 shrink-0 flex items-center justify-center select-none mt-1">
          <svg className="absolute inset-0 w-8 h-8 sm:w-10 sm:h-10 spin-cw-slow pointer-events-none" viewBox="0 0 48 48">
            <circle cx="24" cy="24" r="22" fill="none" stroke="#f97316" strokeWidth="1.2" strokeDasharray="4 3" opacity="0.75" />
          </svg>
          <div className="w-7 h-7 sm:w-8 sm:h-8 rounded-full border border-orange-400 overflow-hidden bg-[#120e0b] p-0.5 shadow-[0_0_12px_rgba(249,115,22,0.35)] flex items-center justify-center">
            <img
              src={effectiveAvatarSrc}
              alt={personaName}
              onError={() => {
                if (!avatarFailed) setAvatarFailed(true);
              }}
              className={isFallbackMark ? 'w-full h-full object-contain p-0.5' : 'w-full h-full object-cover object-top scale-125'}
            />
          </div>
        </div>
      )}

      {/* Message Content Container */}
      <div className={`space-y-1.5 min-w-0 ${isUser ? 'text-right max-w-[85%] sm:max-w-2xl' : 'text-left max-w-3xl flex-1'}`}>
        {/* Message Header Tag */}
        <div
          className={`flex items-center gap-2 font-mono text-[11px] select-none ${
            isUser ? 'justify-end' : 'justify-start'
          }`}
        >
          <span
            className={`engraved-serif font-bold tracking-widest ${
              isUser ? 'text-amber-200/90' : 'text-orange-400'
            }`}
          >
            {isUser ? t.youLabel : personaName.toUpperCase()}
          </span>
          {msg.timestamp && (
            <span className="text-[10px] text-zinc-500">{formatTime(msg.timestamp)}</span>
          )}
          {showEmotionHud && msg.emotion && !isUser && (
            <span className="text-[9px] px-2 py-0.2 bg-black/80 border border-amber-900/60 text-amber-300 uppercase tracking-wider">
              {EMOTION_LABELS[normalizeAppLang(lang)][msg.emotion] || msg.emotion}
            </span>
          )}
        </div>

        {/* Silent Collapsible Internal Reasoning Bubble (100% isolated from TTS) */}
        {thinkingText && (
          <div className="border border-amber-900/40 border-l-2 border-l-sky-400/60 bg-[#0b0c10]/85 text-left">
            <button
              type="button"
              onClick={() => setThinkingOpen((prev) => !prev)}
              aria-expanded={thinkingOpen}
              title={t.thinkingExpandTitle}
              className="w-full flex items-center justify-between gap-2 px-3 py-1.5 text-left font-mono text-[11px] text-zinc-400 hover:text-sky-200 transition-colors focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-sky-400/70"
            >
              <span className="flex items-center gap-1.5 min-w-0">
                <ChevronDown
                  className={`w-3.5 h-3.5 shrink-0 text-sky-400/80 transition-transform ${
                    thinkingOpen ? 'rotate-0' : '-rotate-90'
                  }`}
                />
                <Brain className="w-3.5 h-3.5 shrink-0 text-sky-400/80" />
                <span className="truncate">{t.thinkingLabel}</span>
              </span>
              <span className="inline-flex items-center gap-1 px-1.5 py-0.5 text-[9px] font-mono border border-zinc-700/70 bg-black/60 text-zinc-400 shrink-0">
                <VolumeX className="w-2.5 h-2.5 text-zinc-500" />
                <span>{t.thinkingSilentBadge}</span>
              </span>
            </button>
            {thinkingOpen && (
              <div className="px-3 pb-2.5 pt-2 border-t border-amber-900/30 max-h-60 overflow-y-auto">
                <p className="text-xs font-sans text-zinc-400 leading-relaxed whitespace-pre-wrap break-words select-text">
                  {thinkingText}
                </p>
              </div>
            )}
          </div>
        )}

        {/* Message Deck Plate */}
        <div
          className={`p-3 sm:p-4 text-sm leading-relaxed relative break-words min-w-0 ${
            isUser
              ? 'bg-gradient-to-b from-[#1c140e] to-[#0e0a08] border border-amber-700/60 text-amber-50 shadow-[0_6px_20px_rgba(0,0,0,0.8)]'
              : 'widescreen-steel-deck text-zinc-100'
          }`}
        >
          {isUser && msg.attachments && msg.attachments.length > 0 && (
            <div className="flex flex-wrap justify-end gap-1.5 mb-2.5">
              {msg.attachments.map((att) => (
                <span
                  key={att.id}
                  className="inline-flex items-center gap-1.5 px-2 py-1 rounded bg-black/70 border border-amber-900/60 text-[10px] font-mono text-amber-200"
                >
                  {att.previewDataUrl && (
                    <img
                      src={att.previewDataUrl}
                      alt={att.label}
                      className="w-8 h-6 object-cover rounded-sm border border-zinc-700"
                    />
                  )}
                  <span className="max-w-[140px] truncate">{att.label}</span>
                  {att.redactedCount ? (
                    <span className="text-[9px] text-emerald-300">({att.redactedCount} redacted)</span>
                  ) : null}
                </span>
              ))}
            </div>
          )}
          {renderFormattedContent(msg.content, msg.id, copiedCodeId, onCopyCode, t)}
        </div>

        {/* Inline MCP Tool Telemetry Chips */}
        {!isUser && msg.toolEvents && msg.toolEvents.length > 0 && (
          <div className="flex flex-wrap gap-1.5 pt-0.5">
            {msg.toolEvents.map((ev, idx) => (
              <span
                key={`${msg.id}_tool_${idx}`}
                className={`inline-flex items-center gap-1.5 px-2 py-0.5 text-[10px] font-mono border ${
                  ev.status === 'executed'
                    ? 'border-emerald-500/40 bg-emerald-950/35 text-emerald-300'
                    : ev.status === 'approval_required'
                      ? 'border-orange-500/50 bg-orange-950/40 text-amber-200'
                      : 'border-rose-500/45 bg-rose-950/35 text-rose-300'
                }`}
              >
                <Wrench className="w-3 h-3 shrink-0" />
                <span>{ev.mcp_name || ev.tool_name}</span>
                {typeof ev.latency_ms === 'number' && (
                  <span className="text-zinc-400">{Math.round(ev.latency_ms)}ms</span>
                )}
              </span>
            ))}
          </div>
        )}

        {/* Per-Message HITL Tool Approval Cards */}
        {!isUser &&
          liveApprovals.length > 0 &&
          onApproveTool &&
          onRejectTool && (
            <div className="space-y-2 pt-1">
              {liveApprovals.map((live) => (
                <ToolApprovalCard
                  key={live.id}
                  approval={live}
                  onApprove={onApproveTool}
                  onReject={onRejectTool}
                  onDismiss={onDismissApproval}
                  lang={lang}
                />
              ))}
            </div>
          )}

        {/* Action Toolbar for AI message */}
        {!isUser && (
          <div className="flex items-center gap-3 text-[11px] font-mono text-zinc-400 pt-0.5 select-none">
            <button
              type="button"
              onClick={() => onReplayAudio(msg.content, msg.emotion, msg.ttsResponse)}
              className="hover:text-amber-200 flex items-center gap-1 transition-colors"
              title={t.replayVoiceTitle}
            >
              <Volume2 className="w-3.5 h-3.5 text-orange-400" />
              <span className="engraved-serif text-[10px] font-bold tracking-wider">
                {t.speakBtn}
              </span>
            </button>
            <span className="text-amber-900">•</span>
            <button
              type="button"
              onClick={() => onCopy(msg.id, msg.content)}
              className="hover:text-amber-200 flex items-center gap-1 transition-colors"
              title={t.copyMessageTitle}
            >
              {isCopied ? (
                <>
                  <Check className="w-3.5 h-3.5 text-emerald-400" />
                  <span className="text-emerald-400 text-[10px] font-bold">{t.copiedBadge.toUpperCase()}</span>
                </>
              ) : (
                <>
                  <Copy className="w-3.5 h-3.5 text-orange-400/80" />
                  <span className="engraved-serif text-[10px] font-bold tracking-wider">
                    {t.copyBtn.toUpperCase()}
                  </span>
                </>
              )}
            </button>
          </div>
        )}
      </div>

      {/* Operator Badge */}
      {isUser && (
        <div className="w-8 h-8 sm:w-9 sm:h-9 rounded-full border border-amber-700/70 bg-[#18110c] text-amber-300 flex items-center justify-center engraved-serif font-bold text-[11px] sm:text-xs shrink-0 select-none mt-1 shadow-[0_0_10px_rgba(249,115,22,0.2)]">
          OP
        </div>
      )}
    </div>
  );
});

export const ChatFeedStream: React.FC<ChatFeedStreamProps> = ({
  messages,
  isProcessing,
  activeToolStatus,
  pendingApprovals = [],
  activeSessionId,
  showEmotionHud = true,
  showThinkingBubble = true,
  onApproveTool,
  onRejectTool,
  onDismissApproval,
  errorNotice,
  onDismissError,
  modelNotice,
  onDismissModelNotice,
  onReplayAudio,
  personaAvatarUrl = amadeusAvatarUrl,
  personaName,
  lang,
}) => {
  const t = getUiText(lang).chatFeed;
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const copyCodeTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [copiedCodeId, setCopiedCodeId] = useState<string | null>(null);

  const pendingApprovalsMap = useMemo(() => {
    const m = new Map<string, PendingToolApproval>();
    for (const p of pendingApprovals) m.set(p.id, p);
    return m;
  }, [pendingApprovals]);

  const orphanApprovals = useMemo(() => {
    if (pendingApprovals.length === 0) return EMPTY_APPROVALS;
    const renderedIds = new Set<string>();
    for (const m of messages) {
      for (const a of m.pendingApprovals || []) renderedIds.add(a.id);
    }
    return pendingApprovals.filter(
      (a) =>
        a.status === 'pending' &&
        (!a.session_id || !activeSessionId || a.session_id === activeSessionId) &&
        !renderedIds.has(a.id)
    );
  }, [messages, pendingApprovals, activeSessionId]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isProcessing, errorNotice, modelNotice]);

  useEffect(() => {
    return () => {
      if (copyTimerRef.current !== null) clearTimeout(copyTimerRef.current);
      if (copyCodeTimerRef.current !== null) clearTimeout(copyCodeTimerRef.current);
    };
  }, []);

  const handleCopy = useCallback((id: string, text: string) => {
    navigator.clipboard?.writeText(text);
    setCopiedId(id);
    if (copyTimerRef.current !== null) clearTimeout(copyTimerRef.current);
    copyTimerRef.current = setTimeout(() => setCopiedId(null), 2000);
  }, []);

  const handleCopyCode = useCallback((codeKey: string, codeText: string) => {
    navigator.clipboard?.writeText(codeText);
    setCopiedCodeId(codeKey);
    if (copyCodeTimerRef.current !== null) clearTimeout(copyCodeTimerRef.current);
    copyCodeTimerRef.current = setTimeout(() => setCopiedCodeId(null), 2000);
  }, []);

  return (
    <div className="flex-1 overflow-y-auto p-3 sm:p-4 md:p-6 space-y-4 sm:space-y-6 chalkboard-grid min-w-0">
      {messages.length === 0 ? (
        <div className="min-h-full flex flex-col items-center justify-center text-center p-4 sm:p-8 text-zinc-400 space-y-4 select-none">
          {/* Analog CRT Brand Lockup */}
          <div className="relative px-5 py-4 sm:px-7 sm:py-5 bg-[#090A0C] border border-amber-500/30 shadow-[0_0_28px_rgba(255,176,0,0.08)] max-w-full">
            <span className="absolute top-0 left-0 w-2.5 h-2.5 border-t-2 border-l-2 border-amber-400" />
            <span className="absolute top-0 right-0 w-2.5 h-2.5 border-t-2 border-r-2 border-amber-400" />
            <span className="absolute bottom-0 left-0 w-2.5 h-2.5 border-b-2 border-l-2 border-amber-400" />
            <span className="absolute bottom-0 right-0 w-2.5 h-2.5 border-b-2 border-r-2 border-amber-400" />
            <OpenAmadeusLockup tight className="h-10 sm:h-14 w-auto max-w-full" title="OpenAmadeus" />
          </div>

          <div className="space-y-1.5 max-w-md">
            <h2 className="engraved-heading text-base md:text-lg font-bold tracking-widest">
              {t.emptyTitle}
            </h2>
            <div className="bus-line-horizontal w-48 mx-auto my-1" />
            <p className="text-xs text-zinc-400 font-sans leading-relaxed">
              {t.emptyDesc}
            </p>
          </div>
        </div>
      ) : (
        messages.map((msg) => {
          let liveApprovals = EMPTY_APPROVALS;
          if (msg.pendingApprovals && msg.pendingApprovals.length > 0) {
            const hasOverride = msg.pendingApprovals.some((appr) => {
              const live = pendingApprovalsMap.get(appr.id);
              return live !== undefined && live !== appr;
            });
            liveApprovals = hasOverride
              ? msg.pendingApprovals.map((appr) => pendingApprovalsMap.get(appr.id) || appr)
              : msg.pendingApprovals;
          }
          const rowCopiedCodeId = copiedCodeId && copiedCodeId.startsWith(`${msg.id}_code_`) ? copiedCodeId : null;
          return (
            <ChatMessageRow
              key={msg.id}
              msg={msg}
              personaName={personaName}
              personaAvatarUrl={personaAvatarUrl}
              showEmotionHud={showEmotionHud}
              showThinkingBubble={showThinkingBubble}
              lang={lang}
              t={t}
              isCopied={copiedId === msg.id}
              copiedCodeId={rowCopiedCodeId}
              liveApprovals={liveApprovals}
              onApproveTool={onApproveTool}
              onRejectTool={onRejectTool}
              onDismissApproval={onDismissApproval}
              onReplayAudio={onReplayAudio}
              onCopy={handleCopy}
              onCopyCode={handleCopyCode}
            />
          );
        })
      )}

      {/* Orphan Session-Level Pending HITL Approvals (e.g. hydrated after reload) */}
      {onApproveTool && onRejectTool && orphanApprovals.length > 0 && (
        <div className="max-w-3xl mr-auto space-y-2">
          {orphanApprovals.map((appr) => (
            <ToolApprovalCard
              key={appr.id}
              approval={appr}
              onApprove={onApproveTool}
              onReject={onRejectTool}
              onDismiss={onDismissApproval}
              lang={lang}
            />
          ))}
        </div>
      )}

      {/* Processing / Generating Indicator */}
      {isProcessing && (
        <div className="flex gap-3 max-w-3xl mr-auto items-center">
          <div className="w-9 h-9 rounded-full border border-orange-500/50 shrink-0 bg-[#120e0b] flex items-center justify-center">
            <Cpu className="w-4 h-4 text-orange-400 animate-spin" />
          </div>
          <div className="widescreen-steel-deck px-4 py-3 text-xs font-mono text-amber-200 flex items-center gap-2.5">
            <span className="w-2 h-2 rounded-full bg-orange-400 animate-ping" />
            <span>
              {activeToolStatus
                ? `${t.toolRunningPrefix}: ${activeToolStatus.mcp_name || activeToolStatus.tool_name}`
                : t.processingBadge}
            </span>
          </div>
        </div>
      )}

      {/* Transient Error Notice Banner */}
      {errorNotice && (
        <div className="flex gap-3 max-w-3xl mr-auto items-center p-3.5 border border-rose-500/70 bg-rose-950/40 text-xs font-mono text-rose-200 shadow-lg animate-fadeIn">
          <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
          <div className="flex-1 font-sans">{errorNotice}</div>
          {onDismissError && (
            <button
              onClick={onDismissError}
              className="text-rose-300 hover:text-white p-1"
              title={t.dismissNoticeTitle}
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      )}

      {/* Informative Decommission / Migration Notice Banner */}
      {modelNotice && (
        <div className="flex gap-3 max-w-3xl mr-auto items-center p-3.5 border border-orange-500/70 bg-amber-950/40 text-xs font-mono text-amber-200 shadow-lg animate-fadeIn">
          <AlertTriangle className="w-4 h-4 text-orange-400 shrink-0" />
          <div className="flex-1 font-sans">{modelNotice}</div>
          {onDismissModelNotice && (
            <button
              onClick={onDismissModelNotice}
              className="text-amber-300 hover:text-white p-1 transition-colors"
              title={t.dismissNoticeTitle}
            >
              <X className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      )}

      <div ref={bottomRef} />
    </div>
  );
};
