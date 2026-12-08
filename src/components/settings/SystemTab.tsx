import React, { useEffect, useRef, useState } from 'react';
import { Activity, AlertTriangle, CheckCircle2, Download, ExternalLink, Layers, Loader2, Sparkles, Upload, Zap } from 'lucide-react';
import {
  AffectState,
  BackendMetricsSnapshot,
  ClientTurnTelemetry,
  LLMFallbackSettings,
  McpToolsSnapshot,
  SettingsSectionId,
  VoiceEngineStatus,
  VoiceSettings,
} from '../../types/amadeus';
import { BackendHealth, BackendService, type SetupStatusSnapshot } from '../../services/backendService';
import { getUiText } from '../../i18n';

type SettingsUi = ReturnType<typeof getUiText>['settingsModal'];

interface SystemTabProps {
  t: SettingsUi;
  voiceSettings: VoiceSettings;
  llmSettings?: LLMFallbackSettings;
  onSaveLlmSettings?: (settings: LLMFallbackSettings) => void;
  lastTurnTelemetry?: ClientTurnTelemetry | null;
  turnTelemetryHistory: ClientTurnTelemetry[];
  backendMetrics: BackendMetricsSnapshot | null;
  diagHealth: BackendHealth | null;
  diagVoice: VoiceEngineStatus | null;
  diagTools: McpToolsSnapshot | null;
  localAffect: AffectState | null;
  isRunningDiag: boolean;
  handleRunDiagnostics: (force?: boolean) => void;
  handleResetMetrics: () => void;
  isResettingAffect: boolean;
  handleResetAffectPad: () => void;
  affectResetNotice: string | null;
  tempApiKey: string;
  tempSttKey: string;
  effectiveServerProvider: 'offline' | 'groq' | 'openrouter' | 'gemini';
  setActiveSection: (sec: SettingsSectionId) => void;
  onReopenOnboarding?: () => void;
}

export const SystemTab: React.FC<SystemTabProps> = ({
  t,
  voiceSettings,
  llmSettings,
  onSaveLlmSettings,
  lastTurnTelemetry,
  turnTelemetryHistory,
  backendMetrics,
  diagHealth,
  diagVoice,
  diagTools,
  localAffect,
  isRunningDiag,
  handleRunDiagnostics,
  handleResetMetrics,
  isResettingAffect,
  handleResetAffectPad,
  affectResetNotice,
  tempApiKey,
  tempSttKey,
  effectiveServerProvider,
  setActiveSection,
  onReopenOnboarding,
}) => {
  const [setupStatus, setSetupStatus] = useState<SetupStatusSnapshot | null>(null);
  const [restoreMsg, setRestoreMsg] = useState<string | null>(null);
  const [restoring, setRestoring] = useState(false);
  const restoreInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    void BackendService.getSetupStatus(false).then((s) => {
      if (s) setSetupStatus(s);
    });
  }, []);

  const handleRestoreFile = async (file: File) => {
    setRestoring(true);
    setRestoreMsg(null);
    try {
      const res = await BackendService.restoreBackup(file);
      setRestoreMsg(`Backup restaurado (${res.restored.join(', ')}). Recarregue a página para atualizar as memórias.`);
    } catch (err: any) {
      setRestoreMsg(`Erro: ${err?.message || 'Falha ao restaurar backup.'}`);
    } finally {
      setRestoring(false);
    }
  };
  const isOnlineBackend = diagHealth?.status === 'online';
  const qwenReady =
    diagVoice?.qwen_remote.status === 'ready' || diagVoice?.qwen_local.status === 'ready';
  const hasGroqStt = tempSttKey.trim().startsWith('gsk_') || tempApiKey.trim().startsWith('gsk_');
  const stackRows: {
    id: string;
    title: string;
    spec: string;
    desc: string;
    dotClass: string;
    targetTab: SettingsSectionId;
    links: { label: string; href: string }[];
  }[] = [
    {
      id: 'voice-stack',
      title: t.systemSec.voiceStackTitle,
      spec: 'lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added • faster-qwen3-tts (CUDA Graphs)',
      desc: t.systemSec.voiceStackDesc,
      dotClass: qwenReady
        ? 'bg-emerald-400 shadow-[0_0_6px_#34d399]'
        : diagVoice
          ? 'bg-amber-400'
          : 'bg-zinc-500',
      targetTab: 'voice',
      links: [
        {
          label: 'HuggingFace',
          href: 'https://huggingface.co/lucca3447/Makise_Kurisu_Qwen3_TTS_PTBR_added',
        },
      ],
    },
    {
      id: 'timbre-stack',
      title: t.systemSec.timbreStackTitle,
      spec: 'FrancescoCaracciolo/Kurisu-RVC • yky-h/japanese-hubert-base • hexgrad/Kokoro-82M',
      desc: t.systemSec.timbreStackDesc,
      dotClass:
        diagVoice?.rvc_available || diagVoice?.kokoro_available
          ? 'bg-emerald-400 shadow-[0_0_6px_#34d399]'
          : diagVoice
            ? 'bg-zinc-500'
            : 'bg-amber-400/60',
      targetTab: 'voice',
      links: [
        { label: 'Kurisu-RVC', href: 'https://huggingface.co/FrancescoCaracciolo/Kurisu-RVC' },
        { label: 'Kokoro-82M', href: 'https://huggingface.co/hexgrad/Kokoro-82M' },
      ],
    },
    {
      id: 'input-sync',
      title: t.systemSec.inputSyncTitle,
      spec: 'Silero VAD v5 (ONNX Web) • whisper-large-v3-turbo • F1/F2 Formants • 174 VN Sprites',
      desc: t.systemSec.inputSyncDesc,
      dotClass: hasGroqStt ? 'bg-emerald-400 shadow-[0_0_6px_#34d399]' : 'bg-amber-400',
      targetTab: 'whisper',
      links: [],
    },
    {
      id: 'memory-cortex',
      title: t.systemSec.memoryCortexTitle,
      spec: `FastAPI + ChromaDB (${diagHealth?.chromaCount ?? 36}+) + SQLite WAL • Groq / Gemini / OpenRouter`,
      desc: t.systemSec.memoryCortexDesc,
      dotClass:
        isOnlineBackend && (Boolean(tempApiKey.trim()) || effectiveServerProvider !== 'offline')
          ? 'bg-emerald-400 shadow-[0_0_6px_#34d399]'
          : isOnlineBackend
            ? 'bg-amber-400'
            : 'bg-zinc-500',
      targetTab: 'cortex',
      links: [],
    },
  ];

  return (
    <div className="space-y-4">
      {/* System Doctor, Onboarding Shortcut & Memory Backup/Restore */}
      <div className="p-4 border border-amber-900/60 bg-black/75 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Sparkles className="w-4 h-4 text-orange-400 shrink-0" />
            <h3 className="engraved-serif text-xs font-bold text-amber-100">
              SYSTEM DOCTOR &amp; BACKUP DE MEMÓRIAS
            </h3>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            {onReopenOnboarding && (
              <button
                type="button"
                onClick={onReopenOnboarding}
                className="copper-capsule px-2.5 py-1 text-[10px] font-mono text-amber-200 hover:text-white inline-flex items-center gap-1"
              >
                <Sparkles className="w-3 h-3 text-orange-400" />
                <span>Reabrir Assistente Inicial</span>
              </button>
            )}
            <a
              href={BackendService.getBackupDownloadUrl()}
              download
              className="copper-capsule px-2.5 py-1 text-[10px] font-mono text-amber-200 hover:text-white inline-flex items-center gap-1"
            >
              <Download className="w-3 h-3 text-orange-400" />
              <span>Exportar Backup (.zip)</span>
            </a>
            <input
              ref={restoreInputRef}
              type="file"
              accept=".zip"
              className="hidden"
              onChange={(e) => {
                const f = e.target.files?.[0];
                if (f) void handleRestoreFile(f);
                e.target.value = '';
              }}
            />
            <button
              type="button"
              disabled={restoring}
              onClick={() => restoreInputRef.current?.click()}
              className="px-2.5 py-1 border border-amber-900/60 bg-black/70 text-[10px] font-mono text-zinc-200 hover:text-white hover:border-orange-400 inline-flex items-center gap-1 disabled:opacity-40"
            >
              {restoring ? <Loader2 className="w-3 h-3 animate-spin text-orange-400" /> : <Upload className="w-3 h-3 text-orange-400" />}
              <span>Restaurar (.zip)</span>
            </button>
          </div>
        </div>

        {restoreMsg && (
          <div className="px-3 py-1.5 border border-amber-700/50 bg-black/80 text-xs font-mono text-amber-200">
            {restoreMsg}
          </div>
        )}

        {setupStatus?.doctor && setupStatus.doctor.length > 0 && (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 text-[11px] font-mono">
            {setupStatus.doctor.map((chk) => (
              <div
                key={chk.id}
                className="px-2.5 py-1.5 border border-zinc-800 bg-zinc-950/80 flex items-center gap-2"
              >
                {chk.status === 'ok' ? (
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-400 shrink-0" />
                ) : (
                  <AlertTriangle className={`w-3.5 h-3.5 shrink-0 ${chk.status === 'error' ? 'text-rose-400' : 'text-amber-400'}`} />
                )}
                <span className="text-zinc-300 truncate" title={chk.detail}>
                  <strong className="text-amber-200 uppercase mr-1">{chk.id}:</strong>
                  {chk.detail}
                </span>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Live Latency Telemetry & Diagnostics */}
      <div className="p-4 border border-orange-500/40 bg-black/75 space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Activity className="w-4 h-4 text-orange-400 shrink-0" />
            <h3 className="engraved-serif text-xs font-bold text-amber-100">
              {t.systemSec.telemetryTitle}
            </h3>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => handleRunDiagnostics(true)}
              disabled={isRunningDiag}
              className="copper-capsule px-2.5 py-1 flex items-center gap-1.5 text-[10px] font-bold text-amber-200 hover:text-white disabled:opacity-50"
            >
              {isRunningDiag ? <Loader2 className="w-3 h-3 animate-spin text-orange-400" /> : <Zap className="w-3 h-3 text-orange-400" />}
              <span>{isRunningDiag ? t.systemSec.runningDiagBtn : t.systemSec.runDiagBtn}</span>
            </button>
            <button
              type="button"
              onClick={handleResetMetrics}
              className="px-2 py-1 border border-zinc-700 bg-zinc-900 text-[10px] font-mono text-zinc-300 hover:text-white hover:border-orange-500/50"
            >
              {t.systemSec.resetMetricsBtn}
            </button>
          </div>
        </div>

        {/* Last Turn Waterfall */}
        {lastTurnTelemetry ? (() => {
          const b = lastTurnTelemetry.backend;
          const a = lastTurnTelemetry.audio;
          const displayTtfa =
            lastTurnTelemetry.e2eTtfaMs != null
              ? Math.round(lastTurnTelemetry.e2eTtfaMs)
              : (b?.llm_first_sentence_ms != null
                  ? Math.round(b.llm_first_sentence_ms)
                  : (b?.total_ms != null ? Math.round(b.total_ms) : null));
          const total = displayTtfa ?? b?.total_ms ?? 0;
          const stages = [
            { label: 'STT (Whisper)', ms: lastTurnTelemetry.sttMs, color: 'bg-sky-400' },
            { label: 'RAG / ChromaDB', ms: b?.rag_ms ?? null, color: 'bg-emerald-400' },
            { label: 'Model Discovery', ms: b?.model_discovery_ms ?? null, color: 'bg-amber-400' },
            { label: 'LLM TTFT', ms: b?.llm_ttft_ms ?? null, color: 'bg-orange-400' },
            { label: t.systemSec.firstSentenceLabel, ms: b?.llm_first_sentence_ms ?? null, color: 'bg-orange-500' },
            { label: 'TTS TTFB', ms: a?.ttsTtfbMs ?? null, color: 'bg-purple-400' },
          ].filter((s) => s.ms != null);
          const scaleMax = Math.max(total || 1, ...stages.map((s) => s.ms || 0), 100);
          return (
            <div className="space-y-2 pt-1 border-t border-amber-900/30">
              <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
                <div className="flex items-center gap-1.5 flex-wrap">
                  <span className="text-amber-200 font-bold">E2E TTFA: {displayTtfa ?? '-'}ms</span>
                  {b && (
                    <span className={`px-1.5 py-0.5 text-[9px] border ${b.cold_start ? 'border-amber-500/60 bg-amber-500/15 text-amber-300' : 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'}`}>
                      {b.cold_start ? t.systemSec.coldBadge : t.systemSec.warmBadge}
                    </span>
                  )}
                  {((b?.llm_fallback_attempts || 0) > 0 || a?.ttsFallback) && (
                    <span className="px-1.5 py-0.5 text-[9px] border border-rose-500/50 bg-rose-500/15 text-rose-300">
                      {t.systemSec.fallbackBadge}
                    </span>
                  )}
                </div>
                <span className="text-zinc-400 text-[10px]">
                  {b?.model || 'local'} • {a?.ttsEngine || voiceSettings.engine || 'qwen3'} • {t.systemSec.underrunsLabel}: <strong className={a?.underruns ? 'text-rose-400' : 'text-emerald-400'}>{a?.underruns ?? 0}</strong>
                </span>
              </div>
              <div className="space-y-1">
                {stages.map((s) => (
                  <div key={s.label} className="grid grid-cols-[112px_1fr_52px] items-center gap-2 text-[10px] font-mono">
                    <span className="text-zinc-400 truncate">{s.label}</span>
                    <div className="h-2 bg-zinc-900 border border-zinc-800 overflow-hidden">
                      <div className={`h-full ${s.color}`} style={{ width: `${Math.min(100, Math.max(2, ((s.ms || 0) / scaleMax) * 100))}%` }} />
                    </div>
                    <span className="text-right text-zinc-200">{Math.round(s.ms || 0)}ms</span>
                  </div>
                ))}
              </div>
            </div>
          );
        })() : (
          <p className="text-[11px] text-zinc-400 font-mono">{t.systemSec.noTurnsYet}</p>
        )}

        {/* Aggregated Backend p50/p95 & Cold vs Warm */}
        {backendMetrics && (
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 pt-2 border-t border-amber-900/30 text-[10px] font-mono">
            <div className="p-2 bg-black/80 border border-zinc-800">
              <div className="text-zinc-500">RAG p50 / p95</div>
              <div className="text-emerald-300 font-bold">
                {backendMetrics.chat.rag_ms.p50 ?? '-'} / {backendMetrics.chat.rag_ms.p95 ?? '-'} ms
              </div>
            </div>
            <div className="p-2 bg-black/80 border border-zinc-800">
              <div className="text-zinc-500">Discovery p50 / p95</div>
              <div className="text-amber-300 font-bold">
                {backendMetrics.chat.model_discovery_ms.p50 ?? '-'} / {backendMetrics.chat.model_discovery_ms.p95 ?? '-'} ms
              </div>
            </div>
            <div className="p-2 bg-black/80 border border-zinc-800">
              <div className="text-zinc-500">{t.systemSec.firstSentenceLabel} p50/p95</div>
              <div className="text-orange-300 font-bold">
                {backendMetrics.chat.llm_first_sentence_ms.p50 ?? '-'} / {backendMetrics.chat.llm_first_sentence_ms.p95 ?? '-'} ms
              </div>
            </div>
            <div className="p-2 bg-black/80 border border-zinc-800">
              <div className="text-zinc-500">TTS TTFB / Speed</div>
              <div className="text-purple-300 font-bold">
                {backendMetrics.tts.ttfb_ms.p50 ?? '-'}ms / {backendMetrics.tts.realtime_speed_x.p50 ?? '-'}x
              </div>
            </div>
            <div className="col-span-2 sm:col-span-4 flex flex-wrap items-center justify-between gap-2 px-2 py-1.5 bg-zinc-950/90 border border-zinc-800 text-[10px]">
              <span className="text-zinc-400">
                {t.systemSec.coldVsWarmLabel}:{' '}
                <strong className="text-amber-300">{backendMetrics.chat.cold_vs_warm.cold_avg_total_ms ?? '-'}ms</strong>
                {' '}vs{' '}
                <strong className="text-emerald-300">{backendMetrics.chat.cold_vs_warm.warm_avg_total_ms ?? '-'}ms</strong>
                {' '}(Discovery cold: {backendMetrics.chat.cold_vs_warm.cold_avg_discovery_ms ?? '-'}ms)
              </span>
              <span className="text-zinc-400">
                {t.systemSec.turnsLabel}: {backendMetrics.counters.chat_total} ({turnTelemetryHistory.length} UI) • {t.systemSec.errorsLabel}: {backendMetrics.counters.chat_errors} • Fallbacks LLM/TTS: {backendMetrics.counters.llm_fallbacks}/{backendMetrics.counters.tts_fallbacks} • Aborts: {backendMetrics.counters.chat_aborts + backendMetrics.counters.tts_aborts}
              </span>
            </div>
          </div>
        )}

        {/* Quick Diagnostics Output */}
        {(diagHealth || diagVoice) && (
          <div className="p-2 bg-zinc-950 border border-amber-900/40 text-[10px] font-mono text-zinc-300 space-y-1">
            {diagHealth && (
              <div>
                Backend: <span className="text-emerald-400 font-bold">{diagHealth.status}</span> ({diagHealth.system}) • ChromaDB: {diagHealth.chromaCount} • {t.systemSec.sessionsLabel}: {diagHealth.totalSessions}
              </div>
            )}
            {diagVoice && (
              <div>
                {t.systemSec.qwenRemoteLabel}: <span className={diagVoice.qwen_remote.status === 'ready' ? 'text-emerald-400 font-bold' : 'text-rose-400'}>{diagVoice.qwen_remote.status}</span>
                {diagVoice.qwen_remote.ping_ms != null ? ` (${diagVoice.qwen_remote.ping_ms}ms` : ''}
                {diagVoice.qwen_remote.vram_allocated_mb != null ? `, ${diagVoice.qwen_remote.vram_allocated_mb}MB VRAM)` : diagVoice.qwen_remote.ping_ms != null ? ')' : ''}
                {' '}• {t.systemSec.qwenLocalLabel}: <span className={diagVoice.qwen_local.status === 'ready' ? 'text-emerald-400' : 'text-zinc-500'}>{diagVoice.qwen_local.status}</span>
                {' '}• Kokoro: {diagVoice.kokoro_available ? 'OK' : 'OFF'} • RVC: {diagVoice.rvc_available ? diagVoice.rvc_models.join(', ') : 'OFF'} • Smart Turn: <span className={diagVoice.smart_turn_available ? 'text-emerald-400' : 'text-amber-300'}>{diagVoice.smart_turn_available ? 'ONNX' : 'HEURISTIC'}</span>
              </div>
            )}
          </div>
        )}

        {/* Cognitive Core, MCP Tools & PAD Affect Telemetry (v0.4.0) — always rendered immediately */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-2.5 pt-2 border-t border-amber-900/30 text-[10px] font-mono">
          {backendMetrics?.cognitive && (
            <div className="p-2.5 bg-zinc-950/90 border border-zinc-800 space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="engraved-serif text-[10px] font-bold text-amber-200">
                  {t.systemSec.cognitiveTitle}
                </span>
                <span
                  className={`px-1.5 py-0.5 text-[9px] border ${
                    backendMetrics.cognitive.circuit_open
                      ? 'border-rose-500/60 bg-rose-950/50 text-rose-300'
                      : backendMetrics.cognitive.worker_running
                        ? 'border-emerald-500/50 bg-emerald-950/40 text-emerald-300'
                        : 'border-zinc-700 bg-zinc-900 text-zinc-400'
                  }`}
                >
                  {backendMetrics.cognitive.circuit_open
                    ? t.systemSec.cognitiveCircuitOpen
                    : backendMetrics.cognitive.worker_running
                      ? t.systemSec.cognitiveWorkerOnline
                      : t.systemSec.cognitiveWorkerIdle}
                </span>
              </div>
              <div className="flex flex-wrap gap-x-3 gap-y-1 text-zinc-300">
                <span>{t.systemSec.cognitiveQueueLabel}: <strong className="text-amber-300">{backendMetrics.cognitive.queue_depth}</strong></span>
                <span>{t.systemSec.cognitiveJobsLabel}: <strong className="text-emerald-300">{backendMetrics.cognitive.jobs_completed}</strong>/<strong className="text-rose-300">{backendMetrics.cognitive.jobs_failed}</strong></span>
                <span>{t.systemSec.cognitiveCoreBlocksLabel}: <strong className="text-orange-300">{backendMetrics.cognitive.core_memory_blocks}/4</strong></span>
              </div>
            </div>
          )}

          <div className="p-2.5 bg-zinc-950/90 border border-zinc-800 space-y-1.5">
            <div className="engraved-serif text-[10px] font-bold text-amber-200">
              {t.systemSec.mcpTitle}
            </div>
            <div className="flex flex-wrap gap-x-3 gap-y-1 text-zinc-300">
              <span>{t.systemSec.mcpServersLabel}: <strong className="text-emerald-300">{backendMetrics?.tools?.active_servers ?? diagTools?.servers.length ?? '—'}</strong></span>
              <span>{t.systemSec.mcpToolsLabel}: <strong className="text-amber-300">{backendMetrics?.tools?.registered_tools ?? diagTools?.tools.length ?? '—'}</strong></span>
              <span>{t.systemSec.mcpApprovalsLabel}: <strong className={(backendMetrics?.tools?.pending_approvals ?? 0) > 0 ? 'text-orange-400' : 'text-zinc-400'}>{backendMetrics?.tools?.pending_approvals ?? 0}</strong></span>
            </div>
            <details className="amadeus-details pt-0.5">
              <summary className="text-[10px] text-amber-200/85 hover:text-amber-100 select-none">
                <span>{t.systemSec.mcpToolsSummary} ({diagTools?.tools.length ?? backendMetrics?.tools?.registered_tools ?? 0})</span>
              </summary>
              <div className="mt-1.5 space-y-1 max-h-28 overflow-y-auto pr-1">
                {!diagTools || diagTools.tools.length === 0 ? (
                  <div className="text-zinc-500">{t.systemSec.mcpNoTools}</div>
                ) : (
                  diagTools.tools.map((tool) => (
                    <div key={tool.full_name} className="flex items-center justify-between gap-2 text-[10px] bg-black/70 border border-zinc-800 px-2 py-1">
                      <code className="text-amber-100 truncate">{tool.full_name}</code>
                      <span
                        className={`px-1 py-0.2 border text-[9px] shrink-0 ${
                          tool.risk_level === 'read_only'
                            ? 'border-emerald-500/40 text-emerald-300'
                            : tool.risk_level === 'blocked'
                              ? 'border-rose-500/50 text-rose-300'
                              : 'border-amber-500/50 text-amber-300'
                        }`}
                      >
                        {tool.risk_level}
                      </span>
                    </div>
                  ))
                )}
              </div>
            </details>

            {llmSettings && onSaveLlmSettings && (
              <div className="pt-2 mt-1 border-t border-zinc-800/80 space-y-1">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[10px] text-amber-200/90 font-bold">
                    {t.systemSec.mcpAutoOpenLabel}
                  </span>
                  <div className="flex items-center gap-1.5 shrink-0">
                    <button
                      type="button"
                      className="engraved-toggle"
                      data-active={Boolean(llmSettings.allowAutoOpenMedia)}
                      onClick={() =>
                        onSaveLlmSettings({ ...llmSettings, allowAutoOpenMedia: true })
                      }
                    >
                      ON
                    </button>
                    <span className="text-zinc-600 font-serif">/</span>
                    <button
                      type="button"
                      className="engraved-toggle"
                      data-active={!llmSettings.allowAutoOpenMedia}
                      onClick={() =>
                        onSaveLlmSettings({ ...llmSettings, allowAutoOpenMedia: false })
                      }
                    >
                      OFF
                    </button>
                  </div>
                </div>
                <p className="text-[10px] text-zinc-400 font-sans leading-snug">
                  {t.systemSec.mcpAutoOpenDesc}
                </p>
              </div>
            )}
          </div>

          {backendMetrics?.turn_taking && (
            <div className="md:col-span-2 px-2.5 py-1.5 bg-zinc-950/90 border border-zinc-800 flex flex-wrap items-center justify-between gap-2 text-[10px]">
              <span className="text-zinc-400">
                {t.systemSec.turnTakingLabel}:{' '}
                <strong className="text-amber-200">{backendMetrics.turn_taking.checks_total}</strong>
                {' / '}
                <strong className="text-emerald-300">{backendMetrics.turn_taking.held_count} held</strong>
              </span>
              <span className="text-zinc-400">
                ONNX: <strong className="text-zinc-200">{backendMetrics.turn_taking.onnx_count}</strong> • Heuristic: <strong className="text-zinc-200">{backendMetrics.turn_taking.fallback_count}</strong> • p50: <strong className="text-sky-300">{backendMetrics.turn_taking.latency_ms.p50 ?? '-'}ms</strong>
              </span>
            </div>
          )}

          {localAffect && (
            <div className="md:col-span-2 p-2.5 bg-zinc-950/90 border border-zinc-800 space-y-2">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="space-y-0.5">
                  <div className="engraved-serif text-[10px] font-bold text-amber-200">
                    {t.systemSec.affectTitle}
                  </div>
                  <div className="text-zinc-300">
                    P <strong className="text-amber-200">{localAffect.pleasure.toFixed(2)}</strong> • A <strong className="text-orange-300">{localAffect.arousal.toFixed(2)}</strong> • D <strong className="text-sky-300">{localAffect.dominance.toFixed(2)}</strong> • Rapport: <strong className="text-emerald-300">{localAffect.stageLabel} ({Math.round(localAffect.rapport * 100)}%)</strong>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={handleResetAffectPad}
                  disabled={isResettingAffect}
                  className="min-h-[30px] px-2.5 py-1 border border-amber-700/60 bg-black/80 hover:border-orange-400 text-amber-200 hover:text-white text-[10px] font-bold disabled:opacity-50"
                >
                  {isResettingAffect ? t.systemSec.affectResettingBtn : t.systemSec.affectResetBtn}
                </button>
              </div>
              {affectResetNotice && (
                <div role="status" aria-live="polite" className="text-emerald-300 text-[10px]">
                  {affectResetNotice}
                </div>
              )}
            </div>
          )}

          {backendMetrics?.vision && (
            <div className="p-3 border border-amber-900/40 bg-black/50 space-y-1.5 text-[11px]">
              <div className="flex items-center justify-between">
                <span className="engraved-label">VISION &amp; PRIVACY TELEMETRY</span>
                <button
                  type="button"
                  onClick={() => setActiveSection('vision')}
                  className="text-[10px] text-orange-400 hover:text-amber-200 underline"
                >
                  {t.systemSec.configureAction}
                </button>
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-2 text-[10px] font-mono">
                <div className="p-1.5 bg-zinc-950/80 border border-zinc-800">
                  <div className="text-zinc-500">VISUAL TURNS</div>
                  <div className="text-amber-200 font-bold">{backendMetrics.vision.turns_with_images}</div>
                </div>
                <div className="p-1.5 bg-zinc-950/80 border border-zinc-800">
                  <div className="text-zinc-500">LOCAL VLM</div>
                  <div className="text-emerald-300 font-bold">{backendMetrics.vision.local_vlm_turns}</div>
                </div>
                <div className="p-1.5 bg-zinc-950/80 border border-zinc-800">
                  <div className="text-zinc-500">CO-PILOT SILENT</div>
                  <div className="text-sky-300 font-bold">
                    {backendMetrics.vision.proactive_no_comment}/{backendMetrics.vision.proactive_checks}
                  </div>
                </div>
                <div className="p-1.5 bg-zinc-950/80 border border-zinc-800">
                  <div className="text-zinc-500">REDACTED</div>
                  <div className="text-emerald-300 font-bold">{backendMetrics.vision.secrets_redacted}</div>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>

      {/* Active Runtime Architecture Spec Ledger */}
      <div className="border border-amber-900/45 bg-black/65 divide-y divide-amber-900/30">
        <div className="px-4 py-2.5 flex flex-wrap items-center justify-between gap-2 bg-black/45">
          <div className="flex items-center gap-2">
            <Layers className="w-3.5 h-3.5 text-orange-400 shrink-0" />
            <h3 className="engraved-serif text-xs font-bold text-amber-100">
              {t.systemSec.stackHeading}
            </h3>
          </div>
          <div className="flex items-center gap-3 text-[10px] font-mono">
            <span className="px-2 py-0.5 border border-amber-900/50 bg-zinc-950 text-amber-200">
              {diagHealth?.system || 'AMADEUS OS v0.5.0'}
            </span>
            <a
              href="https://github.com/lucca3447/OpenAmadeus"
              target="_blank"
              rel="noopener noreferrer"
              className="inline-flex items-center gap-1 text-zinc-400 hover:text-amber-200 transition-colors"
            >
              <span>GitHub</span>
              <ExternalLink className="w-3 h-3 text-orange-400" />
            </a>
          </div>
        </div>

        {stackRows.map((row) => (
          <div
            key={row.id}
            className="px-4 py-3 flex flex-col sm:flex-row sm:items-start justify-between gap-2.5"
          >
            <div className="flex items-start gap-2.5 min-w-0">
              <span className={`w-2 h-2 rounded-full shrink-0 mt-1.5 ${row.dotClass}`} />
              <div className="space-y-1 min-w-0">
                <div className="text-xs font-semibold text-amber-100 font-sans">
                  {row.title}
                </div>
                <div className="text-[10px] font-mono text-orange-300/80 break-words">
                  {row.spec}
                </div>
                <p className="text-[11px] text-zinc-300 font-sans leading-relaxed max-w-[74ch]">
                  {row.desc}
                </p>
              </div>
            </div>

            <div className="flex items-center gap-2 sm:shrink-0 pl-4 sm:pl-0 pt-0.5">
              {row.links.map((lnk) => (
                <a
                  key={lnk.href}
                  href={lnk.href}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="px-2 py-1 border border-amber-900/50 bg-black/70 text-[10px] font-mono text-amber-200/90 hover:text-white hover:border-orange-400/70 inline-flex items-center gap-1 transition-colors"
                >
                  <span>{lnk.label}</span>
                  <ExternalLink className="w-2.5 h-2.5 text-orange-400" />
                </a>
              ))}
              <button
                type="button"
                onClick={() => setActiveSection(row.targetTab)}
                className="px-2 py-1 border border-zinc-700 bg-zinc-900/90 text-[10px] font-mono text-zinc-200 hover:text-white hover:border-orange-500/60 transition-colors"
              >
                {t.systemSec.configureAction}
              </button>
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};
