import React, { useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  Cpu,
  Download,
  ExternalLink,
  FolderOpen,
  HardDrive,
  Loader2,
  Sparkles,
  Trash2,
  X,
  Zap,
} from 'lucide-react';
import {
  BackendService,
  type VoiceHubCatalogSnapshot,
  type VoiceHubItem,
  type VoiceHubJobEvent,
} from '../../services/backendService';
import { SpeechService } from '../../services/speechService';

interface VoiceHubPanelProps {
  /** Optional subset filter (e.g. 'stt' for WhisperTab, 'all' for VoiceTab) */
  filterMode?: 'all' | 'stt';
  onCatalogUpdated?: (catalog: VoiceHubCatalogSnapshot) => void;
}

export const VoiceHubPanel: React.FC<VoiceHubPanelProps> = ({
  filterMode = 'all',
  onCatalogUpdated,
}) => {
  const [catalog, setCatalog] = useState<VoiceHubCatalogSnapshot | null>(null);
  const [loading, setLoading] = useState(true);
  const [activeJob, setActiveJob] = useState<VoiceHubJobEvent | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [vramNotice, setVramNotice] = useState<string | null>(null);
  const [editingWeightsDir, setEditingWeightsDir] = useState(false);
  const [weightsDirInput, setWeightsDirInput] = useState('');
  const [savingWeightsDir, setSavingWeightsDir] = useState(false);
  const unsubRef = useRef<(() => void) | null>(null);

  const loadCatalog = async (force = false): Promise<boolean> => {
    setLoading(true);
    const data = await BackendService.getVoiceHubCatalog(force);
    if (data) {
      setCatalog(data);
      setWeightsDirInput(data.weights_dir?.path || '');
      const localStt = data.items.find((i) => i.id === 'whisper_local')?.installed ?? false;
      SpeechService.setLocalSttAvailable(localStt);
      onCatalogUpdated?.(data);
      setLoading(false);
      return true;
    }
    setLoading(false);
    return false;
  };

  useEffect(() => {
    let cancelled = false;
    let timer: number | null = null;
    let attempts = 0;

    const poll = async () => {
      const ok = await loadCatalog(false);
      if (!ok && !cancelled && attempts < 12) {
        attempts += 1;
        timer = window.setTimeout(() => void poll(), 2000);
      }
    };

    void poll();
    return () => {
      cancelled = true;
      if (timer !== null) window.clearTimeout(timer);
      unsubRef.current?.();
    };
  }, []);

  const handleInstall = async (item: VoiceHubItem) => {
    setErrorMsg(null);
    try {
      const { job_id } = await BackendService.installVoiceHubItem(item.id);
      setActiveJob({
        job_id,
        item_id: item.id,
        stage: 'queued',
        percent: 0,
        downloaded_mb: 0,
        total_mb: item.size_mb,
        eta_s: null,
        message: 'Iniciando...',
        done: false,
      });
      unsubRef.current?.();
      unsubRef.current = BackendService.subscribeVoiceHubJob(job_id, (ev) => {
        setActiveJob(ev);
        if (ev.done) {
          if (ev.error && !ev.cancelled) {
            setErrorMsg(ev.error);
          }
          if (ev.catalog) {
            setCatalog(ev.catalog);
            const localStt = ev.catalog.items.find((i) => i.id === 'whisper_local')?.installed ?? false;
            SpeechService.setLocalSttAvailable(localStt);
            onCatalogUpdated?.(ev.catalog);
          } else {
            void loadCatalog(true);
          }
          setTimeout(() => setActiveJob((cur) => (cur?.job_id === job_id ? null : cur)), 2000);
        }
      });
    } catch (err: any) {
      setErrorMsg(err?.message || 'Erro ao iniciar download.');
    }
  };

  const handleCancel = async () => {
    if (!activeJob) return;
    await BackendService.cancelVoiceHubJob(activeJob.job_id);
  };

  const handleDelete = async (itemId: string) => {
    setErrorMsg(null);
    try {
      await BackendService.deleteVoiceHubWeights(itemId);
      await loadCatalog(true);
    } catch (err: any) {
      setErrorMsg(err?.message || 'Erro ao remover pesos.');
    }
  };

  const handleUnloadVram = async (idleMinutes?: number) => {
    setErrorMsg(null);
    try {
      const res = await BackendService.unloadVram(idleMinutes);
      setVramNotice(
        res.qwen_unloaded || res.rvc_unloaded || res.stt_unloaded
          ? 'VRAM/RAM de modelos liberada com sucesso.'
          : 'Nenhum worker GPU residente no momento.'
      );
      await loadCatalog(true);
      setTimeout(() => setVramNotice(null), 3500);
    } catch (err: any) {
      setErrorMsg(err?.message || 'Falha ao liberar VRAM.');
    }
  };

  const handleSaveWeightsDir = async () => {
    if (!weightsDirInput.trim()) return;
    setSavingWeightsDir(true);
    setErrorMsg(null);
    try {
      await BackendService.updateWeightsDir(weightsDirInput.trim());
      setEditingWeightsDir(false);
      await loadCatalog(true);
    } catch (err: any) {
      setErrorMsg(err?.message || 'Pasta invalida.');
    } finally {
      setSavingWeightsDir(false);
    }
  };

  if (loading && !catalog) {
    return (
      <div className="p-4 border border-amber-900/50 bg-black/50 flex items-center gap-2 text-xs font-mono text-amber-200/80">
        <Loader2 className="w-4 h-4 animate-spin text-orange-400" />
        <span>Verificando hardware e modelos locais...</span>
      </div>
    );
  }

  if (!catalog) return null;

  const visibleItems =
    filterMode === 'stt'
      ? catalog.items.filter((i) => i.id === 'whisper_local' || i.id === 'smart_turn')
      : catalog.items.filter((i) => i.id !== 'whisper_local');

  const gpuLabel = catalog.gpu?.available
    ? `${catalog.gpu.name} (${Math.round((catalog.gpu.vram_total_mb || 0) / 1024)} GB VRAM)`
    : 'Sem GPU NVIDIA dedicada (CPU / Nuvem)';

  const freeGb =
    catalog.weights_dir?.free_mb != null ? (catalog.weights_dir.free_mb / 1024).toFixed(1) : '?';

  return (
    <div className="p-4 border border-amber-900/60 bg-black/60 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-amber-900/40 pb-2.5">
        <div>
          <span className="engraved-serif text-xs font-bold text-orange-400 tracking-wider flex items-center gap-1.5">
            <Sparkles className="w-3.5 h-3.5" />
            {filterMode === 'stt' ? 'LOCAL OFFLINE STT HUB' : 'VOICE & MODEL HUB (1-CLIQUE)'}
          </span>
          <div className="text-[10px] font-mono text-zinc-400 mt-0.5 flex flex-wrap items-center gap-3">
            <span className="inline-flex items-center gap-1">
              <Cpu className="w-3 h-3 text-amber-400" />
              {gpuLabel}
            </span>
            <span className="inline-flex items-center gap-1">
              <HardDrive className="w-3 h-3 text-amber-400" />
              {freeGb} GB livres
            </span>
          </div>
        </div>

        {filterMode === 'all' && (
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() => void handleUnloadVram()}
              className="copper-capsule px-2.5 py-1 text-[10px] font-mono text-amber-200 hover:text-white inline-flex items-center gap-1"
              title="Descarrega workers Qwen3/RVC da placa de vídeo imediatamente"
            >
              <Zap className="w-3 h-3 text-orange-400" />
              Liberar VRAM
            </button>
            <button
              type="button"
              onClick={() => setEditingWeightsDir((v) => !v)}
              className="copper-capsule px-2.5 py-1 text-[10px] font-mono text-amber-200 hover:text-white inline-flex items-center gap-1"
              title="Alterar pasta/disco onde os modelos pesados são salvos"
            >
              <FolderOpen className="w-3 h-3 text-orange-400" />
              Pasta de Modelos
            </button>
          </div>
        )}
      </div>

      {/* Weights directory editor */}
      {editingWeightsDir && filterMode === 'all' && (
        <div className="p-3 border border-amber-800/50 bg-black/80 space-y-2">
          <div className="text-[11px] font-mono text-amber-200">
            Pasta de pesos (ex.: <code className="text-orange-300">D:\AmadeusModels</code>)
          </div>
          <div className="flex gap-2">
            <input
              type="text"
              value={weightsDirInput}
              onChange={(e) => setWeightsDirInput(e.target.value)}
              className="flex-1 h-8 px-2.5 bg-black border border-amber-900/60 text-amber-100 font-mono text-xs outline-none focus:border-orange-400"
            />
            <button
              type="button"
              disabled={savingWeightsDir}
              onClick={() => void handleSaveWeightsDir()}
              className="copper-capsule px-3 h-8 text-xs font-mono text-amber-100 disabled:opacity-50"
            >
              {savingWeightsDir ? 'Salvando...' : 'Salvar'}
            </button>
          </div>
        </div>
      )}

      {vramNotice && (
        <div className="px-3 py-1.5 border border-emerald-700/50 bg-emerald-950/40 text-emerald-200 text-[11px] font-mono">
          {vramNotice}
        </div>
      )}

      {errorMsg && (
        <div className="px-3 py-2 border border-red-700/60 bg-red-950/40 text-red-200 text-[11px] font-mono">
          {errorMsg}
        </div>
      )}

      {/* Active SSE Download Progress */}
      {activeJob && (
        <div className="p-3 border border-orange-500/60 bg-orange-950/25 space-y-2">
          <div className="flex items-center justify-between text-xs font-mono text-amber-100">
            <span className="truncate">{activeJob.message}</span>
            <div className="flex items-center gap-2 shrink-0">
              <span>{activeJob.percent}%</span>
              {!activeJob.done && (
                <button
                  type="button"
                  onClick={() => void handleCancel()}
                  className="text-zinc-400 hover:text-red-300"
                  title="Cancelar download"
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              )}
            </div>
          </div>
          <div className="w-full h-1.5 bg-black/80 overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-orange-500 to-amber-300 transition-all duration-200"
              style={{ width: `${activeJob.percent}%` }}
            />
          </div>
          {activeJob.eta_s != null && !activeJob.done && (
            <div className="text-[10px] font-mono text-zinc-400">
              {activeJob.downloaded_mb.toFixed(1)} MB · ETA ~{activeJob.eta_s}s
            </div>
          )}
        </div>
      )}

      {/* Model Cards */}
      <div className="grid grid-cols-1 gap-2.5">
        {visibleItems.map((item) => {
          const isBusy = activeJob?.item_id === item.id && !activeJob.done;
          return (
            <div
              key={item.id}
              className={`p-3 border flex flex-col sm:flex-row sm:items-center justify-between gap-2.5 ${
                item.recommended
                  ? 'border-orange-500/70 bg-orange-950/15'
                  : 'border-amber-900/40 bg-black/50'
              }`}
            >
              <div className="space-y-0.5 min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <span className="font-mono text-xs font-bold text-amber-100">{item.name}</span>
                  {item.recommended && (
                    <span className="text-[9px] font-mono uppercase px-1.5 py-0.5 bg-orange-500/20 border border-orange-400/60 text-orange-300">
                      Recomendado para seu PC
                    </span>
                  )}
                  {item.installed && (
                    <span className="inline-flex items-center gap-1 text-[9px] font-mono uppercase px-1.5 py-0.5 bg-emerald-500/15 border border-emerald-500/50 text-emerald-300">
                      <CheckCircle2 className="w-2.5 h-2.5" /> Instalado
                    </span>
                  )}
                </div>
                <div className="text-[10px] font-mono text-zinc-400">
                  ~{item.size_mb >= 1000 ? `${(item.size_mb / 1024).toFixed(1)} GB` : `${item.size_mb} MB`}
                  {item.requires_nvidia_gpu && !item.gpu_compatible && (
                    <span className="text-amber-400 ml-2">
                      · Requer GPU NVIDIA ({Math.round(item.min_vram_mb / 1024)} GB+ VRAM) — use Google Colab (0 GB VRAM)
                    </span>
                  )}
                </div>
              </div>

              <div className="flex items-center gap-1.5 shrink-0">
                {!item.installed ? (
                  <button
                    type="button"
                    disabled={Boolean(activeJob && !activeJob.done) || (item.requires_nvidia_gpu && !item.gpu_compatible && item.id === 'kurisu_qwen3')}
                    onClick={() => void handleInstall(item)}
                    className="copper-capsule px-3 py-1.5 text-[11px] font-mono text-amber-100 hover:text-white disabled:opacity-40 inline-flex items-center gap-1.5"
                  >
                    {isBusy ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin text-orange-400" />
                    ) : (
                      <Download className="w-3.5 h-3.5 text-orange-400" />
                    )}
                    <span>{isBusy ? 'Instalando...' : 'Instalar'}</span>
                  </button>
                ) : (
                  <button
                    type="button"
                    onClick={() => void handleDelete(item.id)}
                    className="px-2 py-1.5 border border-red-900/50 bg-black/60 text-zinc-400 hover:text-red-300 hover:border-red-600/60 text-[10px] font-mono inline-flex items-center gap-1"
                    title="Remover pesos baixados para liberar espaço"
                  >
                    <Trash2 className="w-3 h-3" />
                    <span>Remover</span>
                  </button>
                )}
              </div>
            </div>
          );
        })}
      </div>

      {/* Colab 0-VRAM shortcut + Idle VRAM Unload toggle */}
      {filterMode === 'all' && (
        <div className="pt-2 border-t border-amber-900/40 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono">
          <a
            href={catalog.colab_url}
            target="_blank"
            rel="noopener noreferrer"
            className="text-orange-300 hover:text-amber-200 inline-flex items-center gap-1 underline underline-offset-2"
          >
            <ExternalLink className="w-3 h-3" />
            <span>Abrir Google Colab Kurisu (0 GB VRAM · Grátis)</span>
          </a>

          <label className="inline-flex items-center gap-2 text-zinc-400 cursor-pointer">
            <input
              type="checkbox"
              checked={(catalog.vram?.idle_unload_minutes || 0) > 0}
              onChange={(e) => void handleUnloadVram(e.target.checked ? 15 : 0)}
              className="accent-orange-500"
            />
            <span>Auto-liberar VRAM após 15 min ocioso</span>
          </label>
        </div>
      )}
    </div>
  );
};
