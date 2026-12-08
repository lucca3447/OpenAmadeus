import React, { useEffect, useRef, useState } from 'react';
import {
  CheckCircle2,
  Download,
  ExternalLink,
  FolderOpen,
  ImagePlus,
  Loader2,
  Sparkles,
  Upload,
} from 'lucide-react';
import {
  BACKEND_URL,
  BackendService,
  type SpriteJobEvent,
  type SpritesStatusSnapshot,
} from '../../services/backendService';
import { configureSpriteRuntime } from '../../services/spriteCatalog';

const SPRITERS_RESOURCE_URL = 'https://www.spriters-resource.com/pc_computer/steinsgate0/asset/108143/';

interface SpritesSectionProps {
  compact?: boolean;
  onSpritesUpdated?: (status: SpritesStatusSnapshot) => void;
}

export const SpritesSection: React.FC<SpritesSectionProps> = ({
  compact = false,
  onSpritesUpdated,
}) => {
  const [status, setStatus] = useState<SpritesStatusSnapshot | null>(null);
  const [loading, setLoading] = useState(true);
  const [job, setJob] = useState<SpriteJobEvent | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [localPath, setLocalPath] = useState('');
  const [isDragging, setIsDragging] = useState(false);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const unsubRef = useRef<(() => void) | null>(null);

  const applyStatus = (next: SpritesStatusSnapshot) => {
    setStatus(next);
    configureSpriteRuntime({
      backendBaseUrl: BACKEND_URL,
      activePackId: next.active_pack_id,
      revision: next.revision,
      customManifest: next.active_manifest ?? null,
    });
    onSpritesUpdated?.(next);
  };

  const refresh = async (probeSteam = true): Promise<boolean> => {
    setLoading(true);
    const data = await BackendService.getSpritesStatus(probeSteam);
    if (data) {
      applyStatus(data);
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
      const ok = await refresh(true);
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

  const trackJob = (jobId: string, initialMsg: string) => {
    setErrorMsg(null);
    setJob({
      job_id: jobId,
      stage: 'queued',
      current: 0,
      total: 174,
      percent: 0,
      message: initialMsg,
      done: false,
    });
    unsubRef.current?.();
    unsubRef.current = BackendService.subscribeSpriteJob(jobId, (ev) => {
      setJob(ev);
      if (ev.done) {
        if (ev.error) {
          setErrorMsg(ev.error);
        } else if (ev.status) {
          applyStatus(ev.status);
        } else {
          void refresh(false);
        }
        setTimeout(() => setJob((cur) => (cur?.job_id === jobId ? null : cur)), 2500);
      }
    });
  };

  const handleSteamImport = async () => {
    setErrorMsg(null);
    try {
      const { job_id } = await BackendService.importSpritesFromSteam();
      trackJob(job_id, 'Extraindo chara.mpk da Steam...');
    } catch (err: any) {
      setErrorMsg(err?.message || 'Falha ao iniciar extração Steam.');
    }
  };

  const handlePathImport = async () => {
    if (!localPath.trim()) return;
    setErrorMsg(null);
    try {
      const { job_id } = await BackendService.importSpritesFromPath(localPath.trim());
      trackJob(job_id, 'Importando caminho local...');
      setLocalPath('');
    } catch (err: any) {
      setErrorMsg(err?.message || 'Falha ao importar caminho.');
    }
  };

  const handleFileUpload = async (file: File) => {
    setErrorMsg(null);
    try {
      const { job_id } = await BackendService.importSpritesFromUpload(file);
      trackJob(job_id, `Processando ${file.name}...`);
    } catch (err: any) {
      setErrorMsg(err?.message || 'Falha ao enviar arquivo.');
    }
  };

  const handleSelectPack = async (packId: string) => {
    setErrorMsg(null);
    try {
      const next = await BackendService.setActiveSpritePack(packId);
      applyStatus(next);
    } catch (err: any) {
      setErrorMsg(err?.message || 'Falha ao trocar pack.');
    }
  };

  const busy = Boolean(job && !job.done);

  return (
    <div className="p-4 border border-amber-900/60 bg-black/60 space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-amber-900/40 pb-2">
        <div>
          <span className="engraved-serif text-xs font-bold text-orange-400 tracking-wider flex items-center gap-1.5">
            <ImagePlus className="w-3.5 h-3.5" />
            VN SPRITE STUDIO &amp; AVATAR PACKS
          </span>
          <p className="text-[10px] font-mono text-zinc-400 mt-0.5">
            {loading && !status
              ? 'Verificando sprites...'
              : `Kurisu VN: ${status?.count ?? 0}/${status?.expected ?? 174} sprites · Pack ativo: ${status?.active_pack_id ?? 'kurisu'}`}
          </p>
        </div>

        <a
          href={BackendService.getSpriteTemplateUrl()}
          download="amadeus_custom_avatar_template.zip"
          className="copper-capsule px-2.5 py-1 text-[10px] font-mono text-amber-200 hover:text-white inline-flex items-center gap-1"
          title="Baixa um template .zip pronto para criar seu próprio Custom Avatar Pack"
        >
          <Download className="w-3 h-3 text-orange-400" />
          <span>Baixar Template (.zip)</span>
        </a>
      </div>

      {/* Method A: 1-Click Steam chara.mpk extraction */}
      {status?.steam_detected_path && (
        <div className="p-3 border border-orange-500/70 bg-orange-950/20 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="space-y-0.5 min-w-0">
            <div className="text-xs font-mono font-bold text-amber-100 flex items-center gap-1.5">
              <Sparkles className="w-3.5 h-3.5 text-orange-400 shrink-0" />
              <span>STEINS;GATE 0 detectado na Steam!</span>
            </div>
            <div className="text-[10px] font-mono text-zinc-400 truncate" title={status.steam_detected_path}>
              {status.steam_detected_path}
            </div>
          </div>
          <button
            type="button"
            disabled={busy}
            onClick={() => void handleSteamImport()}
            className="copper-capsule px-3.5 py-2 text-xs font-mono font-bold text-amber-100 hover:text-white disabled:opacity-40 shrink-0 inline-flex items-center gap-1.5"
          >
            {busy ? <Loader2 className="w-3.5 h-3.5 animate-spin text-orange-400" /> : <ImagePlus className="w-3.5 h-3.5 text-orange-400" />}
            <span>Importar 174 sprites (1 clique)</span>
          </button>
        </div>
      )}

      {/* Live SSE extraction progress */}
      {job && (
        <div className="p-3 border border-orange-500/60 bg-orange-950/25 space-y-1.5">
          <div className="flex items-center justify-between text-xs font-mono text-amber-100">
            <span className="truncate">{job.message}</span>
            <span className="shrink-0">{job.percent}%</span>
          </div>
          <div className="w-full h-1.5 bg-black/80 overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-orange-500 to-amber-300 transition-all duration-150"
              style={{ width: `${job.percent}%` }}
            />
          </div>
        </div>
      )}

      {errorMsg && (
        <div className="px-3 py-2 border border-red-700/60 bg-red-950/40 text-red-200 text-[11px] font-mono">
          {errorMsg}
        </div>
      )}

      {/* Pack Switcher */}
      {status && status.packs.length > 0 && (
        <div className="space-y-1.5">
          <span className="engraved-label block text-[10px]">PACK VISUAL ATIVO (HOT-RELOAD)</span>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
            {status.packs.map((pack) => {
              const active = status.active_pack_id === pack.id;
              return (
                <button
                  key={pack.id}
                  type="button"
                  onClick={() => void handleSelectPack(pack.id)}
                  className={`p-2.5 border text-left font-mono text-xs transition-all flex items-center justify-between gap-2 ${
                    active
                      ? 'border-orange-400 bg-orange-500/15 text-amber-100'
                      : 'border-amber-900/40 bg-black/50 text-zinc-400 hover:text-zinc-200'
                  }`}
                >
                  <div className="min-w-0">
                    <div className="font-bold truncate">{pack.name}</div>
                    <div className="text-[10px] text-zinc-400">
                      {pack.kind === 'builtin'
                        ? 'Núcleo holográfico reativo'
                        : pack.kind === 'canonical'
                          ? `${pack.count}/${pack.expected ?? 174} sprites`
                          : `Custom Pack · ${pack.count} PNGs`}
                    </div>
                  </div>
                  {active && <CheckCircle2 className="w-4 h-4 text-orange-400 shrink-0" />}
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Drag & Drop + Path Import */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={(e) => {
          e.preventDefault();
          setIsDragging(false);
          const f = e.dataTransfer.files?.[0];
          if (f) void handleFileUpload(f);
        }}
        className={`p-4 border border-dashed text-center space-y-2 transition-colors ${
          isDragging ? 'border-orange-400 bg-orange-950/30' : 'border-amber-900/60 bg-black/40'
        }`}
      >
        <input
          ref={fileInputRef}
          type="file"
          accept=".mpk,.zip"
          className="hidden"
          onChange={(e) => {
            const f = e.target.files?.[0];
            if (f) void handleFileUpload(f);
            e.target.value = '';
          }}
        />
        <div className="text-xs font-mono text-amber-200/90">
          Arraste aqui <code className="text-orange-300">chara.mpk</code>, pacote <code className="text-orange-300">.zip</code> de sprites ou um Custom Avatar Pack
        </div>
        <button
          type="button"
          disabled={busy}
          onClick={() => fileInputRef.current?.click()}
          className="copper-capsule px-3 py-1.5 text-[11px] font-mono text-amber-100 hover:text-white inline-flex items-center gap-1.5 disabled:opacity-40"
        >
          <Upload className="w-3.5 h-3.5 text-orange-400" />
          <span>Selecionar arquivo (.mpk / .zip)</span>
        </button>
      </div>

      {!compact && (
        <div className="flex gap-2">
          <input
            type="text"
            placeholder="Ou cole o caminho local (ex.: D:\Games\STEINS;GATE 0\USRDIR\chara.mpk)"
            value={localPath}
            onChange={(e) => setLocalPath(e.target.value)}
            className="flex-1 h-8 px-2.5 bg-black/85 border border-amber-900/60 focus:border-orange-400 text-amber-100 font-mono text-xs outline-none"
          />
          <button
            type="button"
            disabled={busy || !localPath.trim()}
            onClick={() => void handlePathImport()}
            className="copper-capsule px-3 h-8 text-[11px] font-mono text-amber-100 disabled:opacity-40 inline-flex items-center gap-1 shrink-0"
          >
            <FolderOpen className="w-3.5 h-3.5 text-orange-400" />
            <span>Importar</span>
          </button>
        </div>
      )}

      {/* Method B: Educational reference + Legal disclaimer */}
      <div className="pt-2 border-t border-amber-900/40 text-[10px] font-sans text-zinc-400 leading-relaxed space-y-1">
        <div>
          <strong className="text-amber-300/90">Método A (Oficial):</strong> extrai localmente os 174 sprites diretamente da sua cópia Steam/GOG de <em>STEINS;GATE 0</em>.{' '}
          <strong className="text-amber-300/90">Método B (Referência comunitária):</strong>{' '}
          <a
            href={SPRITERS_RESOURCE_URL}
            target="_blank"
            rel="noopener noreferrer"
            className="text-orange-300 hover:text-amber-200 underline inline-flex items-center gap-0.5"
          >
            The Spriters Resource (#108143)
            <ExternalLink className="w-2.5 h-2.5" />
          </a>
        </div>
        <p className="text-zinc-500">
          Aviso Legal: Os sprites originais de Steins;Gate pertencem à MAGES. / 5pb. / Chiyomaru Studio e não são distribuídos neste projeto. O aplicativo funciona 100% com o Holograma Amadeus ou Custom Avatar Packs.
        </p>
      </div>
    </div>
  );
};
