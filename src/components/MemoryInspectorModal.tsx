import React, { useState, useEffect, useRef, useMemo } from 'react';
import { useModalDialog } from '../hooks/useModalDialog';
import { CoreMemorySnapshot, MemoryItem, PersonaProfile } from '../types/amadeus';
import { MemoryService } from '../services/memoryService';
import { BackendService } from '../services/backendService';
import { getUiText } from '../i18n';
import {
  Brain,
  Plus,
  X,
  Tag,
  Sparkles,
  Download,
  Upload,
  Trash2,
  Database,
  ShieldCheck,
  UserCheck,
  Layers,
  Activity,
  Cpu,
  History,
  Save,
} from 'lucide-react';

type InspectorTab = 'all' | 'canonical' | 'learned' | 'custom' | 'core_memory' | 'beliefs';
const CORE_BLOCK_KEYS = ['operator_profile', 'current_projects', 'preferences', 'open_loops'] as const;

interface MemoryInspectorModalProps {
  isOpen: boolean;
  onClose: () => void;
  persona: PersonaProfile;
  recalledMemoryIds?: string[];
  onMemoryAdded?: () => void;
  lang?: string;
}

export const MemoryInspectorModal: React.FC<MemoryInspectorModalProps> = ({
  isOpen,
  onClose,
  persona,
  recalledMemoryIds = [],
  onMemoryAdded,
  lang,
}) => {
  const t = getUiText(lang).memoryModal;
  const [filterSource, setFilterSource] = useState<InspectorTab>('all');
  const [showAddForm, setShowAddForm] = useState(false);
  const [backendAvailable, setBackendAvailable] = useState<boolean>(false);
  const [backendDetails, setBackendDetails] = useState<string>('');

  // Core Memory RAM editor state
  const [coreSnapshot, setCoreSnapshot] = useState<CoreMemorySnapshot | null>(null);
  const [coreDrafts, setCoreDrafts] = useState<Record<string, string>>({});
  const [coreBusyKey, setCoreBusyKey] = useState<string | null>(null);
  const [coreStatusMsg, setCoreStatusMsg] = useState<string | null>(null);

  // Bitemporal Beliefs state
  const [includeHistory, setIncludeHistory] = useState(false);
  const [historyMemories, setHistoryMemories] = useState<MemoryItem[] | null>(null);
  const [historyRefreshTick, setHistoryRefreshTick] = useState(0);
  const [addError, setAddError] = useState<string | null>(null);
  const [historyChains, setHistoryChains] = useState<Record<string, MemoryItem[]>>({});
  const [loadingChainId, setLoadingChainId] = useState<string | null>(null);
  const [confirmClearLearned, setConfirmClearLearned] = useState(false);
  const [inspectorNotice, setInspectorNotice] = useState<{ kind: 'success' | 'error'; text: string } | null>(null);

  // Form states
  const [newTitle, setNewTitle] = useState('');
  const [newKeywords, setNewKeywords] = useState('');
  const [newContent, setNewContent] = useState('');
  const [newCategory, setNewCategory] = useState<MemoryItem['category']>('anecdote');
  const [newEmotion, setNewEmotion] = useState('');

  const dialogRef = useRef<HTMLDialogElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const mountedRef = useRef(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useModalDialog(dialogRef, isOpen);

  const loadCoreMemory = async () => {
    const snap = await BackendService.getCoreMemory();
    if (!mountedRef.current) return;
    if (snap) {
      setCoreSnapshot(snap);
      const nextDrafts: Record<string, string> = {};
      for (const k of CORE_BLOCK_KEYS) {
        nextDrafts[k] = snap.blocks[k]?.content || '';
      }
      setCoreDrafts(nextDrafts);
    }
  };

  useEffect(() => {
    if (!isOpen) {
      setHistoryChains({});
      setConfirmClearLearned(false);
      setInspectorNotice(null);
      return;
    }
    let cancelled = false;
    setHistoryChains({});
    setConfirmClearLearned(false);
    setInspectorNotice(null);
    setCoreStatusMsg(null);
    BackendService.checkHealth().then((health) => {
      if (cancelled || !mountedRef.current) return;
      if (health) {
        setBackendAvailable(true);
        setBackendDetails(`ChromaDB (${health.chromaCount}) + SQLite (${health.totalSessions})`);
        void loadCoreMemory();
      } else {
        setBackendAvailable(false);
        setBackendDetails('LocalStorage');
      }
    });
    return () => {
      cancelled = true;
    };
  }, [isOpen]);

  useEffect(() => {
    if (!isOpen || !backendAvailable || filterSource !== 'beliefs') return;
    let cancelled = false;
    if (includeHistory) {
      BackendService.getMemories({ includeHistory: true })
        .then((items) => {
          if (!cancelled && mountedRef.current) {
            setHistoryMemories(items.filter((m) => m.source === 'learned'));
          }
        })
        .catch(() => {
          if (!cancelled && mountedRef.current) setHistoryMemories(null);
        });
    } else {
      setHistoryMemories(null);
    }
    return () => {
      cancelled = true;
    };
  }, [isOpen, backendAvailable, filterSource, includeHistory, historyRefreshTick]);

  if (!isOpen) return null;

  const handleSaveCoreBlock = async (blockKey: string) => {
    if (!backendAvailable) return;
    const val = (coreDrafts[blockKey] || '').trim();
    setCoreBusyKey(blockKey);
    setCoreStatusMsg(null);
    try {
      const updated = val
        ? await BackendService.updateCoreMemory({ [blockKey]: val })
        : await BackendService.deleteCoreMemoryBlock(blockKey);
      if (!mountedRef.current) return;
      setCoreSnapshot(updated);
      setCoreDrafts((prev) => ({ ...prev, [blockKey]: updated.blocks[blockKey]?.content || '' }));
      setCoreStatusMsg(val ? t.coreMemorySec.savedNotice : t.coreMemorySec.clearedNotice);
    } catch {
      if (mountedRef.current) setCoreStatusMsg(t.coreMemorySec.errorNotice);
    } finally {
      if (mountedRef.current) setCoreBusyKey(null);
    }
  };

  const handleClearCoreBlock = async (blockKey: string) => {
    if (!backendAvailable) return;
    setCoreBusyKey(blockKey);
    setCoreStatusMsg(null);
    try {
      const updated = await BackendService.deleteCoreMemoryBlock(blockKey);
      if (!mountedRef.current) return;
      setCoreSnapshot(updated);
      setCoreDrafts((prev) => ({ ...prev, [blockKey]: '' }));
      setCoreStatusMsg(t.coreMemorySec.clearedNotice);
    } catch {
      if (mountedRef.current) setCoreStatusMsg(t.coreMemorySec.errorNotice);
    } finally {
      if (mountedRef.current) setCoreBusyKey(null);
    }
  };

  const handleToggleBeliefHistory = async (memoryId: string, open: boolean) => {
    if (!open || !backendAvailable || historyChains[memoryId]) return;
    setLoadingChainId(memoryId);
    try {
      const chain = await BackendService.getMemoryHistory(memoryId);
      if (mountedRef.current) {
        setHistoryChains((prev) => ({ ...prev, [memoryId]: chain }));
      }
    } finally {
      if (mountedRef.current) {
        setLoadingChainId((cur) => (cur === memoryId ? null : cur));
      }
    }
  };

  const formatDateShort = (epochSec?: number | null) => {
    if (!epochSec) return '';
    const d = new Date(epochSec * 1000);
    return `${String(d.getDate()).padStart(2, '0')}/${String(d.getMonth() + 1).padStart(2, '0')} ${String(d.getHours()).padStart(2, '0')}:${String(d.getMinutes()).padStart(2, '0')}`;
  };

  const handleAddMemory = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!newTitle.trim() || !newContent.trim()) return;
    setAddError(null);

    const keywords = newKeywords
      .split(',')
      .map((k) => k.trim())
      .filter(Boolean);

    if (backendAvailable) {
      try {
        const created = await BackendService.addMemory({
          title: newTitle.trim().slice(0, 80),
          category: newCategory,
          content: newContent.trim().slice(0, 280),
          triggerKeywords: keywords,
          emotionalWeight: (newEmotion.trim() || 'Factual / Neutro').slice(0, 80),
          source: 'custom',
        });
        if (!created) {
          if (mountedRef.current) setAddError('Falha ao salvar memória no servidor (verifique tamanho máx. 80/280).');
          return;
        }
      } catch (err) {
        if (mountedRef.current) {
          setAddError(err instanceof Error ? err.message : 'Erro ao salvar memória no servidor.');
        }
        return;
      }
    } else {
      MemoryService.addMemory(persona.id, {
        title: newTitle.trim().slice(0, 80),
        category: newCategory,
        triggerKeywords: keywords,
        content: newContent.trim().slice(0, 280),
        emotionalWeight: (newEmotion.trim() || 'Neutro / Factual').slice(0, 80),
        source: 'custom',
      });
    }

    if (!mountedRef.current) return;
    setHistoryChains({});
    setHistoryRefreshTick((n) => n + 1);
    setNewTitle('');
    setNewKeywords('');
    setNewContent('');
    setNewEmotion('');
    setShowAddForm(false);
    onMemoryAdded?.();
  };

  const handleDeleteMemory = async (memoryId: string) => {
    if (backendAvailable) {
      try {
        const ok = await BackendService.deleteMemory(memoryId);
        if (!ok) {
          MemoryService.deleteMemory(persona.id, memoryId);
        }
      } catch {
        MemoryService.deleteMemory(persona.id, memoryId);
      }
    } else {
      MemoryService.deleteMemory(persona.id, memoryId);
    }
    if (!mountedRef.current) return;
    setHistoryChains({});
    setHistoryRefreshTick((n) => n + 1);
    onMemoryAdded?.();
  };

  const handleClearLearned = async () => {
    setConfirmClearLearned(false);
    if (backendAvailable) {
      try {
        await BackendService.clearLearnedMemories();
      } catch {
        // fallback local clear below if needed
      }
    } else {
      MemoryService.clearLearnedMemories(persona.id);
    }
    if (!mountedRef.current) return;
    setHistoryChains({});
    setHistoryRefreshTick((n) => n + 1);
    onMemoryAdded?.();
  };

  const handleExportJSON = () => {
    const json = backendAvailable
      ? JSON.stringify(persona.memories, null, 2)
      : MemoryService.exportMemoriesJSON(persona.id);
    const blob = new Blob([json], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `openamadeus_cortex_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = async (event) => {
      const content = event.target?.result as string;
      if (!content) return;

      if (backendAvailable) {
        try {
          const parsed: MemoryItem[] = JSON.parse(content);
          if (!Array.isArray(parsed)) throw new Error('Invalid JSON');
          const nonCanonical = parsed.filter(
            (m) => m.source !== 'canonical' && m.title && m.content
          );
          let count = 0;
          for (const item of nonCanonical) {
            const created = await BackendService.addMemory({
              title: item.title,
              category: item.category || 'anecdote',
              content: item.content,
              triggerKeywords: Array.isArray(item.triggerKeywords) ? item.triggerKeywords : undefined,
              emotionalWeight: item.emotionalWeight || 'Factual',
              source: item.source === 'learned' ? 'learned' : 'custom',
            });
            if (created) count++;
          }
          if (!mountedRef.current) return;
          setHistoryChains({});
          setInspectorNotice({ kind: 'success', text: `${count} ${t.importSuccessSuffix}` });
          onMemoryAdded?.();
        } catch {
          if (mountedRef.current) {
            setInspectorNotice({ kind: 'error', text: t.importError });
          }
        }
      } else {
        const res = MemoryService.importMemoriesJSON(persona.id, content);
        if (!mountedRef.current) return;
        if (res.success) {
          setHistoryChains({});
          setInspectorNotice({ kind: 'success', text: `${res.count} ${t.importSuccessSuffix}` });
          onMemoryAdded?.();
        } else {
          setInspectorNotice({ kind: 'error', text: t.importError });
        }
      }
    };
    reader.readAsText(file);
    e.target.value = '';
  };

  const { filteredMemories, learnedCount, canonicalCount, customCount, beliefItems } = useMemo(() => {
    let learned = 0;
    let canonical = 0;
    let custom = 0;
    const learnedList: MemoryItem[] = [];
    const filtered: MemoryItem[] = [];
    for (const mem of persona.memories) {
      if (mem.source === 'learned') {
        learned += 1;
        learnedList.push(mem);
      } else if (mem.source === 'custom') {
        custom += 1;
      } else {
        canonical += 1;
      }
      if (
        filterSource === 'all' ||
        (filterSource === 'canonical' && (mem.source === 'canonical' || !mem.source)) ||
        (filterSource === 'learned' && mem.source === 'learned') ||
        (filterSource === 'custom' && mem.source === 'custom')
      ) {
        filtered.push(mem);
      }
    }
    return {
      filteredMemories: filtered,
      learnedCount: learned,
      canonicalCount: canonical,
      customCount: custom,
      beliefItems: includeHistory && historyMemories ? historyMemories : learnedList,
    };
  }, [persona.memories, filterSource, includeHistory, historyMemories]);

  const recalledMemorySet = useMemo(() => new Set(recalledMemoryIds), [recalledMemoryIds]);
  const coreBlocksCount = Object.keys(coreSnapshot?.blocks || {}).length;
  const maxCoreChars = coreSnapshot?.maxBlockChars || 400;

  const filterCapsules: { id: InspectorTab; label: string; count: number; icon: React.FC<{ className?: string }> }[] = [
    { id: 'all', label: t.filters.all, count: persona.memories.length, icon: Layers },
    { id: 'core_memory', label: t.filters.coreMemory, count: coreBlocksCount, icon: Cpu },
    { id: 'beliefs', label: t.filters.beliefs, count: learnedCount, icon: History },
    { id: 'canonical', label: t.filters.canonical, count: canonicalCount, icon: ShieldCheck },
    { id: 'learned', label: t.filters.learned, count: learnedCount, icon: UserCheck },
    { id: 'custom', label: t.filters.custom, count: customCount, icon: Sparkles },
  ];

  const handleFilterTabKeyDown = (e: React.KeyboardEvent, idx: number) => {
    let nextIdx: number | null = null;
    if (e.key === 'ArrowDown' || e.key === 'ArrowRight') {
      nextIdx = (idx + 1) % filterCapsules.length;
    } else if (e.key === 'ArrowUp' || e.key === 'ArrowLeft') {
      nextIdx = (idx - 1 + filterCapsules.length) % filterCapsules.length;
    } else if (e.key === 'Home') {
      nextIdx = 0;
    } else if (e.key === 'End') {
      nextIdx = filterCapsules.length - 1;
    }
    if (nextIdx !== null) {
      e.preventDefault();
      setFilterSource(filterCapsules[nextIdx].id);
      tabRefs.current[nextIdx]?.focus();
    }
  };

  return (
    <dialog
      ref={dialogRef}
      aria-labelledby="amadeus-cortex-title"
      onClose={onClose}
      {...({ closedby: 'any' } as Record<string, string>)}
      className="amadeus-modal-dialog select-none"
    >
      <div className="relative w-[min(95vw,64rem)] max-h-[90vh] flex flex-col md:flex-row chalkboard-grid border border-orange-500/40 shadow-[0_0_50px_rgba(0,0,0,0.95)] overflow-hidden">
        {/* Subtle Radial Amber Spotlight */}
        <div className="absolute inset-0 bg-[radial-gradient(circle_at_60%_25%,rgba(234,88,12,0.09),transparent_65%)] pointer-events-none" />

        {/* ================= LEFT COLUMN: COPPER PCB FILTER CAPSULES + POWER BUS ================= */}
        <aside className="relative md:w-64 shrink-0 border-b md:border-b-0 md:border-r border-amber-900/40 bg-black/45 p-4 flex flex-col justify-between z-10">
          {/* Vertical Glowing Conductor Line */}
          <div className="hidden md:block absolute left-9 top-6 bottom-16 bus-line-vertical z-0" />

          <div className="relative z-10 space-y-4">
            {/* Filter Capsules */}
            <div
              role="tablist"
              aria-label={t.filterAria}
              className="flex md:flex-col gap-2.5 overflow-x-auto md:overflow-visible pb-1 md:pb-0"
            >
              {filterCapsules.map((cap, idx) => {
                const Icon = cap.icon;
                const selected = filterSource === cap.id;
                return (
                  <button
                    key={cap.id}
                    ref={(el) => {
                      tabRefs.current[idx] = el;
                    }}
                    id={`memory-tab-${cap.id}`}
                    type="button"
                    role="tab"
                    aria-selected={selected}
                    aria-controls={`memory-panel-${cap.id}`}
                    tabIndex={selected ? 0 : -1}
                    data-selected={selected}
                    onClick={() => setFilterSource(cap.id)}
                    onKeyDown={(e) => handleFilterTabKeyDown(e, idx)}
                    className="copper-capsule px-4 py-2.5 flex items-center justify-between gap-2 text-left shrink-0 md:w-full"
                  >
                    <div className="flex items-center gap-2.5">
                      <span
                        className={`w-2.5 h-2.5 rounded-full shrink-0 transition-all ${
                          selected
                            ? 'bg-orange-400 shadow-[0_0_8px_#fb923c]'
                            : 'bg-amber-900/70'
                        }`}
                      />
                      <Icon
                        className={`w-4 h-4 shrink-0 ${
                          selected ? 'text-orange-400' : 'text-amber-200/70'
                        }`}
                      />
                      <span
                        className={`engraved-serif font-bold text-xs tracking-widest ${
                          selected ? 'text-amber-100' : 'text-amber-200/70'
                        }`}
                      >
                        {cap.label}
                      </span>
                    </div>
                    <span className="text-[10px] font-mono px-1.5 py-0.2 rounded bg-black/70 border border-amber-900/50 text-orange-400">
                      {cap.count}
                    </span>
                  </button>
                );
              })}
            </div>

            {/* I/O Tools on the Bus */}
            <div className="hidden md:flex flex-col gap-2 pt-3 border-t border-amber-900/30">
              <input
                type="file"
                ref={fileInputRef}
                onChange={handleImportFile}
                accept=".json"
                className="hidden"
              />
              <button
                type="button"
                onClick={() => setShowAddForm((prev) => !prev)}
                className="copper-capsule px-3.5 py-2 flex items-center gap-2 text-amber-200 hover:text-white"
              >
                <Plus className="w-3.5 h-3.5 text-orange-400" />
                <span className="engraved-serif text-[11px] font-bold tracking-wider">
                  {showAddForm ? t.closeEditor : t.injectMemory}
                </span>
              </button>

              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  title={t.importTitle}
                  className="px-2.5 py-1.5 bg-black/75 border border-amber-900/50 hover:border-orange-400 text-zinc-300 hover:text-amber-200 text-[10px] font-mono flex items-center justify-center gap-1 transition-colors"
                >
                  <Upload className="w-3 h-3 text-orange-400" />
                  <span>{t.importBtn}</span>
                </button>
                <button
                  type="button"
                  onClick={handleExportJSON}
                  title={t.exportTitle}
                  className="px-2.5 py-1.5 bg-black/75 border border-amber-900/50 hover:border-orange-400 text-zinc-300 hover:text-amber-200 text-[10px] font-mono flex items-center justify-center gap-1 transition-colors"
                >
                  <Download className="w-3 h-3 text-orange-400" />
                  <span>{t.exportBtn}</span>
                </button>
              </div>

              {learnedCount > 0 && !confirmClearLearned && (
                <button
                  type="button"
                  onClick={() => setConfirmClearLearned(true)}
                  className="px-3 py-1.5 bg-rose-950/35 border border-rose-500/40 hover:border-rose-400 text-rose-300 hover:text-white text-[10px] font-mono flex items-center justify-center gap-1.5 transition-colors"
                >
                  <Trash2 className="w-3 h-3 text-rose-400" />
                  <span>{t.clearLearnedBtn} ({learnedCount})</span>
                </button>
              )}
              {learnedCount > 0 && confirmClearLearned && (
                <div className="p-2.5 bg-rose-950/50 border border-rose-500/60 space-y-2 text-[10px] font-mono">
                  <p className="text-rose-200 leading-snug">{t.clearConfirm}</p>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={() => void handleClearLearned()}
                      className="flex-1 px-2 py-1 bg-rose-700/80 hover:bg-rose-600 text-white font-bold border border-rose-400/60"
                    >
                      {t.clearLearnedBtn}
                    </button>
                    <button
                      type="button"
                      onClick={() => setConfirmClearLearned(false)}
                      className="px-2 py-1 bg-black/70 hover:bg-black text-zinc-300 border border-amber-900/50"
                    >
                      {t.cancelBtn}
                    </button>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* Bottom CÓRTEX RAG Plate + Horizontal Bus Line */}
          <div className="hidden md:block relative z-10 pt-6">
            <div className="bg-black/95 border border-orange-500/60 px-3 py-2 shadow-[0_0_20px_rgba(249,115,22,0.2)]">
              <div className="engraved-serif text-sm font-bold tracking-widest text-amber-100">
                {t.cortexRagTitle}
              </div>
              <div className="text-[9px] font-mono text-orange-400/80 tracking-widest uppercase">
                {backendAvailable ? t.onlineSub : t.offlineSub}
              </div>
            </div>
            <div className="bus-line-horizontal w-full mt-1" />
          </div>
        </aside>

        {/* ================= RIGHT COLUMN: SYNAPTIC MEMORY WORKSPACE ================= */}
        <div className="relative z-10 flex-1 flex flex-col min-h-0">
          {/* Header Bar */}
          <div className="flex items-center justify-between px-6 py-4 border-b border-amber-900/40 bg-black/50">
            <div className="flex items-center gap-3">
              <div className="w-9 h-9 rounded-full border border-orange-500/50 bg-[#120e0b] flex items-center justify-center text-orange-400">
                <Brain className="w-4 h-4" />
              </div>
              <div>
                <h2
                  id="amadeus-cortex-title"
                  className="engraved-heading text-lg md:text-xl font-bold uppercase"
                >
                  {t.headerTitle} // {persona.name}
                </h2>
                <div className="text-[11px] font-mono text-orange-400/80 flex items-center gap-2">
                  <span>{persona.memories.length} {t.vectorsConsolidated}</span>
                  <span className="opacity-40">•</span>
                  <span className={backendAvailable ? 'text-emerald-400' : 'text-amber-300'}>
                    {backendDetails}
                  </span>
                </div>
              </div>
            </div>

            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => setShowAddForm((prev) => !prev)}
                className="md:hidden copper-capsule px-3 py-1.5 text-[10px] text-amber-200 flex items-center gap-1"
              >
                <Plus className="w-3 h-3 text-orange-400" />
                <span>{t.injectShort}</span>
              </button>
              <button
                type="button"
                onClick={onClose}
                title={t.closeTitle}
                aria-label={t.closeTitle}
                className="w-8 h-8 rounded-full border border-amber-900/60 bg-black/60 flex items-center justify-center text-zinc-400 hover:text-amber-200 hover:border-orange-400 transition-colors"
              >
                <X className="w-4 h-4" />
              </button>
            </div>
          </div>

          {/* Scrollable Memory Workspace */}
          <div
            role="tabpanel"
            id={`memory-panel-${filterSource}`}
            aria-labelledby={`memory-tab-${filterSource}`}
            className="flex-1 overflow-y-auto px-6 py-5 space-y-5 font-mono text-xs"
          >
            {inspectorNotice && (
              <div
                role="status"
                className={`flex items-center justify-between gap-2 px-3 py-2 border text-[11px] font-mono ${
                  inspectorNotice.kind === 'error'
                    ? 'border-rose-500/60 bg-rose-950/40 text-rose-200'
                    : 'border-emerald-500/60 bg-emerald-950/40 text-emerald-200'
                }`}
              >
                <span>{inspectorNotice.text}</span>
                <button
                  type="button"
                  onClick={() => setInspectorNotice(null)}
                  className="text-current opacity-80 hover:opacity-100 px-1"
                  aria-label={t.closeTitle}
                >
                  <X className="w-3.5 h-3.5" />
                </button>
              </div>
            )}
            {/* Collapsible Add Memory Steel Deck Form */}
            {showAddForm && (
              <form
                onSubmit={handleAddMemory}
                className="widescreen-steel-deck p-5 space-y-3.5 animate-fadeIn"
              >
                <div className="flex items-center justify-between border-b border-amber-900/40 pb-2">
                  <div className="engraved-serif text-xs font-bold text-amber-200 flex items-center gap-2 tracking-widest">
                    <Sparkles className="w-4 h-4 text-orange-400" />
                    <span>{t.formHeader}</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => setShowAddForm(false)}
                    className="text-[10px] text-zinc-400 hover:text-white"
                  >
                    {t.cancelBtn}
                  </button>
                </div>

                <div>
                  <label htmlFor="memory-new-title" className="engraved-label text-sm block mb-1">
                    {t.titleLabel}
                  </label>
                  <input
                    id="memory-new-title"
                    type="text"
                    required
                    maxLength={80}
                    placeholder={t.titlePlaceholder}
                    value={newTitle}
                    onChange={(e) => setNewTitle(e.target.value)}
                    className="w-full h-9 px-3 bg-black/85 border border-amber-900/60 focus:border-orange-400 text-xs text-amber-100 outline-none"
                  />
                </div>

                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                  <div>
                    <label htmlFor="memory-new-category" className="engraved-label text-sm block mb-1">{t.categoryLabel}</label>
                    <select
                      id="memory-new-category"
                      value={newCategory}
                      onChange={(e) => setNewCategory(e.target.value as MemoryItem['category'])}
                      className="w-full h-9 px-2.5 bg-black/85 border border-amber-900/60 focus:border-orange-400 text-xs text-amber-100 outline-none"
                    >
                      <option value="research">{t.categories.research}</option>
                      <option value="anecdote">{t.categories.anecdote}</option>
                      <option value="relationship">{t.categories.relationship}</option>
                      <option value="biography">{t.categories.biography}</option>
                      <option value="user">{t.categories.user}</option>
                      <option value="secret">{t.categories.secret}</option>
                    </select>
                  </div>
                  <div>
                    <label htmlFor="memory-new-emotion" className="engraved-label text-sm block mb-1">
                      {t.emotionLabel}
                    </label>
                    <input
                      id="memory-new-emotion"
                      type="text"
                      maxLength={80}
                      placeholder={t.emotionPlaceholder}
                      value={newEmotion}
                      onChange={(e) => setNewEmotion(e.target.value)}
                      className="w-full h-9 px-3 bg-black/85 border border-amber-900/60 focus:border-orange-400 text-xs text-amber-100 outline-none"
                    />
                  </div>
                </div>

                <div>
                  <label htmlFor="memory-new-keywords" className="engraved-label text-sm block mb-1">
                    {t.keywordsLabel}
                  </label>
                  <input
                    id="memory-new-keywords"
                    type="text"
                    placeholder={t.keywordsPlaceholder}
                    value={newKeywords}
                    onChange={(e) => setNewKeywords(e.target.value)}
                    className="w-full h-9 px-3 bg-black/85 border border-amber-900/60 focus:border-orange-400 text-xs text-amber-100 outline-none"
                  />
                </div>

                <div>
                  <label htmlFor="memory-new-content" className="engraved-label text-sm block mb-1">
                    {t.contentLabel}
                  </label>
                  <textarea
                    id="memory-new-content"
                    required
                    rows={3}
                    maxLength={280}
                    placeholder={t.contentPlaceholder}
                    value={newContent}
                    onChange={(e) => setNewContent(e.target.value)}
                    className="w-full p-3 bg-black/85 border border-amber-900/60 focus:border-orange-400 text-xs text-amber-100 outline-none resize-none font-sans"
                  />
                  {addError && (
                    <p className="mt-1.5 text-[11px] text-rose-400 font-sans">{addError}</p>
                  )}
                </div>

                <div className="flex justify-end pt-1">
                  <button
                    type="submit"
                    className="copper-capsule px-5 py-2 text-amber-100 hover:text-white flex items-center gap-2"
                  >
                    <Database className="w-3.5 h-3.5 text-orange-400" />
                    <span className="engraved-serif text-xs font-bold tracking-widest">
                      {t.submitBtn}
                    </span>
                  </button>
                </div>
              </form>
            )}

            {/* TAB VIEW: CORE MEMORY (RAM BLOCKS) */}
            {filterSource === 'core_memory' ? (
              <div className="space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-amber-900/40">
                  <div>
                    <div className="engraved-serif text-xs font-bold text-amber-100 tracking-wider">
                      {t.coreMemorySec.title}
                    </div>
                    <p className="text-[11px] text-zinc-400 font-sans mt-0.5">
                      {t.coreMemorySec.subtitle}
                    </p>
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
                  <div className="grid grid-cols-1 gap-3.5">
                    {CORE_BLOCK_KEYS.map((key) => {
                      const meta = coreSnapshot?.blocks[key];
                      const draft = coreDrafts[key] ?? '';
                      const isBusy = coreBusyKey === key;
                      const label = t.coreMemorySec.blocks[key];
                      return (
                        <div
                          key={key}
                          className="p-4 border border-amber-900/50 bg-black/65 space-y-2.5"
                        >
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
                              <span
                                className={
                                  draft.length > maxCoreChars
                                    ? 'text-rose-400 font-bold'
                                    : 'text-zinc-400'
                                }
                              >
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
                            onChange={(e) =>
                              setCoreDrafts((prev) => ({ ...prev, [key]: e.target.value }))
                            }
                            className="w-full p-2.5 bg-black/85 border border-amber-900/60 focus:border-orange-400 text-xs text-amber-100 outline-none resize-y font-sans"
                          />
                          <div className="flex items-center justify-end gap-2">
                            {meta?.content && (
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => handleClearCoreBlock(key)}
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
                              onClick={() => handleSaveCoreBlock(key)}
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
                )}
              </div>
            ) : filterSource === 'beliefs' ? (
              /* TAB VIEW: BITEMPORAL BELIEFS & RECONSOLIDATION */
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
                                onClick={() => handleDeleteMemory(mem.id)}
                                title={t.deleteTitle}
                                aria-label={`${t.deleteTitle} — ${mem.title}`}
                                className="min-w-[28px] min-h-[28px] flex items-center justify-center text-zinc-500 hover:text-rose-400 transition-colors"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                              </button>
                            )}
                          </div>

                          <p className="text-xs text-zinc-200 font-sans leading-relaxed">
                            {mem.content}
                          </p>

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
                              onToggle={(e) =>
                                void handleToggleBeliefHistory(mem.id, e.currentTarget.open)
                              }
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
                                          <span className="text-zinc-500">
                                            → {formatDateShort(node.validTo)}
                                          </span>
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
            ) : (
            /* Memories List */
            <div className="space-y-3">
              {filteredMemories.length === 0 ? (
                <div className="p-10 text-center text-xs text-zinc-500 border border-dashed border-amber-900/40 bg-black/40">
                  {t.emptyFilter}
                </div>
              ) : (
                filteredMemories.map((mem) => {
                  const isRecalled = recalledMemorySet.has(mem.id);
                  const isLearned = mem.source === 'learned';
                  const isCustom = mem.source === 'custom';

                  return (
                    <div
                      key={mem.id}
                      className={`p-4 border transition-all relative ${
                        isRecalled
                          ? 'widescreen-steel-deck border-orange-400 shadow-[0_0_20px_rgba(249,115,22,0.25)]'
                          : isLearned
                            ? 'bg-purple-950/20 border-purple-500/40 hover:border-purple-400/70'
                            : isCustom
                              ? 'bg-amber-950/20 border-amber-500/40 hover:border-amber-400/70'
                              : 'bg-black/65 border-amber-900/40 hover:border-orange-500/50'
                      }`}
                    >
                      <div className="flex items-start justify-between gap-3 mb-2">
                        <div className="flex items-center gap-2 flex-wrap">
                          <span className="engraved-serif text-xs font-bold text-amber-100 tracking-wider">
                            {mem.title}
                          </span>

                          {isLearned ? (
                            <span className="text-[10px] px-2 py-0.5 bg-purple-950/80 text-purple-300 font-bold border border-purple-500/50 flex items-center gap-1">
                              <UserCheck className="w-3 h-3" />
                              <span>{t.badgeLearned}</span>
                            </span>
                          ) : isCustom ? (
                            <span className="text-[10px] px-2 py-0.5 bg-amber-950/80 text-amber-300 font-bold border border-amber-500/50 flex items-center gap-1">
                              <Sparkles className="w-3 h-3" />
                              <span>{t.badgeCustom}</span>
                            </span>
                          ) : (
                            <span className="text-[10px] px-2 py-0.5 bg-zinc-900 text-zinc-400 border border-zinc-700 flex items-center gap-1 uppercase">
                              <ShieldCheck className="w-3 h-3 text-orange-400" />
                              <span>{t.badgeCanonical}</span>
                            </span>
                          )}

                          {isRecalled && (
                            <span className="text-[10px] px-2 py-0.5 bg-orange-500/20 text-orange-300 border border-orange-400/60 flex items-center gap-1 animate-pulse">
                              <Activity className="w-3 h-3" />
                              <span>{t.badgeActive}</span>
                            </span>
                          )}

                          {(mem.confidence != null || (mem.accessCount ?? 0) > 0) && (
                            <span className="text-[10px] px-1.5 py-0.5 bg-black/75 border border-amber-900/50 text-zinc-300">
                              {Math.round((mem.confidence ?? 0.85) * 100)}% • ×{mem.accessCount ?? 0}
                            </span>
                          )}
                        </div>

                        {(isLearned || isCustom) && (
                          <button
                            onClick={() => handleDeleteMemory(mem.id)}
                            title={t.deleteTitle}
                            className="text-zinc-500 hover:text-rose-400 transition-colors p-1"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                        )}
                      </div>

                      <p className="text-xs text-zinc-200 font-sans leading-relaxed mb-3">
                        {mem.content}
                      </p>

                      <div className="flex flex-wrap items-center justify-between text-[11px] text-zinc-400 pt-2 border-t border-amber-900/30 gap-2">
                        <div className="flex items-center gap-1.5 flex-wrap">
                          <Tag className="w-3 h-3 text-orange-400 shrink-0" />
                          {mem.triggerKeywords && mem.triggerKeywords.length > 0 ? (
                            mem.triggerKeywords.map((kw, i) => (
                              <span
                                key={i}
                                className="text-[10px] bg-black/70 border border-amber-900/40 px-1.5 py-0.5 text-amber-300/90"
                              >
                                #{kw}
                              </span>
                            ))
                          ) : (
                            <span className="text-[10px] text-zinc-500">
                              {t.ragIndexed}
                            </span>
                          )}
                        </div>

                        {mem.emotionalWeight && (
                          <div className="text-[10px] text-zinc-400">
                            {t.valencePrefix} <span className="text-amber-200">{mem.emotionalWeight}</span>
                          </div>
                        )}
                      </div>
                    </div>
                  );
                })
              )}
            </div>
            )}
          </div>

          {/* Bottom Bar */}
          <div className="px-6 py-3.5 border-t border-amber-900/40 bg-black/75 flex items-center justify-between">
            <div className="flex items-center gap-2 text-[11px] font-mono text-zinc-400">
              <Database className="w-3.5 h-3.5 text-orange-400" />
              <span>{t.footerNote}</span>
            </div>
            <button
              type="button"
              onClick={onClose}
              className="copper-capsule px-5 py-1.5 text-amber-100 hover:text-white"
            >
              <span className="engraved-serif text-xs font-bold tracking-widest">{t.closeBtn}</span>
            </button>
          </div>
        </div>
      </div>
    </dialog>
  );
};
