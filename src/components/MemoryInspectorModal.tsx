import React, { useState, useEffect, useRef, useMemo } from 'react';
import { useModalDialog } from '../hooks/useModalDialog';
import { CoreMemorySnapshot, MemoryItem, PersonaProfile } from '../types/amadeus';
import { BackendService, type BackendHealth, type MemoryExportFormat } from '../services/backendService';
import { getUniqueEntityTags } from '../services/frontendParsers';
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
} from 'lucide-react';
import { AddMemoryForm } from './memory/AddMemoryForm';
import { CORE_BLOCK_KEYS, PERSONA_DIARY_KEYS, CoreMemoryTab } from './memory/CoreMemoryTab';
import { BeliefsTab } from './memory/BeliefsTab';

type InspectorTab = 'all' | 'canonical' | 'learned' | 'custom' | 'core_memory' | 'beliefs';

interface MemoryInspectorModalProps {
  isOpen: boolean;
  onClose: () => void;
  persona: PersonaProfile;
  recalledMemoryIds?: string[];
  onMemoryAdded?: () => void;
  backendHealth?: BackendHealth | null;
  lang?: string;
}

const formatBackendDetails = (health: BackendHealth): string =>
  `sqlite-vec (${health.vectorCount ?? health.chromaCount}) + SQLite (${health.totalSessions})`;

export const MemoryInspectorModal: React.FC<MemoryInspectorModalProps> = ({
  isOpen,
  onClose,
  persona,
  recalledMemoryIds = [],
  onMemoryAdded,
  backendHealth = null,
  lang,
}) => {
  const t = getUiText(lang).memoryModal;
  const [filterSource, setFilterSource] = useState<InspectorTab>('all');
  const [showAddForm, setShowAddForm] = useState(false);
  const [backendAvailable, setBackendAvailable] = useState<boolean>(Boolean(backendHealth));
  const [backendDetails, setBackendDetails] = useState<string>(() =>
    backendHealth ? formatBackendDetails(backendHealth) : ''
  );

  // Core Memory RAM editor state
  const [coreSnapshot, setCoreSnapshot] = useState<CoreMemorySnapshot | null>(null);
  const [coreDrafts, setCoreDrafts] = useState<Record<string, string>>({});
  const [personaDrafts, setPersonaDrafts] = useState<Record<string, string>>({});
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
  const [showExportPanel, setShowExportPanel] = useState(false);
  const [exportFormat, setExportFormat] = useState<MemoryExportFormat>('markdown');
  const [exportIncludeHistory, setExportIncludeHistory] = useState(false);
  const [exporting, setExporting] = useState(false);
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
    const snap = await BackendService.getCoreMemory(persona.id);
    if (!mountedRef.current) return;
    if (snap) {
      setCoreSnapshot(snap);
      const nextDrafts: Record<string, string> = {};
      for (const k of CORE_BLOCK_KEYS) {
        nextDrafts[k] = snap.blocks[k]?.content || '';
      }
      setCoreDrafts(nextDrafts);
      const nextPersonaDrafts: Record<string, string> = {};
      for (const k of PERSONA_DIARY_KEYS) {
        nextPersonaDrafts[k] = snap.personaBlocks?.[k]?.content || '';
      }
      setPersonaDrafts(nextPersonaDrafts);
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
    if (backendHealth) {
      setBackendAvailable(true);
      setBackendDetails(formatBackendDetails(backendHealth));
      void loadCoreMemory();
      return;
    }
    BackendService.checkHealth().then((health) => {
      if (cancelled || !mountedRef.current) return;
      if (health) {
        setBackendAvailable(true);
        setBackendDetails(formatBackendDetails(health));
        void loadCoreMemory();
      } else {
        setBackendAvailable(false);
        setBackendDetails(t.offlineSub);
      }
    });
    return () => {
      cancelled = true;
    };
  }, [isOpen, backendHealth]);

  useEffect(() => {
    if (!isOpen || !backendAvailable || filterSource !== 'beliefs') return;
    let cancelled = false;
    if (includeHistory) {
      BackendService.getMemories({ includeHistory: true, personaId: persona.id })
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
      setCoreSnapshot((prev) => ({ ...(prev || { blocks: {} }), ...updated }));
      setCoreDrafts((prev) => ({ ...prev, [blockKey]: '' }));
      setCoreStatusMsg(t.coreMemorySec.clearedNotice);
    } catch {
      if (mountedRef.current) setCoreStatusMsg(t.coreMemorySec.errorNotice);
    } finally {
      if (mountedRef.current) setCoreBusyKey(null);
    }
  };

  const handleSavePersonaBlock = async (blockKey: string) => {
    if (!backendAvailable) return;
    const val = (personaDrafts[blockKey] || '').trim();
    setCoreBusyKey(`persona:${blockKey}`);
    setCoreStatusMsg(null);
    try {
      const updated = val
        ? await BackendService.updatePersonaMemory(persona.id, { [blockKey]: val })
        : await BackendService.deletePersonaMemoryBlock(persona.id, blockKey);
      if (!mountedRef.current) return;
      setCoreSnapshot((prev) => ({
        blocks: prev?.blocks || {},
        ...prev,
        personaId: updated.personaId || persona.id,
        personaBlocks: updated.personaBlocks || {},
      }));
      setPersonaDrafts((prev) => ({ ...prev, [blockKey]: updated.personaBlocks?.[blockKey]?.content || '' }));
      setCoreStatusMsg(val ? t.coreMemorySec.savedNotice : t.coreMemorySec.clearedNotice);
    } catch {
      if (mountedRef.current) setCoreStatusMsg(t.coreMemorySec.errorNotice);
    } finally {
      if (mountedRef.current) setCoreBusyKey(null);
    }
  };

  const handleClearPersonaBlock = async (blockKey: string) => {
    if (!backendAvailable) return;
    setCoreBusyKey(`persona:${blockKey}`);
    setCoreStatusMsg(null);
    try {
      const updated = await BackendService.deletePersonaMemoryBlock(persona.id, blockKey);
      if (!mountedRef.current) return;
      setCoreSnapshot((prev) => ({
        blocks: prev?.blocks || {},
        ...prev,
        personaId: updated.personaId || persona.id,
        personaBlocks: updated.personaBlocks || {},
      }));
      setPersonaDrafts((prev) => ({ ...prev, [blockKey]: '' }));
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

    if (!backendAvailable) {
      setAddError(t.backendOfflineNotice);
      return;
    }

    try {
      const created = await BackendService.addMemory({
        title: newTitle.trim().slice(0, 80),
        category: newCategory,
        content: newContent.trim().slice(0, 280),
        triggerKeywords: keywords,
        emotionalWeight: (newEmotion.trim() || 'Factual / Neutro').slice(0, 80),
        source: 'custom',
        personaId: persona.id,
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
    if (!backendAvailable) {
      setInspectorNotice({ kind: 'error', text: t.backendOfflineNotice });
      return;
    }
    try {
      await BackendService.deleteMemory(memoryId);
    } catch {
      if (mountedRef.current) {
        setInspectorNotice({ kind: 'error', text: t.backendOfflineNotice });
      }
      return;
    }
    if (!mountedRef.current) return;
    setHistoryChains({});
    setHistoryRefreshTick((n) => n + 1);
    onMemoryAdded?.();
  };

  const handleClearLearned = async () => {
    setConfirmClearLearned(false);
    if (!backendAvailable) {
      setInspectorNotice({ kind: 'error', text: t.backendOfflineNotice });
      return;
    }
    try {
      await BackendService.clearLearnedMemories(persona.id);
    } catch {
      if (mountedRef.current) {
        setInspectorNotice({ kind: 'error', text: t.backendOfflineNotice });
      }
      return;
    }
    if (!mountedRef.current) return;
    setHistoryChains({});
    setHistoryRefreshTick((n) => n + 1);
    onMemoryAdded?.();
  };

  const triggerBlobDownload = (blob: Blob, filename: string) => {
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleRunExport = async () => {
    setInspectorNotice(null);
    if (!backendAvailable) {
      if (exportFormat === 'json') {
        const json = JSON.stringify(persona.memories, null, 2);
        triggerBlobDownload(new Blob([json], { type: 'application/json' }), `openamadeus_cortex_${Date.now()}.json`);
        return;
      }
      setInspectorNotice({ kind: 'error', text: t.backendOfflineNotice });
      return;
    }

    setExporting(true);
    try {
      const { blob, filename } = await BackendService.exportMemories({
        format: exportFormat,
        includeHistory: exportFormat === 'anki' ? false : exportIncludeHistory,
        personaId: persona.id,
      });
      triggerBlobDownload(blob, filename);
      if (mountedRef.current) {
        setShowExportPanel(false);
      }
    } catch {
      if (mountedRef.current) {
        setInspectorNotice({ kind: 'error', text: t.exportError });
      }
    } finally {
      if (mountedRef.current) setExporting(false);
    }
  };

  const handleImportFile = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (!backendAvailable) {
      setInspectorNotice({ kind: 'error', text: t.backendOfflineNotice });
      e.target.value = '';
      return;
    }

    const reader = new FileReader();
    reader.onload = async (event) => {
      const content = event.target?.result as string;
      if (!content) return;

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
      } else if (mem.source === 'custom' || mem.source === 'mcp_external') {
        custom += 1;
      } else {
        canonical += 1;
      }
      if (
        filterSource === 'all' ||
        (filterSource === 'canonical' && (mem.source === 'canonical' || !mem.source)) ||
        (filterSource === 'learned' && mem.source === 'learned') ||
        (filterSource === 'custom' && (mem.source === 'custom' || mem.source === 'mcp_external'))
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
      <div className="relative w-[calc(100vw-1rem)] sm:w-[min(95vw,64rem)] max-h-[90dvh] flex flex-col md:flex-row chalkboard-grid border border-orange-500/40 shadow-[0_0_50px_rgba(0,0,0,0.95)] overflow-hidden">
        {/* Subtle Radial Amber Spotlight */}
        <div className="absolute inset-0 bg-[radial-gradient(circle_at_60%_25%,rgba(234,88,12,0.09),transparent_65%)] pointer-events-none" />

        {/* ================= LEFT COLUMN: COPPER PCB FILTER CAPSULES + POWER BUS ================= */}
        <aside className="relative md:w-64 shrink-0 border-b md:border-b-0 md:border-r border-amber-900/40 bg-black/45 p-3 sm:p-4 flex flex-col justify-between z-10">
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
                    className="copper-capsule px-3 py-2 sm:px-4 sm:py-2.5 flex items-center justify-between gap-2 text-left shrink-0 md:w-full"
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
                disabled={!backendAvailable}
                onClick={() => setShowAddForm((prev) => !prev)}
                className="copper-capsule px-3.5 py-2 flex items-center gap-2 text-amber-200 hover:text-white disabled:opacity-40 disabled:cursor-not-allowed"
              >
                <Plus className="w-3.5 h-3.5 text-orange-400" />
                <span className="engraved-serif text-[11px] font-bold tracking-wider">
                  {showAddForm ? t.closeEditor : t.injectMemory}
                </span>
              </button>

              <div className="grid grid-cols-2 gap-1.5">
                <button
                  type="button"
                  disabled={!backendAvailable}
                  onClick={() => fileInputRef.current?.click()}
                  title={backendAvailable ? t.importTitle : t.backendOfflineNotice}
                  className="px-2.5 py-1.5 bg-black/75 border border-amber-900/50 hover:border-orange-400 text-zinc-300 hover:text-amber-200 text-[10px] font-mono flex items-center justify-center gap-1 transition-colors disabled:opacity-40 disabled:cursor-not-allowed"
                >
                  <Upload className="w-3 h-3 text-orange-400" />
                  <span>{t.importBtn}</span>
                </button>
                <button
                  type="button"
                  aria-expanded={showExportPanel}
                  onClick={() => setShowExportPanel((prev) => !prev)}
                  title={t.exportTitle}
                  className={`px-2.5 py-1.5 border text-[10px] font-mono flex items-center justify-center gap-1 transition-colors ${
                    showExportPanel
                      ? 'bg-orange-500/20 border-orange-400 text-amber-100'
                      : 'bg-black/75 border-amber-900/50 hover:border-orange-400 text-zinc-300 hover:text-amber-200'
                  }`}
                >
                  <Download className="w-3 h-3 text-orange-400" />
                  <span>{t.exportBtn}</span>
                </button>
              </div>

              {showExportPanel && (
                <div className="p-2.5 bg-black/85 border border-amber-800/60 space-y-2 text-[10px] font-mono">
                  <div className="grid grid-cols-2 gap-1">
                    {(
                      [
                        { id: 'markdown', label: t.exportFormats.markdown },
                        { id: 'obsidian', label: t.exportFormats.obsidian },
                        { id: 'anki', label: t.exportFormats.anki },
                        { id: 'json', label: t.exportFormats.json },
                      ] as ReadonlyArray<{ id: MemoryExportFormat; label: string }>
                    ).map((opt) => (
                      <button
                        key={opt.id}
                        type="button"
                        aria-pressed={exportFormat === opt.id}
                        onClick={() => setExportFormat(opt.id)}
                        className={`px-1.5 py-1 border text-center transition-colors ${
                          exportFormat === opt.id
                            ? 'border-orange-400 bg-orange-500/20 text-amber-100 font-bold'
                            : 'border-amber-900/40 bg-zinc-950/80 text-zinc-400 hover:text-zinc-200'
                        }`}
                      >
                        {opt.label}
                      </button>
                    ))}
                  </div>

                  <label
                    className={`flex items-start gap-1.5 font-sans text-[10px] select-none ${
                      exportFormat === 'anki' ? 'opacity-50 cursor-not-allowed text-zinc-500' : 'text-zinc-300 cursor-pointer'
                    }`}
                  >
                    <input
                      type="checkbox"
                      checked={exportFormat === 'anki' ? false : exportIncludeHistory}
                      disabled={exportFormat === 'anki'}
                      onChange={(e) => setExportIncludeHistory(e.target.checked)}
                      className="mt-0.5 accent-orange-500"
                    />
                    <span>{t.exportIncludeHistoryLabel}</span>
                  </label>

                  {exportFormat === 'anki' && (
                    <p className="text-[10px] font-sans text-zinc-400 leading-snug">
                      {t.exportAnkiNote}
                    </p>
                  )}

                  <button
                    type="button"
                    disabled={exporting || (!backendAvailable && exportFormat !== 'json')}
                    onClick={() => void handleRunExport()}
                    className="w-full px-2 py-1.5 bg-orange-600/25 hover:bg-orange-600/40 border border-orange-400/70 text-amber-100 font-bold flex items-center justify-center gap-1.5 disabled:opacity-40 disabled:cursor-not-allowed"
                  >
                    <Download className="w-3 h-3 text-orange-300" />
                    <span>{exporting ? t.exportingBtn : t.exportDownloadBtn}</span>
                  </button>
                </div>
              )}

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
        <div className="relative z-10 flex-1 flex flex-col min-h-0 min-w-0">
          {/* Header Bar */}
          <div className="flex items-center justify-between gap-2 px-4 py-3 sm:px-6 sm:py-4 border-b border-amber-900/40 bg-black/50">
            <div className="flex items-center gap-2.5 sm:gap-3 min-w-0">
              <div className="w-8 h-8 sm:w-9 sm:h-9 rounded-full border border-orange-500/50 bg-[#120e0b] flex items-center justify-center text-orange-400 shrink-0">
                <Brain className="w-4 h-4" />
              </div>
              <div className="min-w-0">
                <h2
                  id="amadeus-cortex-title"
                  className="engraved-heading text-base sm:text-lg md:text-xl font-bold uppercase truncate"
                >
                  {t.headerTitle} // {persona.name}
                </h2>
                <div className="text-[10px] sm:text-[11px] font-mono text-orange-400/80 flex flex-wrap items-center gap-x-2 gap-y-0.5">
                  <span>{persona.memories.length} {t.vectorsConsolidated}</span>
                  <span className="opacity-40 hidden sm:inline">•</span>
                  <span className={`truncate ${backendAvailable ? 'text-emerald-400' : 'text-amber-300'}`}>
                    {backendDetails}
                  </span>
                </div>
              </div>
            </div>

            <div className="flex items-center gap-1.5 sm:gap-2 shrink-0">
              <button
                type="button"
                onClick={() => setShowAddForm((prev) => !prev)}
                className="md:hidden copper-capsule px-2.5 sm:px-3 py-1.5 text-[10px] text-amber-200 flex items-center gap-1"
              >
                <Plus className="w-3 h-3 text-orange-400" />
                <span>{t.injectShort}</span>
              </button>
              <button
                type="button"
                onClick={onClose}
                title={t.closeTitle}
                aria-label={t.closeTitle}
                className="w-8 h-8 rounded-full border border-amber-900/60 bg-black/60 flex items-center justify-center text-zinc-400 hover:text-amber-200 hover:border-orange-400 transition-colors shrink-0"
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
            className="flex-1 overflow-y-auto px-4 py-4 sm:px-6 sm:py-5 space-y-5 font-mono text-xs"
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
            {showAddForm && (
              <AddMemoryForm
                t={t}
                newTitle={newTitle}
                setNewTitle={setNewTitle}
                newCategory={newCategory}
                setNewCategory={setNewCategory}
                newEmotion={newEmotion}
                setNewEmotion={setNewEmotion}
                newKeywords={newKeywords}
                setNewKeywords={setNewKeywords}
                newContent={newContent}
                setNewContent={setNewContent}
                addError={addError}
                onSubmit={handleAddMemory}
                onCancel={() => setShowAddForm(false)}
              />
            )}

            {filterSource === 'core_memory' ? (
              <CoreMemoryTab
                t={t}
                personaName={persona.name}
                backendAvailable={backendAvailable}
                coreSnapshot={coreSnapshot}
                coreDrafts={coreDrafts}
                setCoreDrafts={setCoreDrafts}
                personaDrafts={personaDrafts}
                setPersonaDrafts={setPersonaDrafts}
                coreBusyKey={coreBusyKey}
                coreStatusMsg={coreStatusMsg}
                maxCoreChars={maxCoreChars}
                onSaveBlock={handleSaveCoreBlock}
                onClearBlock={handleClearCoreBlock}
                onSavePersonaBlock={handleSavePersonaBlock}
                onClearPersonaBlock={handleClearPersonaBlock}
              />
            ) : filterSource === 'beliefs' ? (
              <BeliefsTab
                t={t}
                backendAvailable={backendAvailable}
                includeHistory={includeHistory}
                setIncludeHistory={setIncludeHistory}
                beliefItems={beliefItems}
                historyChains={historyChains}
                loadingChainId={loadingChainId}
                formatDateShort={formatDateShort}
                onDeleteMemory={handleDeleteMemory}
                onToggleBeliefHistory={(id, open) => {
                  void handleToggleBeliefHistory(id, open);
                }}
              />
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
                  const isMcpExternal = mem.source === 'mcp_external';
                  const isCustom = mem.source === 'custom' || isMcpExternal;
                  const domainLabel =
                    mem.lifeDomain && mem.lifeDomain !== 'general'
                      ? t.lifeDomains[mem.lifeDomain]
                      : undefined;
                  const hasConfidenceOrAccess = mem.confidence != null || (mem.accessCount ?? 0) > 0;
                  const hasMultipleEvidence = (mem.evidenceCount ?? 0) > 1;
                  const hasKeywords = Boolean(mem.triggerKeywords && mem.triggerKeywords.length > 0);
                  const uniqueEntityTags = getUniqueEntityTags(mem.entityTags, mem.triggerKeywords, 6);
                  const correctiveText = (mem.correctiveContext ?? '').trim();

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
                              <span>{isMcpExternal ? 'MCP' : t.badgeCustom}</span>
                            </span>
                          ) : (
                            <span className="text-[10px] px-2 py-0.5 bg-zinc-900 text-zinc-400 border border-zinc-700 flex items-center gap-1 uppercase">
                              <ShieldCheck className="w-3 h-3 text-orange-400" />
                              <span>{t.badgeCanonical}</span>
                            </span>
                          )}

                          {domainLabel && (
                            <span className="text-[10px] px-1.5 py-0.5 bg-zinc-900/90 text-amber-200/80 border border-amber-800/50">
                              {domainLabel}
                            </span>
                          )}

                          {isRecalled && (
                            <span className="text-[10px] px-2 py-0.5 bg-orange-500/20 text-orange-300 border border-orange-400/60 flex items-center gap-1 animate-pulse">
                              <Activity className="w-3 h-3" />
                              <span>{t.badgeActive}</span>
                            </span>
                          )}

                          {(hasConfidenceOrAccess || hasMultipleEvidence) && (
                            <span className="text-[10px] px-1.5 py-0.5 bg-black/75 border border-amber-900/50 text-zinc-300">
                              {hasConfidenceOrAccess && `${Math.round((mem.confidence ?? 0.85) * 100)}% • ×${mem.accessCount ?? 0}`}
                              {hasMultipleEvidence && (
                                <span className="text-amber-300/90">
                                  {hasConfidenceOrAccess ? ' · ' : ''}
                                  {t.evidenceBadge.replace('{count}', String(mem.evidenceCount))}
                                </span>
                              )}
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
                          {hasKeywords || uniqueEntityTags.length > 0 ? (
                            <>
                              {hasKeywords &&
                                mem.triggerKeywords.map((kw, i) => (
                                  <span
                                    key={`kw-${i}`}
                                    className="text-[10px] bg-black/70 border border-amber-900/40 px-1.5 py-0.5 text-amber-300/90"
                                  >
                                    #{kw}
                                  </span>
                                ))}
                              {uniqueEntityTags.map((tag, i) => (
                                <span
                                  key={`ent-${i}`}
                                  className="text-[10px] bg-zinc-900/80 border border-zinc-700/60 px-1.5 py-0.5 text-zinc-300"
                                >
                                  {tag}
                                </span>
                              ))}
                            </>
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

                      {correctiveText && (
                        <div className="mt-1.5 text-[10px] text-amber-300/80 font-sans leading-snug">
                          <span className="font-mono text-amber-400/90">{t.caveatPrefix}</span>{' '}
                          <span className="text-amber-100/85">{correctiveText}</span>
                        </div>
                      )}
                    </div>
                  );
                })
              )}
            </div>
            )}
          </div>

          {/* Bottom Bar */}
          <div className="px-4 py-3 sm:px-6 sm:py-3.5 border-t border-amber-900/40 bg-black/75 flex flex-wrap items-center justify-between gap-2">
            <div className="flex items-center gap-2 text-[10px] sm:text-[11px] font-mono text-zinc-400 min-w-0">
              <Database className="w-3.5 h-3.5 text-orange-400 shrink-0" />
              <span className="truncate">{t.footerNote}</span>
            </div>
            <button
              type="button"
              onClick={onClose}
              className="copper-capsule px-4 sm:px-5 py-1.5 text-amber-100 hover:text-white shrink-0 ml-auto"
            >
              <span className="engraved-serif text-xs font-bold tracking-widest">{t.closeBtn}</span>
            </button>
          </div>
        </div>
      </div>
    </dialog>
  );
};
