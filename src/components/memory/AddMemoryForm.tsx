import React from 'react';
import { Database, Sparkles } from 'lucide-react';
import { MemoryItem } from '../../types/amadeus';
import { getUiText } from '../../i18n';

type MemoryUi = ReturnType<typeof getUiText>['memoryModal'];

interface AddMemoryFormProps {
  t: MemoryUi;
  newTitle: string;
  setNewTitle: (v: string) => void;
  newCategory: MemoryItem['category'];
  setNewCategory: (v: MemoryItem['category']) => void;
  newEmotion: string;
  setNewEmotion: (v: string) => void;
  newKeywords: string;
  setNewKeywords: (v: string) => void;
  newContent: string;
  setNewContent: (v: string) => void;
  addError: string | null;
  onSubmit: (e: React.FormEvent) => void;
  onCancel: () => void;
}

export const AddMemoryForm: React.FC<AddMemoryFormProps> = ({
  t,
  newTitle,
  setNewTitle,
  newCategory,
  setNewCategory,
  newEmotion,
  setNewEmotion,
  newKeywords,
  setNewKeywords,
  newContent,
  setNewContent,
  addError,
  onSubmit,
  onCancel,
}) => (
  <form onSubmit={onSubmit} className="widescreen-steel-deck p-5 space-y-3.5 animate-fadeIn">
    <div className="flex items-center justify-between border-b border-amber-900/40 pb-2">
      <div className="engraved-serif text-xs font-bold text-amber-200 flex items-center gap-2 tracking-widest">
        <Sparkles className="w-4 h-4 text-orange-400" />
        <span>{t.formHeader}</span>
      </div>
      <button type="button" onClick={onCancel} className="text-[10px] text-zinc-400 hover:text-white">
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
        <label htmlFor="memory-new-category" className="engraved-label text-sm block mb-1">
          {t.categoryLabel}
        </label>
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
      {addError && <p className="mt-1.5 text-[11px] text-rose-400 font-sans">{addError}</p>}
    </div>

    <div className="flex justify-end pt-1">
      <button
        type="submit"
        className="copper-capsule px-5 py-2 text-amber-100 hover:text-white flex items-center gap-2"
      >
        <Database className="w-3.5 h-3.5 text-orange-400" />
        <span className="engraved-serif text-xs font-bold tracking-widest">{t.submitBtn}</span>
      </button>
    </div>
  </form>
);
