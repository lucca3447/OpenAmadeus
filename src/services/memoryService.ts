import { MemoryItem, PersonaProfile, ChatMessage, CallSession, MemorySource } from '../types/amadeus';
import { KURISU_PERSONA } from '../data/personas/kurisu';

const STORAGE_CUSTOM_MEMORIES = 'amadeus_custom_memories_';
const STORAGE_ACTIVE_SESSION = 'amadeus_active_session';
const STORAGE_SESSIONS_LOG = 'amadeus_sessions_log';
const STORAGE_SESSION_CACHE_PREFIX = 'amadeus_session_cache_';
const MAX_LOCAL_SESSION_MESSAGES = 80;

// Common Portuguese and English stop words to ignore when scoring relevance
const STOP_WORDS = new Set([
  'a', 'ao', 'aos', 'aquela', 'aquelas', 'aquele', 'aqueles', 'aquilo', 'as', 'até',
  'com', 'como', 'da', 'das', 'de', 'dela', 'delas', 'dele', 'deles', 'depois',
  'do', 'dos', 'e', 'ela', 'elas', 'ele', 'eles', 'em', 'entre', 'era', 'eram',
  'essa', 'essas', 'esse', 'esses', 'esta', 'estas', 'este', 'estes', 'eu', 'foi',
  'fomos', 'foram', 'isso', 'isto', 'já', 'lhe', 'lhes', 'mais', 'mas', 'me', 'mesmo',
  'meu', 'meus', 'minha', 'minhas', 'muito', 'na', 'nas', 'não', 'no', 'nos', 'nossa',
  'nossas', 'nosso', 'nossos', 'num', 'numa', 'o', 'os', 'ou', 'para', 'pela', 'pelas',
  'pelo', 'pelos', 'por', 'qual', 'quando', 'que', 'quem', 'se', 'seja', 'sejam', 'sem',
  'ser', 'será', 'serão', 'seu', 'seus', 'só', 'somos', 'sou', 'sua', 'suas', 'também',
  'te', 'tem', 'temos', 'têm', 'tenho', 'ter', 'teu', 'teus', 'tinha', 'tinham', 'toda',
  'todas', 'todo', 'todos', 'tu', 'tua', 'tuas', 'um', 'uma', 'umas', 'uns', 'você',
  'vocês', 'vos',
  // English stop words
  'about', 'all', 'also', 'and', 'are', 'but', 'can', 'did', 'does', 'for', 'from',
  'had', 'has', 'have', 'her', 'here', 'him', 'his', 'how', 'into', 'its', 'just',
  'like', 'more', 'not', 'now', 'our', 'out', 'she', 'some', 'that', 'the', 'their',
  'them', 'then', 'there', 'these', 'they', 'this', 'those', 'very', 'was', 'were',
  'what', 'when', 'where', 'which', 'who', 'why', 'will', 'with', 'would', 'you', 'your'
]);

const CJK_CHAR_RE = /[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff]/;

function isMeaningfulToken(t: string): boolean {
  if (STOP_WORDS.has(t)) return false;
  return CJK_CHAR_RE.test(t) ? t.length >= 2 : t.length > 2;
}

/**
 * Normalizes string by stripping diacritics, punctuation and normalizing whitespace (preserving CJK)
 */
export function normalizeText(text: string): string {
  return text
    .normalize('NFD')
    .replace(/[\u0300-\u036f]/g, '') // strip Latin combining accents only
    .normalize('NFC') // recompose kana dakuten/handakuten (e.g. が, ド, ペ) before punctuation cleanup
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]/gu, ' ') // remove punctuation while keeping Unicode letters/CJK/numbers
    .replace(/\s+/g, ' ')
    .trim();
}

export class MemoryService {
  /**
   * Retrieves the active persona, merging canonical memories with locally stored updates
   */
  static getPersona(personaId = 'kurisu'): PersonaProfile {
    if (personaId === 'kurisu') {
      const storedMemories = localStorage.getItem(`${STORAGE_CUSTOM_MEMORIES}kurisu`);
      if (storedMemories) {
        try {
          const parsed: MemoryItem[] = JSON.parse(storedMemories);
          return {
            ...KURISU_PERSONA,
            memories: [...KURISU_PERSONA.memories, ...parsed],
          };
        } catch (e) {
          console.error('Failed to parse stored memories:', e);
        }
      }
      return KURISU_PERSONA;
    }

    return KURISU_PERSONA;
  }

  /**
   * Enhanced RAG Matcher with diacritics normalization, stop-words filter and token scoring
   */
  static matchMemories(userMessage: string, persona: PersonaProfile): MemoryItem[] {
    const rawTokens = normalizeText(userMessage).split(/\s+/).filter(Boolean);
    const meaningfulTokens = rawTokens.filter(isMeaningfulToken);
    const normalizedMessage = normalizeText(userMessage);

    const scored: { memory: MemoryItem; score: number }[] = [];

    persona.memories.forEach((mem) => {
      let score = 0;

      // 1. Exact match in keywords (high weight)
      mem.triggerKeywords.forEach((kw) => {
        const normKw = normalizeText(kw);
        if (normKw && normalizedMessage.includes(normKw)) {
          score += 4.5;
        }
      });

      // 2. Meaningful token match in title
      const titleTokens = normalizeText(mem.title).split(/\s+/).filter(isMeaningfulToken);
      meaningfulTokens.forEach((ut) => {
        if (titleTokens.includes(ut)) {
          score += 2.5;
        }
      });

      // 3. Meaningful token match in content
      const contentNorm = normalizeText(mem.content);
      meaningfulTokens.forEach((ut) => {
        if (contentNorm.includes(ut)) {
          score += 1.0;
        }
      });

      // 4. Boost learned facts about the user ONLY when there is already a lexical match
      if (mem.source === 'learned' && score > 0) {
        score += 1.5;
      }

      if (score > 1.2) {
        scored.push({ memory: mem, score });
      }
    });

    // Sort descending by relevance score and pick top 4
    scored.sort((a, b) => b.score - a.score);
    return scored.slice(0, 4).map((item) => item.memory);
  }

  private static safeSetItem(key: string, value: string): void {
    try {
      localStorage.setItem(key, value);
    } catch (e) {
      console.warn(`localStorage.setItem failed for key "${key}":`, e);
    }
  }

  /**
   * Adds a newly digitized or learned memory to a persona
   */
  static addMemory(
    personaId: string,
    memory: Omit<MemoryItem, 'id'> & { source?: MemorySource }
  ): MemoryItem {
    const source = memory.source || 'custom';
    const newMemory: MemoryItem = {
      ...memory,
      id: `mem_${source}_${Date.now()}_${Math.random().toString(36).substring(2, 6)}`,
      source,
      createdAt: Date.now(),
    };

    const key = `${STORAGE_CUSTOM_MEMORIES}${personaId}`;
    const existing = localStorage.getItem(key);
    let list: MemoryItem[] = [];
    if (existing) {
      try {
        list = JSON.parse(existing);
      } catch {
        list = [];
      }
    }
    list.push(newMemory);
    this.safeSetItem(key, JSON.stringify(list));

    return newMemory;
  }

  /**
   * Deletes a custom or learned memory
   */
  static deleteMemory(personaId: string, memoryId: string): boolean {
    const key = `${STORAGE_CUSTOM_MEMORIES}${personaId}`;
    const existing = localStorage.getItem(key);
    if (!existing) return false;

    try {
      const list: MemoryItem[] = JSON.parse(existing);
      const filtered = list.filter((m) => m.id !== memoryId);
      this.safeSetItem(key, JSON.stringify(filtered));
      return true;
    } catch {
      return false;
    }
  }

  /**
   * Clears all learned memories for a persona
   */
  static clearLearnedMemories(personaId: string): void {
    const key = `${STORAGE_CUSTOM_MEMORIES}${personaId}`;
    const existing = localStorage.getItem(key);
    if (!existing) return;

    try {
      const list: MemoryItem[] = JSON.parse(existing);
      const kept = list.filter((m) => m.source !== 'learned');
      this.safeSetItem(key, JSON.stringify(kept));
    } catch (e) {
      console.error(e);
    }
  }

  /**
   * Parses <!-- remember: title | content | emotion --> tolerating variable spaces,
   * 2 or 3+ pipe-separated fields, and rejecting template placeholders.
   */
  static parseRememberTag(rawText: string): { title: string; content: string; emotionalWeight: string } | null {
    const match = rawText.match(/<!--\s*remember(?:\s*:\s*|\s+)([\s\S]*?)\s*(?:-->|-+>|>+|$)/i);
    if (!match) return null;
    const parts = match[1].split('|').map((s) => s.trim());
    if (parts.length < 2) return null;
    const title = parts[0];
    const content = parts.length === 2 ? parts[1] : parts.slice(1, -1).join(' | ').trim();
    const emotionalWeight = (parts.length >= 3 ? parts[parts.length - 1] : '') || 'Factual';
    const placeholderRe = /^(t[íi]tulo curto|fato memorizado|sentimento|short title|fact in full sentence|sentiment|タイトル|事実|感情)$/i;
    const noiseRe = /\b(testou a capacidade|testando.*rea[çc][õo]es|teste de debugging|neurocientista kurisu|amadeus kurisu)\b/i;
    if (!title || !content || placeholderRe.test(title) || placeholderRe.test(content) || noiseRe.test(`${title} ${content}`)) {
      return null;
    }
    return { title, content, emotionalWeight };
  }

  // --- Session Management (LocalStorage) ---

  static getActiveSession(): { sessionId: string; messages: ChatMessage[] } {
    const stored = localStorage.getItem(STORAGE_ACTIVE_SESSION);
    if (stored) {
      try {
        const parsed = JSON.parse(stored);
        if (parsed.sessionId && Array.isArray(parsed.messages)) {
          return parsed;
        }
      } catch (e) {
        console.error(e);
      }
    }
    const newSessionId = `sess_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
    const initial = { sessionId: newSessionId, messages: [] };
    this.safeSetItem(STORAGE_ACTIVE_SESSION, JSON.stringify(initial));
    return initial;
  }

  static saveActiveSession(sessionId: string, messages: ChatMessage[], touchInteraction = true): void {
    const capped = messages.length > MAX_LOCAL_SESSION_MESSAGES
      ? messages.slice(-MAX_LOCAL_SESSION_MESSAGES)
      : messages;
    this.safeSetItem(
      STORAGE_ACTIVE_SESSION,
      JSON.stringify({ sessionId, messages: capped })
    );

    // Keep sessions log lightweight (metadata only — avoids serializing 30 full histories on every sentence)
    if (messages.length > 0) {
      const logs = this.getSessionLogs();
      const existingIdx = logs.findIndex((s) => s.id === sessionId);
      const existingSession = existingIdx >= 0 ? logs[existingIdx] : undefined;

      const userMsg = messages.find((m) => m.sender === 'user');
      const summary = userMsg
        ? (userMsg.content.length > 55 ? userMsg.content.slice(0, 55) + '...' : userMsg.content)
        : existingSession?.summary || (messages[0]?.content.slice(0, 50) || 'Nova conversa com Kurisu');

      const lastMsgTs = messages[messages.length - 1]?.timestamp;
      const startedAt = existingSession?.startedAt || messages[0]?.timestamp || Date.now();
      const endedAt = touchInteraction
        ? Date.now()
        : (existingSession?.endedAt || lastMsgTs || startedAt);

      const sessionItem: CallSession = {
        id: sessionId,
        startedAt,
        endedAt,
        summary,
        messageCount: messages.length,
      };

      const sanitizedLogs = logs.map(({ messages: _legacyMsgs, ...meta }) => meta as CallSession);
      if (existingIdx >= 0) {
        if (touchInteraction) {
          sanitizedLogs.splice(existingIdx, 1);
          sanitizedLogs.unshift(sessionItem);
        } else {
          sanitizedLogs[existingIdx] = sessionItem;
        }
      } else if (touchInteraction) {
        sanitizedLogs.unshift(sessionItem);
      } else {
        sanitizedLogs.push(sessionItem);
        sanitizedLogs.sort((a, b) => (b.endedAt || b.startedAt || 0) - (a.endedAt || a.startedAt || 0));
      }

      // Keep up to 30 past sessions in lightweight index
      this.safeSetItem(STORAGE_SESSIONS_LOG, JSON.stringify(sanitizedLogs.slice(0, 30)));
    }
  }

  static archiveAndStartNewSession(currentMessages: ChatMessage[], skipArchive: boolean = false): string {
    const active = this.getActiveSession();
    if (!skipArchive && currentMessages.length > 0) {
      this.saveActiveSession(active.sessionId, currentMessages, false);
      const capped = currentMessages.length > MAX_LOCAL_SESSION_MESSAGES
        ? currentMessages.slice(-MAX_LOCAL_SESSION_MESSAGES)
        : currentMessages;
      this.safeSetItem(`${STORAGE_SESSION_CACHE_PREFIX}${active.sessionId}`, JSON.stringify(capped));
    }

    const newId = `sess_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
    this.safeSetItem(
      STORAGE_ACTIVE_SESSION,
      JSON.stringify({ sessionId: newId, messages: [] })
    );
    return newId;
  }

  static getSessionLogs(): CallSession[] {
    const raw = localStorage.getItem(STORAGE_SESSIONS_LOG);
    if (!raw) return [];
    try {
      return JSON.parse(raw);
    } catch {
      return [];
    }
  }

  static loadSession(sessionId: string): ChatMessage[] | null {
    const active = this.getActiveSession();
    if (active.sessionId === sessionId && active.messages.length > 0) {
      return active.messages;
    }
    const perSessionRaw = localStorage.getItem(`${STORAGE_SESSION_CACHE_PREFIX}${sessionId}`);
    if (perSessionRaw) {
      try {
        const parsed: ChatMessage[] = JSON.parse(perSessionRaw);
        if (Array.isArray(parsed) && parsed.length > 0) {
          this.safeSetItem(STORAGE_ACTIVE_SESSION, JSON.stringify({ sessionId, messages: parsed }));
          return parsed;
        }
      } catch {
        // fallback below
      }
    }
    const logs = this.getSessionLogs();
    const found = logs.find((s) => s.id === sessionId);
    if (found && found.messages && found.messages.length > 0) {
      this.safeSetItem(
        STORAGE_ACTIVE_SESSION,
        JSON.stringify({ sessionId: found.id, messages: found.messages })
      );
      return found.messages;
    }
    return null;
  }

  static deleteSession(sessionId: string): void {
    const logs = this.getSessionLogs().filter((s) => s.id !== sessionId);
    this.safeSetItem(STORAGE_SESSIONS_LOG, JSON.stringify(logs));
    try {
      localStorage.removeItem(`${STORAGE_SESSION_CACHE_PREFIX}${sessionId}`);
    } catch {}
  }

  // --- Export / Import ---

  static exportMemoriesJSON(personaId: string): string {
    const persona = this.getPersona(personaId);
    return JSON.stringify(persona.memories, null, 2);
  }

  static importMemoriesJSON(personaId: string, jsonString: string): { success: boolean; count: number } {
    try {
      const parsed: MemoryItem[] = JSON.parse(jsonString);
      if (!Array.isArray(parsed)) return { success: false, count: 0 };

      // Filter only custom/learned items (canonical are protected)
      const importedCustom = parsed.filter((m) => m.source !== 'canonical');
      const key = `${STORAGE_CUSTOM_MEMORIES}${personaId}`;
      this.safeSetItem(key, JSON.stringify(importedCustom));

      return { success: true, count: importedCustom.length };
    } catch (e) {
      console.error('Import error:', e);
      return { success: false, count: 0 };
    }
  }
}
