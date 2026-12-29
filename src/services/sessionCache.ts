import type { CallSession, ChatMessage } from '../types/amadeus';

const STORAGE_ACTIVE_SESSION_PREFIX = 'amadeus_active_session_';
const STORAGE_SESSIONS_LOG_PREFIX = 'amadeus_sessions_log_';
const STORAGE_SESSION_CACHE_PREFIX = 'amadeus_session_cache_';
const STORAGE_PERSONA_KEY = 'amadeus_persona_id';
const DEFAULT_PERSONA_ID = 'amadeus_kurisu';
const MAX_LOCAL_SESSION_MESSAGES = 80;

/** Normalizes whitespace and trims session preview text on a word boundary when possible. */
export function formatSessionPreview(raw: string, maxLen = 72): string {
  const clean = (raw || '').replace(/\s+/g, ' ').trim();
  if (!clean) return '';
  if (clean.length <= maxLen) return clean;
  const slice = clean.slice(0, maxLen).trimEnd();
  const lastSpace = slice.lastIndexOf(' ');
  const cut = lastSpace >= Math.floor(maxLen * 0.55) ? slice.slice(0, lastSpace).trimEnd() : slice;
  return `${cut}…`;
}

function normalizePersonaId(personaId?: string | null): string {
  const clean = (personaId || '').trim();
  if (!clean || clean === 'kurisu') return DEFAULT_PERSONA_ID;
  return clean;
}

/**
 * Lightweight per-persona localStorage cache for active and recent call sessions.
 * Authoritative persistence lives in the FastAPI SQLite + ChromaDB backend.
 */
export class SessionCache {
  private static currentPersonaId: string | null = null;

  static getActivePersona(): string {
    if (this.currentPersonaId) return this.currentPersonaId;
    try {
      this.currentPersonaId = normalizePersonaId(localStorage.getItem(STORAGE_PERSONA_KEY));
    } catch {
      this.currentPersonaId = DEFAULT_PERSONA_ID;
    }
    return this.currentPersonaId;
  }

  static setActivePersona(personaId: string): void {
    this.currentPersonaId = normalizePersonaId(personaId);
  }

  private static resolvePersona(personaId?: string): string {
    return personaId ? normalizePersonaId(personaId) : this.getActivePersona();
  }

  private static activeKey(personaId?: string): string {
    return `${STORAGE_ACTIVE_SESSION_PREFIX}${this.resolvePersona(personaId)}`;
  }

  private static logKey(personaId?: string): string {
    return `${STORAGE_SESSIONS_LOG_PREFIX}${this.resolvePersona(personaId)}`;
  }

  private static stripEphemeralAttachments(messages: ChatMessage[]): ChatMessage[] {
    return messages.map((msg) => {
      if (!msg.attachments || msg.attachments.length === 0) return msg;
      return {
        ...msg,
        attachments: msg.attachments.map(({ previewDataUrl: _drop, ...meta }) => meta),
      };
    });
  }

  private static safeSetItem(key: string, value: string): void {
    try {
      localStorage.setItem(key, value);
    } catch (e) {
      console.warn(`localStorage.setItem failed for key "${key}":`, e);
    }
  }

  static getActiveSession(personaId?: string): { sessionId: string; messages: ChatMessage[] } {
    const key = this.activeKey(personaId);
    try {
      const stored = localStorage.getItem(key);
      if (stored) {
        const parsed = JSON.parse(stored);
        if (parsed.sessionId && Array.isArray(parsed.messages)) {
          return parsed;
        }
      }
    } catch (e) {
      console.error(e);
    }
    const newSessionId = `sess_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
    const initial = { sessionId: newSessionId, messages: [] };
    this.safeSetItem(key, JSON.stringify(initial));
    return initial;
  }

  static saveActiveSession(
    sessionId: string,
    messages: ChatMessage[],
    touchInteraction = true,
    personaId?: string
  ): void {
    const pid = this.resolvePersona(personaId);
    const capped = this.stripEphemeralAttachments(
      messages.length > MAX_LOCAL_SESSION_MESSAGES
        ? messages.slice(-MAX_LOCAL_SESSION_MESSAGES)
        : messages
    );
    this.safeSetItem(this.activeKey(pid), JSON.stringify({ sessionId, messages: capped }));

    // Keep sessions log lightweight (metadata only — avoids serializing 30 full histories on every sentence)
    if (messages.length > 0) {
      const logs = this.getSessionLogs(pid);
      const existingIdx = logs.findIndex((s) => s.id === sessionId);
      const existingSession = existingIdx >= 0 ? logs[existingIdx] : undefined;

      const userMsg = messages.find((m) => m.sender === 'user');
      const summary = userMsg
        ? formatSessionPreview(userMsg.content, 72)
        : existingSession?.summary || formatSessionPreview(messages[0]?.content || '', 72) || 'Nova conversa com Kurisu';

      const lastMsgTs = messages[messages.length - 1]?.timestamp;
      const startedAt = existingSession?.startedAt || messages[0]?.timestamp || Date.now();
      const endedAt = touchInteraction ? Date.now() : existingSession?.endedAt || lastMsgTs || startedAt;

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

      this.safeSetItem(this.logKey(pid), JSON.stringify(sanitizedLogs.slice(0, 30)));
    }
  }

  static archiveAndStartNewSession(
    currentMessages: ChatMessage[],
    skipArchive = false,
    personaId?: string
  ): string {
    const pid = this.resolvePersona(personaId);
    const active = this.getActiveSession(pid);
    if (!skipArchive && currentMessages.length > 0) {
      this.saveActiveSession(active.sessionId, currentMessages, false, pid);
      const capped = this.stripEphemeralAttachments(
        currentMessages.length > MAX_LOCAL_SESSION_MESSAGES
          ? currentMessages.slice(-MAX_LOCAL_SESSION_MESSAGES)
          : currentMessages
      );
      this.safeSetItem(`${STORAGE_SESSION_CACHE_PREFIX}${active.sessionId}`, JSON.stringify(capped));
    }

    const newId = `sess_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
    this.safeSetItem(this.activeKey(pid), JSON.stringify({ sessionId: newId, messages: [] }));
    return newId;
  }

  static getSessionLogs(personaId?: string): CallSession[] {
    try {
      const raw = localStorage.getItem(this.logKey(personaId));
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  /**
   * Reconciles localStorage with the authoritative backend session list for a persona.
   * Clears stale cached sessions (e.g. after a DB reset or deletion) without touching other personas.
   */
  static syncRemoteSessions(
    remoteSessions: CallSession[],
    personaId?: string
  ): { sessions: CallSession[]; activeCleared: boolean; freshSessionId?: string } {
    const pid = this.resolvePersona(personaId);
    const prevLogs = this.getSessionLogs(pid);
    const remoteIds = new Set(remoteSessions.map((s) => s.id));

    for (const old of prevLogs) {
      if (!remoteIds.has(old.id)) {
        try {
          localStorage.removeItem(`${STORAGE_SESSION_CACHE_PREFIX}${old.id}`);
        } catch {}
      }
    }

    const synced = [...remoteSessions]
      .sort((a, b) => (b.endedAt || b.startedAt || 0) - (a.endedAt || a.startedAt || 0))
      .slice(0, 30);
    this.safeSetItem(this.logKey(pid), JSON.stringify(synced));

    const active = this.getActiveSession(pid);
    if (active.messages.length > 0 && !remoteIds.has(active.sessionId)) {
      try {
        localStorage.removeItem(`${STORAGE_SESSION_CACHE_PREFIX}${active.sessionId}`);
      } catch {}
      const freshSessionId = this.archiveAndStartNewSession([], true, pid);
      return { sessions: synced, activeCleared: true, freshSessionId };
    }

    return { sessions: synced, activeCleared: false };
  }

  static loadSession(sessionId: string, personaId?: string): ChatMessage[] | null {
    const pid = this.resolvePersona(personaId);
    const active = this.getActiveSession(pid);
    if (active.sessionId === sessionId && active.messages.length > 0) {
      return active.messages;
    }
    try {
      const perSessionRaw = localStorage.getItem(`${STORAGE_SESSION_CACHE_PREFIX}${sessionId}`);
      if (perSessionRaw) {
        const parsed: ChatMessage[] = JSON.parse(perSessionRaw);
        if (Array.isArray(parsed) && parsed.length > 0) {
          this.safeSetItem(this.activeKey(pid), JSON.stringify({ sessionId, messages: parsed }));
          return parsed;
        }
      }
    } catch {
      // fallback below
    }
    const logs = this.getSessionLogs(pid);
    const found = logs.find((s) => s.id === sessionId);
    if (found && found.messages && found.messages.length > 0) {
      this.safeSetItem(this.activeKey(pid), JSON.stringify({ sessionId: found.id, messages: found.messages }));
      return found.messages;
    }
    return null;
  }

  static deleteSession(sessionId: string, personaId?: string): void {
    const pid = this.resolvePersona(personaId);
    const logs = this.getSessionLogs(pid).filter((s) => s.id !== sessionId);
    this.safeSetItem(this.logKey(pid), JSON.stringify(logs));
    try {
      localStorage.removeItem(`${STORAGE_SESSION_CACHE_PREFIX}${sessionId}`);
    } catch {}
  }
}
