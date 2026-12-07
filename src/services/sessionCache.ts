import type { CallSession, ChatMessage } from '../types/amadeus';

const STORAGE_ACTIVE_SESSION = 'amadeus_active_session';
const STORAGE_SESSIONS_LOG = 'amadeus_sessions_log';
const STORAGE_SESSION_CACHE_PREFIX = 'amadeus_session_cache_';
const MAX_LOCAL_SESSION_MESSAGES = 80;

/**
 * Lightweight localStorage cache for active and recent call sessions.
 * Authoritative persistence lives in the FastAPI SQLite + ChromaDB backend.
 */
export class SessionCache {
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

  static getActiveSession(): { sessionId: string; messages: ChatMessage[] } {
    try {
      const stored = localStorage.getItem(STORAGE_ACTIVE_SESSION);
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
    this.safeSetItem(STORAGE_ACTIVE_SESSION, JSON.stringify(initial));
    return initial;
  }

  static saveActiveSession(sessionId: string, messages: ChatMessage[], touchInteraction = true): void {
    const capped = this.stripEphemeralAttachments(
      messages.length > MAX_LOCAL_SESSION_MESSAGES
        ? messages.slice(-MAX_LOCAL_SESSION_MESSAGES)
        : messages
    );
    this.safeSetItem(STORAGE_ACTIVE_SESSION, JSON.stringify({ sessionId, messages: capped }));

    // Keep sessions log lightweight (metadata only — avoids serializing 30 full histories on every sentence)
    if (messages.length > 0) {
      const logs = this.getSessionLogs();
      const existingIdx = logs.findIndex((s) => s.id === sessionId);
      const existingSession = existingIdx >= 0 ? logs[existingIdx] : undefined;

      const userMsg = messages.find((m) => m.sender === 'user');
      const summary = userMsg
        ? userMsg.content.length > 55
          ? userMsg.content.slice(0, 55) + '...'
          : userMsg.content
        : existingSession?.summary || messages[0]?.content.slice(0, 50) || 'Nova conversa com Kurisu';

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

      this.safeSetItem(STORAGE_SESSIONS_LOG, JSON.stringify(sanitizedLogs.slice(0, 30)));
    }
  }

  static archiveAndStartNewSession(currentMessages: ChatMessage[], skipArchive = false): string {
    const active = this.getActiveSession();
    if (!skipArchive && currentMessages.length > 0) {
      this.saveActiveSession(active.sessionId, currentMessages, false);
      const capped = this.stripEphemeralAttachments(
        currentMessages.length > MAX_LOCAL_SESSION_MESSAGES
          ? currentMessages.slice(-MAX_LOCAL_SESSION_MESSAGES)
          : currentMessages
      );
      this.safeSetItem(`${STORAGE_SESSION_CACHE_PREFIX}${active.sessionId}`, JSON.stringify(capped));
    }

    const newId = `sess_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`;
    this.safeSetItem(STORAGE_ACTIVE_SESSION, JSON.stringify({ sessionId: newId, messages: [] }));
    return newId;
  }

  static getSessionLogs(): CallSession[] {
    try {
      const raw = localStorage.getItem(STORAGE_SESSIONS_LOG);
      if (!raw) return [];
      const parsed = JSON.parse(raw);
      return Array.isArray(parsed) ? parsed : [];
    } catch {
      return [];
    }
  }

  static mergeRemoteSessions(remoteSessions: CallSession[]): CallSession[] {
    const localLogs = this.getSessionLogs();
    const mergedMap = new Map<string, CallSession>();
    remoteSessions.forEach((s) => mergedMap.set(s.id, s));
    localLogs.forEach((s) => mergedMap.set(s.id, s));
    const merged = Array.from(mergedMap.values())
      .sort((a, b) => (b.endedAt || b.startedAt || 0) - (a.endedAt || a.startedAt || 0))
      .slice(0, 30);
    this.safeSetItem(STORAGE_SESSIONS_LOG, JSON.stringify(merged));
    return merged;
  }

  static loadSession(sessionId: string): ChatMessage[] | null {
    const active = this.getActiveSession();
    if (active.sessionId === sessionId && active.messages.length > 0) {
      return active.messages;
    }
    try {
      const perSessionRaw = localStorage.getItem(`${STORAGE_SESSION_CACHE_PREFIX}${sessionId}`);
      if (perSessionRaw) {
        const parsed: ChatMessage[] = JSON.parse(perSessionRaw);
        if (Array.isArray(parsed) && parsed.length > 0) {
          this.safeSetItem(STORAGE_ACTIVE_SESSION, JSON.stringify({ sessionId, messages: parsed }));
          return parsed;
        }
      }
    } catch {
      // fallback below
    }
    const logs = this.getSessionLogs();
    const found = logs.find((s) => s.id === sessionId);
    if (found && found.messages && found.messages.length > 0) {
      this.safeSetItem(STORAGE_ACTIVE_SESSION, JSON.stringify({ sessionId: found.id, messages: found.messages }));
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
}
