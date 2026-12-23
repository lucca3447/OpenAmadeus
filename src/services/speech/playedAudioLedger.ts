/**
 * Sentence-level Played-Audio Ledger keyed by (turnId, sentenceIndex) on AudioContext.currentTime.
 * Always stores the displayed subtitle text (PT/EN/JA from chat history), never raw <!--ja:...--> TTS tags.
 */

export interface LedgerSentenceEntry {
  index: number;
  displayedText: string;
  startSec: number;
  endSec: number;
  completed: boolean;
}

export interface PlayedAudioSnapshot {
  turnId: string;
  sessionId: string;
  playedText: string;
  spokenSentenceCount: number;
  cutAtRatio: number | null;
}

const MIN_AUDIBLE_RATIO = 0.08;

/** Cuts text proportionally at the nearest word boundary (or character boundary for CJK without spaces). */
export function truncateProportionally(text: string, ratio: number): string {
  const clean = (text || '').trim();
  if (!clean) return '';
  const r = Math.max(0, Math.min(1, ratio));
  if (r < MIN_AUDIBLE_RATIO) return '';
  if (r >= 0.96) return clean;

  const target = Math.max(1, Math.round(clean.length * r));
  if (!clean.includes(' ')) {
    // CJK / spaceless text
    return clean.slice(0, target).trim();
  }

  // Prefer the closest whitespace boundary within +/- 12 chars of target
  let bestIdx = -1;
  let bestDist = Infinity;
  for (let i = Math.max(1, target - 12); i <= Math.min(clean.length - 1, target + 12); i++) {
    if (clean[i] === ' ') {
      const dist = Math.abs(i - target);
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = i;
      }
    }
  }
  const cut = bestIdx > 0 ? clean.slice(0, bestIdx) : clean.slice(0, target);
  return cut.replace(/[,;:\s]+$/, '').trim();
}

export class PlayedAudioLedger {
  private turnId: string | null = null;
  private sessionId: string = '';
  private entries: Map<number, LedgerSentenceEntry> = new Map();

  beginTurn(turnId: string, sessionId: string): void {
    this.turnId = turnId || null;
    this.sessionId = sessionId || '';
    this.entries.clear();
  }

  getActiveTurnId(): string | null {
    return this.turnId;
  }

  recordSentenceWindow(
    turnId: string,
    index: number,
    displayedText: string,
    startSec: number,
    endSec: number,
    completed: boolean = false
  ): void {
    if (!this.turnId || turnId !== this.turnId) return;
    const clean = (displayedText || '').trim();
    if (!clean) return;
    const existing = this.entries.get(index);
    if (existing) {
      existing.startSec = Math.min(existing.startSec, startSec);
      existing.endSec = Math.max(existing.endSec, endSec);
      if (completed) existing.completed = true;
    } else {
      this.entries.set(index, {
        index,
        displayedText: clean,
        startSec,
        endSec: Math.max(startSec, endSec),
        completed,
      });
    }
  }

  snapshotPlayed(nowSec: number): PlayedAudioSnapshot | null {
    if (!this.turnId) return null;
    const ordered = Array.from(this.entries.values()).sort((a, b) => a.index - b.index);
    const parts: string[] = [];
    let spokenCount = 0;
    let cutAtRatio: number | null = null;

    for (const item of ordered) {
      if (item.completed || nowSec >= item.endSec) {
        parts.push(item.displayedText);
        spokenCount += 1;
        continue;
      }
      if (nowSec > item.startSec && nowSec < item.endSec) {
        const dur = Math.max(0.05, item.endSec - item.startSec);
        const ratio = Math.max(0, Math.min(1, (nowSec - item.startSec) / dur));
        cutAtRatio = Number(ratio.toFixed(3));
        const prefix = truncateProportionally(item.displayedText, ratio);
        if (prefix) {
          parts.push(prefix);
          spokenCount += 1;
        }
        break;
      }
      // item.startSec >= nowSec -> prefetched/queued but not yet audible -> discard
      break;
    }

    return {
      turnId: this.turnId,
      sessionId: this.sessionId,
      playedText: parts.join(' ').trim(),
      spokenSentenceCount: spokenCount,
      cutAtRatio,
    };
  }

  clear(): void {
    this.turnId = null;
    this.sessionId = '';
    this.entries.clear();
  }
}
