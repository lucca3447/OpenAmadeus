import type { CameraFraming, CharacterPose, Emotion } from '../../types/amadeus.ts';
import type { EmotionClockEvent } from './types.ts';

export interface VisualStateSnapshot {
  emotion: Emotion;
  pose?: CharacterPose;
  camera?: CameraFraming;
}

export function normalizeEmotionClockEvents(raw: unknown): EmotionClockEvent[] | undefined {
  if (!Array.isArray(raw) || raw.length === 0) return undefined;
  const out: EmotionClockEvent[] = [];
  for (const item of raw) {
    if (!item || typeof item !== 'object') continue;
    const rec = item as Record<string, unknown>;
    const emotion = typeof rec.emotion === 'string' && rec.emotion.trim() ? (rec.emotion.trim() as Emotion) : null;
    if (!emotion) continue;
    const rawOffset = typeof rec.offsetMs === 'number' && Number.isFinite(rec.offsetMs) ? rec.offsetMs : 0;
    out.push({
      emotion,
      pose: typeof rec.pose === 'string' && rec.pose.trim() ? (rec.pose.trim() as CharacterPose) : undefined,
      camera: typeof rec.camera === 'string' && rec.camera.trim() ? (rec.camera.trim() as CameraFraming) : undefined,
      offsetMs: Math.max(0, Math.round(rawOffset)),
    });
  }
  return out.length > 0 ? out : undefined;
}

export interface ScheduleEmotionClockParams {
  events?: EmotionClockEvent[];
  sentenceStartSec: number;
  audioNowSec: number;
  signal: AbortSignal;
  onEvent?: (ev: EmotionClockEvent) => void;
  /** When false (default), offsetMs === 0 is skipped because onStart/reveal applies the initial state. */
  includeZeroOffset?: boolean;
  setTimer?: (fn: () => void, ms: number) => ReturnType<typeof setTimeout>;
  clearTimer?: (id: ReturnType<typeof setTimeout>) => void;
}

/**
 * Schedules intra-sentence emotionEvents relative to `sentenceStartSec` on AudioContext
 * and cancels every pending timer immediately on AbortSignal (barge-in) or explicit cleanup.
 */
export function scheduleEmotionClockEvents(params: ScheduleEmotionClockParams): () => void {
  const {
    events,
    sentenceStartSec,
    audioNowSec,
    signal,
    onEvent,
    includeZeroOffset = false,
    setTimer = (fn, ms) => globalThis.setTimeout(fn, ms),
    clearTimer = (id) => globalThis.clearTimeout(id),
  } = params;

  if (!onEvent || !events || events.length === 0 || signal.aborted) {
    return () => {};
  }

  const baseLeadMs = Math.max(0, (sentenceStartSec - audioNowSec) * 1000);
  const timers = new Set<ReturnType<typeof setTimeout>>();

  const cancelAll = () => {
    for (const id of timers) {
      clearTimer(id);
    }
    timers.clear();
    signal.removeEventListener('abort', cancelAll);
  };

  for (const ev of events) {
    const offsetMs = Math.max(0, ev.offsetMs || 0);
    if (!includeZeroOffset && offsetMs === 0) continue;
    const delayMs = Math.max(0, Math.round(baseLeadMs + offsetMs));
    const id = setTimer(() => {
      timers.delete(id);
      if (timers.size === 0) {
        signal.removeEventListener('abort', cancelAll);
      }
      if (!signal.aborted) {
        onEvent(ev);
      }
    }, delayMs);
    timers.add(id);
  }

  if (timers.size > 0) {
    signal.addEventListener('abort', cancelAll, { once: true });
  }

  return cancelAll;
}

export interface TurnVisualSyncCallbacks {
  hasSpeaker: boolean;
  applyEmotion: (emotion: Emotion) => void;
  applyPose: (pose: CharacterPose) => void;
  applyCamera: (camera: CameraFraming) => void;
  onPreload?: (emotion: Emotion, pose?: CharacterPose, camera?: CameraFraming) => void;
}

/**
 * Coordinates anti-AIRI #3167 visual application for a single chat turn:
 * - When audio playback (`hasSpeaker`) is active, `onMeta` only caches/preloads and never mutates
 *   avatar expression ahead of the AudioContext clock. Visuals apply on `onSentenceReveal` (at
 *   acoustic onset) and `onEmotionClockEvent` (for intra-sentence shifts), with a safe end-of-turn
 *   fallback if no speakable audio ever played.
 * - When muted (`!hasSpeaker`), `onMeta` applies immediately.
 */
export function createTurnVisualSyncController(callbacks: TurnVisualSyncCallbacks) {
  let meta: VisualStateSnapshot = {
    emotion: 'neutral',
    pose: 'default',
    camera: 'closeup',
  };
  let visualAppliedForTurn = false;

  const commitVisual = (next: VisualStateSnapshot) => {
    meta = {
      emotion: next.emotion,
      pose: next.pose ?? meta.pose,
      camera: next.camera ?? meta.camera,
    };
    visualAppliedForTurn = true;
    callbacks.applyEmotion(meta.emotion);
    if (next.pose) callbacks.applyPose(next.pose);
    if (next.camera) callbacks.applyCamera(next.camera);
  };

  return {
    getMeta: (): VisualStateSnapshot => ({ ...meta }),
    wasVisualApplied: (): boolean => visualAppliedForTurn,

    handleMeta: (incoming: VisualStateSnapshot) => {
      meta = {
        emotion: incoming.emotion,
        pose: incoming.pose,
        camera: incoming.camera,
      };
      callbacks.onPreload?.(incoming.emotion, incoming.pose || 'default', incoming.camera);
      if (!callbacks.hasSpeaker) {
        commitVisual(incoming);
      }
    },

    handleSentenceReveal: (visual?: Partial<VisualStateSnapshot>, emotionEvents?: EmotionClockEvent[]) => {
      const initialEvent = emotionEvents?.find((e) => e.offsetMs === 0) ?? emotionEvents?.[0];
      const next: VisualStateSnapshot = {
        emotion: initialEvent?.emotion ?? visual?.emotion ?? meta.emotion,
        pose: initialEvent?.pose ?? visual?.pose ?? meta.pose,
        camera: initialEvent?.camera ?? visual?.camera ?? meta.camera,
      };
      commitVisual(next);
    },

    handleEmotionClockEvent: (ev: EmotionClockEvent) => {
      commitVisual({
        emotion: ev.emotion,
        pose: ev.pose ?? meta.pose,
        camera: ev.camera ?? meta.camera,
      });
    },

    applyFallbackIfUnapplied: (fallback: {
      emotion?: Emotion;
      pose?: CharacterPose;
      camera?: CameraFraming;
      isError?: boolean;
      bargeInTriggered?: boolean;
    }): boolean => {
      if (!callbacks.hasSpeaker || visualAppliedForTurn || fallback.isError || fallback.bargeInTriggered) {
        return false;
      }
      commitVisual({
        emotion: fallback.emotion ?? meta.emotion,
        pose: fallback.pose ?? meta.pose,
        camera: fallback.camera ?? meta.camera,
      });
      return true;
    },
  };
}
