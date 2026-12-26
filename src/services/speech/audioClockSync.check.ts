import assert from 'node:assert/strict';
import {
  createTurnVisualSyncController,
  normalizeEmotionClockEvents,
  scheduleEmotionClockEvents,
} from './audioClockSync.ts';
import type { EmotionClockEvent } from './types.ts';
import { VoiceDuplexClient } from './voiceDuplexClient.ts';

class MockWebSocket {
  readyState = 0;
  binaryType = 'arraybuffer';
  sent: Array<string | Uint8Array> = [];
  onopen: ((ev: any) => void) | null = null;
  onmessage: ((ev: any) => void) | null = null;
  onerror: ((ev: any) => void) | null = null;
  onclose: ((ev: any) => void) | null = null;

  send(data: string | Uint8Array): void {
    this.sent.push(data);
  }

  close(): void {
    this.readyState = 3;
    this.onclose?.({});
  }

  emitOpen(): void {
    this.readyState = 1;
    this.onopen?.({});
  }

  emitJson(obj: Record<string, unknown>): void {
    this.onmessage?.({ data: JSON.stringify(obj) });
  }
}

async function run(): Promise<void> {
  // 1. Anti-AIRI #3167: with active speaker, onMeta MUST NOT mutate visual state before onAudible/reveal
  const appliedEmotions: string[] = [];
  const appliedPoses: string[] = [];
  const appliedCameras: string[] = [];
  const preloaded: string[] = [];

  const speakerSync = createTurnVisualSyncController({
    hasSpeaker: true,
    applyEmotion: (e) => appliedEmotions.push(e),
    applyPose: (p) => appliedPoses.push(p),
    applyCamera: (c) => appliedCameras.push(c),
    onPreload: (e) => preloaded.push(e),
  });

  speakerSync.handleMeta({ emotion: 'happy', pose: 'default', camera: 'medium' });
  assert.deepEqual(preloaded, ['happy']);
  assert.deepEqual(appliedEmotions, [], 'onMeta must not fire setCurrentEmotion while speaker is active');
  assert.deepEqual(appliedPoses, []);
  assert.deepEqual(appliedCameras, []);
  assert.equal(speakerSync.wasVisualApplied(), false);

  // AudioContext onset (reveal) applies initial visual state
  const sentenceEvents: EmotionClockEvent[] = [
    { emotion: 'happy', pose: 'default', camera: 'medium', offsetMs: 0 },
    { emotion: 'smug', pose: 'crossed_arms', camera: 'closeup', offsetMs: 420 },
  ];
  speakerSync.handleSentenceReveal({ emotion: 'happy', pose: 'default', camera: 'medium' }, sentenceEvents);
  assert.deepEqual(appliedEmotions, ['happy']);
  assert.deepEqual(appliedPoses, ['default']);
  assert.deepEqual(appliedCameras, ['medium']);
  assert.equal(speakerSync.wasVisualApplied(), true);

  // Fallback must be a no-op once reveal already applied visuals
  assert.equal(
    speakerSync.applyFallbackIfUnapplied({ emotion: 'neutral', pose: 'default', camera: 'closeup' }),
    false
  );
  assert.deepEqual(appliedEmotions, ['happy']);

  // 2. Active speaker fallback when turn ends without speakable audio (e.g. meta only / noComment)
  const fallbackEmotions: string[] = [];
  const fallbackSync = createTurnVisualSyncController({
    hasSpeaker: true,
    applyEmotion: (e) => fallbackEmotions.push(e),
    applyPose: () => {},
    applyCamera: () => {},
  });
  fallbackSync.handleMeta({ emotion: 'tsundere', pose: 'crossed_arms', camera: 'closeup' });
  assert.deepEqual(fallbackEmotions, []);
  // Barge-in or error must NOT trigger normal fallback
  assert.equal(fallbackSync.applyFallbackIfUnapplied({ emotion: 'tsundere', bargeInTriggered: true }), false);
  assert.equal(fallbackSync.applyFallbackIfUnapplied({ emotion: 'tsundere', isError: true }), false);
  assert.deepEqual(fallbackEmotions, []);
  // Clean end-of-turn fallback applies cached meta emotion so avatar does not stay stuck on listening reaction
  assert.equal(fallbackSync.applyFallbackIfUnapplied({}), true);
  assert.deepEqual(fallbackEmotions, ['tsundere']);

  // 3. Muted mode (speaker === null): onMeta applies immediately
  const mutedEmotions: string[] = [];
  const mutedPoses: string[] = [];
  const mutedSync = createTurnVisualSyncController({
    hasSpeaker: false,
    applyEmotion: (e) => mutedEmotions.push(e),
    applyPose: (p) => mutedPoses.push(p),
    applyCamera: () => {},
  });
  mutedSync.handleMeta({ emotion: 'surprised', pose: 'backview', camera: 'closeup' });
  assert.deepEqual(mutedEmotions, ['surprised']);
  assert.deepEqual(mutedPoses, ['backview']);
  assert.equal(mutedSync.wasVisualApplied(), true);

  // 4. Deterministic AudioContext.currentTime scheduler + immediate cancellation on barge-in (AbortSignal)
  const scheduled: Array<{ id: number; delayMs: number; fn: () => void; cleared: boolean }> = [];
  let nextTimerId = 1;
  const fakeSetTimeout = (fn: () => void, ms: number) => {
    const entry = { id: nextTimerId++, delayMs: ms, fn, cleared: false };
    scheduled.push(entry);
    return entry.id as unknown as ReturnType<typeof setTimeout>;
  };
  const fakeClearTimeout = (id: ReturnType<typeof setTimeout>) => {
    const target = scheduled.find((s) => s.id === (id as unknown as number));
    if (target) target.cleared = true;
  };

  const ctrl1 = new AbortController();
  const fired1: EmotionClockEvent[] = [];
  scheduleEmotionClockEvents({
    events: [
      { emotion: 'happy', offsetMs: 0 },
      { emotion: 'smug', pose: 'crossed_arms', offsetMs: 350 },
      { emotion: 'blushing', offsetMs: 900 },
    ],
    sentenceStartSec: 10.24,
    audioNowSec: 10.0,
    signal: ctrl1.signal,
    onEvent: (ev) => fired1.push(ev),
    setTimer: fakeSetTimeout,
    clearTimer: fakeClearTimeout,
  });

  // offsetMs === 0 skipped (handled by reveal); lead (240ms) + offsetMs scheduled for >0 events
  assert.equal(scheduled.length, 2);
  assert.equal(scheduled[0].delayMs, 590);
  assert.equal(scheduled[1].delayMs, 1140);

  // First intra-sentence shift fires at audio clock time
  scheduled[0].fn();
  assert.equal(fired1.length, 1);
  assert.equal(fired1[0].emotion, 'smug');

  // Barge-in aborts AbortController -> remaining future emotionEvent MUST be cancelled immediately
  ctrl1.abort();
  assert.equal(scheduled[1].cleared, true);
  scheduled[1].fn(); // even if callback were somehow invoked late, signal.aborted blocks it
  assert.equal(fired1.length, 1);

  // 5. normalizeEmotionClockEvents clamps negative offsets and ignores malformed entries
  const normalized = normalizeEmotionClockEvents([
    { emotion: 'happy', offsetMs: -50 },
    { emotion: '', offsetMs: 100 },
    { emotion: 'annoyed', pose: 'crossed_arms', camera: 'medium', offsetMs: 300.4 },
  ]);
  assert.ok(normalized && normalized.length === 2);
  assert.equal(normalized[0].offsetMs, 0);
  assert.equal(normalized[1].emotion, 'annoyed');
  assert.equal(normalized[1].offsetMs, 300);

  // 6. VoiceDuplexClient forwards turnId, sentenceIdx, audioClockMs, emotionEvents to onMeta & onSentence
  const sockets: MockWebSocket[] = [];
  const client = new VoiceDuplexClient('http://127.0.0.1:8000', () => {
    const s = new MockWebSocket();
    sockets.push(s);
    return s as unknown as WebSocket;
  });
  client.connect();
  const sock = sockets[0];
  sock.emitOpen();

  let receivedMeta: any = null;
  let receivedVisual: any = null;
  const { sttPromise, streamPromise } = client.commitTurn(1, {
    sttOnly: false,
    lang: 'en',
    chatRequest: { sessionId: 's1', lang: 'en' },
    handlers: {
      onMeta: (m) => {
        receivedMeta = m;
      },
      onSentence: (_txt, _idx, vis) => {
        receivedVisual = vis;
      },
    },
  });
  sock.emitJson({ type: 'stt.final', turnSeq: 1, text: 'Hello' });
  await sttPromise;

  sock.emitJson({
    type: 'chat.event',
    turnSeq: 1,
    turnId: 'turn_abc',
    sentenceIdx: -1,
    audioClockMs: 0,
    emotionEvents: [{ emotion: 'thinking', pose: 'hand_on_chin', camera: 'closeup', offsetMs: 0 }],
    event: {
      event: 'meta',
      emotion: 'thinking',
      pose: 'hand_on_chin',
      camera: 'closeup',
      turnId: 'turn_abc',
      sentenceIdx: -1,
      audioClockMs: 0,
      emotionEvents: [{ emotion: 'thinking', pose: 'hand_on_chin', camera: 'closeup', offsetMs: 0 }],
    },
  });
  sock.emitJson({
    type: 'chat.event',
    turnSeq: 1,
    turnId: 'turn_abc',
    sentenceIdx: 0,
    audioClockMs: 0,
    emotionEvents: [
      { emotion: 'thinking', offsetMs: 0 },
      { emotion: 'happy', offsetMs: 400 },
    ],
    event: {
      event: 'sentence',
      text: 'Hello there.',
      index: 0,
      emotion: 'thinking',
      turnId: 'turn_abc',
      sentenceIdx: 0,
      audioClockMs: 0,
      emotionEvents: [
        { emotion: 'thinking', offsetMs: 0 },
        { emotion: 'happy', offsetMs: 400 },
      ],
    },
  });
  sock.emitJson({ type: 'chat.event', turnSeq: 1, event: { event: 'done', response: { response: 'Hello there.' } } });
  await streamPromise;

  assert.equal(receivedMeta?.turnId, 'turn_abc');
  assert.equal(receivedMeta?.sentenceIdx, -1);
  assert.equal(receivedMeta?.audioClockMs, 0);
  assert.equal(receivedMeta?.emotionEvents?.length, 1);

  assert.equal(receivedVisual?.turnId, 'turn_abc');
  assert.equal(receivedVisual?.sentenceIdx, 0);
  assert.equal(receivedVisual?.audioClockMs, 0);
  assert.equal(receivedVisual?.emotionEvents?.length, 2);
  assert.equal(receivedVisual?.emotionEvents?.[1]?.offsetMs, 400);

  client.disconnect();
  console.log('audioClockSync.check.ts OK');
}

void run();
