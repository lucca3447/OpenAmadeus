import assert from 'node:assert/strict';
import { encodePcm16Wav } from '../speechDsp.ts';
import { PcmCaptureBuffer } from './pcmCaptureBuffer.ts';
import {
  VoiceDuplexClient,
  WS_MAX_BINARY_CHUNK_BYTES,
  resolveVoiceWsUrl,
  type VoiceBackchannelEvent,
} from './voiceDuplexClient.ts';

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
  // 1. URL derivation
  assert.equal(resolveVoiceWsUrl('http://127.0.0.1:8000'), 'ws://127.0.0.1:8000/api/voice/ws');
  assert.equal(resolveVoiceWsUrl('https://127.0.0.1:8443/'), 'wss://127.0.0.1:8443/api/voice/ws');

  // 2. Binary chunking <= 32KB + vad.silence -> turn.decision + backchannel
  const sockets: MockWebSocket[] = [];
  const client = new VoiceDuplexClient('http://127.0.0.1:8000', () => {
    const s = new MockWebSocket();
    sockets.push(s);
    return s as unknown as WebSocket;
  });

  const backchannels: VoiceBackchannelEvent[] = [];
  client.setBackchannelListener((ev) => backchannels.push(ev));
  client.connect();
  const sock = sockets[0];
  sock.emitOpen();
  assert.equal(client.isConnected(), true);

  // Oversized 70KB buffer must be split into <= 32KB chunks
  client.sendVadSpeech(1);
  client.sendAudioFrame(new Uint8Array(70_000));
  const binaryFrames = sock.sent.filter((x): x is Uint8Array => x instanceof Uint8Array);
  assert.equal(binaryFrames.length, 3);
  for (const frame of binaryFrames) {
    assert.ok(frame.byteLength <= WS_MAX_BINARY_CHUNK_BYTES);
  }

  const decPromise = client.sendVadSilence(1, 780, 1200, 500);
  sock.emitJson({
    type: 'turn.decision',
    turnSeq: 1,
    complete: false,
    probability: 0.38,
    backend: 'smart_turn_onnx',
    threshold: 0.64,
    mediaCalibrated: true,
    recommendedHoldMs: 950,
  });
  sock.emitJson({
    type: 'avatar.backchannel',
    turnSeq: 1,
    action: 'nod',
    intensity: 0.75,
    durationMs: 420,
  });
  const dec = await decPromise;
  assert.ok(dec && dec.complete === false && dec.recommendedHoldMs === 950 && dec.mediaCalibrated === true);
  assert.equal(backchannels.length, 1);
  assert.equal(backchannels[0].action, 'nod');

  // 3. Stale turnSeq isolation after barge_in
  const streamedSentences: string[] = [];
  const { sttPromise, streamPromise } = client.commitTurn(2, {
    sttOnly: false,
    lang: 'en',
    chatRequest: { sessionId: 's1', lang: 'en' },
    handlers: {
      onSentence: (txt) => streamedSentences.push(txt),
    },
  });
  sock.emitJson({ type: 'stt.final', turnSeq: 2, text: 'Hello world' });
  const sttEv = await sttPromise;
  assert.equal(sttEv?.text, 'Hello world');

  // Barge-in increments latestTurnSeq; late sentence from turnSeq=2 must be ignored
  const sentBarge = client.sendBargeIn({
    turnSeq: 2,
    turnId: 'turn_2',
    sessionId: 's1',
    playedText: 'Hi',
  });
  assert.equal(sentBarge, true);
  assert.equal(await streamPromise, false);
  sock.emitJson({ type: 'chat.event', turnSeq: 2, event: { event: 'sentence', text: 'LATE GHOST', index: 0 } });
  assert.equal(streamedSentences.length, 0);

  // 4. Clean disconnect resolves pending commit with null (enabling HTTP fallback)
  const pendingAfterDrop = client.commitTurn(5, { sttOnly: true, lang: 'pt' });
  sock.close();
  assert.equal(client.isConnected(), false);
  assert.equal(client.isTurnSeeded(5), false);
  assert.equal(await pendingAfterDrop.sttPromise, null);

  // 5. End-to-end PCM16LE byte parity: HTTP WAV payload vs WS vad.speech + pre-roll/onset seed + live frames
  const paritySockets: MockWebSocket[] = [];
  const parityClient = new VoiceDuplexClient('http://127.0.0.1:8000', () => {
    const s = new MockWebSocket();
    paritySockets.push(s);
    return s as unknown as WebSocket;
  });
  parityClient.connect();
  const psock = paritySockets[0];
  psock.emitOpen();

  const pcmBuf = new PcmCaptureBuffer();
  const makeSineFrame = (frameIdx: number, amp: number): Float32Array => {
    const f = new Float32Array(512);
    for (let i = 0; i < 512; i++) {
      f[i] = Math.sin((frameIdx * 512 + i) * 0.08) * amp;
    }
    return f;
  };

  // Pre-roll (19 frames = 608ms, capped at 9600 samples) — NOT sent to WS yet
  for (let i = 0; i < 19; i++) {
    pcmBuf.appendFrame(makeSineFrame(i, 0.02), false);
  }
  assert.equal(psock.sent.length, 0);

  // Onset before minHoldMs (3 frames = 96ms, including out-of-range values to verify [-1, 1] clamping)
  for (let i = 19; i < 22; i++) {
    const f = makeSineFrame(i, i === 20 ? 1.4 : 0.45);
    pcmBuf.appendFrame(f, true);
  }
  assert.equal(psock.sent.length, 0);

  // minHoldMs reached: send vad.speech + flush promoted pre-roll + onset chunks in strict order
  const seedChunks = pcmBuf.promoteAndSnapshotSpeechChunks();
  assert.equal(parityClient.sendVadSpeech(10, seedChunks), true);
  assert.equal(parityClient.isTurnSeeded(10), true);
  assert.equal(typeof psock.sent[0], 'string');
  assert.equal(JSON.parse(psock.sent[0] as string).type, 'vad.speech');

  // Active speech (10 frames) + micro-pause (4 low-energy frames) + more speech (6 frames) + silence tail (24 frames)
  for (let i = 22; i < 66; i++) {
    const amp = i < 32 ? 0.6 : i < 36 ? 0.005 : i < 42 ? 0.5 : 0.0;
    const chunk = pcmBuf.appendFrame(makeSineFrame(i, amp), true);
    assert.ok(chunk !== null);
    // Also exercise non-zero byteOffset Int16Array subarray view on one frame
    if (i === 25) {
      const padded = new Int16Array(chunk.length + 17);
      padded.set(chunk, 17);
      const sub = padded.subarray(17, 17 + chunk.length);
      assert.equal(parityClient.sendAudioFrame(sub), true);
    } else {
      assert.equal(parityClient.sendAudioFrame(chunk), true);
    }
  }

  // Reassemble WS binary payload sent BEFORE turn.commit
  const wsBinFrames = psock.sent.filter((x): x is Uint8Array => x instanceof Uint8Array);
  assert.ok(wsBinFrames.length > 0);
  for (const frame of wsBinFrames) {
    assert.ok(frame.byteLength <= WS_MAX_BINARY_CHUNK_BYTES);
  }
  const wsTotalBytes = wsBinFrames.reduce((acc, f) => acc + f.byteLength, 0);
  const wsBytes = new Uint8Array(wsTotalBytes);
  let off = 0;
  for (const f of wsBinFrames) {
    wsBytes.set(new Uint8Array(f.buffer, f.byteOffset, f.byteLength), off);
    off += f.byteLength;
  }

  // Compare against HTTP WAV PCM16LE payload (44-byte RIFF header stripped)
  const { chunks: httpChunks, sampleCount: httpSamples } = pcmBuf.takeUtterance();
  const wavBlob = encodePcm16Wav(httpChunks, httpSamples, 16000);
  const wavBytes = new Uint8Array(await wavBlob.arrayBuffer());
  const httpPcmBytes = wavBytes.subarray(44);

  assert.equal(wsBytes.byteLength, httpPcmBytes.byteLength);
  assert.deepEqual(wsBytes, httpPcmBytes);

  // Mid-utterance drop clears seededTurnSeq even if socket later reconnects
  psock.close();
  assert.equal(parityClient.isTurnSeeded(10), false);
  parityClient.disconnect();

  // Wake Word standby & wake.triggered protocol + session.configured/reconnect auto-resync
  const wakeSockets: MockWebSocket[] = [];
  const wakeClient = new VoiceDuplexClient('http://127.0.0.1:8000', () => {
    const s = new MockWebSocket();
    wakeSockets.push(s);
    return s as unknown as WebSocket;
  });
  let triggeredKeyword = '';
  wakeClient.setWakeTriggeredListener((ev) => {
    triggeredKeyword = ev.keyword;
  });
  wakeClient.connect();
  const wsock = wakeSockets[0];
  wsock.emitOpen();
  assert.equal(wakeClient.isLocalKwsActive(), false);

  // Calling setWakeStandby(true) before session.configured arrives remembers desire and auto-sends on config
  assert.equal(wakeClient.setWakeStandby(true), false);
  wsock.emitJson({
    type: 'session.configured',
    ok: true,
    wakeWord: { available: true, active: true, standby: false, backend: 'sherpa_kws', activePhrases: ['amadeus', 'kurisu'] },
  });
  assert.equal(wakeClient.isLocalKwsActive(), true);
  assert.equal(JSON.parse(wsock.sent[0] as string).type, 'wake.standby');
  assert.equal(JSON.parse(wsock.sent[0] as string).active, true);

  // Server re-config reporting standby=false forces automatic re-assertion of wake.standby: true
  wsock.emitJson({
    type: 'session.configured',
    ok: true,
    wakeWord: { available: true, active: true, standby: false, backend: 'sherpa_kws', activePhrases: ['amadeus', 'kurisu'] },
  });
  assert.equal(JSON.parse(wsock.sent[1] as string).type, 'wake.standby');
  assert.equal(JSON.parse(wsock.sent[1] as string).active, true);

  const standbyPcm = new Int16Array(512).fill(1200);
  assert.equal(wakeClient.sendWakeStandbyFrame(standbyPcm), true);
  assert.ok(wsock.sent[2] instanceof Uint8Array);

  wsock.emitJson({
    type: 'wake.triggered',
    keyword: 'AMADEUS',
    rawPhrase: 'amadeus',
    backend: 'sherpa_kws',
    windowSec: 15,
    mediaCalibrated: false,
  });
  assert.equal(triggeredKeyword, 'AMADEUS');
  // Post-wake turn still seeds pre-roll cleanly
  assert.equal(wakeClient.sendVadSpeech(11, [standbyPcm]), true);
  assert.equal(wakeClient.isTurnSeeded(11), true);
  wakeClient.disconnect();

  client.disconnect();
  console.log('voiceDuplexClient.check.ts OK');
}

void run();
