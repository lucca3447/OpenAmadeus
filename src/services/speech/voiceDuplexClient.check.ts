import assert from 'node:assert/strict';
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
  assert.equal(await pendingAfterDrop.sttPromise, null);

  client.disconnect();
  console.log('voiceDuplexClient.check.ts OK');
}

void run();
