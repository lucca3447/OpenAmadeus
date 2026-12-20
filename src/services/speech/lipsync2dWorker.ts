/// <reference lib="webworker" />
import * as ort from 'onnxruntime-web/wasm';
import {
  CausalLogMelExtractor,
  createInitialHysteresisState,
  LIPSYNC_CONV_CACHE_SHAPE,
  LIPSYNC_CONV_CACHE_SIZE,
  LIPSYNC_FRAME_DURATION_SEC,
  LIPSYNC_HIDDEN_STATE_SHAPE,
  LIPSYNC_N_MELS,
  mapLipSyncFrameWithHysteresis,
  normalizeSpeechRms,
  resampleTo16kMono,
  type LipSyncFrame,
  type LipSyncHysteresisState,
} from './lipsync2dDriver';

interface InitMsg {
  type: 'init';
  modelUrl: string;
}

interface ResetMsg {
  type: 'reset';
  seq: number;
}

interface ChunkMsg {
  type: 'chunk';
  seq: number;
  pcm: Float32Array;
  sampleRate: number;
  startTimeSec: number;
}

type WorkerRequest = InitMsg | ResetMsg | ChunkMsg;

const workerScope = self as unknown as {
  location: Location;
  onmessage: ((ev: MessageEvent<WorkerRequest>) => void) | null;
  postMessage: (msg: unknown) => void;
};

let session: ort.InferenceSession | null = null;
let activeSeq = 0;
let hState = new Float32Array(1);
let convCache = new Float32Array(LIPSYNC_CONV_CACHE_SIZE);
let hysteresis: LipSyncHysteresisState = createInitialHysteresisState();
const melExtractor = new CausalLogMelExtractor();

let pendingMelChunks: Float32Array[] = [];
let pendingMelFrames = 0;
let streamOriginSec: number | null = null;
let emittedFrames = 0;
let queueChain: Promise<void> = Promise.resolve();

function resetStreamingState(nextSeq: number): void {
  activeSeq = nextSeq;
  hState = new Float32Array(1);
  convCache = new Float32Array(LIPSYNC_CONV_CACHE_SIZE);
  hysteresis = createInitialHysteresisState();
  melExtractor.reset();
  pendingMelChunks = [];
  pendingMelFrames = 0;
  streamOriginSec = null;
  emittedFrames = 0;
}

async function initModel(modelUrl: string): Promise<void> {
  try {
    // Reuse onnxruntime-web WASM assets already staged in public/vad/ (zero extra npm deps)
    ort.env.wasm.wasmPaths = new URL('/vad/', workerScope.location.href).href;
    ort.env.wasm.numThreads = 1;

    const res = await fetch(modelUrl, { cache: 'no-cache' });
    if (!res.ok) {
      workerScope.postMessage({ type: 'unavailable', reason: `HTTP ${res.status}` });
      return;
    }
    const contentType = res.headers.get('content-type') || '';
    if (contentType.includes('text/html')) {
      workerScope.postMessage({ type: 'unavailable', reason: 'Unexpected HTML response' });
      return;
    }
    const bytes = new Uint8Array(await res.arrayBuffer());
    if (bytes.byteLength < 64) {
      workerScope.postMessage({ type: 'unavailable', reason: 'Empty ONNX payload' });
      return;
    }

    session = await ort.InferenceSession.create(bytes, {
      executionProviders: ['wasm'],
    });
    resetStreamingState(activeSeq);
    workerScope.postMessage({ type: 'ready' });
  } catch (err) {
    session = null;
    workerScope.postMessage({
      type: 'unavailable',
      reason: err instanceof Error ? err.message : String(err),
    });
  }
}

async function processChunk(msg: ChunkMsg): Promise<void> {
  if (!session || msg.seq !== activeSeq) return;

  if (streamOriginSec === null) {
    streamOriginSec = msg.startTimeSec;
  }

  const pcm16k = normalizeSpeechRms(resampleTo16kMono(msg.pcm, msg.sampleRate));
  const mel = melExtractor.pushSamples(pcm16k);
  if (mel.frames === 0) return;

  pendingMelChunks.push(mel.data);
  pendingMelFrames += mel.frames;

  // Streaming model consumes even multiples of 2 mel frames (20 ms -> 1 output frame at 50 Hz)
  const batchFrames = pendingMelFrames - (pendingMelFrames % 2);
  if (batchFrames < 2) return;

  const batchData = new Float32Array(batchFrames * LIPSYNC_N_MELS);
  let writePos = 0;
  let remaining = batchData.length;
  const leftover: Float32Array[] = [];

  for (const chunk of pendingMelChunks) {
    if (remaining <= 0) {
      leftover.push(chunk);
      continue;
    }
    if (chunk.length <= remaining) {
      batchData.set(chunk, writePos);
      writePos += chunk.length;
      remaining -= chunk.length;
    } else {
      batchData.set(chunk.subarray(0, remaining), writePos);
      leftover.push(chunk.subarray(remaining));
      writePos += remaining;
      remaining = 0;
    }
  }
  pendingMelChunks = leftover;
  pendingMelFrames -= batchFrames;

  const melInputName = session.inputNames.includes('mel_chunk')
    ? 'mel_chunk'
    : session.inputNames.includes('mel')
      ? 'mel'
      : session.inputNames[0];

  const feeds: Record<string, ort.Tensor> = {
    [melInputName]: new ort.Tensor('float32', batchData, [1, batchFrames, LIPSYNC_N_MELS]),
  };
  if (session.inputNames.includes('h_in')) {
    feeds.h_in = new ort.Tensor('float32', hState, [...LIPSYNC_HIDDEN_STATE_SHAPE]);
  }
  if (session.inputNames.includes('conv_cache_in')) {
    feeds.conv_cache_in = new ort.Tensor('float32', convCache, [...LIPSYNC_CONV_CACHE_SHAPE]);
  }

  const outputs = await session.run(feeds);
  if (msg.seq !== activeSeq) return;

  if (outputs.h_out?.data instanceof Float32Array) {
    hState = new Float32Array(outputs.h_out.data);
  }
  if (outputs.conv_cache_out?.data instanceof Float32Array) {
    convCache = new Float32Array(outputs.conv_cache_out.data);
  }

  const curvesTensor = outputs.mouth_curves;
  const rhubarbTensor = outputs.rhubarb9_logits;
  if (!curvesTensor) return;

  const curvesData = curvesTensor.data as Float32Array;
  const rhubarbData = (rhubarbTensor?.data as Float32Array | undefined) ?? null;
  const outFrames = Number(curvesTensor.dims[1] ?? 0);
  if (outFrames <= 0) return;

  const baseTime = streamOriginSec ?? msg.startTimeSec;
  const frames: LipSyncFrame[] = new Array(outFrames);
  for (let i = 0; i < outFrames; i++) {
    hysteresis = mapLipSyncFrameWithHysteresis(curvesData, i * 3, rhubarbData, i * 9, hysteresis);
    frames[i] = {
      timeSec: baseTime + (emittedFrames + i) * LIPSYNC_FRAME_DURATION_SEC,
      mouth: hysteresis.mouth,
      amplitude: hysteresis.amplitude,
    };
  }
  emittedFrames += outFrames;

  workerScope.postMessage({ type: 'frames', seq: msg.seq, frames });
}

workerScope.onmessage = (ev: MessageEvent<WorkerRequest>) => {
  const msg = ev.data;
  if (!msg) return;
  if (msg.type === 'init') {
    queueChain = queueChain.then(() => initModel(msg.modelUrl));
  } else if (msg.type === 'reset') {
    resetStreamingState(msg.seq);
  } else if (msg.type === 'chunk') {
    queueChain = queueChain.then(() => processChunk(msg)).catch(() => {});
  }
};
