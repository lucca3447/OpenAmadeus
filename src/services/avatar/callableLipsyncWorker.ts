/// <reference lib="webworker" />
import * as ort from 'onnxruntime-web/wasm';
import { Arkit, FPS, LipSync } from './vendor/callableLipsync/index.js';
import { resampleTo16kMono } from '../speech/lipsync2dDriver';
import {
  deriveMouthStateFromVisemes,
  deriveVisemesFromArkitMouth,
  filterSpeechArkitBlendshapes,
} from './speechToFaceFilters';
import type { SpeechToFaceFrame } from './types';

interface InitMsg {
  type: 'init';
  modelBaseUrl: string;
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

type WorkerInbound = InitMsg | ResetMsg | ChunkMsg;

const FRAME_DURATION_SEC = 1 / FPS; // 40 ms @ 25 fps

let lipSync: LipSync | null = null;
let arkit: Arkit | null = null;
let activeSeq = 0;
let streamOriginSec: number | null = null;
let emittedFrameCount = 0;
let pendingChain: Promise<void> = Promise.resolve();

function createStrictLocalLoader(baseUrl: string, subdir: string) {
  const cleanBase = baseUrl.replace(/\/+$/, '');
  return async (name: string): Promise<ArrayBuffer> => {
    // Reject any path traversal or external URL; strictly fetch from local backend Model Hub route
    if (!/^[A-Za-z0-9._-]+$/.test(name)) {
      throw new Error(`Invalid model asset filename: ${name}`);
    }
    const resp = await fetch(`${cleanBase}/${subdir}/${name}`);
    if (!resp.ok) {
      throw new Error(`Model Hub asset fetch failed (${resp.status}): ${subdir}/${name}`);
    }
    return resp.arrayBuffer();
  };
}

async function initEngine(modelBaseUrl: string): Promise<void> {
  try {
    ort.env.wasm.wasmPaths = '/vad/';
    ort.env.wasm.numThreads = 1;

    const modelLoader = createStrictLocalLoader(modelBaseUrl, 'tiny');
    const arkitLoader = createStrictLocalLoader(modelBaseUrl, 'arkit');

    const [loadedSync, loadedArkit] = await Promise.all([
      LipSync.load(ort, {
        model: 'tiny',
        // 160 ms lookahead fits inside JITTER_BUFFER_SEC = 0.24 without inflating TTFA
        ahead: 0.16,
        load: modelLoader,
        session: { executionProviders: ['wasm'], graphOptimizationLevel: 'all' },
      }),
      Arkit.load({
        model: 'tiny',
        load: arkitLoader,
      }),
    ]);

    lipSync = loadedSync;
    arkit = loadedArkit;
    streamOriginSec = null;
    emittedFrameCount = 0;
    self.postMessage({ type: 'ready' });
  } catch (err) {
    lipSync = null;
    arkit = null;
    self.postMessage({
      type: 'unavailable',
      reason: err instanceof Error ? err.message : String(err),
    });
  }
}

function resetStream(seq: number): void {
  activeSeq = seq;
  streamOriginSec = null;
  emittedFrameCount = 0;
  if (lipSync) {
    try {
      lipSync.reset();
    } catch {}
  }
}

async function processChunk(msg: ChunkMsg): Promise<void> {
  if (!lipSync || !arkit || msg.seq !== activeSeq) return;
  if (!msg.pcm || msg.pcm.length === 0) return;

  const pcm16k = resampleTo16kMono(msg.pcm, msg.sampleRate, 16000);
  if (pcm16k.length === 0) return;

  if (streamOriginSec === null) {
    streamOriginSec = msg.startTimeSec;
    emittedFrameCount = 0;
  }

  const flameFrames = await lipSync.process(pcm16k);
  if (msg.seq !== activeSeq || flameFrames.length === 0) return;

  const outFrames: SpeechToFaceFrame[] = [];
  const names = arkit.names;

  for (let f = 0; f < flameFrames.length; f++) {
    const weights = arkit.convert(flameFrames[f]);
    const rawMap: Record<string, number> = {};
    for (let i = 0; i < names.length; i++) {
      rawMap[names[i]] = weights[i];
    }

    // Strict allowlist filter: mouth/jaw/lower-face only (never overwrites Layer 1/2 eyes/blinks/brows/head)
    const filteredArkit = filterSpeechArkitBlendshapes(rawMap);
    const visemes = deriveVisemesFromArkitMouth(filteredArkit);
    const jawOpen = filteredArkit?.jawOpen ?? 0;
    const { mouth, amplitude } = deriveMouthStateFromVisemes(visemes, jawOpen);

    const timeSec = streamOriginSec + emittedFrameCount * FRAME_DURATION_SEC;
    emittedFrameCount += 1;

    outFrames.push({
      timeSec,
      mouth,
      amplitude,
      visemes,
      arkit: filteredArkit,
      source: amplitude > 0.02 ? 'callable_lipsync' : 'silent',
    });
  }

  if (outFrames.length > 0 && msg.seq === activeSeq) {
    self.postMessage({ type: 'frames', seq: msg.seq, frames: outFrames });
  }
}

self.onmessage = (ev: MessageEvent<WorkerInbound>) => {
  const msg = ev.data;
  if (!msg) return;
  if (msg.type === 'init') {
    pendingChain = pendingChain.then(() => initEngine(msg.modelBaseUrl));
    return;
  }
  if (msg.type === 'reset') {
    resetStream(msg.seq);
    return;
  }
  if (msg.type === 'chunk') {
    pendingChain = pendingChain.then(() => processChunk(msg));
  }
};
