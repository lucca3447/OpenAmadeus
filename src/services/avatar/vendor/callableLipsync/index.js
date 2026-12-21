// Vendored from callabledev/callable-lipsync v0.5.0 (commit 08a9b3c6e31ee67f2362f2c4afc4666133f44c82)
// License: Apache-2.0 (see ./LICENSE in this directory)
// Modification notice (Apache-2.0 Section 4(b)): default `loader()` replaced with a fail-closed guard
// so no implicit network `fetch` or `node:fs` calls exist; callers must pass an explicit local `load` callback.
//
// callable-lipsync: 16 kHz speech in, FLAME 2023 Open frames out at 25 fps. Runs on onnxruntime-web, in a page, a worker or Node.
import { Engine } from './engine.js';
export { Engine };
export { Arkit } from './arkit.js';

export const VERSION = '0.5.0';
export const SAMPLE_RATE = 16000, FPS = 25, FRAME = 640;
// what the 118 numbers of a frame are: [first, one past the last]. Rotations are axis-angle, in radians.
export const LAYOUT = { expression: [0, 100], chest: [100, 103], jaw: [103, 106], neck: [106, 109], leftEye: [109, 112], rightEye: [112, 115], travel: [115, 118] };
// seconds of audio ahead of a frame -> the engine's settings; `ready`: frames after a frame's own start until it is computed
export const AHEAD = { 0.64: { known: 12, wait: 4, ready: 16 }, 0.48: { known: 8, wait: 4, ready: 12 }, 0.32: { known: 4, wait: 4, ready: 8 }, 0.16: { known: 0, wait: 4, ready: 5 }, 0.08: { known: -2, wait: 2, ready: 3 }, 0: { known: -4, wait: 0, ready: 1 } };

// Fail-closed: require an explicit local `load(name) => Promise<ArrayBuffer>` callback (Model Hub local route).
export async function loader() {
  throw new Error('callable-lipsync (vendored): pass an explicit local { load } callback');
}

export class LipSync {
  static async load(ort, { model = 'tiny', base = null, load = null, session = null, ...settings } = {}) {
    const m = new LipSync(); m.engine = await Engine.create(ort, load || await loader(model, base), session ? { session } : {}); m.nano = m.engine.nano; m.ahead = 0.64; m.expressiveness = 2; m.reset(settings); return m;
  }
  reset({ ahead = this.ahead, seed = null, expressiveness = this.expressiveness } = {}) {
    if (this.nano) ahead = 0.16; const mode = AHEAD[ahead]; if (!mode) throw new Error('callable-lipsync: ahead must be one of ' + Object.keys(AHEAD).join(', '));
    this.ahead = +ahead; this.expressiveness = expressiveness; this.delayFrames = mode.ready; this.seed = seed ?? (Math.random() * 2 ** 31) | 0; this.samples = 0;
    this.engine.reset({ known: mode.known, wait: mode.wait, guide: expressiveness, seed: this.seed });
  }
  async process(samples) { this.samples += samples.length; this.engine.push(samples); return (await this.engine.step()).map(f => f.data); }
  async flush() { const want = Math.floor(this.samples / FRAME) - this.engine.out; if (want <= 0) return []; return (await this.process(new Float32Array((this.delayFrames + 12) * FRAME))).slice(0, want); }
}
