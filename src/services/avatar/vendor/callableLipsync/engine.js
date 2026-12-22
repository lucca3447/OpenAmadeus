// callable-lipsync as a stream: 16 kHz audio in, FLAME 2023 Open frames out at 25 fps
// (118 numbers: 100 expression, 3 chest rotation, 3 jaw, 3 neck, 6 eyes, 3 travel in m).
// Runs the model's ONNX graphs with onnxruntime (web or node); works in a page, a worker or Node.
//
// Audio ahead of a frame: the lips use `wait` frames of it (4 = 0.16 s, the model's full view; fewer: silence stands
// in for the rest), the head `known` frames more past that (12 = 0.64 s in all; 8, 4, 0; -4 with wait 0 = none).
// `quiet` (default on): after 0.4 s without sound the mouth is eased to the model's closed pose (meta.closed), and released as sound returns.
// `floor`: the level of a faint noise added to the audio (1e-4 = -80 dB; 0 = none), so that long digital silence reads as a quiet room.
// Every block of the network keeps its past outputs, so a new 40 ms of audio costs one frame of each block.
const FRAME = 640, LOUD = 1e-5, HOLD = 10;          // samples a frame; the mean square of a frame with sound in it (-50 dB); frames after the last sound before the mouth is eased shut
function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

export class Engine {
  static async create(ort, load, options = {}) {
    const e = new Engine(); e.ort = ort; e.meta = JSON.parse(new TextDecoder().decode(await load('meta.json'))); e.s = {}; e.bytes = 0;
    for (const n of e.meta.graphs) { const b = await load(n + '.onnx'); e.bytes += b.byteLength; e.s[n] = await ort.InferenceSession.create(new Uint8Array(b), options.session || {}); }
    e.nano = e.meta.kind === 'nano';          // the small model: face, jaw and the head's rotation straight from the audio; no draws, no chest, eyes or blinks; always 0.16 s of audio ahead
    if (!e.nano) { const tb = await load('tables.bin'), T = e.meta.tables; e.dig = new Float32Array(tb, T.dig.offset, T.dig.shape[0] * T.dig.shape[1]); e.template = new Float32Array(tb, T.template.offset, T.template.shape[0] * T.template.shape[1]); }
    e.layers = []; let src = 'e'; e.meta.trunk.forEach((b, i) => { e.layers.push({ name: 't' + i, src, ...b }); src = 't' + i; }); e.hName = src; e.meta.slow.forEach((b, i) => { e.layers.push({ name: 's' + i, src, ...b }); src = 's' + i; }); e.sName = src;
    e.zero = new Float32Array(e.meta.width); e.reset({}); return e;
  }
  reset({ known = 12, wait = 4, guide = 2, temp = 1, blinkTemp = 1, smooth = 0.75, seed = 1, hop = null, record = false, floor = 1e-4, quiet = true } = {}) {
    const m = this.meta; if (this.nano) { wait = m.future; known = 0; hop = 1; } Object.assign(this, { known, wait, guide, temp, blinkTemp, smooth, record, floor, quiet }); this.en = []; this.en0 = 0; this.enAcc = 0; this.enN = 0; this.lastLoud = -1e9; this.gate = 0; this.hiss = rng(0x5bd1e995);          // the noise floor is the same on every run: the lips do not depend on the seed
    this.hop = hop || (wait === m.future && known >= m.stride ? m.stride : 1); this.rand = rng(seed); this.blinkRand = rng(seed ^ 0x9e3779b9);          // blinks draw from their own sequence, so the motion does not depend on how the audio was cut into chunks
    this.audio = new Float32Array(1 << 16); this.a0 = 0; this.an = 0;          // samples [a0, an) are held
    this.col = { e: [] }; this.n = { e: 0 }; for (const l of this.layers) { this.col[l.name] = []; this.n[l.name] = 0; }          // each block's outputs per frame, final up to n
    this.naux = 0; this.aux = []; this.nface = 0; this.face = [];
    if (!this.nano) { this.ha = new Float32Array(2 * m.ahid); this.hb = new Float32Array(2 * m.ahid); this.hx = new Float32Array(4 * m.hid); } this.blinkLast = 0; this.blinkStart = -1;
    this.nb = 0; this.q = []; this.pose = []; this.y1 = null; this.y2 = null; this.out = 0;
    this.ms = { lips: 0, heads: 0, tokens: 0, frames: 0, calls: 0 }; this.log = { digits: [], probs: [], blinks: [], face: [] };
  }
  push(x) {
    if (this.an - this.a0 + x.length > this.audio.length) { const from = Math.max(this.a0, this.an - 16 * FRAME); let n = this.audio.length; while (n < this.an - from + x.length) n *= 2; const b = new Float32Array(n); b.set(this.audio.subarray(from - this.a0, this.an - this.a0)); this.audio = b; this.a0 = from; }
    const o = this.an - this.a0, a = this.audio, g = 2 * this.floor, r = this.hiss; this.an += x.length;
    for (let i = 0; i < x.length; i++) { this.enAcc += x[i] * x[i]; if (++this.enN === FRAME) { this.en.push(this.enAcc / FRAME > LOUD); this.enAcc = 0; this.enN = 0; } }          // per frame: is there sound (over -50 dB); en[k - en0] is frame k's
    if (this.en.length > 4096) { const cut = Math.min(this.en.length - 1024, (this.nano ? this.out : this.nface) - HOLD - 1 - this.en0); if (cut > 0) { this.en.splice(0, cut); this.en0 += cut; } }          // a long stream: drop what the silence gate no longer reads
    if (g) for (let i = 0; i < x.length; i++) a[o + i] = x[i] + g * (r() + r() + r() - 1.5); else a.set(x, o);          // a noise floor (-80 dB): exact digital silence is something the model never heard, and after 2.5 s of it the lips drift open
  }
  t(data, dims) { return new this.ort.Tensor('float32', data, dims); }
  async run(name, feeds) { this.ms.calls++; return this.s[name].run(feeds); }
  window(f0, f1, end) {          // audio of frames [f0, f1), zeros before the stream and from sample `end` on
    const x = new Float32Array((f1 - f0) * FRAME), a = Math.max(f0 * FRAME, this.a0, 0), b = Math.min(f1 * FRAME, end, this.an); if (b > a) x.set(this.audio.subarray(a - this.a0, b - this.a0), a - f0 * FRAME); return x;
  }
  async fe(f0, f1, end) {          // the vectors into the trunk for frames [f0, f1) -> rows
    const w = this.meta.width, x = this.window(f0 - 2, f1, end), r = (await this.run('fe', { audio: this.t(x, [1, x.length]) })).e.data, o = []; for (let i = f0; i < f1; i++) o.push(r.slice((i - f0 + 2) * w, (i - f0 + 3) * w)); return o;
  }
  async blockCols(l, frames, get) {          // block l at `frames` from its input's columns
    const w = this.meta.width, N = frames.length, x = new Float32Array(N * w * 3);
    for (let i = 0; i < N; i++) { const t = frames[i], taps = l.ahead ? [t - l.d, t, t + l.d] : [t - 2 * l.d, t - l.d, t]; for (let k = 0; k < 3; k++) { const c = await get(l.src, taps[k]); for (let j = 0; j < w; j++) x[(i * w + j) * 3 + k] = c[j]; } }
    const y = (await this.run(l.name, { x: this.t(x, [N, w, 3]) })).y.data, o = []; for (let i = 0; i < N; i++) o.push(y.slice(i * w, (i + 1) * w)); return o;
  }
  async final(nE) {          // everything the audio up to frame nE (exclusive) settles for good
    if (nE > this.n.e) { (await this.fe(this.n.e, nE, nE * FRAME)).forEach((c, i) => { this.col.e[this.n.e + i] = c; }); this.n.e = nE; }
    const get = async (name, t) => (t < 0 ? this.zero : this.col[name][t]);
    for (const l of this.layers) { const lim = this.n[l.src] - (l.ahead ? l.d : 0); if (lim > this.n[l.name]) { const fr = []; for (let t = this.n[l.name]; t < lim; t++) fr.push(t); (await this.blockCols(l, fr, get)).forEach((c, i) => { this.col[l.name][fr[i]] = c; }); this.n[l.name] = lim; } }
  }
  async spec(f) {          // frame f's features [h, s] from audio up to frame f + wait only, silence after it
    const nE = f + this.wait + 1, lim = { e: nE }, sc = { e: [] }; for (const l of this.layers) { lim[l.name] = lim[l.src] - (l.ahead ? l.d : 0); sc[l.name] = []; }
    (await this.fe(nE, f + this.meta.future + 1, nE * FRAME)).forEach((c, i) => { sc.e[nE + i] = c; });
    const get = async (name, t) => { if (t < 0) return this.zero; if (t < lim[name]) return this.col[name][t]; if (!sc[name][t]) sc[name][t] = (await this.blockCols(this.layers.find(l => l.name === name), [t], get))[0]; return sc[name][t]; };
    return [await get(this.hName, f), await get(this.sName, f)];
  }
  async faces(H) {          // output frames [nface, nface + H): face, upper face, blinks
    const m = this.meta, w = m.width, hs = new Float32Array(H * w), fh = new Float32Array(2 * w * H);
    for (let i = 0; i < H; i++) { const t = this.nface + i, [h, s] = this.wait === m.future ? [this.col[this.hName][t], this.col[this.sName][t]] : await this.spec(t); hs.set(h, i * w); for (let c = 0; c < w; c++) { fh[c * H + i] = h[c]; fh[(w + c) * H + i] = s[c]; } }
    const fc = new Float32Array((await this.run('face', { h: this.t(hs, [H, w]) })).face.data), closed = this.meta.closed;
    for (let i = 0; i < H; i++) {          // no sound for a while (as far as this frame may hear): the mouth eases to the model's own closed pose. Left alone it drifts half open in long silences
      const tt = this.nface + i, upto = Math.min(this.en0 + this.en.length - 1, tt + this.wait); for (let k = Math.max(this.en0, tt - HOLD); k <= upto; k++) if (this.en[k - this.en0]) this.lastLoud = Math.max(this.lastLoud, k);
      const silent = this.lastLoud < tt - HOLD; this.gate = silent ? this.gate + 0.2 * (1 - this.gate) : this.gate * 0.45; const gt = this.quiet && closed ? this.gate : 0;
      if (this.record) this.log.face.push(Array.from(fc.subarray(i * 101, i * 101 + 101)));
      if (gt > 1e-3) for (let c = 0; c < 101; c++) fc[i * 101 + c] += gt * (closed[c] - fc[i * 101 + c]);
    }
    const hd = await this.run('head', { f: this.t(fh, [1, 2 * w, H]) }), B = m.blink, Z = m.Z, z = new Float32Array(hd.z.data);
    for (let i = 0; i < H; i++) {
      const tt = this.nface + i, bucket = Math.min(Math.floor((tt - this.blinkLast) / 5), B.since - 1), p = 1 / (1 + Math.exp(-hd.blink.data[i * B.since + bucket] / this.blinkTemp));
      if ((tt - this.blinkLast >= B.gap || this.blinkStart < 0) && this.blinkRand() < p) { this.blinkStart = tt; this.blinkLast = tt + 1; if (this.record) this.log.blinks.push(tt); }
      if (this.blinkStart >= 0 && tt - this.blinkStart < B.len) for (let k = 0; k < Z; k++) z[i * Z + k] += this.template[(tt - this.blinkStart) * Z + k];
    }
    const o = await this.run('open', { face: this.t(fc, [H, 101]), z: this.t(z, [H, Z]) });
    for (let i = 0; i < H; i++) this.face[this.nface + i] = { expr: o.expr.data.slice(i * 100, i * 100 + 100), jaw: o.jaw.data.slice(i * 3, i * 3 + 3) };
    this.nface += H;
  }
  async sides() {          // what the audio sides say for the frames whose features are final
    const m = this.meta, w = m.width, a = this.naux, b = this.n[this.sName], H = b - a, fw = new Float32Array(2 * w * (H + 4));          // their first convolution reads 4 frames back (zeros before the stream)
    for (let i = 0; i < H + 4; i++) { const t = a - 4 + i; if (t < 0) continue; const h = this.col[this.hName][t], s = this.col[this.sName][t]; for (let c = 0; c < w; c++) { fw[c * (H + 4) + i] = h[c]; fw[(w + c) * (H + 4) + i] = s[c]; } }
    const au = await this.run('aud', { f: this.t(fw, [1, 2 * w, H + 4]), ha: this.t(this.ha, [2, 1, m.ahid]), hb: this.t(this.hb, [2, 1, m.ahid]) }); this.ha = au.ha2.data; this.hb = au.hb2.data;
    for (let i = 0; i < H; i++) this.aux[a + i] = au.aux.data.slice(i * 34, i * 34 + 34); this.naux = b;
  }
  async block() {          // the pose of frames [nb * stride, (nb + 1) * stride)
    const m = this.meta, S = m.stride, K = S + m.look, i0 = this.nb * S, v = new Float32Array(35 * K);
    for (let k = 0; k < K; k++) { if (k - S >= this.known) continue; v[34 * K + k] = 1; const a = this.aux[i0 - S + k]; if (a) for (let c = 0; c < 34; c++) v[c * K + k] = a[c]; }
    const bank = Math.min(Math.max(Math.floor((m.look - this.known + 3) / 4), 0), m.bank - 1), c = (await this.run('ctx', { v: this.t(v, [1, 35 * K]) })).c.data.slice(bank * m.hid, (bank + 1) * m.hid);
    const D = m.dim, n = this.q.length, q1 = n ? this.q[n - 1] : new Float32Array(D), q2 = n > 1 ? this.q[n - 2] : q1;
    const g = await this.run('gru', { c: this.t(c, [1, m.hid]), q1: this.t(q1, [1, D]), q2: this.t(q2, [1, D]), first: this.t(new Float32Array([n ? 0 : 1]), [1]), hx: this.t(this.hx, [2, 2, m.hid]) });
    this.hx = g.hx2.data; const h = new Float32Array(g.h.data), q = new Float32Array(D), dg = [], pr = [];
    for (let d = 0; d < D; d++) {
      const p = (await this.run('digit', { h: this.t(h, [2, m.hid]), d: new this.ort.Tensor('int64', BigInt64Array.from([BigInt(d)]), []), guide: this.t(new Float32Array([this.guide]), []), temp: this.t(new Float32Array([this.temp]), []) })).p.data;
      let u = this.rand(), t = 0, acc = 0; for (; t < m.levels[d] - 1; t++) { acc += p[t]; if (u < acc) break; }
      const row = (d * m.Lm + t) * m.hid; for (let k = 0; k < m.hid; k++) { h[k] += this.dig[row + k]; h[m.hid + k] += this.dig[row + k]; }
      q[d] = (t - m.half[d]) / m.half[d]; if (this.record) { dg.push(t); pr.push(Array.from(p)); }
    }
    if (this.record) { this.log.digits.push(dg); this.log.probs.push(pr); }
    this.q.push(q); if (this.q.length > m.dec_blocks) this.q.shift(); const N = this.q.length, qw = new Float32Array(N * D); this.q.forEach((x, j) => qw.set(x, j * D));
    const pose = (await this.run('vqdec', { q: this.t(qw, [1, N, D]) })).pose.data, body = [0, 1, 2, 12, 13, 14];
    for (let j = 0; j < S; j++) {
      const p = pose.slice(j * 15, j * 15 + 15);
      if (this.smooth < 1) { if (!this.y1) { this.y1 = body.map(b => p[b]); this.y2 = this.y1.slice(); } body.forEach((b, k) => { this.y1[k] += this.smooth * (p[b] - this.y1[k]); this.y2[k] += this.smooth * (this.y1[k] - this.y2[k]); p[b] = this.y2[k]; }); }
      this.pose[i0 + j] = p;
    }
    this.nb++;
  }
  mute(tt) {          // the silence gate's value for frame tt (frames in order)
    const upto = Math.min(this.en0 + this.en.length - 1, tt + this.wait); for (let k = Math.max(this.en0, tt - HOLD); k <= upto; k++) if (this.en[k - this.en0]) this.lastLoud = Math.max(this.lastLoud, k);
    this.gate = this.lastLoud < tt - HOLD ? this.gate + 0.2 * (1 - this.gate) : this.gate * 0.45; return this.quiet && this.meta.closed ? this.gate : 0;
  }
  async stepNano() {
    const m = this.meta, w = m.width, done = [], have = Math.floor(this.an / FRAME), t0 = performance.now(); if (have > this.n.e) await this.final(have);
    for (let lim = Math.min(this.n[this.hName], this.n[this.sName]); this.out < lim;) {
      const H = Math.min(8, lim - this.out), h = new Float32Array(H * w), s = new Float32Array(H * w); for (let i = 0; i < H; i++) { h.set(this.col[this.hName][this.out + i], i * w); s.set(this.col[this.sName][this.out + i], i * w); }
      const o = await this.run('out', { h: this.t(h, [H, w]), s: this.t(s, [H, w]) }), closed = m.closed;
      for (let i = 0; i < H; i++) {
        const d = new Float32Array(118), fc = new Float32Array(103); fc.set(o.expr.data.subarray(i * 100, i * 100 + 100)); fc.set(o.jaw.data.subarray(i * 3, i * 3 + 3), 100); if (this.record) this.log.face.push(Array.from(fc));
        const gt = this.mute(this.out); if (gt > 1e-3) for (let c = 0; c < 103; c++) fc[c] += gt * (closed[c] - fc[c]);
        d.set(fc.subarray(0, 100)); d.set(fc.subarray(100, 103), 103); d.set(o.rot.data.subarray(i * 3, i * 3 + 3), 106);          // the head's rotation goes on the neck
        done.push({ index: this.out, data: d }); const old = this.out - 160; if (old >= 0) for (const k in this.col) delete this.col[k][old]; this.out++; this.ms.frames++;
      }
    }
    this.ms.lips += performance.now() - t0; return done;
  }
  // Runs whatever the audio pushed so far allows; returns the new frames [{index, data}] in order.
  async step() {
    if (this.nano) return this.stepNano();
    const m = this.meta, S = m.stride, done = [], have = Math.floor(this.an / FRAME); let t0 = performance.now();
    const nE = this.hop > 1 ? Math.floor((have - m.future) / this.hop) * this.hop + m.future : have;
    if (nE > this.n.e) await this.final(nE);
    const H = Math.min(nE - this.wait, this.wait === m.future ? this.n[this.sName] : 1e9) - this.nface; if (H > 0) for (let i = 0; i < H; i += 8) await this.faces(Math.min(8, H - i));
    this.ms.lips += performance.now() - t0; t0 = performance.now();
    if (this.n[this.sName] > this.naux) await this.sides();
    this.ms.heads += performance.now() - t0; t0 = performance.now();
    while (this.nb * S < this.nface && this.naux >= this.nb * S + this.known) await this.block();
    this.ms.tokens += performance.now() - t0;
    while (this.out < this.nface && this.out < this.nb * S) {
      const fr = this.face[this.out], p = this.pose[this.out], d = new Float32Array(118); d.set(fr.expr); d.set(p.subarray(0, 3), 100); d.set(fr.jaw, 103); d.set(p.subarray(3, 15), 106);
      done.push({ index: this.out, data: d }); delete this.face[this.out]; delete this.pose[this.out]; const old = this.out - 160; if (old >= 0) { delete this.aux[old]; for (const k in this.col) delete this.col[k][old]; } this.out++; this.ms.frames++;
    }
    return done;
  }
}
