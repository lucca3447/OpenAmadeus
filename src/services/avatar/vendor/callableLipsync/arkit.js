// Frames as ARKit blendshape weights.
//
//   import { LipSync, Arkit } from 'callable-lipsync';
//   const arkit = await Arkit.load({ model: 'tiny', base: '/models/arkit/' });   // in Node, leave `base` out
//   const weights = arkit.convert(frame);      // Float32Array(51), each 0..1, in the order of arkit.names
//
// The weights are the ones that make ARKit rigs' faces do what the frame's face does. The converter was fitted on
// several ARKit rigs: on each it knows where 21 points of the face go for every shape (the lips' middles, two inner-lip
// points towards each corner, the corners, the chin, both eyelids, three points along each brow). It puts the same
// points on the frame's face and solves for the weights that move them the same way on those rigs (exactly: the
// problem has one answer, so the Python package gives the same weights). The eight eyeLook weights come from the eyes'
// rotation. The head, neck and chest rotations and the travel are not blendshapes: apply those to your rig's bones
// from the frame itself.
const MOUTH_PTS = ['ULi', 'LLi', 'ULo', 'LLo', 'CL', 'CR', 'CH', 'UL', 'LL', 'UR', 'LR'];
const EYE_PTS = ['ULl', 'LLl', 'ULr', 'LLr', 'BIl', 'BMl', 'BOl', 'BIr', 'BMr', 'BOr'];
const LIDS = ['ULl', 'LLl', 'ULr', 'LLr'];

function rotation(x, y, z, R) {          // axis-angle -> row-major 3x3
  const t = Math.hypot(x, y, z); if (t < 1e-9) { R[0] = 1; R[1] = -z; R[2] = y; R[3] = z; R[4] = 1; R[5] = -x; R[6] = -y; R[7] = x; R[8] = 1; return R; }
  const kx = x / t, ky = y / t, kz = z / t, c = Math.cos(t), s = Math.sin(t), v = 1 - c;
  R[0] = c + kx * kx * v; R[1] = kx * ky * v - kz * s; R[2] = kx * kz * v + ky * s; R[3] = ky * kx * v + kz * s; R[4] = c + ky * ky * v; R[5] = ky * kz * v - kx * s; R[6] = kz * kx * v - ky * s; R[7] = kz * ky * v + kx * s; R[8] = c + kz * kz * v; return R;
}

// One of the two solves: the weights in 0..1 that minimise w.H.w / 2 - b.w with b = G f, exactly (an active-set solve,
// started from which weights sat at 0 or 1 in the last frame; the answer does not depend on the start).
class Box {
  constructor(H, G, m, nf) { this.H = H; this.G = G; this.m = m; this.nf = nf; this.b = new Float64Array(m); this.w = new Float64Array(m); this.z = new Float64Array(m); this.lo = new Uint8Array(m).fill(1); this.hi = new Uint8Array(m); this.L = new Float64Array(m * m); this.rhs = new Float64Array(m); }
  solve(f) {
    const { H, G, b, w, z, lo, hi, m, nf, L, rhs } = this, tol = 1e-9, ix = [];
    for (let a = 0; a < m; a++) { let s = 0; for (let k = 0; k < nf; k++) s += G[a * nf + k] * f[k]; b[a] = s; }
    for (let i = 0; i < m; i++) w[i] = hi[i] ? 1 : 0;          // the free weights start at 0, as in Python: never from a last frame's NaN
    for (let it = 0; it < 20 * m; it++) {
      for (;;) {          // the best weights with the bound ones held; walk towards them until none leaves 0..1
        ix.length = 0; for (let i = 0; i < m; i++) if (!lo[i] && !hi[i]) ix.push(i); const q = ix.length; if (!q) break;
        for (let a = 0; a < q; a++) { let s = b[ix[a]]; for (let j = 0; j < m; j++) if (lo[j] || hi[j]) s -= H[ix[a] * m + j] * w[j]; rhs[a] = s; }
        for (let a = 0; a < q; a++) for (let c = 0; c <= a; c++) { let s = H[ix[a] * m + ix[c]]; for (let k = 0; k < c; k++) s -= L[a * m + k] * L[c * m + k]; L[a * m + c] = a === c ? Math.sqrt(s) : s / L[c * m + c]; }          // Cholesky
        for (let a = 0; a < q; a++) { let s = rhs[a]; for (let k = 0; k < a; k++) s -= L[a * m + k] * rhs[k]; rhs[a] = s / L[a * m + a]; }
        for (let a = q - 1; a >= 0; a--) { let s = rhs[a]; for (let k = a + 1; k < q; k++) s -= L[k * m + a] * rhs[k]; rhs[a] = s / L[a * m + a]; }
        let step = Infinity, any = false; for (let a = 0; a < q; a++) { const i = ix[a], t = rhs[a]; z[i] = t; if (t < -tol) { any = true; step = Math.min(step, w[i] / Math.max(w[i] - t, 1e-300)); } else if (t > 1 + tol) { any = true; step = Math.min(step, (1 - w[i]) / Math.max(t - w[i], 1e-300)); } }
        if (!any) { for (let a = 0; a < q; a++) w[ix[a]] = z[ix[a]]; break; }
        step = Math.max(0, step);
        for (let a = 0; a < q; a++) { const i = ix[a], t = z[i], s = t < -tol ? w[i] / Math.max(w[i] - t, 1e-300) : t > 1 + tol ? (1 - w[i]) / Math.max(t - w[i], 1e-300) : Infinity; w[i] += step * (t - w[i]); if (s <= step + 1e-12) { if (t < 0) { lo[i] = 1; w[i] = 0; } else { hi[i] = 1; w[i] = 1; } } }
      }
      let k = -1, worst = 1e-10; for (let i = 0; i < m; i++) { if (!lo[i] && !hi[i]) continue; let g = -b[i]; for (let j = 0; j < m; j++) g += H[i * m + j] * w[j]; const bad = lo[i] ? -g : g; if (bad > worst) { worst = bad; k = i; } }          // a bound weight that would rather move inward
      if (k < 0) break; lo[k] = hi[k] = 0;
    }
    return w;
  }
}

export class Arkit {
  // options: model 'tiny' or 'nano' (whose resting face the weights are measured from) or rest (your own frame of 118,
  // whose eyes then count as open);
  // base: URL of the folder with arkit.json and arkit.bin (browser); load: your own (name) => ArrayBuffer;
  // lookRange: the eye rotation, in radians, that counts as an eyeLook weight of 1
  static async load({ model = 'tiny', base = null, load = null, ...options } = {}) {
    if (!load) { const { loader } = await import('./index.js'); load = await loader('arkit', base); }
    const meta = JSON.parse(new TextDecoder().decode(await load('arkit.json'))); return new Arkit(meta, await load('arkit.bin'), { model, ...options });
  }
  constructor(meta, buf, { model = 'tiny', rest = null, lookRange = 0.5 } = {}) {
    const d = {}; for (const [k, a] of Object.entries(meta.arrays)) { const n = a.shape.reduce((x, y) => x * y, 1); d[k] = Float64Array.from(new Float32Array(buf, a.offset, n)); }
    Object.assign(this, d); this.names = meta.names; this.index = Object.fromEntries(this.names.map((n, i) => [n, i])); this.lookRange = lookRange;
    this.rest = Float64Array.from(rest || meta.rest[model]); this.np = meta.points.length; this.pt = Object.fromEntries(meta.points.map((n, i) => [n, i]));
    this.mouth = meta.mouth; this.upper = meta.upper; this.offset = rest ? new Float64Array(meta.eye_offset.tiny.length) : Float64Array.from(meta.eye_offset[model]); this.e = meta.eye_unit;
    this.v = new Float64Array(this.np * 3); this.R = new Float64Array(9); this.r = Float64Array.from(this.points(this.rest));
    const r = this.r, cl = 3 * this.pt.CL, cr = 3 * this.pt.CR; this.s = 50 / Math.hypot(r[cl] - r[cr], r[cl + 1] - r[cr + 1], r[cl + 2] - r[cr + 2]);          // mm on a 50 mm mouth, per metre
    this.fm = new Float64Array(3 * MOUTH_PTS.length + 3); this.fu = new Float64Array(3 * EYE_PTS.length + 2);
    this.bm = new Box(this.mouth_H, this.mouth_G, this.mouth.length, this.fm.length); this.bu = new Box(this.upper_H, this.upper_G, this.upper.length, this.fu.length); this.out = new Float32Array(this.names.length);
  }
  points(f) {          // a frame -> the 21 points, flat (x, y, z each), the head still
    const U = this.np, v = this.v, E = this.expr, R = rotation(f[103], f[104], f[105], this.R), PD = this.jaw_dirs, JE = this.jaw_joint_expr, n3 = U * 3; v.set(this.template); let jx = this.jaw_joint[0], jy = this.jaw_joint[1], jz = this.jaw_joint[2];
    for (let i = 0; i < 100; i++) { const c = f[i]; if (c === 0) continue; const o = i * n3; for (let k = 0; k < n3; k++) v[k] += c * E[o + k]; jx += c * JE[3 * i]; jy += c * JE[3 * i + 1]; jz += c * JE[3 * i + 2]; }
    for (let p = 0; p < 9; p++) { const c = R[p] - (p % 4 === 0 ? 1 : 0); if (c === 0) continue; const o = p * n3; for (let k = 0; k < n3; k++) v[k] += c * PD[o + k]; }
    for (let u = 0; u < U; u++) { const w = this.jaw_weight[u]; if (w === 0) continue; const x = v[3 * u] - jx, y = v[3 * u + 1] - jy, z = v[3 * u + 2] - jz; v[3 * u] += w * (R[0] * x + R[1] * y + R[2] * z - x); v[3 * u + 1] += w * (R[3] * x + R[4] * y + R[5] * z - y); v[3 * u + 2] += w * (R[6] * x + R[7] * y + R[8] * z - z); }
    return v;
  }
  // A frame (118 numbers) -> its 51 weights. The returned array is reused by the next call: copy it to keep it.
  convert(f) {
    const v = this.points(f), r = this.r, pt = this.pt, fm = this.fm, fu = this.fu, s = this.s, e = this.e, out = this.out, dy = (k) => v[3 * pt[k] + 1] - r[3 * pt[k] + 1];
    MOUTH_PTS.forEach((k, i) => { for (let c = 0; c < 3; c++) fm[3 * i + c] = (v[3 * pt[k] + c] - r[3 * pt[k] + c]) * s; });
    const nm = 3 * MOUTH_PTS.length; fm[nm] = (dy('ULi') - dy('LLi')) * s; fm[nm + 1] = (dy('UL') - dy('LL')) * s; fm[nm + 2] = (dy('UR') - dy('LR')) * s;          // the inner lips' gaps: middle, towards each corner
    EYE_PTS.forEach((k, i) => { const sc = LIDS.includes(k) ? e : s; for (let c = 0; c < 3; c++) fu[3 * i + c] = (v[3 * pt[k] + c] - r[3 * pt[k] + c]) * sc - this.offset[3 * i + c]; });
    const ne = 3 * EYE_PTS.length; fu[ne] = (dy('ULl') - dy('LLl')) * e - this.offset[ne]; fu[ne + 1] = (dy('ULr') - dy('LLr')) * e - this.offset[ne + 1];          // the eyelid gaps, from the model's usual open eyes
    out.fill(0); const wm = this.bm.solve(fm), wu = this.bu.solve(fu);
    this.mouth.forEach((k, a) => { out[k] = Math.min(1, Math.max(0, wm[a])); }); this.upper.forEach((k, a) => { out[k] = Math.min(1, Math.max(0, wu[a])); });
    const R = this.lookRange, set = (name, x) => { out[this.index[name]] = Math.min(1, Math.max(0, x / R)); };          // +x is the face's left; turning about +x looks down, about +y towards the face's left
    set('eyeLookDownLeft', f[109]); set('eyeLookUpLeft', -f[109]); set('eyeLookOutLeft', f[110]); set('eyeLookInLeft', -f[110]);
    set('eyeLookDownRight', f[112]); set('eyeLookUpRight', -f[112]); set('eyeLookInRight', f[113]); set('eyeLookOutRight', -f[113]);
    return out;
  }
}
