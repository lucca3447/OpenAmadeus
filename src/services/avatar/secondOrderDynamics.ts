import { clampRange } from './types.ts';
import type { Vec3Like } from './vrmRaycastZones.ts';

export interface SecondOrderParams {
  readonly f: number;
  readonly z: number;
  readonly r: number;
}

/** Staggered hierarchical frequency/damping presets for Living 3D Body (eyes/head lead, extremities trail). */
export const LIVING_BODY_DYNAMICS_PRESETS = {
  head: { f: 4.2, z: 0.88, r: 0.35 },
  neck: { f: 3.3, z: 0.90, r: 0.15 },
  clavicle: { f: 2.7, z: 0.90, r: 0.10 },
  armTarget: { f: 2.4, z: 0.86, r: 0.20 },
  torso: { f: 2.1, z: 0.94, r: 0.0 },
  wrist: { f: 1.9, z: 0.84, r: -0.10 },
  fingers: { f: 3.6, z: 0.92, r: 0.0 },
} as const satisfies Record<string, SecondOrderParams>;

/**
 * Pole-clamped, sub-stepped Second-Order Dynamics integrator (f, z, r).
 * Guarantees unconditional stability on variable dt (<= 0.05 s) and near-invariant
 * settling time (t90) across 30, 60, and 120 FPS.
 *
 * - `f` (Hz): natural frequency (responsiveness)
 * - `z`: damping ratio (0..1 underdamped, 1 critically damped, >1 overdamped)
 * - `r`: initial response (0 smooth, >0 anticipation/overshoot, <0 anticipation dip)
 */
export class SecondOrderDynamics {
  private readonly k1: number;
  private readonly k2: number;
  private readonly k3: number;
  private readonly tCrit: number;

  private xp: number;
  private y: number;
  private yd: number;

  constructor(f: number, z: number, r: number, x0 = 0) {
    const safeF = Math.max(0.1, Number.isFinite(f) ? f : 2.0);
    const safeZ = Math.max(0.05, Number.isFinite(z) ? z : 1.0);
    const safeR = Number.isFinite(r) ? r : 0;

    this.k1 = safeZ / (Math.PI * safeF);
    this.k2 = 1 / (4 * Math.PI * Math.PI * safeF * safeF);
    this.k3 = (safeR * safeZ) / (2 * Math.PI * safeF);
    const stabilityCrit = 0.8 * (Math.sqrt(4 * this.k2 + this.k1 * this.k1) - this.k1);
    this.tCrit = Math.max(1e-3, Math.min(1 / 120, stabilityCrit));

    const init = Number.isFinite(x0) ? x0 : 0;
    this.xp = init;
    this.y = init;
    this.yd = 0;
  }

  reset(x0 = 0): void {
    const init = Number.isFinite(x0) ? x0 : 0;
    this.xp = init;
    this.y = init;
    this.yd = 0;
  }

  getValue(): number {
    return this.y;
  }

  step(rawDtSec: number, x: number, xd?: number): number {
    const dt = clampRange(rawDtSec, 0, 0.05);
    const target = Number.isFinite(x) ? x : this.xp;
    if (dt <= 1e-6) {
      return this.y;
    }

    const vel = xd !== undefined && Number.isFinite(xd) ? xd : (target - this.xp) / dt;
    this.xp = target;

    const substeps = Math.min(6, Math.max(1, Math.ceil(dt / this.tCrit)));
    const subDt = dt / substeps;
    const k2Stable = Math.max(
      this.k2,
      (subDt * subDt) * 0.5 + (subDt * this.k1) * 0.5,
      subDt * this.k1,
    );

    for (let i = 0; i < substeps; i++) {
      this.y += subDt * this.yd;
      this.yd += (subDt * (target + this.k3 * vel - this.y - this.k1 * this.yd)) / k2Stable;
    }

    if (!Number.isFinite(this.y) || !Number.isFinite(this.yd)) {
      this.y = target;
      this.yd = 0;
    }
    return this.y;
  }
}

/**
 * 3-axis pole-clamped SecondOrderDynamics wrapper (zero-GC when `out` is provided).
 * Inherits strict `dt <= 0.05 s` clamping per axis for Alt-Tab / tab-resume safety.
 */
export class SecondOrderVec3 {
  private readonly dx: SecondOrderDynamics;
  private readonly dy: SecondOrderDynamics;
  private readonly dz: SecondOrderDynamics;

  constructor(f: number, z: number, r: number, init?: Vec3Like) {
    this.dx = new SecondOrderDynamics(f, z, r, init?.x ?? 0);
    this.dy = new SecondOrderDynamics(f, z, r, init?.y ?? 0);
    this.dz = new SecondOrderDynamics(f, z, r, init?.z ?? 0);
  }

  reset(v?: Vec3Like): void {
    this.dx.reset(v?.x ?? 0);
    this.dy.reset(v?.y ?? 0);
    this.dz.reset(v?.z ?? 0);
  }

  getValue(out?: Vec3Like): Vec3Like {
    const res = out ?? { x: 0, y: 0, z: 0 };
    res.x = this.dx.getValue();
    res.y = this.dy.getValue();
    res.z = this.dz.getValue();
    return res;
  }

  step(rawDtSec: number, target: Vec3Like, out?: Vec3Like): Vec3Like {
    const res = out ?? { x: 0, y: 0, z: 0 };
    res.x = this.dx.step(rawDtSec, target.x);
    res.y = this.dy.step(rawDtSec, target.y);
    res.z = this.dz.step(rawDtSec, target.z);
    return res;
  }
}
