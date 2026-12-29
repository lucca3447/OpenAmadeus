import { clampRange } from './types.ts';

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
