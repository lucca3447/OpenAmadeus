import type { Live2DCoreModel } from './types.ts';

interface PhysicsNormalization {
  Position: { Minimum: number; Default: number; Maximum: number };
  Angle: { Minimum: number; Default: number; Maximum: number };
}

interface PhysicsInputDef {
  Source: { Target: string; Id: string };
  Weight: number;
  Type: 'X' | 'Y' | 'Angle';
  Reflect: boolean;
}

interface PhysicsOutputDef {
  Destination: { Target: string; Id: string };
  VertexIndex: number;
  Scale: number;
  Weight: number;
  Type: 'X' | 'Y' | 'Angle';
  Reflect: boolean;
}

interface PhysicsVertexDef {
  Position: { X: number; Y: number };
  Mobility: number;
  Delay: number;
  Acceleration: number;
  Radius: number;
}

interface PhysicsSettingDef {
  Id: string;
  Input: PhysicsInputDef[];
  Output: PhysicsOutputDef[];
  Vertices: PhysicsVertexDef[];
  Normalization: PhysicsNormalization;
}

interface PhysicsJson {
  Version?: number;
  Meta?: {
    EffectiveForces?: {
      Gravity?: { X: number; Y: number };
      Wind?: { X: number; Y: number };
    };
    Fps?: number;
  };
  PhysicsSettings?: PhysicsSettingDef[];
}

interface ParticleState {
  x: number;
  y: number;
  lastX: number;
  lastY: number;
  vx: number;
  vy: number;
  forceX: number;
  forceY: number;
  mobility: number;
  delay: number;
  acceleration: number;
  radius: number;
}

interface RigRuntime {
  def: PhysicsSettingDef;
  particles: ParticleState[];
  inputParamIdx: number[];
  outputParamIdx: number[];
  prevOutputs: Float32Array;
  currOutputs: Float32Array;
}

function normalizeValue(
  value: number,
  min: number,
  max: number,
  def: number,
  normMin: number,
  normMax: number,
  normDef: number,
  reflect: boolean,
): number {
  const clamped = value < min ? min : value > max ? max : value;
  const maxVal = max - def;
  const minVal = min - def;
  let result = normDef;
  if (clamped >= def && Math.abs(maxVal) > 1e-6) {
    result = normDef + ((clamped - def) / maxVal) * (normMax - normDef);
  } else if (clamped < def && Math.abs(minVal) > 1e-6) {
    result = normDef + ((clamped - def) / minVal) * (normMin - normDef);
  }
  return reflect ? -result : result;
}

/**
 * Clean-room Live2D `.physics3.json` 2D pendulum chain evaluator (AGPL-3.0-or-later).
 * Runs a fixed-timestep accumulator at the `.physics3.json` declared `Meta.Fps` (e.g. 30 Hz)
 * with linear output interpolation so hair/tie/coat physics never accelerates on 60+ Hz displays.
 */
export class CubismPhysicsEvaluator {
  private readonly rigs: RigRuntime[] = [];
  private readonly gravityX: number;
  private readonly gravityY: number;
  private readonly windX: number;
  private readonly windY: number;
  private readonly fps: number;
  private readonly fixedDt: number;
  private accumulator = 0;

  constructor(jsonText: string, paramIndexMap: Map<string, number>) {
    const parsed = JSON.parse(jsonText) as PhysicsJson;
    const forces = parsed.Meta?.EffectiveForces;
    this.gravityX = forces?.Gravity?.X ?? 0;
    this.gravityY = forces?.Gravity?.Y ?? -1;
    this.windX = forces?.Wind?.X ?? 0;
    this.windY = forces?.Wind?.Y ?? 0;
    const declaredFps = parsed.Meta?.Fps;
    this.fps =
      typeof declaredFps === 'number' && Number.isFinite(declaredFps) && declaredFps > 0
        ? Math.min(240, Math.max(1, declaredFps))
        : 30;
    this.fixedDt = 1 / this.fps;

    const settings = Array.isArray(parsed.PhysicsSettings) ? parsed.PhysicsSettings : [];
    for (let i = 0; i < settings.length; i++) {
      const def = settings[i];
      if (!def || !Array.isArray(def.Vertices) || def.Vertices.length < 2) continue;
      const particles: ParticleState[] = def.Vertices.map((v) => ({
        x: v.Position?.X ?? 0,
        y: v.Position?.Y ?? 0,
        lastX: v.Position?.X ?? 0,
        lastY: v.Position?.Y ?? 0,
        vx: 0,
        vy: 0,
        forceX: 0,
        forceY: 0,
        mobility: Number.isFinite(v.Mobility) ? v.Mobility : 1,
        delay: Math.max(0.01, Number.isFinite(v.Delay) ? v.Delay : 1),
        acceleration: Number.isFinite(v.Acceleration) ? v.Acceleration : 1,
        radius: Math.max(0, Number.isFinite(v.Radius) ? v.Radius : 0),
      }));
      const inputParamIdx = (def.Input || []).map((inp) => paramIndexMap.get(inp.Source?.Id) ?? -1);
      const outputParamIdx = (def.Output || []).map((out) => paramIndexMap.get(out.Destination?.Id) ?? -1);
      const outLen = (def.Output || []).length;
      this.rigs.push({
        def,
        particles,
        inputParamIdx,
        outputParamIdx,
        prevOutputs: new Float32Array(outLen),
        currOutputs: new Float32Array(outLen),
      });
    }
  }

  get rigCount(): number {
    return this.rigs.length;
  }

  get targetFps(): number {
    return this.fps;
  }

  private stepFixed(model: Live2DCoreModel): void {
    const params = model.parameters;

    for (let r = 0; r < this.rigs.length; r++) {
      const rig = this.rigs[r];
      const { def, particles, inputParamIdx, outputParamIdx, prevOutputs, currOutputs } = rig;
      prevOutputs.set(currOutputs);

      const norm = def.Normalization;
      const posNorm = norm?.Position ?? { Minimum: -10, Default: 0, Maximum: 10 };
      const angNorm = norm?.Angle ?? { Minimum: -10, Default: 0, Maximum: 10 };

      let totalTransX = 0;
      let totalTransY = 0;
      let totalAngleDeg = 0;

      // 1. Accumulate normalized inputs
      const inputs = def.Input || [];
      for (let i = 0; i < inputs.length; i++) {
        const idx = inputParamIdx[i];
        if (idx < 0) continue;
        const inp = inputs[i];
        const weight = (inp.Weight ?? 0) * 0.01;
        if (weight === 0) continue;
        const val = params.values[idx];
        const min = params.minimumValues[idx];
        const max = params.maximumValues[idx];
        const defVal = params.defaultValues[idx];
        if (inp.Type === 'Angle') {
          totalAngleDeg +=
            normalizeValue(val, min, max, defVal, angNorm.Minimum, angNorm.Maximum, angNorm.Default, Boolean(inp.Reflect)) *
            weight;
        } else {
          const n = normalizeValue(
            val,
            min,
            max,
            defVal,
            posNorm.Minimum,
            posNorm.Maximum,
            posNorm.Default,
            Boolean(inp.Reflect),
          );
          if (inp.Type === 'X') totalTransX += n * weight;
          else totalTransY += n * weight;
        }
      }

      // 2. Integrate pendulum chain at exact Meta.Fps step (downward resting vector = -Gravity = (0, +1))
      const rad = (totalAngleDeg * Math.PI) / 180;
      const cosA = Math.cos(rad);
      const sinA = Math.sin(rad);

      particles[0].x = totalTransX;
      particles[0].y = totalTransY;

      const totalForceX = -this.gravityX * cosA + this.gravityY * sinA + this.windX;
      const totalForceY = -this.gravityX * sinA - this.gravityY * cosA + this.windY;

      for (let i = 1; i < particles.length; i++) {
        const prev = particles[i - 1];
        const cur = particles[i];
        cur.forceX = totalForceX * cur.acceleration;
        cur.forceY = totalForceY * cur.acceleration;
        cur.lastX = cur.x;
        cur.lastY = cur.y;

        // At fixedDt = 1 / fps, delayFactor equals cur.delay (rate-invariant across all display refresh rates)
        const delayFactor = cur.delay;
        const step = delayFactor * delayFactor;
        cur.x += cur.vx * delayFactor + cur.forceX * step * 0.01;
        cur.y += cur.vy * delayFactor + cur.forceY * step * 0.01;

        // Enforce pendulum radius constraint from previous particle
        let dx = cur.x - prev.x;
        let dy = cur.y - prev.y;
        const dist = Math.hypot(dx, dy);
        if (dist > 1e-6) {
          dx /= dist;
          dy /= dist;
        } else {
          dx = 0;
          dy = 1;
        }
        cur.x = prev.x + dx * cur.radius;
        cur.y = prev.y + dy * cur.radius;

        cur.vx = ((cur.x - cur.lastX) / Math.max(0.01, delayFactor)) * cur.mobility;
        cur.vy = ((cur.y - cur.lastY) / Math.max(0.01, delayFactor)) * cur.mobility;
      }

      // 3. Snapshot rig outputs for smooth render-rate interpolation
      const outputs = def.Output || [];
      for (let i = 0; i < outputs.length; i++) {
        const idx = outputParamIdx[i];
        if (idx < 0) continue;
        const out = outputs[i];
        const vIdx = out.VertexIndex;
        if (vIdx < 1 || vIdx >= particles.length) continue;

        const pCur = particles[vIdx];
        const pPrev = particles[vIdx - 1];
        let rawOut = 0;
        if (out.Type === 'Angle') {
          const dx = pCur.x - pPrev.x;
          const dy = pCur.y - pPrev.y;
          // Angle relative to downward resting vector (0, 1)
          rawOut = Math.atan2(dx, Math.abs(dy) < 1e-5 ? 1e-5 : dy);
        } else if (out.Type === 'X') {
          rawOut = pCur.x - pPrev.x;
        } else {
          rawOut = pCur.y - pPrev.y;
        }

        if (out.Reflect) rawOut = -rawOut;
        currOutputs[i] = rawOut * (out.Scale ?? 1);
      }
    }
  }

  evaluate(model: Live2DCoreModel, rawDt: number): void {
    const dt = Math.min(0.05, Math.max(0, Number.isFinite(rawDt) ? rawDt : 0));
    this.accumulator = Math.min(this.accumulator + dt, this.fixedDt * 4);

    // Epsilon tolerates IEEE-754 accumulation (e.g. 2 * (1/60) vs 1/30)
    const eps = 1e-7;
    while (this.accumulator + eps >= this.fixedDt) {
      this.stepFixed(model);
      this.accumulator = Math.max(0, this.accumulator - this.fixedDt);
    }

    const alpha = Math.min(1, Math.max(0, this.accumulator / this.fixedDt));
    const params = model.parameters;

    for (let r = 0; r < this.rigs.length; r++) {
      const rig = this.rigs[r];
      const outputs = rig.def.Output || [];
      for (let i = 0; i < outputs.length; i++) {
        const idx = rig.outputParamIdx[i];
        if (idx < 0) continue;
        const out = outputs[i];
        const interp = rig.prevOutputs[i] + (rig.currOutputs[i] - rig.prevOutputs[i]) * alpha;
        const weight = Math.min(1, Math.max(0, (out.Weight ?? 100) * 0.01));
        const min = params.minimumValues[idx];
        const max = params.maximumValues[idx];
        const nextVal = params.values[idx] * (1 - weight) + interp * weight;
        params.values[idx] = nextVal < min ? min : nextVal > max ? max : nextVal;
      }
    }
  }
}
