import type { Live2DCoreModel } from './types.ts';

interface ExpressionParamDef {
  Id: string;
  Value: number;
  Blend?: 'Add' | 'Multiply' | 'Overwrite';
}

interface ExpressionJson {
  FadeInTime?: number;
  FadeOutTime?: number;
  Parameters?: ExpressionParamDef[];
}

interface ActiveExpression {
  name: string;
  params: ExpressionParamDef[];
  fadeIn: number;
  fadeOut: number;
  weight: number;
  fadingOut: boolean;
}

/** Clean-room `.exp3.json` cross-fading expression controller (Add / Multiply / Overwrite). */
export class CubismExpressionPlayer {
  private readonly library = new Map<string, ExpressionJson>();
  private active: ActiveExpression[] = [];

  constructor(expressions: ReadonlyArray<{ name: string; jsonText: string }>) {
    for (let i = 0; i < expressions.length; i++) {
      try {
        const parsed = JSON.parse(expressions[i].jsonText) as ExpressionJson;
        if (parsed && Array.isArray(parsed.Parameters)) {
          this.library.set(expressions[i].name, parsed);
        }
      } catch {
        // Skip malformed expression JSON gracefully
      }
    }
  }

  get names(): string[] {
    return Array.from(this.library.keys());
  }

  setExpression(name: string | null): void {
    for (let i = 0; i < this.active.length; i++) {
      this.active[i].fadingOut = true;
    }
    if (!name) return;
    const def = this.library.get(name);
    if (!def || !def.Parameters) return;
    this.active.push({
      name,
      params: def.Parameters,
      fadeIn: Math.max(0.05, def.FadeInTime ?? 0.35),
      fadeOut: Math.max(0.05, def.FadeOutTime ?? 0.35),
      weight: 0,
      fadingOut: false,
    });
  }

  apply(model: Live2DCoreModel, paramIndexMap: Map<string, number>, rawDt: number): void {
    const dt = Math.min(0.05, Math.max(0, rawDt));
    const params = model.parameters;

    for (let i = this.active.length - 1; i >= 0; i--) {
      const expr = this.active[i];
      if (expr.fadingOut) {
        expr.weight = Math.max(0, expr.weight - dt / expr.fadeOut);
        if (expr.weight <= 0.0001) {
          this.active.splice(i, 1);
          continue;
        }
      } else {
        expr.weight = Math.min(1, expr.weight + dt / expr.fadeIn);
      }

      const w = expr.weight;
      for (let p = 0; p < expr.params.length; p++) {
        const item = expr.params[p];
        const idx = paramIndexMap.get(item.Id);
        if (idx === undefined) continue;
        const cur = params.values[idx];
        const blend = item.Blend || 'Add';
        let next = cur;
        if (blend === 'Overwrite') {
          next = cur * (1 - w) + item.Value * w;
        } else if (blend === 'Multiply') {
          next = cur * (1 + (item.Value - 1) * w);
        } else {
          next = cur + item.Value * w;
        }
        const min = params.minimumValues[idx];
        const max = params.maximumValues[idx];
        params.values[idx] = next < min ? min : next > max ? max : next;
      }
    }
  }
}

interface MotionCurve {
  Target: 'Model' | 'Parameter' | 'PartOpacity' | string;
  Id: string;
  FadeInTime?: number;
  FadeOutTime?: number;
  Segments: number[];
}

interface MotionJson {
  Meta?: {
    Duration?: number;
    Fps?: number;
    Loop?: boolean;
    FadeInTime?: number;
    FadeOutTime?: number;
  };
  Curves?: MotionCurve[];
}

/**
 * Evaluates a single Cubism3 `.motion3.json` curve segment array at `timeSec`.
 * Segment encoding:
 * - Start: `[t0, v0]`
 * - Type `0` (Linear): `[0, t1, v1]`
 * - Type `1` (Bezier): `[1, cx1, cy1, cx2, cy2, t1, v1]`
 * - Type `2` (Stepped): `[2, t1, v1]`
 * - Type `3` (InverseStepped): `[3, t1, v1]`
 */
export function evaluateCubismMotionCurve(segments: readonly number[], timeSec: number): number {
  if (segments.length < 2) return 0;
  let t0 = segments[0];
  let v0 = segments[1];
  if (timeSec <= t0) return v0;

  let i = 2;
  while (i < segments.length) {
    const segType = segments[i++];
    if (segType === 0) {
      if (i + 1 >= segments.length) break;
      const t1 = segments[i++];
      const v1 = segments[i++];
      if (timeSec <= t1) {
        const span = t1 - t0;
        const u = span > 1e-6 ? (timeSec - t0) / span : 1;
        return v0 + (v1 - v0) * u;
      }
      t0 = t1;
      v0 = v1;
    } else if (segType === 1) {
      if (i + 5 >= segments.length) break;
      const cx1 = segments[i++];
      const cy1 = segments[i++];
      const cx2 = segments[i++];
      const cy2 = segments[i++];
      const t1 = segments[i++];
      const v1 = segments[i++];
      if (timeSec <= t1) {
        const span = t1 - t0;
        // Standard Cubism3 uniform-t cubic Bezier evaluation
        const u = span > 1e-6 ? Math.min(1, Math.max(0, (timeSec - t0) / span)) : 1;
        const inv = 1 - u;
        void cx1;
        void cx2;
        return (
          inv * inv * inv * v0 +
          3 * inv * inv * u * cy1 +
          3 * inv * u * u * cy2 +
          u * u * u * v1
        );
      }
      t0 = t1;
      v0 = v1;
    } else if (segType === 2) {
      if (i + 1 >= segments.length) break;
      const t1 = segments[i++];
      const v1 = segments[i++];
      if (timeSec < t1) return v0;
      t0 = t1;
      v0 = v1;
    } else if (segType === 3) {
      if (i + 1 >= segments.length) break;
      const t1 = segments[i++];
      const v1 = segments[i++];
      if (timeSec <= t1) return v1;
      t0 = t1;
      v0 = v1;
    } else {
      break;
    }
  }
  return v0;
}

interface PlayingMotion {
  group: string;
  motion: MotionJson;
  elapsed: number;
  duration: number;
  fadeIn: number;
  fadeOut: number;
  loop: boolean;
}

/** Clean-room `.motion3.json` player supporting parameter & part-opacity tracks with fade in/out. */
export class CubismMotionPlayer {
  private readonly groups = new Map<string, MotionJson[]>();
  private current: PlayingMotion | null = null;

  constructor(motions: ReadonlyArray<{ group: string; index: number; jsonText: string }>) {
    const sorted = [...motions].sort((a, b) => a.index - b.index);
    for (let i = 0; i < sorted.length; i++) {
      try {
        const parsed = JSON.parse(sorted[i].jsonText) as MotionJson;
        if (!parsed || !Array.isArray(parsed.Curves)) continue;
        const list = this.groups.get(sorted[i].group) ?? [];
        list.push(parsed);
        this.groups.set(sorted[i].group, list);
      } catch {
        // Ignore malformed motion JSON
      }
    }
  }

  get groupSummary(): Record<string, number> {
    const out: Record<string, number> = {};
    for (const [k, v] of this.groups.entries()) {
      out[k] = v.length;
    }
    return out;
  }

  play(group: string, index?: number, loop?: boolean): boolean {
    const list = this.groups.get(group);
    if (!list || list.length === 0) return false;
    const pickedIdx =
      typeof index === 'number' && index >= 0 && index < list.length
        ? index
        : Math.floor(Math.random() * list.length);
    const motion = list[pickedIdx];
    const duration = Math.max(0.1, motion.Meta?.Duration ?? 2.0);
    this.current = {
      group,
      motion,
      elapsed: 0,
      duration,
      fadeIn: Math.max(0.05, motion.Meta?.FadeInTime ?? 0.3),
      fadeOut: Math.max(0.05, motion.Meta?.FadeOutTime ?? 0.3),
      loop: loop ?? Boolean(motion.Meta?.Loop),
    };
    return true;
  }

  isPlaying(): boolean {
    return this.current !== null;
  }

  apply(
    model: Live2DCoreModel,
    paramIndexMap: Map<string, number>,
    partIndexMap: Map<string, number>,
    rawDt: number,
  ): void {
    const active = this.current;
    if (!active) return;

    const dt = Math.min(0.05, Math.max(0, rawDt));
    active.elapsed += dt;

    let sampleTime = active.elapsed;
    let weight = 1;

    if (active.loop) {
      sampleTime = active.elapsed % active.duration;
      if (active.elapsed < active.fadeIn) {
        weight = active.elapsed / active.fadeIn;
      }
    } else {
      if (active.elapsed >= active.duration) {
        this.current = null;
        return;
      }
      if (active.elapsed < active.fadeIn) {
        weight = active.elapsed / active.fadeIn;
      } else if (active.duration - active.elapsed < active.fadeOut) {
        weight = Math.max(0, (active.duration - active.elapsed) / active.fadeOut);
      }
    }

    const curves = active.motion.Curves || [];
    const params = model.parameters;
    const parts = model.parts;

    for (let i = 0; i < curves.length; i++) {
      const curve = curves[i];
      if (!curve.Segments || curve.Segments.length < 2) continue;
      const val = evaluateCubismMotionCurve(curve.Segments, sampleTime);
      if (curve.Target === 'Parameter') {
        const idx = paramIndexMap.get(curve.Id);
        if (idx === undefined) continue;
        const next = params.values[idx] * (1 - weight) + val * weight;
        const min = params.minimumValues[idx];
        const max = params.maximumValues[idx];
        params.values[idx] = next < min ? min : next > max ? max : next;
      } else if (curve.Target === 'PartOpacity') {
        const idx = partIndexMap.get(curve.Id);
        if (idx === undefined) continue;
        parts.opacities[idx] = Math.min(1, Math.max(0, val));
      }
    }
  }
}

interface PosePartDef {
  Id: string;
  Link?: string[];
}

interface PoseJson {
  FadeInTime?: number;
  Groups?: PosePartDef[][];
}

/** Clean-room `.pose3.json` part-opacity exclusivity controller. */
export class CubismPoseController {
  private readonly groups: Array<Array<{ idx: number; linkIdx: number[] }>> = [];
  private readonly fadeIn: number;

  constructor(jsonText: string, partIndexMap: Map<string, number>) {
    const parsed = JSON.parse(jsonText) as PoseJson;
    this.fadeIn = Math.max(0.05, parsed.FadeInTime ?? 0.35);
    const rawGroups = Array.isArray(parsed.Groups) ? parsed.Groups : [];
    for (let g = 0; g < rawGroups.length; g++) {
      const group = rawGroups[g];
      if (!Array.isArray(group) || group.length === 0) continue;
      const resolved: Array<{ idx: number; linkIdx: number[] }> = [];
      for (let i = 0; i < group.length; i++) {
        const idx = partIndexMap.get(group[i]?.Id);
        if (idx === undefined) continue;
        const linkIdx = (group[i].Link || [])
          .map((lid) => partIndexMap.get(lid))
          .filter((v): v is number => v !== undefined);
        resolved.push({ idx, linkIdx });
      }
      if (resolved.length > 0) this.groups.push(resolved);
    }
  }

  apply(model: Live2DCoreModel, rawDt: number): void {
    const dt = Math.min(0.05, Math.max(0, rawDt));
    const opacities = model.parts.opacities;
    const step = dt / this.fadeIn;

    for (let g = 0; g < this.groups.length; g++) {
      const group = this.groups[g];
      let visibleIdx = 0;
      for (let i = 0; i < group.length; i++) {
        if (opacities[group[i].idx] > 0.001) {
          visibleIdx = i;
          break;
        }
      }
      for (let i = 0; i < group.length; i++) {
        const item = group[i];
        const nextOpacity =
          i === visibleIdx
            ? Math.min(1, opacities[item.idx] + step)
            : Math.max(0, opacities[item.idx] - step);
        opacities[item.idx] = nextOpacity;
        for (let l = 0; l < item.linkIdx.length; l++) {
          opacities[item.linkIdx[l]] = nextOpacity;
        }
      }
    }
  }
}
