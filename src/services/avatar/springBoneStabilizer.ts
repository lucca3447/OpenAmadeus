import type { MToonMaterial, VRM, VRMSpringBoneJoint, VRMSpringBoneManager } from '@pixiv/three-vrm';
import { clampRange } from './types.ts';

export const SPRING_MAX_DT_SEC = 0.05;
export const SPRING_TARGET_STEP_SEC = 1 / 60;
export const SPRING_MAX_SUBSTEPS = 3;

export interface SpringSubstepPlan {
  dtEff: number;
  steps: number;
  subDt: number;
}

interface JointGravityBaseline {
  joint: VRMSpringBoneJoint;
  dirX: number;
  dirY: number;
  dirZ: number;
  power: number;
}

/**
 * Computes a stutter-free sub-stepping plan guaranteeing `subDt <= 1/60 s` (max 3 substeps/frame)
 * across 24/30/60/120 FPS and frame spikes clamped to 50 ms.
 */
export function computeSpringSubsteps(rawDtSec: number): SpringSubstepPlan {
  const dtEff = clampRange(rawDtSec, 0, SPRING_MAX_DT_SEC);
  if (dtEff <= 1e-6) {
    return { dtEff: 0, steps: 0, subDt: 0 };
  }
  const steps = Math.min(SPRING_MAX_SUBSTEPS, Math.max(1, Math.ceil(dtEff / SPRING_TARGET_STEP_SEC)));
  return {
    dtEff,
    steps,
    subDt: dtEff / steps,
  };
}

/**
 * Stabilizes VRM SpringBones with 60 Hz fixed sub-stepping (<= 1/60s, max 3 substeps/frame),
 * subtle non-drifting ambient wind, and clean velocity reset after document.hidden (Alt-Tab).
 * Steps VRM subsystems in exact `@pixiv/three-vrm` v3.7.0 order without double-stepping SpringBones.
 */
export class SpringBoneStabilizer {
  private baselines: JointGravityBaseline[] = [];
  private lastSubsteps = 0;

  captureBaselines(vrm: VRM | null): void {
    this.baselines = [];
    const manager = vrm?.springBoneManager;
    if (!manager || !manager.joints) return;
    manager.joints.forEach((joint) => {
      const s = joint.settings;
      if (!s || !s.gravityDir) return;
      this.baselines.push({
        joint,
        dirX: s.gravityDir.x,
        dirY: s.gravityDir.y,
        dirZ: s.gravityDir.z,
        power: Number.isFinite(s.gravityPower) ? s.gravityPower : 0,
      });
    });
  }

  clear(): void {
    this.baselines = [];
    this.lastSubsteps = 0;
  }

  getLastSubsteps(): number {
    return this.lastSubsteps;
  }

  private applySubtleWind(timeSec: number, hairSway: number): void {
    if (this.baselines.length === 0) return;
    const windX = Math.sin(timeSec * 1.15) * 0.032 + clampRange(hairSway, -1, 1) * 0.018;
    const windZ = Math.cos(timeSec * 0.78) * 0.02;

    for (let i = 0; i < this.baselines.length; i++) {
      const b = this.baselines[i];
      const s = b.joint.settings;
      if (!s || !s.gravityDir) continue;
      // Preserve baseline vertical gravity and add subtle horizontal breeze without cumulative drift
      s.gravityDir.set(b.dirX + windX, b.dirY, b.dirZ + windZ).normalize();
      s.gravityPower = b.power;
    }
  }

  stepSpringBonesOnly(
    manager: VRMSpringBoneManager | null | undefined,
    rawDtSec: number,
    timeSec: number,
    hairSway = 0,
  ): SpringSubstepPlan {
    const plan = computeSpringSubsteps(rawDtSec);
    this.lastSubsteps = plan.steps;
    if (!manager || plan.steps === 0) return plan;

    this.applySubtleWind(timeSec, hairSway);
    for (let i = 0; i < plan.steps; i++) {
      manager.update(plan.subDt);
    }
    return plan;
  }

  /**
   * Advances VRM subsystems in exact VRMCore + VRM order:
   * humanoid -> lookAt -> expressionManager -> nodeConstraintManager -> sub-stepped springBoneManager -> materials.
   */
  stepVrmFrame(vrm: VRM, rawDtSec: number, timeSec: number, hairSway = 0): SpringSubstepPlan {
    const plan = computeSpringSubsteps(rawDtSec);
    this.lastSubsteps = plan.steps;
    const dtEff = plan.dtEff;

    vrm.humanoid?.update();
    if (vrm.lookAt) {
      vrm.lookAt.update(dtEff);
    }
    if (vrm.expressionManager) {
      vrm.expressionManager.update();
    }
    if (vrm.nodeConstraintManager) {
      vrm.nodeConstraintManager.update();
    }
    if (vrm.springBoneManager && plan.steps > 0) {
      this.applySubtleWind(timeSec, hairSway);
      for (let i = 0; i < plan.steps; i++) {
        vrm.springBoneManager.update(plan.subDt);
      }
    }
    if (vrm.materials) {
      for (let i = 0; i < vrm.materials.length; i++) {
        const mat = vrm.materials[i] as MToonMaterial & { update?: (d: number) => void };
        if (typeof mat.update === 'function') {
          mat.update(dtEff);
        }
      }
    }
    return plan;
  }

  /** Resets SpringBone tail velocities cleanly on return from `document.hidden` (Alt-Tab / minimize). */
  handleVisibilityResume(vrm: VRM | null): void {
    if (!vrm) return;
    vrm.springBoneManager?.reset();
  }
}
