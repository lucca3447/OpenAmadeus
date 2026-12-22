import type { CameraFraming } from '../../../types/amadeus';
import type { TouchZone } from '../types.ts';

export type Live2DRuntimeKind = 'cubism_core' | 'purism_core';
export type Live2DExpressionLayer = 'base' | 'blush';

export interface Live2DHitRegion {
  /** HitArea name from .model3.json (or '__silhouette__' for general body bounds). */
  name: string;
  /** Mapped canonical TouchZone (or null for pure silhouette). */
  zone: TouchZone | null;
  /** Normalized canvas coordinates in [0, 1] (top-left origin). */
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface Live2DModelBundle {
  modelJsonText: string;
  mocBuffer: ArrayBuffer;
  textures: Array<{ name: string; buffer: ArrayBuffer; mimeType: string }>;
  physicsJsonText?: string | null;
  poseJsonText?: string | null;
  expressions: Array<{ name: string; jsonText: string }>;
  motions: Array<{
    group: string;
    index: number;
    name?: string;
    fadeInTime?: number;
    fadeOutTime?: number;
    jsonText: string;
  }>;
}

export interface Live2DLoadedMeta {
  coreVersion: string;
  runtimeKind: Live2DRuntimeKind;
  mocVersion: number;
  parameterCount: number;
  parameterIds?: string[];
  drawableCount: number;
  partCount: number;
  expressions: string[];
  motionGroups: Record<string, number>;
  motionEntries?: Record<string, string[]>;
  hitAreas: string[];
  hasPhysics: boolean;
}

export type ParentToSandboxMessage =
  | {
      type: 'init';
      sessionToken: string;
      runtimeKind: Live2DRuntimeKind;
      coreJsBuffer: ArrayBuffer;
      modelBundle: Live2DModelBundle;
      framing: CameraFraming;
      isFloating: boolean;
      width: number;
      height: number;
      dpr: number;
    }
  | {
      type: 'frame';
      sessionToken: string;
      dt: number;
      params: Record<string, number>;
      framing: CameraFraming;
      paused?: boolean;
    }
  | {
      type: 'resize';
      sessionToken: string;
      width: number;
      height: number;
      dpr: number;
    }
  | {
      type: 'setExpression';
      sessionToken: string;
      name: string | null;
      layer?: Live2DExpressionLayer;
    }
  | {
      type: 'triggerMotion';
      sessionToken: string;
      group: string;
      index?: number;
      loop?: boolean;
    }
  | {
      type: 'dispose';
      sessionToken: string;
    };

export type SandboxToParentMessage =
  | {
      type: 'sandboxBooted';
      sessionToken: string;
    }
  | {
      type: 'ready';
      sessionToken: string;
      meta: Live2DLoadedMeta;
      hitRegions: Live2DHitRegion[];
    }
  | {
      type: 'hitRegions';
      sessionToken: string;
      hitRegions: Live2DHitRegion[];
    }
  | {
      type: 'error';
      sessionToken: string;
      message: string;
      stack?: string;
    };

/** Pluggable low-level Core ABI contract (Cubism Core 4/5 primary; PurismCore MIT WASM compatible). */
export interface Live2DCoreModel {
  readonly parameters: {
    readonly count: number;
    readonly ids: readonly string[];
    readonly minimumValues: Float32Array;
    readonly maximumValues: Float32Array;
    readonly defaultValues: Float32Array;
    readonly values: Float32Array;
  };
  readonly parts: {
    readonly count: number;
    readonly ids: readonly string[];
    readonly opacities: Float32Array;
  };
  readonly drawables: {
    readonly count: number;
    readonly ids: readonly string[];
    readonly constantFlags: Uint8Array;
    readonly dynamicFlags: Uint8Array;
    readonly textureIndices: Int32Array;
    readonly drawOrders: Int32Array;
    /** Cubism Core 4.x / 5.0-5.2 (ABI 5); moved to top-level `model.renderOrders` in Core 5-r.5 / 6.0.1 (ABI 6). */
    readonly renderOrders?: Int32Array;
    readonly opacities: Float32Array;
    readonly maskCounts: Int32Array;
    readonly masks: readonly Int32Array[];
    readonly vertexCounts: Int32Array;
    readonly vertexPositions: readonly Float32Array[];
    readonly vertexUvs: readonly Float32Array[];
    readonly indexCounts: Int32Array;
    readonly indices: readonly Uint16Array[];
    readonly multiplyColors?: Float32Array;
    readonly screenColors?: Float32Array;
  };
  readonly canvasinfo: {
    readonly CanvasWidth: number;
    readonly CanvasHeight: number;
    readonly PixelsPerUnit: number;
    readonly CanvasOriginX: number;
    readonly CanvasOriginY: number;
  };
  /** Cubism Core 5-r.5 / 6.0.1 (ABI 6): top-level renderOrders (drawableCount + offscreenCount). */
  readonly renderOrders?: Int32Array;
  getRenderOrders?(): Int32Array;
  update(): void;
  resetDrawableDynamicFlags?(): void;
  release?(): void;
  _release?(): void;
}

export interface Live2DCoreAdapter {
  readonly kind: Live2DRuntimeKind;
  readonly version: string;
  checkMocConsistency(buffer: ArrayBuffer): boolean;
  createModel(buffer: ArrayBuffer): { model: Live2DCoreModel; mocVersion: number; releaseMoc: () => void };
}
