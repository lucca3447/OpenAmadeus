export declare const VERSION: string;
export declare const SAMPLE_RATE: 16000, FPS: 25, FRAME: 640;
export declare const LAYOUT: Record<'expression' | 'chest' | 'jaw' | 'neck' | 'leftEye' | 'rightEye' | 'travel', [number, number]>;
export declare const AHEAD: Record<number, { known: number; wait: number; ready: number }>;
export type ModelName = 'tiny' | 'nano';
export type Load = (name: string) => Promise<ArrayBuffer>;
export interface Settings { ahead?: 0.64 | 0.48 | 0.32 | 0.16 | 0.08 | 0; seed?: number | null; expressiveness?: number }
export interface LoadOptions extends Settings { model?: ModelName; base?: string | null; load?: Load | null; session?: object | null }
export declare function loader(model?: ModelName, base?: string | null): Promise<Load>;
export declare class LipSync {
  static load(ort: unknown, options?: LoadOptions): Promise<LipSync>;
  readonly nano: boolean; ahead: number; expressiveness: number; seed: number;
  /** A frame is ready this many frames (of 40 ms) after its own start. */
  delayFrames: number;
  engine: Engine;
  reset(settings?: Settings): void;
  /** 16 kHz mono samples in, the frames they settled out (118 numbers each, see LAYOUT). */
  process(samples: Float32Array): Promise<Float32Array[]>;
  flush(): Promise<Float32Array[]>;
}
export interface EngineOptions { known?: number; wait?: number; guide?: number; temp?: number; blinkTemp?: number; smooth?: number; seed?: number; hop?: number | null; record?: boolean; floor?: number; quiet?: boolean }
export declare class Engine {
  static create(ort: unknown, load: Load, options?: { session?: object }): Promise<Engine>;
  readonly nano: boolean; out: number; meta: Record<string, unknown>;
  reset(options?: EngineOptions): void;
  push(samples: Float32Array): void;
  step(): Promise<{ index: number; data: Float32Array }[]>;
}
export interface ArkitOptions { model?: ModelName; rest?: ArrayLike<number> | null; base?: string | null; load?: Load | null; lookRange?: number }
/** Frames as the 51 ARKit blendshape weights. */
export declare class Arkit {
  static load(options?: ArkitOptions): Promise<Arkit>;
  /** The blendshape names, in the order of the weights. */
  readonly names: string[];
  readonly index: Record<string, number>;
  /** A frame (118 numbers) to its 51 weights, each 0..1. The returned array is reused by the next call. */
  convert(frame: ArrayLike<number>): Float32Array;
}
