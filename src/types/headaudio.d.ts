declare module '@met4citizen/headaudio/dist/headaudio.min.mjs' {
  export class HeadAudio extends AudioWorkletNode {
    onvalue: ((key: string, value: number) => void) | null;
    constructor(audioCtx: AudioContext, options?: Record<string, unknown>);
    loadModel(url: string, reset?: boolean): Promise<void>;
    update(dtMs: number): void;
    start(): void;
    stop(): void;
  }
}
