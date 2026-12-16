import { computeLumaGrid, DIFF_GRID_HEIGHT, DIFF_GRID_WIDTH } from './frameDiff.ts';
import {
  CapturedFrame,
  estimateImageTokens,
  FrameSource,
  FrameSourceCapabilities,
  VISION_QUALITY_PRESETS,
  VisionQualityPreset,
} from './types.ts';

const makeFrameId = (src: string) => `${src}_${Date.now()}_${Math.random().toString(36).slice(2, 7)}`;

function waitForVideoReady(video: HTMLVideoElement): Promise<void> {
  if (video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0) {
    return Promise.resolve();
  }
  return new Promise((resolve) => {
    let settled = false;
    const finish = () => {
      if (settled) return;
      settled = true;
      video.removeEventListener('loadeddata', finish);
      video.removeEventListener('canplay', finish);
      resolve();
    };
    video.addEventListener('loadeddata', finish, { once: true });
    video.addEventListener('canplay', finish, { once: true });
    window.setTimeout(finish, 1500);
  });
}

export class WebFrameSource implements FrameSource {
  private streams: { screen: MediaStream | null; camera: MediaStream | null } = {
    screen: null,
    camera: null,
  };
  private videos: { screen: HTMLVideoElement | null; camera: HTMLVideoElement | null } = {
    screen: null,
    camera: null,
  };
  private canvas: HTMLCanvasElement | null = null;
  private diffCanvas: HTMLCanvasElement | null = null;

  getCapabilities(): FrameSourceCapabilities {
    const hasMedia = typeof navigator !== 'undefined' && Boolean(navigator.mediaDevices);
    const isDesktop = typeof window !== 'undefined' && Boolean(window.amadeusDesktop?.isDesktop);
    return {
      screen: hasMedia && typeof navigator.mediaDevices.getDisplayMedia === 'function',
      camera: hasMedia && typeof navigator.mediaDevices.getUserMedia === 'function',
      nativeDesktop: isDesktop,
    };
  }

  private createHiddenVideo(stream: MediaStream): HTMLVideoElement {
    const video = document.createElement('video');
    video.muted = true;
    video.playsInline = true;
    video.autoplay = true;
    video.srcObject = stream;
    void video.play().catch(() => {});
    return video;
  }

  async startScreenStream(onEnded?: () => void): Promise<MediaStream> {
    this.stopScreenStream();
    if (!this.getCapabilities().screen) {
      throw new Error('Screen capture (getDisplayMedia) is not supported in this browser.');
    }
    const stream = await navigator.mediaDevices.getDisplayMedia({
      video: { frameRate: { ideal: 5, max: 10 } },
      audio: false,
    });
    const videoTrack = stream.getVideoTracks()[0];
    if (videoTrack) {
      videoTrack.onended = () => {
        this.stopScreenStream();
        onEnded?.();
      };
    }
    const video = this.createHiddenVideo(stream);
    this.streams.screen = stream;
    this.videos.screen = video;
    await waitForVideoReady(video);
    return stream;
  }

  stopScreenStream(): void {
    const stream = this.streams.screen;
    if (stream) {
      stream.getTracks().forEach((t) => {
        t.onended = null;
        t.stop();
      });
    }
    if (this.videos.screen) {
      this.videos.screen.srcObject = null;
    }
    this.streams.screen = null;
    this.videos.screen = null;
  }

  async startCameraStream(deviceId?: string, onEnded?: () => void): Promise<MediaStream> {
    this.stopCameraStream();
    if (!this.getCapabilities().camera) {
      throw new Error('Camera capture (getUserMedia) is not supported in this browser.');
    }
    const videoConstraints: MediaTrackConstraints = {
      width: { ideal: 640 },
      height: { ideal: 480 },
      ...(deviceId ? { deviceId: { exact: deviceId } } : { facingMode: 'user' }),
    };
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: false,
      });
    } catch (err: any) {
      // Desktop USB webcams can reject facingMode/resolution constraints with OverconstrainedError
      if (!deviceId && err?.name === 'OverconstrainedError') {
        stream = await navigator.mediaDevices.getUserMedia({ video: true, audio: false });
      } else {
        throw err;
      }
    }
    const videoTrack = stream.getVideoTracks()[0];
    if (videoTrack) {
      videoTrack.onended = () => {
        this.stopCameraStream();
        onEnded?.();
      };
    }
    const video = this.createHiddenVideo(stream);
    this.streams.camera = stream;
    this.videos.camera = video;
    await waitForVideoReady(video);
    return stream;
  }

  stopCameraStream(): void {
    const stream = this.streams.camera;
    if (stream) {
      stream.getTracks().forEach((t) => {
        t.onended = null;
        t.stop();
      });
    }
    if (this.videos.camera) {
      this.videos.camera.srcObject = null;
    }
    this.streams.camera = null;
    this.videos.camera = null;
  }

  getStream(kind: 'screen' | 'camera'): MediaStream | null {
    return this.streams[kind];
  }

  async captureFrame(
    kind: 'screen' | 'camera',
    preset: VisionQualityPreset,
    overrideMaxWidth?: number
  ): Promise<CapturedFrame | null> {
    const video = this.videos[kind];
    if (!video || !this.streams[kind]) return null;
    if (video.paused) {
      void video.play().catch(() => {});
    }
    if (video.videoWidth === 0 || video.videoHeight === 0) {
      await waitForVideoReady(video);
    }
    if (video.videoWidth === 0 || video.videoHeight === 0) return null;

    const spec = VISION_QUALITY_PRESETS[preset][kind];
    const maxW = overrideMaxWidth ?? spec.maxWidth;
    const scale = video.videoWidth > maxW ? maxW / video.videoWidth : 1;
    const targetW = Math.max(1, Math.round(video.videoWidth * scale));
    const targetH = Math.max(1, Math.round(video.videoHeight * scale));

    if (!this.canvas) {
      this.canvas = document.createElement('canvas');
    }
    this.canvas.width = targetW;
    this.canvas.height = targetH;
    const ctx = this.canvas.getContext('2d');
    if (!ctx) return null;
    ctx.drawImage(video, 0, 0, targetW, targetH);

    const mimeType = 'image/jpeg' as const;
    const dataUrl = this.canvas.toDataURL(mimeType, spec.quality);
    const commaIdx = dataUrl.indexOf(',');
    const b64Len = commaIdx >= 0 ? dataUrl.length - commaIdx - 1 : dataUrl.length;
    const byteEstimate = Math.round((b64Len * 3) / 4);

    return {
      id: makeFrameId(kind),
      dataUrl,
      mimeType,
      source: kind,
      width: targetW,
      height: targetH,
      byteEstimate,
      estimatedTokens: estimateImageTokens(targetW, targetH),
      capturedAt: Date.now(),
    };
  }

  captureLumaGrid(kind: 'screen' | 'camera'): Float32Array | null {
    const video = this.videos[kind];
    if (!video || !this.streams[kind] || video.videoWidth === 0 || video.videoHeight === 0) {
      return null;
    }
    if (video.paused) {
      void video.play().catch(() => {});
    }
    if (!this.diffCanvas) {
      this.diffCanvas = document.createElement('canvas');
      this.diffCanvas.width = DIFF_GRID_WIDTH;
      this.diffCanvas.height = DIFF_GRID_HEIGHT;
    }
    const ctx = this.diffCanvas.getContext('2d', { willReadFrequently: true });
    if (!ctx) return null;
    ctx.drawImage(video, 0, 0, DIFF_GRID_WIDTH, DIFF_GRID_HEIGHT);
    const imgData = ctx.getImageData(0, 0, DIFF_GRID_WIDTH, DIFF_GRID_HEIGHT);
    return computeLumaGrid(imgData.data, DIFF_GRID_WIDTH, DIFF_GRID_HEIGHT);
  }

  stopAll(): void {
    this.stopScreenStream();
    this.stopCameraStream();
  }
}

export const webFrameSource = new WebFrameSource();
