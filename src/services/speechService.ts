import type { AudioTurnMetrics } from '../types/amadeus';
import type { AvatarRendererKind } from '../types/avatar';
import type {
  SpeechToFaceDriver,
  SpeechToFaceDriverInfo,
  SpeechToFaceDriverPreference,
  SpeechToFaceFrame,
} from './avatar/types';
import {
  applyAffectProsody,
  formatEdgeRatePercent,
  formatEdgePitchHz,
  classifyFormantMouth,
  normalizeForSpeech,
  normalizeTranscriptLore,
  encodePcm16Wav,
} from './speechDsp';
import { BACKEND_URL } from './backendService';
import {
  SpeechAudioEngine,
  type PcmScheduleCallback,
  type SpeechFrameCallback,
  type StreamResetCallback,
} from './speech/audioEngine';
import { MicCaptureController, type VoiceDuplexMicBridge } from './speech/micCapture';
import { PlayedAudioLedger, type PlayedAudioSnapshot } from './speech/playedAudioLedger';
import { SpeechPlaybackController } from './speech/playbackController';
import { createSentenceSpeaker } from './speech/sentenceSpeaker';
import {
  VoiceDuplexClient,
  type VoiceBackchannelEvent,
  type VoiceBargeInPayload,
  type VoiceChatStreamHandlers,
  type VoiceDuplexSessionConfig,
  type VoiceWakeStatus,
  type VoiceWakeTriggeredEvent,
  type VoiceSttFinalEvent,
  type VoiceTurnDecision,
} from './speech/voiceDuplexClient';
import type {
  EmotionClockEvent,
  LipSyncCallback,
  MicConfig,
  PcmTimeline,
  SentenceSpeaker,
  SpeakOptions,
  SpeechCallback,
  SpeechStateCallback,
} from './speech/types';
import { getAvailableVoices } from './speech/webSpeechFallback';

export {
  applyAffectProsody,
  formatEdgeRatePercent,
  formatEdgePitchHz,
  classifyFormantMouth,
  normalizeForSpeech,
  normalizeTranscriptLore,
  encodePcm16Wav,
};

export type {
  EmotionClockEvent,
  LipSyncCallback,
  MicConfig,
  PcmTimeline,
  PlayedAudioSnapshot,
  SentenceSpeaker,
  SpeakOptions,
  SpeechCallback,
  SpeechStateCallback,
  VoiceBackchannelEvent,
  VoiceBargeInPayload,
  VoiceChatStreamHandlers,
  VoiceDuplexMicBridge,
  VoiceDuplexSessionConfig,
  VoiceWakeStatus,
  VoiceWakeTriggeredEvent,
  VoiceSttFinalEvent,
  VoiceTurnDecision,
};

const audioEngine = new SpeechAudioEngine();
const playback = new SpeechPlaybackController(audioEngine);
const playedLedger = new PlayedAudioLedger();
const voiceDuplex = new VoiceDuplexClient(BACKEND_URL);
let bargeInHandler: ((snapshot: PlayedAudioSnapshot) => void) | null = null;

function handleStopWithLedger(): PlayedAudioSnapshot | null {
  const snap = playedLedger.snapshotPlayed(audioEngine.getCurrentTime());
  playedLedger.clear();
  playback.stopSpeaking();
  if (snap && bargeInHandler) {
    try {
      bargeInHandler(snap);
    } catch {}
  }
  return snap;
}

const micCapture = new MicCaptureController(
  audioEngine,
  () => {
    handleStopWithLedger();
  },
  () => audioEngine.softDuck(300),
  () => audioEngine.restoreDuck()
);

/**
 * Compatible static facade over modular speech capture, Web Audio DSP/lip-sync,
 * neural/PCM streaming playback, and sentence-level prefetching.
 */
export class SpeechService {
  static consumeLastSttMs(): number | null {
    return micCapture.consumeLastSttMs();
  }

  static getLastAudioMetrics(): AudioTurnMetrics {
    return playback.getLastAudioMetrics();
  }

  static isRecognitionSupported(): boolean {
    return micCapture.isRecognitionSupported();
  }

  static setMicConfig(config: MicConfig): void {
    micCapture.setMicConfig(config);
  }

  static getEffectiveGroqKey(): string {
    return micCapture.getEffectiveGroqKey();
  }

  static setLocalSttAvailable(available: boolean): void {
    micCapture.setLocalSttAvailable(available);
  }

  static setDuplexBridge(bridge: VoiceDuplexMicBridge | null): void {
    micCapture.setDuplexBridge(bridge);
  }

  static handleLocalWakeTriggered(ev: VoiceWakeTriggeredEvent): void {
    micCapture.handleLocalWakeTriggered(ev);
  }

  static getVoiceDuplexClient(): VoiceDuplexClient {
    return voiceDuplex;
  }

  static sendVoiceBargeIn(payload: VoiceBargeInPayload): boolean {
    return voiceDuplex.sendBargeIn(payload);
  }

  static isLocalSttAvailable(): boolean {
    return micCapture.isLocalSttAvailable();
  }

  static setLipSync2dAvailable(available: boolean): void {
    audioEngine.setLipSync2dAvailable(available);
  }

  static setCallableLipsyncAvailable(available: boolean): void {
    audioEngine.setCallableLipsyncAvailable(available);
  }

  static setCallableLipsyncSuspended(suspended: boolean): void {
    audioEngine.setCallableLipsyncSuspended(suspended);
  }

  static setSpeechDriverPreference(preference: SpeechToFaceDriverPreference): void {
    audioEngine.setSpeechDriverPreference(preference);
  }

  static getSpeechDriverPreference(): SpeechToFaceDriverPreference {
    return audioEngine.getSpeechDriverPreference();
  }

  static setActiveAvatarRenderer(renderer: AvatarRendererKind): void {
    audioEngine.setActiveAvatarRenderer(renderer);
  }

  static getSpeechDriverInfos(): SpeechToFaceDriverInfo[] {
    return audioEngine.getSpeechDriverInfos();
  }

  static getMicAnalyser(): AnalyserNode | null {
    return micCapture.getMicAnalyser();
  }

  static isUserSpeaking(): boolean {
    return micCapture.isUserSpeaking();
  }

  static getLatestUserVoiceAmp(): number {
    return micCapture.getLatestUserVoiceAmp();
  }

  static initRecognition(
    onResult: SpeechCallback,
    onStateChange: SpeechStateCallback,
    onError?: (message: string) => void,
    onInterim?: (text: string) => void,
    onUtteranceEnd?: () => void,
    onTranscribing?: (transcribing: boolean) => void
  ): boolean {
    return micCapture.initRecognition(onResult, onStateChange, onError, onInterim, onUtteranceEnd, onTranscribing);
  }

  static startListening(): Promise<boolean> {
    return micCapture.startListening();
  }

  static stopListening(discard = false): void {
    micCapture.stopListening(discard);
  }

  static toggleListening(): boolean {
    return micCapture.toggleListening();
  }

  static startPushToTalk(): void {
    micCapture.startPushToTalk();
  }

  static stopPushToTalk(): void {
    micCapture.stopPushToTalk();
  }

  static getAvailableVoices(): Promise<SpeechSynthesisVoice[]> {
    return getAvailableVoices();
  }

  static getAnalyser(): AnalyserNode | null {
    return audioEngine.getAnalyser();
  }

  static isAcousticPlaybackActive(): boolean {
    return audioEngine.isAcousticPlaybackActive();
  }

  static addLipSyncListener(cb: LipSyncCallback): () => void {
    return audioEngine.addLipSyncListener(cb);
  }

  static registerSpeechToFaceDriver(driver: SpeechToFaceDriver): void {
    audioEngine.registerSpeechToFaceDriver(driver);
  }

  static unregisterSpeechToFaceDriver(driverId: string): void {
    audioEngine.unregisterSpeechToFaceDriver(driverId);
  }

  static getLatestSpeechFrame(): SpeechToFaceFrame | null {
    return audioEngine.getLatestSpeechFrame();
  }

  static getAudioCurrentTime(): number {
    return audioEngine.getCurrentTime();
  }

  static addSpeechFrameListener(cb: SpeechFrameCallback): () => void {
    return audioEngine.addSpeechFrameListener(cb);
  }

  static addPcmScheduleListener(cb: PcmScheduleCallback): () => void {
    return audioEngine.addPcmScheduleListener(cb);
  }

  static hasPcmScheduleListeners(): boolean {
    return audioEngine.hasPcmScheduleListeners();
  }

  static addStreamResetListener(cb: StreamResetCallback): () => void {
    return audioEngine.addStreamResetListener(cb);
  }

  static speak(text: string, options: SpeakOptions = {}): Promise<void> {
    return playback.speak(text, options);
  }

  static createSentenceSpeaker(options: SpeakOptions): SentenceSpeaker {
    return createSentenceSpeaker(audioEngine, playback, options, playedLedger);
  }

  static beginTurnLedger(turnId: string, sessionId: string): void {
    playedLedger.beginTurn(turnId, sessionId);
  }

  static clearTurnLedger(turnId?: string): void {
    if (!turnId || playedLedger.getActiveTurnId() === turnId) {
      playedLedger.clear();
    }
  }

  static setBargeInHandler(cb: ((snapshot: PlayedAudioSnapshot) => void) | null): void {
    bargeInHandler = cb;
  }

  static fetchCachedFiller(
    options: SpeakOptions,
    variant = 0,
    signal?: AbortSignal,
    reason: 'mcp_tool' | 'document_extract' | 'inspect_visual_high' = 'mcp_tool'
  ): Promise<Response | null> {
    return playback.fetchCachedFiller(options, variant, signal, reason);
  }

  static warmFillerCache(options: SpeakOptions, variant = 0): Promise<void> {
    return playback.warmFillerCache(options, variant);
  }

  static stopSpeaking(): PlayedAudioSnapshot | null {
    return handleStopWithLedger();
  }
}
