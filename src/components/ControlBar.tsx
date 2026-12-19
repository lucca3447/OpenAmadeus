import React, { useRef, useState } from 'react';
import {
  Mic,
  MicOff,
  Volume2,
  VolumeX,
  Zap,
  Brain,
  Settings,
  PhoneOff,
  Headphones,
  Square,
  Send,
  Monitor,
  Camera,
  Paperclip,
} from 'lucide-react';
import { MicMode } from '../types/amadeus';
import type { CapturedFrame, TextAttachmentItem } from '../services/vision/types';
import { AttachmentTray, type PreviewableAttachment } from './vision/AttachmentTray';
import { getUiText } from '../i18n';

interface ControlBarProps {
  onSendMessage: (message: string) => void;
  isListening: boolean;
  onToggleMic: () => void;
  micMode?: MicMode;
  onToggleMicMode?: () => void;
  interimTranscript?: string;
  voiceEnabled: boolean;
  onToggleVoice: () => void;
  isSpeaking?: boolean;
  onStopSpeaking?: () => void;
  onOpenMemory: () => void;
  onOpenSettings: () => void;
  onEndCall: () => void;
  streamEnabled?: boolean;
  onToggleStream?: () => void;
  isQwen?: boolean;
  disabled?: boolean;
  lang?: string;
  screenActive?: boolean;
  cameraActive?: boolean;
  onToggleScreen?: () => void;
  onToggleCamera?: () => void;
  onAttachFiles?: (files: FileList) => void;
  onPaste?: (e: React.ClipboardEvent) => void;
  pendingImages?: CapturedFrame[];
  pendingTextFiles?: TextAttachmentItem[];
  isExtractingFile?: boolean;
  onRemovePendingImage?: (id: string) => void;
  onRemovePendingTextFile?: (id: string) => void;
  onPreviewAttachment?: (target: PreviewableAttachment) => void;
}

export const ControlBar: React.FC<ControlBarProps> = ({
  onSendMessage,
  isListening,
  onToggleMic,
  micMode = 'ptt',
  onToggleMicMode,
  interimTranscript = '',
  voiceEnabled,
  onToggleVoice,
  isSpeaking = false,
  onStopSpeaking,
  onOpenMemory,
  onOpenSettings,
  onEndCall,
  streamEnabled = false,
  onToggleStream,
  isQwen = false,
  disabled = false,
  lang,
  screenActive = false,
  cameraActive = false,
  onToggleScreen,
  onToggleCamera,
  onAttachFiles,
  onPaste,
  pendingImages = [],
  pendingTextFiles = [],
  isExtractingFile = false,
  onRemovePendingImage,
  onRemovePendingTextFile,
  onPreviewAttachment,
}) => {
  const ui = getUiText(lang);
  const t = ui.controls;
  const tv = ui.vision;
  const [inputValue, setInputValue] = useState('');
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const hasAttachments = pendingImages.length > 0 || pendingTextFiles.length > 0;

  const handleSend = (e?: React.FormEvent) => {
    if (e) e.preventDefault();
    if ((!inputValue.trim() && !hasAttachments) || disabled) return;
    onSendMessage(inputValue.trim());
    setInputValue('');
  };

  return (
    <div className="w-full max-w-5xl mx-auto flex flex-col gap-1.5 pt-1 sm:pt-2 pb-1 sm:pb-3 px-1 sm:px-2 z-30 select-none font-mono">
      {onRemovePendingImage && onRemovePendingTextFile && onPreviewAttachment && (
        <AttachmentTray
          images={pendingImages}
          textFiles={pendingTextFiles}
          isExtracting={isExtractingFile}
          onRemoveImage={onRemovePendingImage}
          onRemoveTextFile={onRemovePendingTextFile}
          onPreview={onPreviewAttachment}
          lang={lang}
        />
      )}
      <div className="w-full flex flex-col lg:flex-row items-center gap-2 sm:gap-2.5">
      {/* Left Astrolabe Ring Controls */}
      <div className="flex flex-wrap items-center justify-center gap-1.5 sm:gap-2 max-w-full lg:shrink-0">
        {/* Astrolabe Mic Toggle */}
        <button
          type="button"
          onClick={onToggleMic}
          disabled={disabled && !isListening}
          aria-label={
            isListening
              ? t.micPttTitle
              : micMode === 'hands_free'
                ? t.micVadTitle
                : t.micPttTitle
          }
          title={
            isListening
              ? t.micPttTitle
              : micMode === 'hands_free'
                ? t.micVadTitle
                : t.micPttTitle
          }
          className={`relative w-10 h-10 rounded-full flex items-center justify-center transition-all border ${
            isListening
              ? 'bg-sky-500/20 border-sky-400 text-sky-300 shadow-[0_0_14px_rgba(56,189,248,0.5)] animate-pulse'
              : 'bg-[#120e0b] border-orange-500/50 text-orange-400 hover:border-orange-400 hover:scale-105'
          }`}
        >
          <span className="absolute inset-1 rounded-full border border-dashed border-amber-500/40 pointer-events-none" />
          {isListening ? <Mic className="w-4 h-4" /> : <MicOff className="w-4 h-4" />}
        </button>

        {/* PTT vs Hands-Free VAD Toggle */}
        {onToggleMicMode && (
          <button
            type="button"
            onClick={onToggleMicMode}
            title={
              t.modeToggleTitle
            }
            className={`h-9 px-2.5 rounded-full text-[10px] font-bold flex items-center gap-1 transition-all border ${
              micMode === 'hands_free'
                ? 'bg-[#0c202e] border-sky-400/60 text-sky-300 shadow-[0_0_10px_rgba(56,189,248,0.3)]'
                : 'bg-[#120e0b] border-amber-900/60 text-zinc-400 hover:text-amber-200 hover:border-orange-500/50'
            }`}
          >
            <Headphones className="w-3.5 h-3.5" />
            <span>{micMode === 'hands_free' ? 'VAD' : 'PTT'}</span>
          </button>
        )}

        {/* Screen & Camera Toggles in Call Mode */}
        {onToggleScreen && (
          <button
            type="button"
            onClick={onToggleScreen}
            aria-label={screenActive ? tv.stopScreenTitle : tv.startScreenTitle}
            title={screenActive ? tv.stopScreenTitle : tv.startScreenTitle}
            className={`w-9 h-9 rounded-full flex items-center justify-center transition-all border ${
              screenActive
                ? 'bg-sky-500/20 border-sky-400 text-sky-300 shadow-[0_0_12px_rgba(56,189,248,0.45)]'
                : 'bg-[#120e0b] border-amber-900/60 text-zinc-400 hover:text-sky-300 hover:border-sky-400/60'
            }`}
          >
            <Monitor className="w-4 h-4" />
          </button>
        )}

        {onToggleCamera && (
          <button
            type="button"
            onClick={onToggleCamera}
            aria-label={cameraActive ? tv.stopCameraTitle : tv.startCameraTitle}
            title={cameraActive ? tv.stopCameraTitle : tv.startCameraTitle}
            className={`w-9 h-9 rounded-full flex items-center justify-center transition-all border ${
              cameraActive
                ? 'bg-rose-500/20 border-rose-400 text-rose-300 shadow-[0_0_12px_rgba(244,63,94,0.45)]'
                : 'bg-[#120e0b] border-amber-900/60 text-zinc-400 hover:text-orange-400 hover:border-orange-500/60'
            }`}
          >
            <Camera className="w-4 h-4" />
          </button>
        )}

        {onAttachFiles && (
          <>
            <input
              ref={fileInputRef}
              type="file"
              multiple
              accept="image/png,image/jpeg,image/webp,.pdf,.docx,.pptx,.xlsx,.odt,.ods,.odp,.epub,.rtf,.py,.ts,.tsx,.js,.jsx,.json,.md,.txt,.rs,.go,.cpp,.c,.h,.html,.css,.sql,.yaml,.yml,.toml,.log,.csv"
              className="hidden"
              onChange={(e) => {
                if (e.target.files && e.target.files.length > 0) {
                  onAttachFiles(e.target.files);
                }
                e.target.value = '';
              }}
            />
            <button
              type="button"
              onClick={() => fileInputRef.current?.click()}
              disabled={disabled}
              aria-label={tv.attachFileTitle}
              title={tv.attachFileTitle}
              className="w-9 h-9 rounded-full bg-[#120e0b] border border-amber-900/60 text-zinc-400 hover:text-amber-200 hover:border-orange-500/60 transition-colors flex items-center justify-center disabled:opacity-40"
            >
              <Paperclip className="w-4 h-4" />
            </button>
          </>
        )}

        {/* Manual Barge-In / Cut Voice Button */}
        {isSpeaking && onStopSpeaking && (
          <button
            type="button"
            onClick={onStopSpeaking}
            title={t.stopVoiceTitle}
            className="copper-capsule px-3.5 py-1.5 flex items-center gap-1.5 text-amber-300 hover:text-white border-amber-400 shadow-[0_0_14px_rgba(245,158,11,0.45)] animate-pulse"
          >
            <Square className="w-3.5 h-3.5 fill-amber-400 text-amber-400" />
            <span className="engraved-serif text-[10px] font-bold tracking-widest">{t.stopVoiceBtn}</span>
          </button>
        )}
      </div>

      {/* Center Input + Metallic TRANSMIT Capsule */}
      <form onSubmit={handleSend} className="w-full flex-1 min-w-0 flex items-center gap-1.5 sm:gap-2">
        <input
          type="text"
          value={inputValue}
          onChange={(e) => setInputValue(e.target.value)}
          onPaste={onPaste}
          placeholder={
            interimTranscript
              ? `[${t.voiceBadge}] ${interimTranscript}`
              : isListening
                ? micMode === 'hands_free'
                  ? t.placeholderListeningVad
                  : t.placeholderListeningPtt
                : disabled
                  ? t.placeholderProcessing
                  : t.placeholderDefault
          }
          disabled={disabled}
          className="flex-1 min-w-0 h-10 bg-[#080706]/95 border border-amber-900/60 focus:border-orange-400 rounded-full px-3.5 sm:px-4 text-sm text-zinc-100 placeholder-zinc-500 outline-none font-sans shadow-inner transition-colors"
        />
        <button
          type="submit"
          disabled={disabled || (!inputValue.trim() && !hasAttachments)}
          title={t.sendTitle}
          aria-label={t.sendTitle}
          className="copper-capsule h-10 px-3 sm:px-4 flex items-center gap-1.5 text-amber-200 hover:text-white disabled:opacity-40 shrink-0"
        >
          <Send className="w-3.5 h-3.5 text-orange-400" />
          <span className="hidden sm:inline engraved-serif text-xs font-bold tracking-widest">{t.sendBtn}</span>
        </button>
      </form>

      {/* Right Astrolabe Ring Actions + Metallic Red CANCEL Pill */}
      <div className="flex flex-wrap items-center justify-center gap-1.5 sm:gap-2 max-w-full lg:shrink-0">
        {isQwen && onToggleStream && (
          <button
            type="button"
            onClick={onToggleStream}
            aria-label={t.streamTitle}
            title={
              t.streamTitle
            }
            className={`w-9 h-9 rounded-full flex items-center justify-center transition-all border ${
              streamEnabled
                ? 'bg-[#0c202e] border-sky-400/60 text-sky-300 shadow-[0_0_12px_rgba(56,189,248,0.4)]'
                : 'bg-[#120e0b] border-amber-900/60 text-zinc-400 hover:text-amber-200'
            }`}
          >
            <Zap className="w-4 h-4" />
          </button>
        )}

        {/* TTS Voice Toggle */}
        <button
          type="button"
          onClick={onToggleVoice}
          aria-label={voiceEnabled ? t.voiceOnTitle : t.voiceOffTitle}
          title={voiceEnabled ? t.voiceOnTitle : t.voiceOffTitle}
          className={`w-9 h-9 rounded-full flex items-center justify-center transition-all border ${
            voiceEnabled
              ? 'bg-[#201509] border-orange-500/60 text-orange-400 shadow-[0_0_12px_rgba(249,115,22,0.3)]'
              : 'bg-[#120e0b] border-amber-900/60 text-zinc-500 hover:text-zinc-300'
          }`}
        >
          {voiceEnabled ? <Volume2 className="w-4 h-4" /> : <VolumeX className="w-4 h-4" />}
        </button>

        {/* Memory Cortex Inspector */}
        <button
          type="button"
          onClick={onOpenMemory}
          aria-label={t.memoryBtnTitle}
          title={t.memoryBtnTitle}
          className="w-9 h-9 rounded-full bg-[#120e0b] border border-amber-900/60 text-sky-400 hover:text-white hover:border-sky-400/60 transition-colors flex items-center justify-center"
        >
          <Brain className="w-4 h-4" />
        </button>

        {/* Settings Workbench */}
        <button
          type="button"
          onClick={onOpenSettings}
          aria-label={t.settingsBtnTitle}
          title={t.settingsBtnTitle}
          className="w-9 h-9 rounded-full bg-[#120e0b] border border-amber-900/60 text-zinc-300 hover:text-orange-400 hover:border-orange-500/60 transition-colors flex items-center justify-center"
        >
          <Settings className="w-4 h-4" />
        </button>

        {/* Metallic Red CANCEL Pill */}
        <button
          type="button"
          onClick={onEndCall}
          title={t.endCallTitle}
          className="h-9 px-3.5 rounded-full bg-gradient-to-b from-rose-900/80 to-black border border-rose-500/60 text-rose-200 hover:text-white hover:border-rose-400 shadow-[0_0_14px_rgba(244,63,94,0.35)] transition-all flex items-center gap-1.5"
        >
          <PhoneOff className="w-3.5 h-3.5 text-rose-400" />
          <span className="engraved-serif text-[11px] font-bold tracking-widest">CANCEL</span>
        </button>
      </div>
      </div>
    </div>
  );
};
