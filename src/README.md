# `src/` — Frontend Shell & Avatar Studio

Top-level **React 19.3 + TypeScript 5.8 + Vite 6** application powering the OpenAmadeus HUD, Settings modal, Memory Inspector, Onboarding wizard, Floating Companion overlay, and **0 GB neural VRAM** Avatar Studio.

## Entry Points & Structure

- `App.tsx` — Top-level UI shell, turn orchestration, and modal routing (`SettingsModal`, `MemoryInspectorModal`, `OnboardingWizard`, `LegalNoticeModal`).
- `components/` — HUD (`CallHeader`, `ControlBar`, `ChatFeedStream`, `AppSidebar`), avatar stages (`AvatarStage`, `Living25DSpriteCanvas`, `Live2DAvatarStage`, `VrmAvatarStage`), `MemoryInspectorModal`, `FloatingCompanionApp`, and `SettingsModal`.
- `components/settings/` — Tabbed settings (`CortexTab`, `VoiceTab`, `WhisperTab`, `VisionTab`, `DisplayTab`, `ModelHubPanel`, `SystemTab`, `SpritesSection`, `Live2DAssetsPanel`, `VrmAssetsPanel`).
- `hooks/` — Focused state hooks (`usePersistedSettings`, `useChatTurn`, `useVoiceInput`, `useVision`, `useToolApprovals`, `useIdleInitiative`, `useModalDialog`).
- `services/` — Backend HTTP/SSE client (`backendService.ts`), audio/VAD/duplex (`speech/`), avatar drivers & `.vrma`/6-layer motion (`avatar/`), Model Hub state (`modelHub.ts`, `modelHubMonitor.ts`), vision guards (`vision/`), LLM catalog (`llmCatalog.ts`), session cache (`sessionCache.ts`).
- `i18n/` — 4-language UI dictionaries (`en.ts`, `pt.ts`, `ja.ts`, `zh.ts`) verified for strict key/type parity by `i18n.check.ts`.
- `types/` — Domain & Electron IPC TypeScript definitions (`amadeus.ts`, `avatar.ts`).
- `utils/` — Shared helpers including `workerEndpoint.ts` (1-click `#token=` fragment extraction into `sessionStorage`).

## End-to-End Runtime Flows

### 1. Chat & Full-Duplex Voice Turn
```text
Mic / Text (useVoiceInput / PromptBar)
  → VoiceDuplexClient (WS /api/voice/ws, transparent HTTP fallback)
  → backendService.ts (SSE /api/chat/stream with clientTimezone + active personaId)
  → SpeechService playbackController (Qwen3-TTS / Pocket / Kokoro / Edge / Web Speech)
  → AudioClockSync (defers onMeta emotion updates until audible playback starts)
  → AvatarBehaviorEngine (60 FPS PAD + Rapport + gaze + blink + lip-sync)
```

### 2. 3D Speech-to-Face (`MotionBroker` → `OpenAniRetargeter`)
```text
Synthesized PCM (24 kHz)
  → MotionBroker (server) selects GPU face3d (LAM_Audio2Expression WS) or wav2arkit_cpu (ONNX)
  → Streams ARKit-52 frames to VrmAvatarStage (faceOnly packet mode)
  → OpenAniRetargeter applies face channels only, preserving .vrma / 6-layer body motion
  → callable-lipsync pauses automatically while active; resumes cleanly on fallback
```

## Where to Edit When Adding X

| Task | Files to Touch |
| :--- | :--- |
| **Add / update UI string** | Update all 4 files `src/i18n/{en,pt,ja,zh}.ts` together, then run `npm run test:frontend` (`i18n.check.ts`). |
| **Add a Settings field or tab** | `src/types/amadeus.ts` → `src/hooks/usePersistedSettings.ts` → `src/components/settings/<Tab>.tsx` → `src/components/SettingsModal.tsx`. |
| **Add a Model Hub pack card** | Register pack server-side in `server/app/services/model_hub.py`, add item ID union in `src/services/backendService.ts`, add `title`/`desc` in all 4 `src/i18n/*.ts`, and extend `src/services/modelHub.check.ts`. |
| **Add a Speech-to-Face driver** | Implement under `src/services/avatar/`, wire priority/fallback in `VrmAvatarStage.tsx` / `DisplayTab.tsx`, and add checks in `speechToFaceDrivers.check.ts`. |
| **Add a remote GPU worker option** | Parse/redact URL secrets strictly through `src/utils/workerEndpoint.ts` (never `localStorage`, never query strings) and test in `workerEndpoint.check.ts`. |

## Architectural Rules

- **0 GB neural VRAM default:** Avatar Studio stages run in CPU/WebGL2/WASM by default with zero bundled copyrighted assets.
- **4-language parity:** Every leaf key in `en.ts` must exist with matching shape in `pt.ts`, `ja.ts`, and `zh.ts`.
- **Ephemeral worker tokens:** Keep GPU Worker Bearer tokens in `sessionStorage` only (`utils/workerEndpoint.ts`).
- **Dynamic pack names:** Always format Model Hub VRAM warnings from the localized item title (`formatHubVramTooLowDesc`).
- **Audio-synced emotions:** Defer emotion/expression transitions via `AudioClockSync` so visual changes match audible speech.

## Checks & Tests

```bash
npm run typecheck       # tsc --noEmit + tsconfig.electron.json
npm run test:frontend   # runs all *.check.ts suites (i18n, workerEndpoint, modelHub, avatar, speech)
npx vite build          # verifies production renderer bundle
```
