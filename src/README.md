# `src/` — Frontend Shell & Avatar Studio

Top-level React 19 + TypeScript 5.8 + Vite 6 application powering the OpenAmadeus HUD, Settings modal, Memory Inspector, Onboarding wizard, Floating Companion overlay, and **0 GB neural VRAM** Avatar Studio.

## Entry Points & Structure

- `App.tsx` — Top-level UI shell, turn orchestration, and modal routing.
- `components/` — HUD (`CallHeader`, `ControlBar`, `ChatFeedStream`, `AppSidebar`), avatar stages (`AvatarStage`, `Living25DSpriteCanvas`, `Live2DAvatarStage`, `VrmAvatarStage`), `MemoryInspectorModal`, `FloatingCompanionApp`, and `SettingsModal`.
- `components/settings/` — Tabbed settings (`CortexTab`, `VoiceTab`, `WhisperTab`, `VisionTab`, `DisplayTab`, `ModelHubPanel`, `SystemTab`).
- `hooks/` — Focused state hooks (`usePersistedSettings`, `useChatTurn`, `useVoiceInput`, `useVision`, `useToolApprovals`, `useIdleInitiative`, `useModalDialog`).
- `services/` — Backend HTTP/SSE client (`backendService.ts`), audio/VAD/duplex (`speech/`), avatar drivers & `.vrma`/6-layer motion (`avatar/`), Model Hub state (`modelHub.ts`, `modelHubMonitor.ts`), vision guards (`vision/`), LLM catalog (`llmCatalog.ts`).
- `i18n/` — Trilingual + Chinese UI dictionaries (`pt.ts`, `en.ts`, `ja.ts`, `zh.ts`) checked for key parity by `i18n.check.ts`.
- `utils/` — Shared helpers including `workerEndpoint.ts` (1-click `#token=` parsing into `sessionStorage`).

## Architectural Rules

- **0 GB neural VRAM default:** Avatar Studio stages run in CPU/WebGL2/WASM by default with zero bundled copyrighted assets.
- **4-language parity:** Any UI copy change must update `en.ts`, `pt.ts`, `ja.ts`, and `zh.ts` together.
- **Ephemeral worker tokens:** Parse `#token=` fragments via `utils/workerEndpoint.ts` and keep tokens in `sessionStorage` only (never `localStorage` or logs).
- **Dynamic pack names:** Format Model Hub warnings from the active localized item title (e.g. `formatHubVramTooLowDesc`).

## Checks & Tests

```bash
npm run typecheck
npm run test:frontend   # runs all *.check.ts suites (i18n, workerEndpoint, modelHub, avatar, speech)
npx vite build
```
