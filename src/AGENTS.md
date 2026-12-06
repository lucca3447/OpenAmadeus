# Frontend Rules (`src/`)

- Stack: React 19, TypeScript (`strict`, `noUnusedLocals`, `noUnusedParameters`), Vite, Tailwind CSS.
- Conventions:
  - Keep state/side-effects in focused hooks under `src/hooks/`.
  - Place modal subcomponents in domain folders (e.g., `src/components/settings/`).
  - Keep pure parsing/gating logic in `src/services/` with lightweight Node self-checks (`*.check.ts`) runnable via `npm run test:frontend`.
- Core contracts:
  - Inline tags from backend/LLM: `<!--emotion:...,pose:...,camera:...-->`, `<!--ja:...-->`, `<!--remember:...-->`.
  - Streaming chat/tools/approvals flow through `src/services/backendService.ts` SSE events.
  - Audio capture, Silero VAD (`public/vad/`), Smart Turn pre-roll, and Web Audio DSP live in `speechService.ts` (facade), `src/services/speech/`, `speechDsp.ts`, and `vadGate.ts`.
  - Keep `pt`, `en`, and `ja` i18n keys in parity.
- Verification (run targeted checks before `npm run build`):
  - `npm run typecheck`
  - `npm run test:frontend`
