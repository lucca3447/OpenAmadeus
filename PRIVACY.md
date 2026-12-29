# Privacy Policy

OpenAmadeus is designed as a **local-first, privacy-first** desktop AI companion. We do not operate telemetry servers, analytics pipelines, advertising SDKs, or mandatory cloud accounts.

## 1. Data Stored Locally

By default, all personal data stays on your device under the application data directory (`DATA_DIR`):

- **Conversations & Memory (`amadeus.db`):** Chat history, bitemporal memories, memory graph edges, and affective state are stored locally in SQLite (`sqlite-vec` + FTS5).
- **Settings & Personas:** UI preferences, connection profiles, and local persona files are stored locally.
- **Model Weights & Caches:** Optional local STT, TTS, embeddings, vision, and avatar assets downloaded via Model Hub are stored in your configured weights directory (`storage_config.json`).

## 2. Independent Opt-In Controls

Sensitive local capabilities are disabled or gated by explicit user controls:

- **Screen Perception (Channel A — CPU):** Opt-in only. Captured frames and window metadata are processed locally in memory and never uploaded unless you explicitly send a turn to an external LLM/VLM provider.
- **Camera Perception (Channel B — CPU):** Independent opt-in toggle. Face/gaze telemetry runs locally on CPU (`0 GB` neural VRAM) and raw video is never recorded or transmitted.
- **Microphone & Voice Input:** Activated only when you use Push-to-Talk, VAD, or optional local Wake Word detection.
- **External Tools (MCP):** Fail-closed human-in-the-loop approval is required before executing external tool actions.

## 3. Outbound Network Connections

OpenAmadeus makes outbound network requests **only** in the following cases:

1. **User-Configured AI Providers:** When you configure a cloud LLM, VLM, or remote TTS/STT endpoint (e.g., OpenAI, Google Gemini, Groq, DeepSeek, or a self-hosted LAN/Colab URL), prompts and any attached context for that turn are sent directly from your machine to that provider under that provider's own privacy policy. Running 100% locally (e.g., `llama.cpp` / Ollama + local CPU speech) sends zero conversation data off-device.
2. **On-Demand Model Hub Downloads:** When you click install/repair for a local model pack, the sidecar downloads pinned weights from `huggingface.co` (or a user-configured HTTPS `HF_ENDPOINT` mirror validated against SSRF policies and verified with mandatory SHA-256 digests).
3. **Desktop Update Checks:** The Electron desktop app performs lightweight, non-blocking update checks against GitHub Releases (`api.github.com/repos/lucca3447/OpenAmadeus/releases/latest` and `github.com` release metadata such as `latest.yml` used by `electron-updater`) to notify you of newer stable versions. Downloading or installing an update is strictly opt-in.

## 4. Backups, Export & Deletion

- You can export your memories, create/restore `.zip` backups from **Settings → System**, or delete all local data at any time by removing your `DATA_DIR` folder (uninstalling the Windows app preserves `AppData` by default so your local memories are not lost unexpectedly).

## 5. Contact & Security Reports

For privacy questions or security reports, please open an issue or follow the responsible disclosure process in [SECURITY.md](SECURITY.md).
