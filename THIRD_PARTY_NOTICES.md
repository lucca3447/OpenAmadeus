# Third-Party Notices & SPDX License Attributions

OpenAmadeus Companion is licensed under **AGPL-3.0-or-later**. All bundled runtime dependencies and opt-in Model Hub artifacts are verified OSI / permissive licenses with zero `pickle` weight formats.

## Windows Continuous Perception Base Stack (`v0.8.5`, CPU / 0 GB VRAM)

| Component | License (SPDX) | Role |
| :--- | :--- | :--- |
| `dxcam` (`0.3.0`) | `MIT` | Single-owner DXGI Desktop Duplication screen capture on Windows |
| `windows-cap` (`0.1.2`) | `MIT` | Windows Graphics Capture (WGC) fallback |
| `uiautomation` (`2.0.29`) | `Apache-2.0` | Windows UI Automation (`IUIAutomationCacheRequest`) |
| `comtypes` (`1.5.1`) | `MIT` | Windows COM STA bindings for UIA & DXGI |
| `winrt-runtime` & `winrt-Windows.*` | `MIT` | Native Windows CPU OCR (`Windows.Media.Ocr`) |

## Opt-In Vision Packs (Model Hub — Downloaded On Demand with SHA-256)

| Component | License (SPDX) | Role |
| :--- | :--- | :--- |
| `RapidOCR` (`3.x`) + `PP-OCRv5` ONNX | `Apache-2.0` | Optional CPU OCR fallback (reuses `onnxruntime`; excludes `RapidOCRLite`) |
| `OpenCV` (`opencv-python-headless`) + `YuNet` (`face_detection_yunet_2023mar.onnx`) | `Apache-2.0` / `MIT` | Optional local-first face detection gate (230 KB ONNX) |
| `MediaPipe` (`FaceLandmarker`, `face_landmarker.task`) | `Apache-2.0` | Optional local-first ARKit-52 symbolic gaze/posture telemetry |

## Audio, Avatar & Document Runtime Components

| Component | License (SPDX) | Role |
| :--- | :--- | :--- |
| `callable-lipsync` (vendored JS + ONNX) | `Apache-2.0` | CPU/WASM real-time ARKit-52 speech-to-face lip-sync |
| `Depth-Anything-V2 Small` (ONNX INT8) | `Apache-2.0` | On-demand CPU depth map generation for 2.5D sprites |
| `Kokoro-ONNX` & `espeakng-loader` | `Apache-2.0` / `GPL-3.0-or-later` | Local CPU trilingual TTS |
| `faster-whisper` (`CTranslate2`) | `MIT` | Local CPU speech-to-text (JA/ZH primary & universal fallback) |
| `sherpa-onnx` (`sherpa-onnx-core`) | `Apache-2.0` | Unified local CPU ONNX runtime for Parakeet TDT, Moonshine EN, KeywordSpotter & Pocket TTS |
| `NVIDIA NeMo Parakeet TDT 0.6B v3` (`sherpa-onnx` INT8) | `CC-BY-4.0` | Opt-in local CPU speech-to-text for PT/EN (Model Hub, SHA-256 verified) |
| `Useful Sensors Moonshine Base EN` (`sherpa-onnx` INT8) | `MIT` | Opt-in low-latency local CPU speech-to-text for EN (Model Hub, SHA-256 verified) |
| `k2-fsa sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01` | `Apache-2.0` | Opt-in local CPU wake-word keyword spotting (official `k2-fsa/sherpa-onnx` release, SHA-256 verified). Note: weights were trained on GigaSpeech XL and are downloaded on demand by the user — never redistributed in OpenAmadeus binaries (ref. `k2-fsa/sherpa-onnx#3802`). |
| `DuplexTurn Nano` (`neilonix88/DuplexTurn`, `duplexturn_nano_eou_int8.onnx`) | `Apache-2.0` | Opt-in local CPU semantic end-of-utterance turn detector (14 languages, INT8 ONNX, commit-pinned & SHA-256 verified via Model Hub) |
| `Kyutai Pocket TTS` (`csukuangfj2/sherpa-onnx-pocket-tts-int8-2026-01-26`) | `CC-BY-4.0` (weights) / `MIT` & `Apache-2.0` (code) | Opt-in local CPU English TTS via `sherpa-onnx` (Model Hub, commit-pinned & SHA-256 verified) |
| `kyutai-labs/delayed-streams-modeling` (`test_wavs/bria.wav`) | `Apache-2.0` | Bundled default English voice reference sample for Pocket TTS (`default_voice_bria.wav`, downloaded on demand with SHA-256) |
| `Kreuzberg` | `MIT` | Multi-format CPU document ingestion |
| `sqlite-vec` | `MIT` / `Apache-2.0` | Local SQLite vector search |
