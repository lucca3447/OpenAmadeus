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
| `RapidOCR` (`3.x`) + `SWHL/RapidOCR` ONNX (`PP-OCRv4` det/rec + `PP-OCRv1` cls) | `Apache-2.0` | Optional CPU OCR fallback (commit-pinned & SHA-256 verified via Model Hub; reuses `onnxruntime`; excludes `RapidOCRLite`) |
| `OpenCV` (`opencv-python-headless`) + `YuNet` (`opencv/face_detection_yunet`, `face_detection_yunet_2023mar.onnx`) | `Apache-2.0` / `MIT` | Optional local-first face detection gate (230 KB ONNX, commit-pinned & SHA-256 verified) |
| `MediaPipe` (`FaceLandmarker`, `face_landmarker.task`) | `Apache-2.0` | Optional local-first ARKit-52 symbolic gaze/posture telemetry (SHA-256 verified) |

## Audio, Memory, Avatar & Document Runtime Components

| Component | License (SPDX) | Role |
| :--- | :--- | :--- |
| `Silero VAD` (`@ricky0123/vad-web`, `silero_vad_v5.onnx`) | `MIT` | Client-side neural voice activity detection (WASM/ONNX) |
| `@met4citizen/headaudio` & `wlipsync` | `MIT` | Client-side real-time lip-sync drivers |
| `lipsync-2d` (`Lumonopolis/lipsync-2d`, `lipsync_student_streaming_fp16.onnx`) | `Apache-2.0` | Opt-in causal 50 Hz 2D lip-sync ONNX model (commit-pinned & SHA-256 verified via Model Hub) |
| `callable-lipsync` (vendored JS + ONNX, `callabledev/callable-lipsync`) | `Apache-2.0` | CPU/WASM real-time ARKit-52 speech-to-face lip-sync (commit-pinned & SHA-256 verified) |
| `OpenANI-1` (`howdeploy/OpenANI-1` weights & `howdeploy/OpenANImates` `models/openani-1/openani/` inference package) | `Apache-2.0` | Experimental opt-in (off-by-default in `v0.9.5`) neural 3D motion + ARKit-52 producer (`server/app/services/openani_vendor/`, `LICENSE`/`NOTICE` preserved per Apache-2.0 §4(d); isolated venv + `.safetensors` weights downloaded on-demand via Model Hub, zero pickle, zero PyTorch in base sidecar) |
| `Depth-Anything-V2 Small` (`onnx-community/depth-anything-v2-small`, ONNX INT8) | `Apache-2.0` | On-demand CPU depth map generation for 2.5D sprites (commit-pinned & SHA-256 verified) |
| `Kokoro-ONNX` (`thewh1teagle/kokoro-onnx`) & `espeakng-loader` | `Apache-2.0` / `GPL-3.0-or-later` | Local CPU trilingual TTS (SHA-256 verified via Model Hub) |
| `faster-whisper` (`CTranslate2`) + `Systran/faster-whisper-small` | `MIT` | Local CPU speech-to-text (JA/ZH primary & universal fallback, commit-pinned & SHA-256 verified via Model Hub) |
| `sherpa-onnx` (`sherpa-onnx-core`) | `Apache-2.0` | Unified local CPU ONNX runtime for Parakeet TDT, Moonshine EN, KeywordSpotter & Pocket TTS |
| `NVIDIA NeMo Parakeet TDT 0.6B v3` (`csukuangfj/sherpa-onnx-nemo-parakeet-tdt-0.6b-v3-int8`) | `CC-BY-4.0` ([license](https://creativecommons.org/licenses/by/4.0/)) | Opt-in local CPU STT for PT/EN (Model Hub, commit-pinned & SHA-256 verified). Attribution: NVIDIA NeMo ([nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3)); modified/quantized to INT8 ONNX by [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). Never redistributed in OpenAmadeus binaries. |
| `Useful Sensors Moonshine Base EN` (`csukuangfj/sherpa-onnx-moonshine-base-en-int8`) | `MIT` | Opt-in low-latency local CPU speech-to-text for EN (Model Hub, commit-pinned & SHA-256 verified) |
| `k2-fsa sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01` | `Apache-2.0` (code) / GigaSpeech XL data notice | Opt-in local CPU wake-word keyword spotting (official `k2-fsa/sherpa-onnx` release, SHA-256 verified). Note: weights were trained on GigaSpeech XL (academic/non-commercial corpus terms) and are downloaded on demand by the user — never redistributed in OpenAmadeus binaries (ref. `k2-fsa/sherpa-onnx#3802`). |
| `DuplexTurn Nano & Small` (`neilonix88/DuplexTurn`, `duplexturn_nano_eou_int8.onnx` & `DuplexTurn-Small`) | `Apache-2.0` | Opt-in local CPU (`Nano`, 14 languages, INT8 ONNX) and local GPU (`Small`, via `gpu_worker`) semantic end-of-utterance turn detectors (commit-pinned & SHA-256 verified via Model Hub) |
| `wav2arkit_cpu` (`myned-ai/wav2arkit_cpu`, ONNX) | `Apache-2.0` | Opt-in local CPU ARKit-52 3D speech-to-face model (0 GB neural VRAM, SHA-256 verified via Model Hub) |
| `LAM_Audio2Expression` (`aigc3d/LAM_Audio2Expression`, weights `3DAIGC/LAM_audio2exp`) | `Apache-2.0` | Opt-in GPU ARKit-52 3D speech-to-face inference in `server/gpu_worker/modules/face3d.py` (minimal PyTorch port; weights downloaded on demand via Model Hub, zero PyTorch in base sidecar) |
| `NVIDIA Audio2Face-3D BYO-NIM gRPC Client Protocol` (`NVIDIA/Audio2Face-3D-Samples`) | `Apache-2.0` | Optional thin gRPC client interface (`server/gpu_worker/modules/byo_nim_grpc.py`, isolated from base CPU sidecar) for user-supplied Audio2Face-3D NIM endpoints |
| `hs-rerank-1` (`hindsight-ai/hs-rerank-1`, ONNX) | `MIT` | Opt-in local CPU semantic recall reranker (`server/app/services/reranker_service.py`, SHA-256 verified via Model Hub) |
| `Qwen3-Embedding` & `Qwen3-Reranker` (`Qwen/Qwen3-Embedding`, `Qwen/Qwen3-Reranker`) | `Apache-2.0` | Opt-in local GPU memory embeddings and recall reranking (`server/gpu_worker/modules/rag_gpu.py`) |
| `Smart Turn v3` (`pipecat-ai/smart-turn-v3`, legacy local-only fallback) | `BSD-2-Clause` | Legacy offline semantic turn detector support when pre-installed locally (auto-download disabled) |
| `Kyutai Pocket TTS` (`csukuangfj2/sherpa-onnx-pocket-tts-int8-2026-01-26`) | `CC-BY-4.0` ([license](https://creativecommons.org/licenses/by/4.0/), weights) / `MIT` & `Apache-2.0` (code) | Opt-in local CPU English TTS via `sherpa-onnx` (Model Hub, commit-pinned & SHA-256 verified). Attribution: Kyutai Labs ([kyutai/pocket-tts](https://huggingface.co/kyutai/pocket-tts)); modified/quantized to INT8 ONNX by [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx). Never redistributed in OpenAmadeus binaries; custom voice references require explicit owner consent (ADR-02). |
| `kyutai-labs/delayed-streams-modeling` (`test_wavs/bria.wav`) | `Apache-2.0` | Default English voice reference sample for Pocket TTS (`default_voice_bria.wav`, downloaded on demand with SHA-256) |
| `intfloat/multilingual-e5-small` (`Xenova/multilingual-e5-small`, ONNX INT8) | `MIT` | Opt-in multilingual PT/EN/JA/ZH CPU memory embeddings (commit-pinned & SHA-256 verified via Model Hub) |
| `sentence-transformers/all-MiniLM-L6-v2` (Chroma ONNX export) | `Apache-2.0` | Offline fallback CPU memory embeddings (SHA-256 verified archive & weights) |
| `Kreuzberg` | `MIT` | Multi-format CPU document ingestion |
| `sqlite-vec` | `MIT` / `Apache-2.0` | Local SQLite vector search |
